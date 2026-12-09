package chatstate_test

import (
	"context"
	"encoding/json"
	"testing"
	"time"

	"charm.land/fantasy"
	"github.com/google/uuid"
	"github.com/sqlc-dev/pqtype"
	"github.com/stretchr/testify/require"

	"github.com/coder/coder/v2/coderd/database"
	"github.com/coder/coder/v2/coderd/x/chatd/chatprompt"
	"github.com/coder/coder/v2/coderd/x/chatd/chatstate"
	"github.com/coder/coder/v2/coderd/x/chatd/chattool"
	"github.com/coder/coder/v2/codersdk"
	"github.com/coder/coder/v2/testutil"
)

func seedAssistantTwoToolCalls(
	ctx context.Context,
	t *testing.T,
	f *testFixture,
	m *chatstate.ChatMachine,
	chatID uuid.UUID,
	call1ID, call1Name, call2ID, call2Name string,
) (int64, database.Chat) {
	t.Helper()
	parts := []codersdk.ChatMessagePart{
		codersdk.ChatMessageToolCall(call1ID, call1Name, json.RawMessage(`{}`)),
		codersdk.ChatMessageToolCall(call2ID, call2Name, json.RawMessage(`{}`)),
	}
	raw, err := chatprompt.MarshalParts(parts)
	require.NoError(t, err)

	var assistantID int64
	chat, err := m.Update(ctx, func(tx *chatstate.Tx, store database.Store, _ *chatstate.ChatSnapshot) error {
		if err := ownChat(ctx, tx, store, chatID); err != nil {
			return err
		}
		res, err := tx.CommitStep(chatstate.CommitStepInput{
			Messages: []chatstate.Message{{
				Role:           database.ChatMessageRoleAssistant,
				Content:        raw,
				Visibility:     database.ChatMessageVisibilityBoth,
				ContentVersion: chatprompt.CurrentContentVersion,
				ModelConfigID:  uuid.NullUUID{UUID: f.Model.ID, Valid: true},
			}},
		})
		if err != nil {
			return err
		}
		assistantID = res.InsertedMessages[0].ID
		return nil
	})
	require.NoError(t, err)
	return assistantID, chat
}

func seedCompletedJournalReceipt(
	ctx context.Context,
	t *testing.T,
	store database.Store,
	chat database.Chat,
	assistantMsgID int64,
	providerCallID string,
	toolName string,
	resp fantasy.ToolResponse,
) uuid.UUID {
	t.Helper()
	callID := chattool.ToolCallID(chat.ID, assistantMsgID, providerCallID)
	now := time.Now().UTC().Truncate(time.Microsecond)
	_, err := store.DispatchChatToolCall(ctx, database.DispatchChatToolCallParams{
		ID:             callID,
		MessageID:      assistantMsgID,
		ToolName:       toolName,
		RecoveryClass:  "at_most_once",
		BudgetMs:       (15 * time.Minute).Milliseconds(),
		StartedAt:      now,
		ChatID:         chat.ID,
		RunnerID:       chat.RunnerID.UUID,
		HistoryVersion: chat.HistoryVersion,
	})
	require.NoError(t, err)

	encoded, err := chatprompt.MarshalToolCallRecord(chatprompt.ToolCallRecord{
		Version:  chatprompt.ToolCallRecordVersion,
		Response: resp,
	})
	require.NoError(t, err)
	rows, err := store.CompleteChatToolCall(ctx, database.CompleteChatToolCallParams{
		Status:      database.ChatToolCallStatusCompleted,
		Result:      json.RawMessage(encoded),
		StartedAt:   now,
		CompletedAt: now.Add(time.Second),
		ID:          callID,
	})
	require.NoError(t, err)
	require.Equal(t, int64(1), rows)
	return callID
}

func TestChatStateJournalReceiptsOnUnownedInterruptSendAndQueuePromotion(t *testing.T) {
	t.Parallel()

	t.Run("UnownedInterruptCommitsCompletedReceiptWithAttachmentAndTombstonesPending", func(t *testing.T) {
		t.Parallel()
		f := newTestFixture(t)
		ctx := testutil.Context(t, testutil.WaitShort)
		created := createTestChat(t, f)
		m := chatstate.NewChatMachine(f.DB, f.Pub, created.Chat.ID)

		assistantID, chat := seedAssistantTwoToolCalls(ctx, t, f, m, created.Chat.ID, "call-attach", "attach_file", "call-slow", "execute")

		fileID := uuid.New()
		attachResp := chattool.WithAttachments(
			fantasy.NewTextResponse(`{"attached":true}`),
			chattool.AttachmentMetadata{FileID: fileID, MediaType: "text/plain", Name: "notes.txt"},
		)
		completedID := seedCompletedJournalReceipt(ctx, t, f.DB, chat, assistantID, "call-attach", "attach_file", attachResp)
		pendingID := chattool.ToolCallID(chat.ID, assistantID, "call-slow")

		// Abandon so the chat becomes unowned running.
		_, err := m.Update(ctx, func(tx *chatstate.Tx, _ database.Store, _ *chatstate.ChatSnapshot) error {
			_, err := tx.Abandon(chatstate.AbandonInput{})
			return err
		})
		require.NoError(t, err)

		var result chatstate.InterruptResult
		_, err = m.Update(ctx, func(tx *chatstate.Tx, _ database.Store, _ *chatstate.ChatSnapshot) error {
			var err error
			result, err = tx.Interrupt(chatstate.InterruptInput{Reason: "stop"})
			return err
		})
		require.NoError(t, err)
		require.True(t, result.FinishedInterruption)
		// Promoted assistant file row + attach_file result + slow synthetic cancellation + tool-batch-usage row.
		require.Len(t, result.CancellationMessages, 4)
		require.Equal(t, database.ChatMessageRoleAssistant, result.CancellationMessages[0].Role)
		fileParts, err := chatprompt.ParseContent(result.CancellationMessages[0])
		require.NoError(t, err)
		require.Len(t, fileParts, 1)
		require.Equal(t, fileID, fileParts[0].FileID.UUID)

		attachParts, err := chatprompt.ParseContent(result.CancellationMessages[1])
		require.NoError(t, err)
		require.False(t, attachParts[0].IsError)
		require.JSONEq(t, `{"attached":true}`, string(attachParts[0].Result))

		slowParts, err := chatprompt.ParseContent(result.CancellationMessages[2])
		require.NoError(t, err)
		require.True(t, slowParts[0].IsError)
		require.Contains(t, string(slowParts[0].Result), "stop")

		require.Equal(t, database.ChatMessageRoleTool, result.CancellationMessages[3].Role)
		require.Equal(t, database.ChatMessageVisibilityModel, result.CancellationMessages[3].Visibility)
		require.Equal(t, int64(1000), result.CancellationMessages[3].RuntimeMs.Int64)

		// Verify journal states: completed -> committed (result cleared), pending -> canceled tombstone.
		completedRow, err := f.DB.GetChatToolCallByID(ctx, completedID)
		require.NoError(t, err)
		require.Equal(t, database.ChatToolCallStatusCommitted, completedRow.Status)
		require.False(t, completedRow.Result.Valid)

		pendingRow, err := f.DB.GetChatToolCallByID(ctx, pendingID)
		require.NoError(t, err)
		require.Equal(t, database.ChatToolCallStatusCanceled, pendingRow.Status)
	})

	t.Run("SendMessageFromE0CommitsCompletedReceipt", func(t *testing.T) {
		t.Parallel()
		f := newTestFixture(t)
		ctx := testutil.Context(t, testutil.WaitShort)
		created := createTestChat(t, f)
		m := chatstate.NewChatMachine(f.DB, f.Pub, created.Chat.ID)

		assistantID, chat := seedAssistantTwoToolCalls(ctx, t, f, m, created.Chat.ID, "call-done", "message_agent", "call-err", "execute")
		completedID := seedCompletedJournalReceipt(ctx, t, f.DB, chat, assistantID, "call-done", "message_agent", fantasy.NewTextResponse(`{"sent":true}`))

		// FinishError parks the chat in E0 while the completed receipt remains in chat_tool_calls.
		_, err := m.Update(ctx, func(tx *chatstate.Tx, _ database.Store, _ *chatstate.ChatSnapshot) error {
			_, err := tx.FinishError(chatstate.FinishErrorInput{
				LastError: pqtype.NullRawMessage{RawMessage: json.RawMessage(`{"message":"boom"}`), Valid: true},
			})
			return err
		})
		require.NoError(t, err)

		var sendRes chatstate.SendMessageResult
		_, err = m.Update(ctx, func(tx *chatstate.Tx, _ database.Store, _ *chatstate.ChatSnapshot) error {
			var err error
			sendRes, err = tx.SendMessage(chatstate.SendMessageInput{
				Message:      userTextMessage("retry please", f.User.ID, f.Model.ID),
				BusyBehavior: chatstate.BusyBehaviorQueue,
				MaxQueueSize: 10,
			})
			return err
		})
		require.NoError(t, err)
		// 2 tool results (real receipt + synthetic cancel) + 1 user message.
		require.Len(t, sendRes.InsertedMessages, 3)

		doneParts, err := chatprompt.ParseContent(sendRes.InsertedMessages[0])
		require.NoError(t, err)
		require.False(t, doneParts[0].IsError)
		require.JSONEq(t, `{"sent":true}`, string(doneParts[0].Result))

		row, err := f.DB.GetChatToolCallByID(ctx, completedID)
		require.NoError(t, err)
		require.Equal(t, database.ChatToolCallStatusCommitted, row.Status)
	})

	t.Run("QueuePromotionFromE1CommitsCompletedReceipt", func(t *testing.T) {
		t.Parallel()
		f := newTestFixture(t)
		ctx := testutil.Context(t, testutil.WaitShort)
		created := createTestChat(t, f)
		m := chatstate.NewChatMachine(f.DB, f.Pub, created.Chat.ID)

		assistantID, chat := seedAssistantTwoToolCalls(ctx, t, f, m, created.Chat.ID, "call-done", "attach_file", "call-slow", "execute")
		fileID := uuid.New()
		attachResp := chattool.WithAttachments(
			fantasy.NewTextResponse(`{"attached":true}`),
			chattool.AttachmentMetadata{FileID: fileID, MediaType: "text/plain", Name: "report.txt"},
		)
		completedID := seedCompletedJournalReceipt(ctx, t, f.DB, chat, assistantID, "call-done", "attach_file", attachResp)

		// Queue a message while running so FinishError lands in E1.
		var queuedID int64
		_, err := m.Update(ctx, func(tx *chatstate.Tx, _ database.Store, _ *chatstate.ChatSnapshot) error {
			res, err := tx.SendMessage(chatstate.SendMessageInput{
				Message:      userTextMessage("queued follow-up", f.User.ID, f.Model.ID),
				BusyBehavior: chatstate.BusyBehaviorQueue,
				MaxQueueSize: 10,
			})
			if err != nil {
				return err
			}
			queuedID = res.QueuedMessage.ID
			_, err = tx.FinishError(chatstate.FinishErrorInput{
				LastError: pqtype.NullRawMessage{RawMessage: json.RawMessage(`{"message":"boom"}`), Valid: true},
			})
			return err
		})
		require.NoError(t, err)
		require.Equal(t, chatstate.StateE1, f.classify(ctx, t, created.Chat.ID))

		// Steering the queued message from E1 promotes it via promoteQueuedRows.
		var steerRes chatstate.SteerQueuedMessageResult
		_, err = m.Update(ctx, func(tx *chatstate.Tx, _ database.Store, _ *chatstate.ChatSnapshot) error {
			var err error
			steerRes, err = tx.SteerQueuedMessage(chatstate.SteerQueuedMessageInput{QueuedMessageID: queuedID})
			return err
		})
		require.NoError(t, err)
		// Promoted assistant file row + attach_file result + slow cancel + usage row + promoted user message.
		require.Len(t, steerRes.InsertedMessages, 5)
		require.Equal(t, database.ChatMessageRoleAssistant, steerRes.InsertedMessages[0].Role)

		attachParts, err := chatprompt.ParseContent(steerRes.InsertedMessages[1])
		require.NoError(t, err)
		require.False(t, attachParts[0].IsError)
		require.JSONEq(t, `{"attached":true}`, string(attachParts[0].Result))

		require.Equal(t, database.ChatMessageVisibilityModel, steerRes.InsertedMessages[3].Visibility)
		require.Equal(t, int64(1000), steerRes.InsertedMessages[3].RuntimeMs.Int64)

		row, err := f.DB.GetChatToolCallByID(ctx, completedID)
		require.NoError(t, err)
		require.Equal(t, database.ChatToolCallStatusCommitted, row.Status)
	})

	t.Run("EditMessageCancelsOpenToolCalls", func(t *testing.T) {
		t.Parallel()
		f := newTestFixture(t)
		ctx := testutil.Context(t, testutil.WaitShort)
		created := createTestChat(t, f)
		m := chatstate.NewChatMachine(f.DB, f.Pub, created.Chat.ID)
		firstUserMsgID := created.InitialMessages[0].ID

		assistantID, chat := seedAssistantTwoToolCalls(ctx, t, f, m, created.Chat.ID, "call-1", "execute", "call-2", "read_file")
		completedID := seedCompletedJournalReceipt(ctx, t, f.DB, chat, assistantID, "call-1", "execute", fantasy.NewTextResponse(`{"ok":true}`))

		_, err := m.Update(ctx, func(tx *chatstate.Tx, _ database.Store, _ *chatstate.ChatSnapshot) error {
			_, err := tx.EditMessage(chatstate.EditMessageInput{
				MessageID: firstUserMsgID,
				CreatedBy: f.User.ID,
				Content:   userTextMessage("edited prompt", f.User.ID, f.Model.ID).Content,
			})
			return err
		})
		require.NoError(t, err)

		row, err := f.DB.GetChatToolCallByID(ctx, completedID)
		require.NoError(t, err)
		require.Equal(t, database.ChatToolCallStatusCanceled, row.Status)
		require.False(t, row.Result.Valid)
	})

	t.Run("ClearContextFromE0CancelsOpenToolCalls", func(t *testing.T) {
		t.Parallel()
		f := newTestFixture(t)
		ctx := testutil.Context(t, testutil.WaitShort)
		created := createTestChat(t, f)
		m := chatstate.NewChatMachine(f.DB, f.Pub, created.Chat.ID)

		assistantID, chat := seedAssistantTwoToolCalls(ctx, t, f, m, created.Chat.ID, "call-done", "attach_file", "call-open", "execute")
		completedID := seedCompletedJournalReceipt(ctx, t, f.DB, chat, assistantID, "call-done", "attach_file", fantasy.NewTextResponse(`{"attached":true}`))

		// Also leave call-open in 'dispatched'.
		openID := chattool.ToolCallID(chat.ID, assistantID, "call-open")
		_, err := f.DB.DispatchChatToolCall(ctx, database.DispatchChatToolCallParams{
			ID:             openID,
			MessageID:      assistantID,
			ToolName:       "execute",
			RecoveryClass:  "agent_deduped",
			BudgetMs:       (15 * time.Minute).Milliseconds(),
			StartedAt:      time.Now().UTC(),
			ChatID:         chat.ID,
			RunnerID:       chat.RunnerID.UUID,
			HistoryVersion: chat.HistoryVersion,
		})
		require.NoError(t, err)

		_, err = m.Update(ctx, func(tx *chatstate.Tx, _ database.Store, _ *chatstate.ChatSnapshot) error {
			_, err := tx.FinishError(chatstate.FinishErrorInput{
				LastError: pqtype.NullRawMessage{RawMessage: json.RawMessage(`{"message":"boom"}`), Valid: true},
			})
			return err
		})
		require.NoError(t, err)

		_, err = m.Update(ctx, func(tx *chatstate.Tx, _ database.Store, _ *chatstate.ChatSnapshot) error {
			_, err := tx.ClearContext(chatstate.ClearContextInput{
				Messages: []chatstate.Message{userTextMessage("cleared", f.User.ID, f.Model.ID)},
			})
			return err
		})
		require.NoError(t, err)

		for _, id := range []uuid.UUID{completedID, openID} {
			row, err := f.DB.GetChatToolCallByID(ctx, id)
			require.NoError(t, err)
			require.Equal(t, database.ChatToolCallStatusCanceled, row.Status)
			require.False(t, row.Result.Valid)
		}
	})
}
