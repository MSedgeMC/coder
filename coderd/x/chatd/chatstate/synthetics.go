package chatstate

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"time"

	"charm.land/fantasy"
	"github.com/google/uuid"
	"github.com/sqlc-dev/pqtype"
	"golang.org/x/xerrors"

	"cdr.dev/slog/v3"
	"github.com/coder/coder/v2/coderd/database"
	"github.com/coder/coder/v2/coderd/x/chatd/chatprompt"
	"github.com/coder/coder/v2/coderd/x/chatd/chattool"
	"github.com/coder/coder/v2/codersdk"
)

// AgentCancelResult carries the workspace agent's cancel response and whether
// the agent still had a record of the call.
type AgentCancelResult struct {
	Response fantasy.ToolResponse
	Received bool
}

// ClosePendingToolCallsInput configures [ClosePendingToolCalls].
type ClosePendingToolCallsInput struct {
	Chat      database.Chat
	MessageID int64
	Calls     []fantasy.ToolCallContent
	// Reason is the fallback error text for unresolved calls without a
	// completed journal receipt, an AgentCanceled response, or a dispatched
	// at_most_once row.
	Reason string
	// ClosedAt is the timestamp stamped on canceled tombstones, fallback
	// result CreatedAt fields, and open-call billing windows. Defaults to
	// time.Now().UTC() when zero.
	ClosedAt time.Time
	// AgentCanceled optionally maps provider tool-call ID to the workspace
	// agent's cancel result. When Received is false for an already-dispatched
	// journal row (e.g., agent restarted or expired its entry), ClosePendingToolCalls
	// does not trust "canceled before it ran" and falls back to an indeterminate
	// in-progress error instead.
	AgentCanceled map[string]AgentCancelResult
	// FallbackIntervals optionally provides in-memory execution timings by
	// call index when a call has no journal row.
	FallbackIntervals map[int]chatprompt.BilledInterval
	// TruncateText optionally caps fallback and agent-canceled text content to
	// the model context byte budget.
	TruncateText func(string) string
	// BillDispatched controls whether open 'dispatched' journal rows and
	// FallbackIntervals are billed up to ClosedAt. When false, only completed
	// journal receipts are billed.
	BillDispatched bool
}

// ClosePendingToolCalls claims any completed/expired journal receipts for
// input.Calls, tombstones open calls as 'canceled', projects the ordered
// chat_messages rows (including promoted attachments and dual user/model
// visibility), and appends a single model-only tool-batch-usage row when
// billable runtime is non-zero.
func ClosePendingToolCalls(
	ctx context.Context,
	store database.Store,
	logger slog.Logger,
	input ClosePendingToolCallsInput,
) ([]Message, error) {
	if len(input.Calls) == 0 {
		return nil, nil
	}

	closedAt := input.ClosedAt
	if closedAt.IsZero() {
		closedAt = time.Now().UTC()
	}

	toolCallIDs := chattool.ToolCallIDs(input.Chat.ID, input.MessageID, input.Calls)
	claimedByID := make(map[uuid.UUID]database.ClaimCompletedChatToolCallsByMessageRow)
	journalByID := make(map[uuid.UUID]database.ChatToolCall)
	if input.MessageID > 0 {
		// ClaimCompletedChatToolCallsByMessage locks all open rows (dispatched,
		// completed, expired) FOR UPDATE under the chat lock first, serializing
		// strictly against any concurrent CompleteChatToolCall.
		claimedRows, err := store.ClaimCompletedChatToolCallsByMessage(ctx, database.ClaimCompletedChatToolCallsByMessageParams{
			ChatID:    input.Chat.ID,
			MessageID: input.MessageID,
		})
		if err != nil {
			return nil, xerrors.Errorf("claim completed chat tool calls: %w", err)
		}
		for _, row := range claimedRows {
			claimedByID[row.ID] = row
		}
		allRows, err := store.GetChatToolCallsByMessage(ctx, database.GetChatToolCallsByMessageParams{
			ChatID:    input.Chat.ID,
			MessageID: input.MessageID,
		})
		if err != nil {
			return nil, xerrors.Errorf("load chat tool calls: %w", err)
		}
		for _, row := range allRows {
			journalByID[row.ID] = row
		}
	}

	projectedInputs := make([]chatprompt.ProjectedToolResultInput, 0, len(input.Calls))
	var (
		tombstoneIDs   []uuid.UUID
		tombstoneNames []string
		billedWindows  []chatprompt.BilledInterval
	)
	for i, call := range input.Calls {
		callID, hasID := toolCallIDs[call.ToolCallID]
		if claimed, ok := claimedByID[callID]; hasID && ok {
			completedAt := closedAt
			if claimed.CompletedAt.Valid && !claimed.CompletedAt.Time.IsZero() {
				completedAt = claimed.CompletedAt.Time
			}
			projectedInputs = append(projectedInputs, chatprompt.ProjectedToolResultFromJournalRow(
				ctx, logger, call.ToolCallID, call.ToolName, claimed.Result, completedAt,
			))
			if iv, billed := chatprompt.BilledIntervalForJournalRow(
				call.ToolName,
				claimed.StartedAt,
				claimed.CompletedAt,
				claimed.DispatchedAt,
				claimed.DeadlineAt,
				closedAt,
			); billed {
				billedWindows = append(billedWindows, iv)
			}
			continue
		}

		if hasID {
			tombstoneIDs = append(tombstoneIDs, callID)
			tombstoneNames = append(tombstoneNames, call.ToolName)
		}

		row, hasRow := journalByID[callID]
		isDispatched := hasID && hasRow && row.Status == database.ChatToolCallStatusDispatched
		cancelRes, hasCancelResp := input.AgentCanceled[call.ToolCallID]
		var resp fantasy.ToolResponse
		switch {
		case hasCancelResp && (cancelRes.Received || !isDispatched):
			// Trust Received == true unconditionally. Trust Received == false
			// ("canceled before it ran; no changes were made") only when no
			// dispatched journal row exists; if the call was dispatched, the
			// agent may have restarted or evicted its record after running it.
			resp = cancelRes.Response
		case hasCancelResp && isDispatched:
			resp = fantasy.NewTextErrorResponse(chatprompt.InterruptedAtMostOnceToolMessage)
		case isDispatched && row.RecoveryClass == chatprompt.ToolCallRecoveryClassAtMostOnce:
			resp = fantasy.NewTextErrorResponse(chatprompt.InterruptedAtMostOnceToolMessage)
		default:
			resp = fantasy.NewTextErrorResponse(input.Reason)
		}
		if input.TruncateText != nil {
			resp.Content = input.TruncateText(resp.Content)
		}
		projectedInputs = append(projectedInputs, chatprompt.ProjectedToolResultInput{
			Content:   chatprompt.ToolResultContentFromResponse(call.ToolCallID, call.ToolName, resp, nil),
			CreatedAt: closedAt,
		})

		if !input.BillDispatched {
			continue
		}
		if hasID && hasRow && !row.StartedAt.IsZero() {
			if iv, billed := chatprompt.BilledIntervalForJournalRow(
				call.ToolName,
				row.StartedAt,
				row.CompletedAt,
				row.DispatchedAt,
				row.DeadlineAt,
				closedAt,
			); billed {
				billedWindows = append(billedWindows, iv)
			}
			continue
		}
		if chatprompt.UnbilledSubagentToolNames[call.ToolName] {
			continue
		}
		if iv, ok := input.FallbackIntervals[i]; ok && !iv.Start.IsZero() {
			end := iv.End
			if end.IsZero() {
				end = closedAt
			}
			if !end.Before(iv.Start) {
				billedWindows = append(billedWindows, chatprompt.BilledInterval{Start: iv.Start, End: end})
			}
		}
	}

	if input.MessageID > 0 && len(tombstoneIDs) > 0 {
		if err := store.UpsertCanceledChatToolCalls(ctx, database.UpsertCanceledChatToolCallsParams{
			IDs:        tombstoneIDs,
			ChatID:     input.Chat.ID,
			MessageID:  input.MessageID,
			ToolNames:  tombstoneNames,
			CanceledAt: closedAt,
		}); err != nil {
			return nil, xerrors.Errorf("upsert canceled chat tool calls: %w", err)
		}
	}

	projected, err := chatprompt.ProjectToolResultMessages(ctx, logger, projectedInputs, chatprompt.ProjectToolResultMessagesOptions{PromoteAttachments: true})
	if err != nil {
		return nil, err
	}
	modelConfigID := uuid.NullUUID{
		UUID:  input.Chat.LastModelConfigID,
		Valid: input.Chat.LastModelConfigID != uuid.Nil,
	}
	out := make([]Message, 0, len(projected)+1)
	for _, pm := range projected {
		out = append(out, Message{
			Role:           pm.Role,
			Content:        pm.Content,
			Visibility:     pm.Visibility,
			ContentVersion: chatprompt.CurrentContentVersion,
			ModelConfigID:  modelConfigID,
		})
	}
	if content, runtimeMs, ok, err := chatprompt.ToolBatchUsageMessage(
		chatprompt.BilledIntervalsDuration(billedWindows),
		len(billedWindows),
	); err != nil {
		return nil, err
	} else if ok {
		out = append(out, Message{
			Role:           database.ChatMessageRoleTool,
			Content:        content,
			Visibility:     database.ChatMessageVisibilityModel,
			ContentVersion: chatprompt.CurrentContentVersion,
			ModelConfigID:  modelConfigID,
			RuntimeMs:      sql.NullInt64{Int64: runtimeMs, Valid: true},
		})
	}
	return out, nil
}

// synthesizePendingToolCancellations builds [Message] inserts that satisfy
// every outstanding tool call on the chat's last assistant message.
//
// When dynamicOnly is true, only dynamic tool calls receive synthetic
// cancellation results. When false, any completed or expired receipts in
// chat_tool_calls for that assistant message are claimed and projected
// faithfully, while non-completed calls receive synthetic cancellations and
// 'canceled' tombstones.
//
// Returns (nil, nil) when there is nothing to close.
//
//nolint:revive // dynamicOnly is a domain flag, not a control flag.
func synthesizePendingToolCancellations(
	ctx context.Context,
	store database.Store,
	logger slog.Logger,
	chat database.Chat,
	reason string,
	dynamicOnly bool,
) ([]Message, error) {
	calls, messageID, err := outstandingToolCallsWithMessageID(ctx, store, chat, dynamicOnly)
	if err != nil {
		return nil, err
	}
	if len(calls) == 0 {
		return nil, nil
	}

	if dynamicOnly {
		var out []Message
		for _, call := range calls {
			result := codersdk.ChatMessageToolResult(call.ToolCallID, call.ToolName, json.RawMessage(fmt.Sprintf("%q", reason)), true, false)
			raw, err := chatprompt.MarshalParts([]codersdk.ChatMessagePart{result})
			if err != nil {
				return nil, xerrors.Errorf("marshal synthetic tool result: %w", err)
			}
			out = append(out, Message{
				Role:           database.ChatMessageRoleTool,
				Content:        raw,
				Visibility:     database.ChatMessageVisibilityBoth,
				ContentVersion: chatprompt.CurrentContentVersion,
				ModelConfigID:  uuid.NullUUID{UUID: chat.LastModelConfigID, Valid: true},
			})
		}
		return out, nil
	}

	fantasyCalls := make([]fantasy.ToolCallContent, len(calls))
	for i, call := range calls {
		fantasyCalls[i] = fantasy.ToolCallContent{
			ToolCallID: call.ToolCallID,
			ToolName:   call.ToolName,
		}
	}
	return ClosePendingToolCalls(ctx, store, logger, ClosePendingToolCallsInput{
		Chat:           chat,
		MessageID:      messageID,
		Calls:          fantasyCalls,
		Reason:         reason,
		ClosedAt:       time.Now().UTC(),
		BillDispatched: false,
	})
}

// pendingDynamicToolCallIDs returns the dynamic tool-call IDs on the
// chat's last assistant message that do not yet have a matching
// tool-result message in active history. The returned map is keyed by
// tool-call ID and valued by tool name so callers can build matching
// result messages without re-parsing the assistant content.
func pendingDynamicToolCallIDs(ctx context.Context, store database.Store, chat database.Chat) (map[string]string, error) {
	calls, _, err := outstandingToolCallsWithMessageID(ctx, store, chat, true)
	if err != nil {
		return nil, err
	}
	pending := make(map[string]string, len(calls))
	for _, call := range calls {
		pending[call.ToolCallID] = call.ToolName
	}
	return pending, nil
}

// outstandingToolCalls returns, in assistant-part order, the tool calls on the
// chat's last assistant message that have no matching tool result.
//
//nolint:revive // dynamicOnly is a domain flag, not a control flag.
func outstandingToolCalls(ctx context.Context, store database.Store, chat database.Chat, dynamicOnly bool) ([]codersdk.ChatMessagePart, error) {
	calls, _, err := outstandingToolCallsWithMessageID(ctx, store, chat, dynamicOnly)
	return calls, err
}

// outstandingToolCallsWithMessageID returns, in assistant-part order, the tool
// calls on the chat's last assistant message that have no matching tool result
// in that message or in a tool message after it, along with the assistant
// message ID.
//
//nolint:revive // dynamicOnly is a domain flag, not a control flag.
func outstandingToolCallsWithMessageID(ctx context.Context, store database.Store, chat database.Chat, dynamicOnly bool) ([]codersdk.ChatMessagePart, int64, error) {
	var dynamicToolNames map[string]bool
	if dynamicOnly {
		var err error
		dynamicToolNames, err = parseDynamicToolNamesFromRaw(chat.DynamicTools)
		if err != nil {
			return nil, 0, xerrors.Errorf("parse dynamic tool names: %w", err)
		}
		if len(dynamicToolNames) == 0 {
			return nil, 0, nil
		}
	}
	parts, answered, messageID, err := lastAssistantTurn(ctx, store, chat.ID)
	if err != nil {
		return nil, 0, err
	}
	var out []codersdk.ChatMessagePart
	for _, p := range parts {
		// Provider-executed tool calls are answered server-side by the
		// LLM provider. A synthetic client tool-result for them is
		// invalid replay history: Anthropic rejects a plain tool_result
		// block that references a server_tool_use ID.
		if p.Type != codersdk.ChatMessagePartTypeToolCall || p.ProviderExecuted || answered[p.ToolCallID] {
			continue
		}
		if dynamicOnly && !dynamicToolNames[p.ToolName] {
			continue
		}
		out = append(out, p)
	}
	return out, messageID, nil
}

// lastAssistantTurn returns the parts of the chat's last assistant
// message, the IDs of the tool calls answered in that message or by
// a tool message after it, and the last assistant message ID.
// Provider-executed tool results (e.g. web_search) are persisted inside
// the assistant message itself.
func lastAssistantTurn(ctx context.Context, store database.Store, chatID uuid.UUID) ([]codersdk.ChatMessagePart, map[string]bool, int64, error) {
	lastAssistant, err := store.GetLastChatMessageByRole(ctx, database.GetLastChatMessageByRoleParams{
		ChatID: chatID,
		Role:   database.ChatMessageRoleAssistant,
	})
	if errors.Is(err, sql.ErrNoRows) {
		return nil, nil, 0, nil
	}
	if err != nil {
		return nil, nil, 0, xerrors.Errorf("get last assistant message: %w", err)
	}
	parts, err := chatprompt.ParseContent(lastAssistant)
	if err != nil {
		return nil, nil, 0, xerrors.Errorf("parse assistant message: %w", err)
	}
	afterMsgs, err := store.GetChatMessagesByChatID(ctx, database.GetChatMessagesByChatIDParams{
		ChatID:  chatID,
		AfterID: lastAssistant.ID,
	})
	if err != nil {
		return nil, nil, 0, xerrors.Errorf("get messages after assistant: %w", err)
	}
	answered := make(map[string]bool)
	markAnswered := func(msgParts []codersdk.ChatMessagePart) {
		for _, p := range msgParts {
			if p.Type == codersdk.ChatMessagePartTypeToolResult {
				answered[p.ToolCallID] = true
			}
		}
	}
	markAnswered(parts)
	for _, msg := range afterMsgs {
		if msg.Role != database.ChatMessageRoleTool {
			continue
		}
		messageParts, err := chatprompt.ParseContent(msg)
		if err != nil {
			// An unparsable historical message must not fail the scan;
			// its tool results are treated as unknown.
			continue
		}
		markAnswered(messageParts)
	}
	return parts, answered, lastAssistant.ID, nil
}

// parseDynamicToolNamesFromRaw is a private mirror of
// chatd.parseDynamicToolNames so chatstate does not pull a runtime
// dependency on the chatd package. It accepts a nullable raw JSON
// blob and returns a name set.
func parseDynamicToolNamesFromRaw(raw pqtype.NullRawMessage) (map[string]bool, error) {
	if !raw.Valid || len(raw.RawMessage) == 0 {
		return map[string]bool{}, nil
	}
	var tools []codersdk.DynamicTool
	if err := json.Unmarshal(raw.RawMessage, &tools); err != nil {
		return nil, err
	}
	out := make(map[string]bool, len(tools))
	for _, t := range tools {
		out[t.Name] = true
	}
	return out, nil
}
