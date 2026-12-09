package chatstate

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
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
	toolCallIDs := chattool.ToolCallIDs(chat.ID, messageID, fantasyCalls)

	claimedByID := make(map[uuid.UUID]database.ClaimCompletedChatToolCallsByMessageRow)
	if messageID > 0 {
		claimedRows, err := store.ClaimCompletedChatToolCallsByMessage(ctx, database.ClaimCompletedChatToolCallsByMessageParams{
			ChatID:    chat.ID,
			MessageID: messageID,
		})
		if err != nil {
			return nil, xerrors.Errorf("claim completed chat tool calls: %w", err)
		}
		for _, row := range claimedRows {
			claimedByID[row.ID] = row
		}
	}

	projectedInputs := make([]chatprompt.ProjectedToolResultInput, 0, len(calls))
	var (
		tombstoneIDs   []uuid.UUID
		tombstoneNames []string
		billedWindows  []billedInterval
	)
	for _, call := range calls {
		callID, hasID := toolCallIDs[call.ToolCallID]
		if claimed, ok := claimedByID[callID]; hasID && ok {
			var completedAt time.Time
			if claimed.CompletedAt.Valid {
				completedAt = claimed.CompletedAt.Time
			}
			projectedInputs = append(projectedInputs, chatprompt.ProjectedToolResultFromJournalRow(
				ctx, slog.Make(), call.ToolCallID, call.ToolName, claimed.Result, completedAt,
			))
			if !unbilledOrchestrationToolNames[call.ToolName] && !claimed.StartedAt.IsZero() && !completedAt.IsZero() {
				billedWindows = append(billedWindows, billedInterval{start: claimed.StartedAt, end: completedAt})
			}
			continue
		}
		if hasID {
			tombstoneIDs = append(tombstoneIDs, callID)
			tombstoneNames = append(tombstoneNames, call.ToolName)
		}
		projectedInputs = append(projectedInputs, chatprompt.ProjectedToolResultInput{
			Content: fantasy.ToolResultContent{
				ToolCallID: call.ToolCallID,
				ToolName:   call.ToolName,
				Result:     fantasy.ToolResultOutputContentError{Error: xerrors.New(reason)},
			},
		})
	}

	if messageID > 0 && len(tombstoneIDs) > 0 {
		if err := store.UpsertCanceledChatToolCalls(ctx, database.UpsertCanceledChatToolCallsParams{
			IDs:        tombstoneIDs,
			ChatID:     chat.ID,
			MessageID:  messageID,
			ToolNames:  tombstoneNames,
			CanceledAt: time.Now().UTC(),
		}); err != nil {
			return nil, xerrors.Errorf("upsert canceled chat tool calls: %w", err)
		}
	}

	projected, err := chatprompt.ProjectToolResultMessages(ctx, slog.Make(), projectedInputs, chatprompt.ProjectToolResultMessagesOptions{PromoteAttachments: true})
	if err != nil {
		return nil, err
	}
	out := make([]Message, 0, len(projected)+1)
	for _, pm := range projected {
		out = append(out, Message{
			Role:           pm.Role,
			Content:        pm.Content,
			Visibility:     pm.Visibility,
			ContentVersion: chatprompt.CurrentContentVersion,
			ModelConfigID:  uuid.NullUUID{UUID: chat.LastModelConfigID, Valid: true},
		})
	}
	if usageMsg, ok, err := syntheticBatchUsageMessage(chat.LastModelConfigID, billedWindows); err != nil {
		return nil, err
	} else if ok {
		out = append(out, usageMsg)
	}
	return out, nil
}

// unbilledOrchestrationToolNames mirrors chatd.unbilledSubagentToolNames so
// parent-side orchestration tools are not double-billed alongside child chats.
var unbilledOrchestrationToolNames = map[string]bool{
	"spawn_agent":          true,
	"wait_agent":           true,
	"message_agent":        true,
	"interrupt_agent":      true,
	"list_agents":          true,
	"list_subagent_models": true,
}

type billedInterval struct {
	start time.Time
	end   time.Time
}

func syntheticBatchUsageMessage(modelConfigID uuid.UUID, intervals []billedInterval) (Message, bool, error) {
	runtimeMs := unionIntervalDuration(intervals).Milliseconds()
	if runtimeMs <= 0 {
		return Message{}, false, nil
	}
	payload, err := json.Marshal(struct {
		BilledMs    int64 `json:"billed_ms"`
		BilledCalls int   `json:"billed_calls"`
	}{
		BilledMs:    runtimeMs,
		BilledCalls: len(intervals),
	})
	if err != nil {
		return Message{}, false, xerrors.Errorf("marshal tool batch usage payload: %w", err)
	}
	content, err := chatprompt.MarshalParts([]codersdk.ChatMessagePart{{
		Type:   codersdk.ChatMessagePartType("tool-batch-usage"),
		Result: payload,
	}})
	if err != nil {
		return Message{}, false, xerrors.Errorf("marshal tool batch usage part: %w", err)
	}
	return Message{
		Role:           database.ChatMessageRoleTool,
		Content:        content,
		Visibility:     database.ChatMessageVisibilityModel,
		ContentVersion: chatprompt.CurrentContentVersion,
		ModelConfigID:  uuid.NullUUID{UUID: modelConfigID, Valid: modelConfigID != uuid.Nil},
		RuntimeMs:      sql.NullInt64{Int64: runtimeMs, Valid: true},
	}, true, nil
}

func unionIntervalDuration(intervals []billedInterval) time.Duration {
	valid := slices.DeleteFunc(slices.Clone(intervals), func(iv billedInterval) bool {
		return iv.end.Before(iv.start)
	})
	if len(valid) == 0 {
		return 0
	}
	slices.SortFunc(valid, func(a, b billedInterval) int {
		return a.start.Compare(b.start)
	})
	curStart, curEnd := valid[0].start, valid[0].end
	var total time.Duration
	for _, iv := range valid[1:] {
		if iv.start.After(curEnd) {
			total += curEnd.Sub(curStart)
			curStart, curEnd = iv.start, iv.end
			continue
		}
		if iv.end.After(curEnd) {
			curEnd = iv.end
		}
	}
	return total + curEnd.Sub(curStart)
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
