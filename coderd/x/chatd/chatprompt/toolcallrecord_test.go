package chatprompt_test

import (
	"context"
	"database/sql"
	"encoding/json"
	"testing"
	"time"

	"charm.land/fantasy"
	"github.com/google/uuid"
	"github.com/sqlc-dev/pqtype"
	"github.com/stretchr/testify/require"

	"github.com/coder/coder/v2/coderd/database"
	"github.com/coder/coder/v2/coderd/x/chatd/chatprompt"
	"github.com/coder/coder/v2/coderd/x/chatd/chattool"
	"github.com/coder/coder/v2/codersdk"
	"github.com/coder/coder/v2/testutil"
)

func TestToolCallRecordRoundTripAndUnknownVersion(t *testing.T) {
	t.Parallel()

	mcpID := uuid.New()
	fileID := uuid.New()
	resp := chattool.WithAttachments(
		fantasy.NewTextResponse("hello\x00world"),
		chattool.AttachmentMetadata{
			FileID:    fileID,
			MediaType: "image/png",
			Name:      "shot.png",
		},
	)
	rec := chatprompt.ToolCallRecord{
		Version:           chatprompt.ToolCallRecordVersion,
		Response:          resp,
		ProviderMetadata:  json.RawMessage(`{"openai":{"detail":"original"}}`),
		MCPServerConfigID: mcpID,
	}

	raw, err := chatprompt.MarshalToolCallRecord(rec)
	require.NoError(t, err)
	require.NotContains(t, string(raw), `\u0000`, "NUL bytes must be encoded for Postgres jsonb")

	decoded, err := chatprompt.UnmarshalToolCallRecord(raw)
	require.NoError(t, err)
	require.Equal(t, rec.Version, decoded.Version)
	require.Equal(t, "hello\x00world", decoded.Response.Content)
	require.Equal(t, rec.Response.Metadata, decoded.Response.Metadata)
	require.JSONEq(t, string(rec.ProviderMetadata), string(decoded.ProviderMetadata))
	require.Equal(t, mcpID, decoded.MCPServerConfigID)

	// Unknown future version must fail decode rather than silently succeeding.
	_, err = chatprompt.UnmarshalToolCallRecord([]byte(`{"v":99,"response":{"content":"ok"}}`))
	require.Error(t, err)

	// Missing response field in v1 must also fail decode instead of decoding as blank success.
	_, err = chatprompt.UnmarshalToolCallRecord([]byte(`{"v":1}`))
	require.Error(t, err)

	// Malformed JSON or unknown version in ProjectedToolResultFromJournalRow
	// resolves to an explicit indeterminate error result.
	ts := time.Date(2026, 5, 1, 10, 0, 0, 0, time.UTC)
	projected := chatprompt.ProjectedToolResultFromJournalRow(
		context.Background(),
		testutil.Logger(t),
		"call-future",
		"my_tool",
		pqtype.NullRawMessage{RawMessage: []byte(`{"v":99}`), Valid: true},
		ts,
	)
	errOutput, ok := projected.Content.Result.(fantasy.ToolResultOutputContentError)
	require.True(t, ok)
	require.Equal(t, chatprompt.ToolCallDecodeErrorMessage, errOutput.Error.Error())
	require.Equal(t, ts, projected.CreatedAt)
}

func TestProjectToolResultMessagesAttachmentsAndUserResult(t *testing.T) {
	t.Parallel()

	ctx := context.Background()
	logger := testutil.Logger(t)
	fileID := uuid.New()
	mcpID := uuid.New()
	ts := time.Date(2026, 5, 1, 12, 0, 0, 0, time.UTC)

	attachResp := chattool.WithAttachments(
		fantasy.NewTextResponse(`{"attached":true}`),
		chattool.AttachmentMetadata{
			FileID:    fileID,
			MediaType: "text/plain",
			Name:      "report.txt",
		},
	)
	acpResp := chattool.WithUserResult(
		fantasy.NewTextResponse(`{"status":"idle","response":"model summary"}`),
		map[string]any{"status": "idle", "messages": []string{"full transcript"}},
	)

	inputs := []chatprompt.ProjectedToolResultInput{
		{
			Content:   chatprompt.ToolResultContentFromResponse("call-1", "attach_file", attachResp, nil),
			CreatedAt: ts,
		},
		{
			Content:           chatprompt.ToolResultContentFromResponse("call-2", "acp_wait_agent", acpResp, nil),
			MCPServerConfigID: mcpID,
			CreatedAt:         ts,
		},
	}

	rows, err := chatprompt.ProjectToolResultMessages(ctx, logger, inputs, chatprompt.ProjectToolResultMessagesOptions{PromoteAttachments: true})
	require.NoError(t, err)
	require.Len(t, rows, 4, "expected promoted assistant file row + attach_file both row + acp user row + acp model row")

	// Row 0: promoted assistant file row.
	require.Equal(t, database.ChatMessageRoleAssistant, rows[0].Role)
	require.Equal(t, database.ChatMessageVisibilityBoth, rows[0].Visibility)
	assistantParts, err := chatprompt.ParseContent(database.ChatMessage{
		Content:        rows[0].Content,
		ContentVersion: chatprompt.CurrentContentVersion,
	})
	require.NoError(t, err)
	require.Len(t, assistantParts, 1)
	require.Equal(t, codersdk.ChatMessagePartTypeFile, assistantParts[0].Type)
	require.Equal(t, fileID, assistantParts[0].FileID.UUID)
	require.Equal(t, "report.txt", assistantParts[0].Name)

	// Row 1: attach_file tool result (visibility='both').
	require.Equal(t, database.ChatMessageRoleTool, rows[1].Role)
	require.Equal(t, database.ChatMessageVisibilityBoth, rows[1].Visibility)

	// Row 2 & 3: acp_wait_agent dual visibility ('user' then 'model').
	require.Equal(t, database.ChatMessageRoleTool, rows[2].Role)
	require.Equal(t, database.ChatMessageVisibilityUser, rows[2].Visibility)
	userParts, err := chatprompt.ParseContent(database.ChatMessage{
		Content:        rows[2].Content,
		ContentVersion: chatprompt.CurrentContentVersion,
	})
	require.NoError(t, err)
	require.Len(t, userParts, 1)
	require.Contains(t, string(userParts[0].Result), "full transcript")
	require.Equal(t, mcpID, userParts[0].MCPServerConfigID.UUID)

	require.Equal(t, database.ChatMessageRoleTool, rows[3].Role)
	require.Equal(t, database.ChatMessageVisibilityModel, rows[3].Visibility)
	modelParts, err := chatprompt.ParseContent(database.ChatMessage{
		Content:        rows[3].Content,
		ContentVersion: chatprompt.CurrentContentVersion,
	})
	require.NoError(t, err)
	require.Len(t, modelParts, 1)
	require.Contains(t, string(modelParts[0].Result), "model summary")
	require.Equal(t, mcpID, modelParts[0].MCPServerConfigID.UUID)
}

func TestBilledIntervalForJournalRowAndUnionDuration(t *testing.T) {
	t.Parallel()

	base := time.Date(2026, 5, 1, 12, 0, 0, 0, time.UTC)

	// Unbilled subagent orchestration tools are excluded.
	_, ok := chatprompt.BilledIntervalForJournalRow(
		"wait_agent",
		base,
		sql.NullTime{Time: base.Add(30 * time.Second), Valid: true},
		base,
		base.Add(60*time.Second),
		base.Add(30*time.Second),
	)
	require.False(t, ok)

	// Completed row uses [startedAt, completedAt].
	ivCompleted, ok := chatprompt.BilledIntervalForJournalRow(
		"execute",
		base,
		sql.NullTime{Time: base.Add(20 * time.Second), Valid: true},
		base,
		base.Add(60*time.Second),
		base.Add(10*time.Minute),
	)
	require.True(t, ok)
	require.Equal(t, base, ivCompleted.Start)
	require.Equal(t, base.Add(20*time.Second), ivCompleted.End)

	// Open dispatched row caps end at min(closedAt, startedAt + budget) so post-crash downtime is not billed.
	ivCapped, ok := chatprompt.BilledIntervalForJournalRow(
		"execute",
		base.Add(10*time.Second),
		sql.NullTime{},
		base,
		base.Add(30*time.Second),
		base.Add(2*time.Hour),
	)
	require.True(t, ok)
	require.Equal(t, base.Add(10*time.Second), ivCapped.Start)
	require.Equal(t, base.Add(40*time.Second), ivCapped.End)

	// Union merges overlapping intervals [0,20s] and [10s,40s] => 40s.
	require.Equal(t, 40*time.Second, chatprompt.BilledIntervalsDuration([]chatprompt.BilledInterval{ivCompleted, ivCapped}))

	// Batch usage message round-trips expected fields.
	content, runtimeMs, ok, err := chatprompt.ToolBatchUsageMessage(40*time.Second, 2)
	require.NoError(t, err)
	require.True(t, ok)
	require.Equal(t, int64(40000), runtimeMs)
	require.Contains(t, string(content.RawMessage), `"type":"tool-batch-usage"`)
	require.Contains(t, string(content.RawMessage), `"billed_ms":40000`)
	require.Contains(t, string(content.RawMessage), `"billed_calls":2`)
}
