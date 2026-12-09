package chatd

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"charm.land/fantasy"
	"github.com/google/uuid"
	"github.com/stretchr/testify/require"

	"cdr.dev/slog/v3/sloggers/slogtest"
	"github.com/coder/coder/v2/coderd/database"
	"github.com/coder/coder/v2/coderd/database/dbgen"
	"github.com/coder/coder/v2/coderd/database/dbtestutil"
	"github.com/coder/coder/v2/coderd/x/agenthooks/dispatch"
	"github.com/coder/coder/v2/coderd/x/chatd/chatloop"
	"github.com/coder/coder/v2/coderd/x/chatd/chatprompt"
	"github.com/coder/coder/v2/coderd/x/chatd/chatstate"
	"github.com/coder/coder/v2/coderd/x/chatd/chattool"
	"github.com/coder/coder/v2/coderd/x/chatd/messagepartbuffer"
	"github.com/coder/coder/v2/codersdk"
	"github.com/coder/coder/v2/codersdk/toolsdk/workspacetools"
	"github.com/coder/coder/v2/codersdk/workspacesdk"
	"github.com/coder/coder/v2/testutil"
	"github.com/coder/quartz"
)

type journalTestMCPTool struct {
	name     string
	readOnly bool
	configID uuid.UUID
	run      func(ctx context.Context, call fantasy.ToolCall) (fantasy.ToolResponse, error)
}

func (t *journalTestMCPTool) Info() fantasy.ToolInfo {
	return fantasy.ToolInfo{Name: t.name}
}

func (t *journalTestMCPTool) Run(ctx context.Context, call fantasy.ToolCall) (fantasy.ToolResponse, error) {
	return t.run(ctx, call)
}

func (t *journalTestMCPTool) ProviderOptions() fantasy.ProviderOptions     { return nil }
func (t *journalTestMCPTool) SetProviderOptions(_ fantasy.ProviderOptions) {}
func (t *journalTestMCPTool) IsReadOnlyMCPTool() bool                      { return t.readOnly }
func (t *journalTestMCPTool) MCPServerConfigID() uuid.UUID                 { return t.configID }

type journalTestSerialTool struct {
	name string
	run  func(ctx context.Context, call fantasy.ToolCall) (fantasy.ToolResponse, error)
}

func (t *journalTestSerialTool) Info() fantasy.ToolInfo {
	return fantasy.ToolInfo{Name: t.name}
}

func (t *journalTestSerialTool) Run(ctx context.Context, call fantasy.ToolCall) (fantasy.ToolResponse, error) {
	return t.run(ctx, call)
}

func (t *journalTestSerialTool) ProviderOptions() fantasy.ProviderOptions     { return nil }
func (t *journalTestSerialTool) SetProviderOptions(_ fantasy.ProviderOptions) {}
func (t *journalTestSerialTool) SerialToolCalls() bool                        { return true }

type journalTestFindTools struct {
	observedNames   []string
	observedErrored []bool
	runs            atomic.Int32
}

func (t *journalTestFindTools) Info() fantasy.ToolInfo {
	return fantasy.ToolInfo{Name: chattool.FindToolsName}
}

func (t *journalTestFindTools) Run(_ context.Context, _ fantasy.ToolCall) (fantasy.ToolResponse, error) {
	t.runs.Add(1)
	return fantasy.NewTextResponse(`{"tools":[]}`), nil
}

func (t *journalTestFindTools) ProviderOptions() fantasy.ProviderOptions     { return nil }
func (t *journalTestFindTools) SetProviderOptions(_ fantasy.ProviderOptions) {}
func (t *journalTestFindTools) SerialToolCalls() bool                        { return true }
func (t *journalTestFindTools) ObserveStepToolResults(names []string, errored []bool) {
	t.observedNames = append([]string(nil), names...)
	t.observedErrored = append([]bool(nil), errored...)
}

type journalTestChatEnv struct {
	db             database.Store
	rawDB          *sql.DB
	chat           database.Chat
	runnerID       uuid.UUID
	workerID       uuid.UUID
	assistantMsgID int64
	modelConfigID  uuid.UUID
}

func newJournalTestChatEnv(t *testing.T, ctx context.Context, calls []codersdk.ChatMessagePart) journalTestChatEnv {
	t.Helper()
	db, ps, rawDB := dbtestutil.NewDBWithSQLDB(t)
	user := dbgen.User(t, db, database.User{})
	org := dbgen.Organization(t, db, database.Organization{})
	dbgen.OrganizationMember(t, db, database.OrganizationMember{UserID: user.ID, OrganizationID: org.ID})
	dbgen.ChatProvider(t, db, database.ChatProvider{Provider: "openai", DisplayName: "OpenAI"})
	model := dbgen.ChatModelConfig(t, db, database.ChatModelConfig{
		Model:          "gpt-test",
		ContextLimit:   128000,
		OrganizationID: org.ID,
	})

	userRaw, err := chatprompt.MarshalParts([]codersdk.ChatMessagePart{codersdk.ChatMessageText("hi")})
	require.NoError(t, err)
	created, err := chatstate.CreateChat(ctx, db, ps, chatstate.CreateChatInput{
		OrganizationID:    org.ID,
		OwnerID:           user.ID,
		LastModelConfigID: model.ID,
		Title:             "journal-test",
		ClientType:        database.ChatClientTypeUi,
		InitialMessages: []chatstate.Message{{
			Role:           database.ChatMessageRoleUser,
			Content:        userRaw,
			Visibility:     database.ChatMessageVisibilityBoth,
			ContentVersion: chatprompt.CurrentContentVersion,
			ModelConfigID:  uuid.NullUUID{UUID: model.ID, Valid: true},
			CreatedBy:      uuid.NullUUID{UUID: user.ID, Valid: true},
		}},
	})
	require.NoError(t, err)

	workerID := uuid.New()
	runnerID := uuid.New()
	machine := chatstate.NewChatMachine(db, ps, created.Chat.ID)

	assistantRaw, err := chatprompt.MarshalParts(calls)
	require.NoError(t, err)

	var assistantMsgID int64
	chat, err := machine.Update(ctx, func(tx *chatstate.Tx, _ database.Store, _ *chatstate.ChatSnapshot) error {
		if _, err := tx.Acquire(chatstate.AcquireInput{
			WorkerID: workerID,
			RunnerID: runnerID,
		}); err != nil {
			return err
		}
		res, err := tx.CommitStep(chatstate.CommitStepInput{
			Messages: []chatstate.Message{{
				Role:           database.ChatMessageRoleAssistant,
				Content:        assistantRaw,
				Visibility:     database.ChatMessageVisibilityBoth,
				ContentVersion: chatprompt.CurrentContentVersion,
				ModelConfigID:  uuid.NullUUID{UUID: model.ID, Valid: true},
			}},
		})
		if err != nil {
			return err
		}
		assistantMsgID = res.InsertedMessages[0].ID
		return nil
	})
	require.NoError(t, err)

	return journalTestChatEnv{
		db:             db,
		rawDB:          rawDB,
		chat:           chat,
		runnerID:       runnerID,
		workerID:       workerID,
		assistantMsgID: assistantMsgID,
		modelConfigID:  model.ID,
	}
}

func TestDeriveToolCallBudgetAndClassifyToolRecovery(t *testing.T) {
	t.Parallel()

	budget, hasDecl := deriveToolCallBudget("execute", `{"command":"sleep 10","timeout":"20m"}`, 0)
	require.True(t, hasDecl)
	require.Equal(t, 22*time.Minute, budget)

	budget, hasDecl = deriveToolCallBudget("execute", `{"command":"sleep 10 &","timeout":"20m"}`, 0)
	require.False(t, hasDecl)
	require.Equal(t, defaultToolBudget, budget)

	budget, hasDecl = deriveToolCallBudget("wait_agent", `{"chat_id":"abc","timeout_seconds":600}`, 0)
	require.True(t, hasDecl)
	require.Equal(t, 12*time.Minute, budget)

	budget, hasDecl = deriveToolCallBudget("wait_agent", `{"chat_id":"abc","timeout_seconds":999999999999}`, 0)
	require.True(t, hasDecl)
	require.Equal(t, maxBudgetDuration, budget)

	budget, hasDecl = deriveToolCallBudget("acp_wait_agent", `{"timeout_seconds":0}`, 0)
	require.True(t, hasDecl)
	require.Equal(t, toolBudgetHeadroom, budget)

	budget, hasDecl = deriveToolCallBudget("create_workspace", `{}`, 0)
	require.False(t, hasDecl)
	require.Equal(t, workspaceCreateStartBudget, budget)

	budget, hasDecl = deriveToolCallBudget("stop_workspace", `{}`, 0)
	require.False(t, hasDecl)
	require.Equal(t, workspaceStopBudget, budget)

	budget, hasDecl = deriveToolCallBudget("computer", `{"action":"wait","duration":240}`, 0)
	require.False(t, hasDecl)
	require.Equal(t, 6*time.Minute, budget)

	budget, hasDecl = deriveToolCallBudget("advisor", `{}`, 20*time.Minute)
	require.False(t, hasDecl)
	require.Equal(t, 25*time.Minute, budget)

	// Recovery classification including external MCP ReadOnlyHint.
	roMCP := &journalTestMCPTool{name: "srv__get", readOnly: true}
	rwMCP := &journalTestMCPTool{name: "srv__mutate", readOnly: false}
	require.Equal(t, recoveryClassReplayable, classifyToolRecovery(roMCP.name, roMCP))
	require.Equal(t, recoveryClassAtMostOnce, classifyToolRecovery(rwMCP.name, rwMCP))
	require.Equal(t, recoveryClassWait, classifyToolRecovery("wait_agent", nil))
	require.Equal(t, recoveryClassAgentDeduped, classifyToolRecovery("execute", nil))
	require.Equal(t, recoveryClassAtMostOnce, classifyToolRecovery("message_agent", nil))
	require.Equal(t, recoveryClassAgentDeduped, classifyToolRecovery("ws__tool", &chattool.WorkspaceMCPTool{}))
}

func TestToolCallJournal_FastSiblingReplayAndSlowRetry(t *testing.T) {
	t.Parallel()

	ctx := testutil.Context(t, testutil.WaitShort)
	env := newJournalTestChatEnv(t, ctx, []codersdk.ChatMessagePart{
		codersdk.ChatMessageToolCall("call-fast", "attach_file", json.RawMessage(`{}`)),
		codersdk.ChatMessageToolCall("call-acp", "acp_wait_agent", json.RawMessage(`{}`)),
		codersdk.ChatMessageToolCall("call-slow", "read_file", json.RawMessage(`{}`)),
	})

	// Test both attachment preservation and user_result preservation via two fast siblings.
	fileID := uuid.New()
	var fastRuns, acpRuns, slowRuns atomic.Int32
	fastTool := &journalTestMCPTool{
		name: "attach_file",
		run: func(_ context.Context, _ fantasy.ToolCall) (fantasy.ToolResponse, error) {
			fastRuns.Add(1)
			return chattool.WithAttachments(
				fantasy.NewTextResponse(`{"attached":true}`),
				chattool.AttachmentMetadata{FileID: fileID, MediaType: "image/png", Name: "shot.png"},
			), nil
		},
	}
	acpTool := &journalTestMCPTool{
		name: "acp_wait_agent",
		run: func(_ context.Context, _ fantasy.ToolCall) (fantasy.ToolResponse, error) {
			acpRuns.Add(1)
			return chattool.WithUserResult(
				fantasy.NewTextResponse(`{"status":"idle"}`),
				map[string]any{"user_view": "ok"},
			), nil
		},
	}

	// Attempt 1: fast completes, slow blocks until attempt1Ctx cancels (simulating 15m timer/crash).
	attempt1Ctx, cancelAttempt1 := context.WithCancel(ctx)
	var fastCompleted atomic.Int32
	fastDone := make(chan struct{})
	slowTool := &journalTestMCPTool{
		name: "read_file",
		run: func(callCtx context.Context, _ fantasy.ToolCall) (fantasy.ToolResponse, error) {
			n := slowRuns.Add(1)
			if n == 1 {
				<-fastDone
				cancelAttempt1()
				<-callCtx.Done()
				return fantasy.NewTextErrorResponse("swallowed cancel"), nil
			}
			return fantasy.NewTextResponse(`{"content":"recovered"}`), nil
		},
	}

	calls := []fantasy.ToolCallContent{
		{ToolCallID: "call-fast", ToolName: "attach_file", Input: `{}`},
		{ToolCallID: "call-acp", ToolName: "acp_wait_agent", Input: `{}`},
		{ToolCallID: "call-slow", ToolName: "read_file", Input: `{}`},
	}
	ids := chattool.ToolCallIDs(env.chat.ID, env.assistantMsgID, calls)

	clk := quartz.NewMock(t)
	t0 := time.Date(2026, 6, 1, 10, 0, 0, 0, time.UTC)
	clk.Set(t0)

	// Wrap journal so slow waits until both fast siblings finish persisting.
	journal1 := newDBToolCallJournal(env.db, clk, testutil.Logger(t), env.chat, env.runnerID, env.chat.HistoryVersion, env.assistantMsgID, ids, nil, 0, nil)
	wrappedJournal1 := &signalingJournal{
		ToolCallJournal: journal1,
		onComplete: func(callID string) {
			if callID == "call-fast" || callID == "call-acp" {
				if fastCompleted.Add(1) == 2 {
					close(fastDone)
				}
			}
		},
	}

	_, err := chatloop.ExecuteLocalTools(attempt1Ctx, chatloop.ExecuteLocalToolsOptions{
		Tools:     []fantasy.AgentTool{fastTool, acpTool, slowTool},
		ToolCalls: calls,
		Journal:   wrappedJournal1,
		Logger:    testutil.Logger(t),
		Clock:     clk,
	})
	require.ErrorIs(t, err, context.Canceled)
	require.Equal(t, int32(1), fastRuns.Load())
	require.Equal(t, int32(1), acpRuns.Load())
	require.Equal(t, int32(1), slowRuns.Load())

	// Attempt 2: both fast siblings replay without re-running; slow resumes and completes.
	clk.Set(t0.Add(2 * time.Minute))
	journal2 := newDBToolCallJournal(env.db, clk, testutil.Logger(t), env.chat, env.runnerID, env.chat.HistoryVersion, env.assistantMsgID, ids, nil, 0, nil)
	step, err := chatloop.ExecuteLocalTools(ctx, chatloop.ExecuteLocalToolsOptions{
		Tools:     []fantasy.AgentTool{fastTool, acpTool, slowTool},
		ToolCalls: calls,
		Journal:   journal2,
		Logger:    testutil.Logger(t),
		Clock:     clk,
	})
	require.NoError(t, err)
	require.Equal(t, int32(1), fastRuns.Load(), "attach_file must replay cached receipt without re-executing")
	require.Equal(t, int32(1), acpRuns.Load(), "acp_wait_agent must replay cached receipt without re-executing")
	require.Equal(t, int32(2), slowRuns.Load(), "slow replayable sibling must resume")
	require.Len(t, step.Content, 3)

	tr0, ok := fantasy.AsContentType[fantasy.ToolResultContent](step.Content[0])
	require.True(t, ok)
	attachments, err := chattool.AttachmentsFromMetadata(tr0.ClientMetadata)
	require.NoError(t, err)
	require.Len(t, attachments, 1)
	require.Equal(t, fileID, attachments[0].FileID)

	tr1, ok := fantasy.AsContentType[fantasy.ToolResultContent](step.Content[1])
	require.True(t, ok)
	userRes, err := chattool.UserResultFromMetadata(tr1.ClientMetadata)
	require.NoError(t, err)
	require.JSONEq(t, `{"user_view":"ok"}`, string(userRes))
}

type signalingJournal struct {
	chatloop.ToolCallJournal
	onComplete func(providerCallID string)
}

func (s *signalingJournal) Complete(ctx context.Context, input chatloop.JournalCompleteInput) (chatloop.JournalCompleteResult, error) {
	res, err := s.ToolCallJournal.Complete(ctx, input)
	if err == nil && s.onComplete != nil {
		s.onComplete(input.Call.ToolCallID)
	}
	return res, err
}

func TestToolCallJournal_AtMostOnceVsReadOnlyMCPAndExpiry(t *testing.T) {
	t.Parallel()

	ctx := testutil.Context(t, testutil.WaitShort)
	env := newJournalTestChatEnv(t, ctx, []codersdk.ChatMessagePart{
		codersdk.ChatMessageToolCall("call-mut", "srv__mutate", json.RawMessage(`{}`)),
		codersdk.ChatMessageToolCall("call-ro", "srv__read", json.RawMessage(`{}`)),
		codersdk.ChatMessageToolCall("call-wait", "wait_agent", json.RawMessage(`{"chat_id":"11111111-1111-1111-1111-111111111111","timeout_seconds":60}`)),
		codersdk.ChatMessageToolCall("call-exec", "execute", json.RawMessage(`{"command":"sleep 30","timeout":"30s"}`)),
	})

	var mutRuns, roRuns, waitRuns, execRuns atomic.Int32
	mutTool := &journalTestMCPTool{
		name:     "srv__mutate",
		readOnly: false,
		run: func(_ context.Context, _ fantasy.ToolCall) (fantasy.ToolResponse, error) {
			mutRuns.Add(1)
			return fantasy.NewTextResponse(`{"mutated":true}`), nil
		},
	}
	roTool := &journalTestMCPTool{
		name:     "srv__read",
		readOnly: true,
		run: func(_ context.Context, _ fantasy.ToolCall) (fantasy.ToolResponse, error) {
			roRuns.Add(1)
			return fantasy.NewTextResponse(`{"read":"ok"}`), nil
		},
	}
	waitTool := &journalTestMCPTool{
		name: "wait_agent",
		run: func(_ context.Context, _ fantasy.ToolCall) (fantasy.ToolResponse, error) {
			waitRuns.Add(1)
			return fantasy.NewTextResponse(`{"status":"waiting"}`), nil
		},
	}
	execTool := &journalTestMCPTool{
		name: "execute",
		run: func(_ context.Context, _ fantasy.ToolCall) (fantasy.ToolResponse, error) {
			execRuns.Add(1)
			return fantasy.NewTextResponse(`{"success":true}`), nil
		},
	}

	calls := []fantasy.ToolCallContent{
		{ToolCallID: "call-mut", ToolName: "srv__mutate", Input: `{}`},
		{ToolCallID: "call-ro", ToolName: "srv__read", Input: `{}`},
		{ToolCallID: "call-wait", ToolName: "wait_agent", Input: `{"chat_id":"11111111-1111-1111-1111-111111111111","timeout_seconds":60}`},
		{ToolCallID: "call-exec", ToolName: "execute", Input: `{"command":"sleep 30","timeout":"30s"}`},
	}
	ids := chattool.ToolCallIDs(env.chat.ID, env.assistantMsgID, calls)

	// Simulate pod crash mid-flight: all 4 rows exist as 'dispatched'.
	// Make call-wait and call-exec expired (deadline_at in the past), while
	// call-mut and call-ro still have budget remaining.
	now := time.Now().UTC().Truncate(time.Microsecond)
	for _, tc := range calls {
		tool := map[string]fantasy.AgentTool{
			"srv__mutate": mutTool,
			"srv__read":   roTool,
			"wait_agent":  waitTool,
			"execute":     execTool,
		}[tc.ToolName]
		_, err := env.db.DispatchChatToolCall(ctx, database.DispatchChatToolCallParams{
			ID:             ids[tc.ToolCallID],
			MessageID:      env.assistantMsgID,
			ToolName:       tc.ToolName,
			RecoveryClass:  classifyToolRecovery(tc.ToolName, tool),
			BudgetMs:       int64((15 * time.Minute).Milliseconds()),
			StartedAt:      now,
			ChatID:         env.chat.ID,
			RunnerID:       env.runnerID,
			HistoryVersion: env.chat.HistoryVersion,
		})
		require.NoError(t, err)
	}
	// Backdate deadline_at for wait_agent and execute so db_now >= deadline_at.
	_, err := env.rawDB.ExecContext(ctx, `
		UPDATE chat_tool_calls
		SET deadline_at = statement_timestamp() - interval '1 minute'
		WHERE id IN ($1, $2)
	`, ids["call-wait"], ids["call-exec"])
	require.NoError(t, err)

	journal := newDBToolCallJournal(env.db, quartz.NewReal(), testutil.Logger(t), env.chat, env.runnerID, env.chat.HistoryVersion, env.assistantMsgID, ids, nil, 0, nil)
	step, err := chatloop.ExecuteLocalTools(ctx, chatloop.ExecuteLocalToolsOptions{
		Tools:     []fantasy.AgentTool{mutTool, roTool, waitTool, execTool},
		ToolCalls: calls,
		Journal:   journal,
		Logger:    testutil.Logger(t),
		Clock:     quartz.NewReal(),
	})
	require.NoError(t, err)

	require.Equal(t, int32(0), mutRuns.Load(), "at_most_once MCP without ReadOnlyHint must NOT re-run")
	require.Equal(t, int32(1), roRuns.Load(), "MCP with ReadOnlyHint=true MUST re-run within budget")
	require.Equal(t, int32(0), waitRuns.Load(), "expired wait_agent must synthesize timeout without running")
	require.Equal(t, int32(0), execRuns.Load(), "expired execute must synthesize error without running")

	// Check call-mut: uncertainty error.
	trMut, ok := fantasy.AsContentType[fantasy.ToolResultContent](step.Content[0])
	require.True(t, ok)
	errMut, isErr := trMut.Result.(fantasy.ToolResultOutputContentError)
	require.True(t, isErr)
	require.Contains(t, errMut.Error.Error(), "already in progress when the server restarted")

	// Check call-ro: succeeded.
	trRO, ok := fantasy.AsContentType[fantasy.ToolResultContent](step.Content[1])
	require.True(t, ok)
	txtRO, isTxt := trRO.Result.(fantasy.ToolResultOutputContentText)
	require.True(t, isTxt)
	require.JSONEq(t, `{"read":"ok"}`, txtRO.Text)

	// Check call-wait: non-error timed_out result.
	trWait, ok := fantasy.AsContentType[fantasy.ToolResultContent](step.Content[2])
	require.True(t, ok)
	txtWait, isTxt := trWait.Result.(fantasy.ToolResultOutputContentText)
	require.True(t, isTxt, "expired wait_agent must be a non-error text result")
	require.Contains(t, txtWait.Text, `"timed_out":true`)

	// Check call-exec: error with background_process_id.
	trExec, ok := fantasy.AsContentType[fantasy.ToolResultContent](step.Content[3])
	require.True(t, ok)
	errExec, isErr := trExec.Result.(fantasy.ToolResultOutputContentError)
	require.True(t, isErr)
	require.Contains(t, errExec.Error.Error(), "exceeded its time budget")
	require.Contains(t, errExec.Error.Error(), ids["call-exec"].String())
}

func TestToolCallJournal_ZombieFenceAndSerialHaltAndCASBlock(t *testing.T) {
	t.Parallel()

	ctx := testutil.Context(t, testutil.WaitShort)
	env := newJournalTestChatEnv(t, ctx, []codersdk.ChatMessagePart{
		codersdk.ChatMessageToolCall("call-c1", "computer", json.RawMessage(`{"action":"screenshot"}`)),
		codersdk.ChatMessageToolCall("call-c2", "computer", json.RawMessage(`{"action":"screenshot"}`)),
	})

	calls := []fantasy.ToolCallContent{
		{ToolCallID: "call-c1", ToolName: "computer", Input: `{"action":"screenshot"}`},
		{ToolCallID: "call-c2", ToolName: "computer", Input: `{"action":"screenshot"}`},
	}
	ids := chattool.ToolCallIDs(env.chat.ID, env.assistantMsgID, calls)

	var c2Runs atomic.Int32
	serialComp := &journalTestSerialTool{
		name: "computer",
		run: func(_ context.Context, call fantasy.ToolCall) (fantasy.ToolResponse, error) {
			if call.ID == "call-c1" {
				// Simulate another pod taking ownership of the chat while C1 is running.
				_, err := env.rawDB.ExecContext(ctx, `UPDATE chats SET runner_id = $1 WHERE id = $2`, uuid.New(), env.chat.ID)
				require.NoError(t, err)
				return fantasy.NewTextResponse(`{"step":1}`), nil
			}
			c2Runs.Add(1)
			return fantasy.NewTextResponse(`{"step":2}`), nil
		},
	}

	journal := newDBToolCallJournal(env.db, quartz.NewReal(), testutil.Logger(t), env.chat, env.runnerID, env.chat.HistoryVersion, env.assistantMsgID, ids, nil, 0, nil)
	_, err := chatloop.ExecuteLocalTools(ctx, chatloop.ExecuteLocalToolsOptions{
		Tools:     []fantasy.AgentTool{serialComp},
		ToolCalls: calls,
		Journal:   journal,
		Logger:    testutil.Logger(t),
		Clock:     quartz.NewReal(),
	})
	require.ErrorIs(t, err, errTaskExpectedExit, "stale runner losing lease must abort before starting C2")
	require.Equal(t, int32(0), c2Runs.Load(), "C2 must never execute once lease is lost")

	// Verify zombie CAS after commit/cancel updates 0 rows.
	require.NoError(t, env.db.CommitChatToolCallsByMessage(ctx, database.CommitChatToolCallsByMessageParams{
		ChatID:    env.chat.ID,
		MessageID: env.assistantMsgID,
	}))
	rows, err := env.db.CompleteChatToolCall(ctx, database.CompleteChatToolCallParams{
		Status:      database.ChatToolCallStatusCompleted,
		Result:      json.RawMessage(`{"v":1}`),
		CompletedAt: time.Now().UTC(),
		ID:          ids["call-c1"],
	})
	require.NoError(t, err)
	require.Equal(t, int64(0), rows, "zombie CAS after committed must update 0 rows")
}

func TestToolCallJournal_FindToolsSkipSpawnDispatchErrorAndUnknownVersion(t *testing.T) {
	t.Parallel()

	ctx := testutil.Context(t, testutil.WaitShort)
	env := newJournalTestChatEnv(t, ctx, []codersdk.ChatMessagePart{
		codersdk.ChatMessageToolCall("call-mcp", "srv__fail", json.RawMessage(`{}`)),
		codersdk.ChatMessageToolCall("call-find", chattool.FindToolsName, json.RawMessage(`{}`)),
		codersdk.ChatMessageToolCall("call-spawn", spawnAgentToolName, json.RawMessage(`{}`)),
		codersdk.ChatMessageToolCall("call-future", "read_file", json.RawMessage(`{}`)),
	})

	calls := []fantasy.ToolCallContent{
		{ToolCallID: "call-mcp", ToolName: "srv__fail", Input: `{}`},
		{ToolCallID: "call-find", ToolName: chattool.FindToolsName, Input: `{}`},
		{ToolCallID: "call-spawn", ToolName: spawnAgentToolName, Input: `{}`},
		{ToolCallID: "call-future", ToolName: "read_file", Input: `{}`},
	}
	ids := chattool.ToolCallIDs(env.chat.ID, env.assistantMsgID, calls)

	// Seed call-mcp as completed error and call-future as unknown v=99 record.
	now := time.Now().UTC().Truncate(time.Microsecond)
	for _, seed := range []struct {
		callID string
		name   string
		raw    string
	}{
		{"call-mcp", "srv__fail", `{"v":1,"response":{"content":"boom","is_error":true}}`},
		{"call-future", "read_file", `{"v":99,"response":{"content":"future"}}`},
	} {
		_, err := env.db.DispatchChatToolCall(ctx, database.DispatchChatToolCallParams{
			ID:             ids[seed.callID],
			MessageID:      env.assistantMsgID,
			ToolName:       seed.name,
			RecoveryClass:  recoveryClassReplayable,
			BudgetMs:       int64((15 * time.Minute).Milliseconds()),
			StartedAt:      now,
			ChatID:         env.chat.ID,
			RunnerID:       env.runnerID,
			HistoryVersion: env.chat.HistoryVersion,
		})
		require.NoError(t, err)
		rows, err := env.db.CompleteChatToolCall(ctx, database.CompleteChatToolCallParams{
			Status:      database.ChatToolCallStatusCompleted,
			Result:      json.RawMessage(seed.raw),
			CompletedAt: now.Add(time.Second),
			ID:          ids[seed.callID],
		})
		require.NoError(t, err)
		require.Equal(t, int64(1), rows)
	}

	var mcpRuns, futureRuns atomic.Int32
	mcpTool := &journalTestMCPTool{
		name: "srv__fail",
		run: func(_ context.Context, _ fantasy.ToolCall) (fantasy.ToolResponse, error) {
			mcpRuns.Add(1)
			return fantasy.NewTextResponse("should not run"), nil
		},
	}
	findTool := &journalTestFindTools{}
	dispatchErr := &dispatch.Error{Err: errors.New("hook failed")}
	spawnTool := &journalTestMCPTool{
		name: spawnAgentToolName,
		run: func(_ context.Context, _ fantasy.ToolCall) (fantasy.ToolResponse, error) {
			return fantasy.ToolResponse{}, dispatchErr
		},
	}
	futureTool := &journalTestMCPTool{
		name: "read_file",
		run: func(_ context.Context, _ fantasy.ToolCall) (fantasy.ToolResponse, error) {
			futureRuns.Add(1)
			return fantasy.NewTextResponse("must not re-run"), nil
		},
	}

	ignoreErrLogger := slogtest.Make(t, &slogtest.Options{IgnoreErrors: true})
	journal := newDBToolCallJournal(env.db, quartz.NewReal(), ignoreErrLogger, env.chat, env.runnerID, env.chat.HistoryVersion, env.assistantMsgID, ids, nil, 0, nil)
	step, err := chatloop.ExecuteLocalTools(ctx, chatloop.ExecuteLocalToolsOptions{
		Tools:     []fantasy.AgentTool{mcpTool, findTool, spawnTool, futureTool},
		ToolCalls: calls,
		Journal:   journal,
		Logger:    ignoreErrLogger,
		Clock:     quartz.NewReal(),
	})
	require.NoError(t, err)

	// 1. find_tools skipped journal, ran serially, and observed srv__fail's IsError=true.
	require.Equal(t, int32(1), findTool.runs.Load())
	require.Equal(t, int32(0), mcpRuns.Load())
	_, err = env.db.GetChatToolCallByID(ctx, ids["call-find"])
	require.ErrorIs(t, err, sql.ErrNoRows, "find_tools must not create a journal row")
	require.Equal(t, []string{"srv__fail", chattool.FindToolsName, spawnAgentToolName, "read_file"}, findTool.observedNames)
	require.True(t, findTool.observedErrored[0], "find_tools must observe cached MCP IsError=true")

	// 2. spawn_agent *dispatch.Error was NOT journaled and stays typed in step.Content.
	spawnRow, err := env.db.GetChatToolCallByID(ctx, ids["call-spawn"])
	require.NoError(t, err)
	require.Equal(t, database.ChatToolCallStatusDispatched, spawnRow.Status, "Go error must not be cached as completed")
	trSpawn, ok := fantasy.AsContentType[fantasy.ToolResultContent](step.Content[2])
	require.True(t, ok)
	errSpawn, isErr := trSpawn.Result.(fantasy.ToolResultOutputContentError)
	require.True(t, isErr)
	require.ErrorAs(t, errSpawn.Error, new(*dispatch.Error))

	// 3. Unknown future version v=99 resolved to indeterminate error without re-running.
	require.Equal(t, int32(0), futureRuns.Load())
	trFuture, ok := fantasy.AsContentType[fantasy.ToolResultContent](step.Content[3])
	require.True(t, ok)
	errFuture, isErr := trFuture.Result.(fantasy.ToolResultOutputContentError)
	require.True(t, isErr)
	require.Equal(t, chatprompt.ToolCallDecodeErrorMessage, errFuture.Error.Error())
}

func TestToolCallJournal_OwnedInterruptProjectsReceiptsAndTombstones(t *testing.T) {
	t.Parallel()

	ctx := testutil.Context(t, testutil.WaitShort)
	env := newJournalTestChatEnv(t, ctx, []codersdk.ChatMessagePart{
		codersdk.ChatMessageToolCall("call-attach", "attach_file", json.RawMessage(`{}`)),
		codersdk.ChatMessageToolCall("call-acp", "acp_wait_agent", json.RawMessage(`{}`)),
		codersdk.ChatMessageToolCall("call-exec", "execute", json.RawMessage(`{"command":"sleep 60"}`)),
		codersdk.ChatMessageToolCall("call-serial", "computer", json.RawMessage(`{"action":"screenshot"}`)),
	})

	calls := []fantasy.ToolCallContent{
		{ToolCallID: "call-attach", ToolName: "attach_file"},
		{ToolCallID: "call-acp", ToolName: "acp_wait_agent"},
		{ToolCallID: "call-exec", ToolName: "execute"},
		{ToolCallID: "call-serial", ToolName: "computer"},
	}
	ids := chattool.ToolCallIDs(env.chat.ID, env.assistantMsgID, calls)

	t0 := time.Date(2026, 6, 1, 10, 0, 0, 0, time.UTC)
	fileID := uuid.New()
	attachResp := chattool.WithAttachments(
		fantasy.NewTextResponse(`{"attached":true}`),
		chattool.AttachmentMetadata{FileID: fileID, MediaType: "text/plain", Name: "out.log"},
	)
	acpResp := chattool.WithUserResult(
		fantasy.NewTextResponse(`{"status":"idle","response":"done"}`),
		map[string]any{"status": "idle", "messages": []string{"transcript"}},
	)

	seedRow := func(callID, name string, startedAt time.Time, resp *fantasy.ToolResponse, completedAt time.Time) {
		_, err := env.db.DispatchChatToolCall(ctx, database.DispatchChatToolCallParams{
			ID:             ids[callID],
			MessageID:      env.assistantMsgID,
			ToolName:       name,
			RecoveryClass:  recoveryClassAtMostOnce,
			BudgetMs:       int64((15 * time.Minute).Milliseconds()),
			StartedAt:      startedAt,
			ChatID:         env.chat.ID,
			RunnerID:       env.runnerID,
			HistoryVersion: env.chat.HistoryVersion,
		})
		require.NoError(t, err)
		if resp != nil {
			encoded, err := chatprompt.MarshalToolCallRecord(chatprompt.ToolCallRecord{
				Version:  chatprompt.ToolCallRecordVersion,
				Response: *resp,
			})
			require.NoError(t, err)
			_, err = env.db.CompleteChatToolCall(ctx, database.CompleteChatToolCallParams{
				Status:      database.ChatToolCallStatusCompleted,
				Result:      json.RawMessage(encoded),
				CompletedAt: completedAt,
				ID:          ids[callID],
			})
			require.NoError(t, err)
		}
	}

	// attach_file & acp_wait_agent completed; execute still dispatched; serial never dispatched.
	seedRow("call-attach", "attach_file", t0, &attachResp, t0.Add(2*time.Second))
	seedRow("call-acp", "acp_wait_agent", t0, &acpResp, t0.Add(4*time.Second))
	seedRow("call-exec", "execute", t0, nil, time.Time{})

	interruptedAt := t0.Add(10 * time.Second)
	canceled := map[string]fantasy.ToolResponse{
		"call-exec": fantasy.NewTextResponse(`{"canceled":true,"output":"partial"}`),
	}

	msgs, err := committedPendingLocalToolCancellationMessages(
		ctx,
		env.db,
		testutil.Logger(t),
		env.chat,
		interruptedAt,
		map[int]messagepartbuffer.ToolCompletion{},
		canceled,
	)
	require.NoError(t, err)
	// Expected rows:
	// 0: promoted assistant file row (out.log)
	// 1: attach_file tool result (both)
	// 2: acp_wait_agent tool result (user)
	// 3: acp_wait_agent tool result (model)
	// 4: execute canceled result (both)
	// 5: serial synthetic interrupted result (both)
	// 6: tool-batch-usage row (model, runtime = 10s from t0..t0+10s)
	require.Len(t, msgs, 7)

	require.Equal(t, database.ChatMessageRoleAssistant, msgs[0].Role)
	require.Equal(t, database.ChatMessageRoleTool, msgs[1].Role)
	require.Equal(t, database.ChatMessageVisibilityBoth, msgs[1].Visibility)
	require.Equal(t, database.ChatMessageRoleTool, msgs[2].Role)
	require.Equal(t, database.ChatMessageVisibilityUser, msgs[2].Visibility)
	require.Equal(t, database.ChatMessageRoleTool, msgs[3].Role)
	require.Equal(t, database.ChatMessageVisibilityModel, msgs[3].Visibility)
	require.Equal(t, database.ChatMessageRoleTool, msgs[4].Role)
	require.Contains(t, string(msgs[4].Content.RawMessage), "partial")
	require.Equal(t, database.ChatMessageRoleTool, msgs[5].Role)
	require.Contains(t, string(msgs[5].Content.RawMessage), interruptedToolResultErrorMessage)
	require.Equal(t, int64(10_000), msgs[6].RuntimeMs.Int64)

	// Verify journal statuses: completed -> committed (result=NULL); exec & never-dispatched serial -> canceled tombstones.
	for _, committedCall := range []string{"call-attach", "call-acp"} {
		row, err := env.db.GetChatToolCallByID(ctx, ids[committedCall])
		require.NoError(t, err)
		require.Equal(t, database.ChatToolCallStatusCommitted, row.Status)
		require.False(t, row.Result.Valid)
	}
	for _, canceledCall := range []string{"call-exec", "call-serial"} {
		row, err := env.db.GetChatToolCallByID(ctx, ids[canceledCall])
		require.NoError(t, err)
		require.Equal(t, database.ChatToolCallStatusCanceled, row.Status)
	}
}

func TestToolCallJournal_ConcurrentDispatchAndChatMachineUpdateNoDeadlock(t *testing.T) {
	t.Parallel()

	ctx := testutil.Context(t, testutil.WaitShort)
	env := newJournalTestChatEnv(t, ctx, []codersdk.ChatMessagePart{
		codersdk.ChatMessageToolCall("c1", "read_file", json.RawMessage(`{}`)),
	})
	_, ps := dbtestutil.NewDB(t)
	machine := chatstate.NewChatMachine(env.db, ps, env.chat.ID)

	var wg sync.WaitGroup
	for i := range 10 {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			_, err := env.db.DispatchChatToolCall(ctx, database.DispatchChatToolCallParams{
				ID:             uuid.New(),
				MessageID:      env.assistantMsgID,
				ToolName:       "read_file",
				RecoveryClass:  recoveryClassReplayable,
				BudgetMs:       int64((5 * time.Minute).Milliseconds()),
				StartedAt:      time.Now().UTC(),
				ChatID:         env.chat.ID,
				RunnerID:       env.runnerID,
				HistoryVersion: env.chat.HistoryVersion,
			})
			if err != nil && !errors.Is(err, sql.ErrNoRows) {
				t.Errorf("dispatch %d unexpected error: %v", idx, err)
			}
		}(i)
	}
	for range 5 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			_, err := machine.Update(ctx, func(tx *chatstate.Tx, _ database.Store, _ *chatstate.ChatSnapshot) error {
				_, err := tx.RecordGenerationAttempt(chatstate.RecordGenerationAttemptInput{})
				return err
			})
			if err != nil {
				t.Errorf("machine update unexpected error: %v", err)
			}
		}()
	}
	wg.Wait()
}

func TestExecuteWallDurationUsesDispatchedAtAcrossRetry(t *testing.T) {
	t.Parallel()

	ctx := testutil.Context(t, testutil.WaitShort)
	dispatchedAt := time.Now().Add(-2 * time.Second)
	remaining := 10 * time.Second
	ctx = chattool.WithToolCallBudget(ctx, chattool.ToolCallBudget{
		DispatchedAt:         dispatchedAt,
		RemainingDeclared:    remaining,
		HasRemainingDeclared: true,
	})

	fakeConn := &fakeExecuteBudgetConn{}
	tool := chattool.Execute(chattool.ExecuteOptions{
		GetWorkspaceConn: func(context.Context) (workspacesdk.AgentConn, error) {
			return fakeConn, nil
		},
	})
	resp, err := tool.Run(ctx, fantasy.ToolCall{
		ID:    "call-exec",
		Name:  chattool.ExecuteToolName,
		Input: `{"command":"echo hi","timeout":"20m"}`,
	})
	require.NoError(t, err)
	require.False(t, resp.IsError)

	var result workspacetools.ExecuteResult
	require.NoError(t, json.Unmarshal([]byte(resp.Content), &result))
	require.True(t, result.Success)
	require.GreaterOrEqual(t, result.WallDurationMs, int64(1900), "WallDurationMs must count from dispatched_at")
}

func TestToolCallJournal_InFlightBudgetExpiryAndStarvedChatFullBudget(t *testing.T) {
	t.Parallel()

	ctx := testutil.Context(t, testutil.WaitShort)
	env := newJournalTestChatEnv(t, ctx, []codersdk.ChatMessagePart{
		codersdk.ChatMessageToolCall("call-expire", "wait_agent", json.RawMessage(`{"chat_id":"22222222-2222-2222-2222-222222222222","timeout_seconds":60}`)),
	})

	calls := []fantasy.ToolCallContent{
		{ToolCallID: "call-expire", ToolName: "wait_agent", Input: `{"chat_id":"22222222-2222-2222-2222-222222222222","timeout_seconds":60}`},
	}
	ids := chattool.ToolCallIDs(env.chat.ID, env.assistantMsgID, calls)

	// Verify starved chat before first dispatch has no journal row yet and receives full budget.
	_, err := env.db.GetChatToolCallByID(ctx, ids["call-expire"])
	require.ErrorIs(t, err, sql.ErrNoRows)

	clk := quartz.NewMock(t)
	t0 := time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC)
	clk.Set(t0)
	budgetTrap := clk.Trap().AfterFunc("chatloop", "tool-budget")
	defer budgetTrap.Close()

	var observedRemaining time.Duration
	waitTool := &journalTestMCPTool{
		name: "wait_agent",
		run: func(callCtx context.Context, _ fantasy.ToolCall) (fantasy.ToolResponse, error) {
			budget, ok := chattool.ToolCallBudgetFromContext(callCtx)
			require.True(t, ok)
			require.True(t, budget.HasRemainingDeclared)
			observedRemaining = budget.RemainingDeclared
			<-callCtx.Done()
			// Even if the tool swallows context cancellation into a generic error,
			// budget expiry must discard it and persist the canonical wait timeout result.
			return fantasy.NewTextErrorResponse("swallowed"), nil
		},
	}

	journal := newDBToolCallJournal(env.db, clk, testutil.Logger(t), env.chat, env.runnerID, env.chat.HistoryVersion, env.assistantMsgID, ids, nil, 0, nil)
	doneCh := make(chan chatloop.PersistedStep, 1)
	errCh := make(chan error, 1)
	go func() {
		step, err := chatloop.ExecuteLocalTools(ctx, chatloop.ExecuteLocalToolsOptions{
			Tools:     []fantasy.AgentTool{waitTool},
			ToolCalls: calls,
			Journal:   journal,
			Logger:    testutil.Logger(t),
			Clock:     clk,
		})
		if err != nil {
			errCh <- err
			return
		}
		doneCh <- step
	}()

	call := budgetTrap.MustWait(ctx)
	call.MustRelease(ctx)
	// Full budget = 60s declared + 2m headroom = 3m.
	require.InDelta(t, (3 * time.Minute).Seconds(), call.Duration.Seconds(), 5.0)
	clk.Advance(call.Duration).MustWait(ctx)

	select {
	case err := <-errCh:
		require.NoError(t, err)
	case step := <-doneCh:
		require.Len(t, step.Content, 1)
		tr, ok := fantasy.AsContentType[fantasy.ToolResultContent](step.Content[0])
		require.True(t, ok)
		txt, isTxt := tr.Result.(fantasy.ToolResultOutputContentText)
		require.True(t, isTxt, "wait_agent budget expiry must return non-error timeout JSON")
		require.Contains(t, txt.Text, `"timed_out":true`)
		require.InDelta(t, (60 * time.Second).Seconds(), observedRemaining.Seconds(), 5.0)
	case <-ctx.Done():
		t.Fatal("timed out waiting for expired tool call")
	}

	row, err := env.db.GetChatToolCallByID(ctx, ids["call-expire"])
	require.NoError(t, err)
	require.Equal(t, database.ChatToolCallStatusExpired, row.Status)
}

type fakeExecuteBudgetConn struct {
	workspacesdk.AgentConn
}

func (*fakeExecuteBudgetConn) StartProcess(_ context.Context, _ workspacesdk.StartProcessRequest) (workspacesdk.StartProcessResponse, error) {
	return workspacesdk.StartProcessResponse{ID: "proc-1"}, nil
}

func (*fakeExecuteBudgetConn) ProcessOutput(_ context.Context, _ string, _ *workspacesdk.ProcessOutputOptions) (workspacesdk.ProcessOutputResponse, error) {
	exitCode := 0
	return workspacesdk.ProcessOutputResponse{
		Output:   "hi\n",
		ExitCode: &exitCode,
		Running:  false,
	}, nil
}
