package chatd

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"slices"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"charm.land/fantasy"
	fantasyopenai "charm.land/fantasy/providers/openai"
	"github.com/google/uuid"
	"github.com/stretchr/testify/require"
	"go.uber.org/mock/gomock"
	"golang.org/x/xerrors"

	"cdr.dev/slog/v3"
	"cdr.dev/slog/v3/sloggers/slogtest"
	"github.com/coder/coder/v2/coderd/database"
	"github.com/coder/coder/v2/coderd/database/dbgen"
	"github.com/coder/coder/v2/coderd/database/dbtestutil"
	"github.com/coder/coder/v2/coderd/database/pubsub"
	"github.com/coder/coder/v2/coderd/x/agenthooks/dispatch"
	"github.com/coder/coder/v2/coderd/x/chatd/chatloop"
	"github.com/coder/coder/v2/coderd/x/chatd/chatprompt"
	"github.com/coder/coder/v2/coderd/x/chatd/chatstate"
	"github.com/coder/coder/v2/coderd/x/chatd/chattool"
	"github.com/coder/coder/v2/coderd/x/chatd/messagepartbuffer"
	"github.com/coder/coder/v2/codersdk"
	"github.com/coder/coder/v2/codersdk/toolsdk/workspacetools"
	"github.com/coder/coder/v2/codersdk/workspacesdk"
	"github.com/coder/coder/v2/codersdk/workspacesdk/agentconnmock"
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

func (*journalTestMCPTool) ProviderOptions() fantasy.ProviderOptions     { return nil }
func (*journalTestMCPTool) SetProviderOptions(_ fantasy.ProviderOptions) {}
func (t *journalTestMCPTool) IsReadOnlyMCPTool() bool                    { return t.readOnly }
func (t *journalTestMCPTool) MCPServerConfigID() uuid.UUID               { return t.configID }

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

func (*journalTestSerialTool) ProviderOptions() fantasy.ProviderOptions     { return nil }
func (*journalTestSerialTool) SetProviderOptions(_ fantasy.ProviderOptions) {}
func (*journalTestSerialTool) SerialToolCalls() bool                        { return true }

type journalTestFindTools struct {
	observedNames   []string
	observedErrored []bool
	runs            atomic.Int32
}

func (*journalTestFindTools) Info() fantasy.ToolInfo {
	return fantasy.ToolInfo{Name: chattool.FindToolsName}
}

func (t *journalTestFindTools) Run(_ context.Context, _ fantasy.ToolCall) (fantasy.ToolResponse, error) {
	t.runs.Add(1)
	return fantasy.NewTextResponse(`{"tools":[]}`), nil
}

func (*journalTestFindTools) ProviderOptions() fantasy.ProviderOptions     { return nil }
func (*journalTestFindTools) SetProviderOptions(_ fantasy.ProviderOptions) {}
func (*journalTestFindTools) SerialToolCalls() bool                        { return true }
func (t *journalTestFindTools) ObserveStepToolResults(names []string, errored []bool) {
	t.observedNames = append([]string(nil), names...)
	t.observedErrored = append([]bool(nil), errored...)
}

type journalTestChatEnv struct {
	db             database.Store
	ps             pubsub.Pubsub
	rawDB          *sql.DB
	chat           database.Chat
	runnerID       uuid.UUID
	workerID       uuid.UUID
	assistantMsgID int64
	modelConfigID  uuid.UUID
}

func newJournalTestChatEnv(ctx context.Context, t *testing.T, calls []codersdk.ChatMessagePart) journalTestChatEnv {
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
		ps:             ps,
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
	env := newJournalTestChatEnv(ctx, t, []codersdk.ChatMessagePart{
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
	env := newJournalTestChatEnv(ctx, t, []codersdk.ChatMessagePart{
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
			BudgetMs:       (15 * time.Minute).Milliseconds(),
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
	require.Contains(t, errMut.Error.Error(), "started earlier and its result was not recorded")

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

	// Check call-exec: structured ExecuteResult JSON with exit_code=-1 and background_process_id.
	trExec, ok := fantasy.AsContentType[fantasy.ToolResultContent](step.Content[3])
	require.True(t, ok)
	txtExec, isTxt := trExec.Result.(fantasy.ToolResultOutputContentText)
	require.True(t, isTxt, "expired execute must emit top-level ExecuteResult JSON, not double-wrapped error string")
	var execRes workspacetools.ExecuteResult
	require.NoError(t, json.Unmarshal([]byte(txtExec.Text), &execRes))
	require.False(t, execRes.Success)
	require.Equal(t, -1, execRes.ExitCode)
	require.False(t, execRes.Running)
	require.Equal(t, ids["call-exec"].String(), execRes.BackgroundProcessID)
	require.Contains(t, execRes.Error, "exceeded its time budget")
}

func TestToolCallJournal_ZombieFenceAndSerialHaltAndCASBlock(t *testing.T) {
	t.Parallel()

	ctx := testutil.Context(t, testutil.WaitShort)
	env := newJournalTestChatEnv(ctx, t, []codersdk.ChatMessagePart{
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
		StartedAt:   time.Now().UTC(),
		CompletedAt: time.Now().UTC(),
		ID:          ids["call-c1"],
	})
	require.NoError(t, err)
	require.Equal(t, int64(0), rows, "zombie CAS after committed must update 0 rows")
}

func TestToolCallJournal_FindToolsSkipSpawnDispatchErrorAndUnknownVersion(t *testing.T) {
	t.Parallel()

	ctx := testutil.Context(t, testutil.WaitShort)
	env := newJournalTestChatEnv(ctx, t, []codersdk.ChatMessagePart{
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
			BudgetMs:       (15 * time.Minute).Milliseconds(),
			StartedAt:      now,
			ChatID:         env.chat.ID,
			RunnerID:       env.runnerID,
			HistoryVersion: env.chat.HistoryVersion,
		})
		require.NoError(t, err)
		rows, err := env.db.CompleteChatToolCall(ctx, database.CompleteChatToolCallParams{
			Status:      database.ChatToolCallStatusCompleted,
			Result:      json.RawMessage(seed.raw),
			StartedAt:   now,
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
	dispatchErr := &dispatch.Error{Err: xerrors.New("hook failed")}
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
	env := newJournalTestChatEnv(ctx, t, []codersdk.ChatMessagePart{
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
			BudgetMs:       (15 * time.Minute).Milliseconds(),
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
				StartedAt:   startedAt,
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
	canceled := map[string]chatstate.AgentCancelResult{
		"call-exec": {
			Response: fantasy.NewTextResponse(`{"canceled":true,"output":"partial"}`),
			Received: true,
		},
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
	env := newJournalTestChatEnv(ctx, t, []codersdk.ChatMessagePart{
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
				BudgetMs:       (5 * time.Minute).Milliseconds(),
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
	env := newJournalTestChatEnv(ctx, t, []codersdk.ChatMessagePart{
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

func TestToolCallJournal_StaleRunnerBlockedOnAlreadyDispatchedRow(t *testing.T) {
	t.Parallel()

	ctx := testutil.Context(t, testutil.WaitShort)
	env := newJournalTestChatEnv(ctx, t, []codersdk.ChatMessagePart{
		codersdk.ChatMessageToolCall("call-live", "srv__mutate", json.RawMessage(`{}`)),
	})
	calls := []fantasy.ToolCallContent{
		{ToolCallID: "call-live", ToolName: "srv__mutate", Input: `{}`},
	}
	ids := chattool.ToolCallIDs(env.chat.ID, env.assistantMsgID, calls)

	// Pod B acquires ownership and dispatches call-live as 'dispatched'.
	podBRunnerID := uuid.New()
	_, err := env.rawDB.ExecContext(ctx, `UPDATE chats SET runner_id = $1 WHERE id = $2`, podBRunnerID, env.chat.ID)
	require.NoError(t, err)

	_, err = env.db.DispatchChatToolCall(ctx, database.DispatchChatToolCallParams{
		ID:             ids["call-live"],
		MessageID:      env.assistantMsgID,
		ToolName:       "srv__mutate",
		RecoveryClass:  recoveryClassAtMostOnce,
		BudgetMs:       (15 * time.Minute).Milliseconds(),
		StartedAt:      time.Now().UTC(),
		ChatID:         env.chat.ID,
		RunnerID:       podBRunnerID,
		HistoryVersion: env.chat.HistoryVersion,
	})
	require.NoError(t, err)

	// Case 1: Stale Pod A (old runnerID) tries Begin on the already-dispatched row.
	// It must see JournalActionFenceLost and must NOT expire Pod B's live row.
	staleJournal := newDBToolCallJournal(env.db, quartz.NewReal(), testutil.Logger(t), env.chat, env.runnerID, env.chat.HistoryVersion, env.assistantMsgID, ids, nil, 0, nil)
	res, err := staleJournal.Begin(ctx, calls[0], &journalTestMCPTool{name: "srv__mutate"}, time.Now().UTC())
	require.NoError(t, err)
	require.Equal(t, chatloop.JournalActionFenceLost, res.Action)
	require.ErrorIs(t, res.FenceError, errTaskExpectedExit)

	row, err := env.db.GetChatToolCallByID(ctx, ids["call-live"])
	require.NoError(t, err)
	require.Equal(t, database.ChatToolCallStatusDispatched, row.Status, "stale runner must not mutate live dispatched row")

	// Case 2: Chat moves to 'interrupting'; even Pod B must fail the dispatch fence.
	_, err = env.rawDB.ExecContext(ctx, `UPDATE chats SET status = 'interrupting' WHERE id = $1`, env.chat.ID)
	require.NoError(t, err)
	podBJournal := newDBToolCallJournal(env.db, quartz.NewReal(), testutil.Logger(t), env.chat, podBRunnerID, env.chat.HistoryVersion, env.assistantMsgID, ids, nil, 0, nil)
	res, err = podBJournal.Begin(ctx, calls[0], &journalTestMCPTool{name: "srv__mutate"}, time.Now().UTC())
	require.NoError(t, err)
	require.Equal(t, chatloop.JournalActionFenceLost, res.Action)
	require.ErrorIs(t, res.FenceError, errTaskExpectedExit)
}

func TestToolCallJournal_ClaimLocksDispatchedRowsAgainstConcurrentComplete(t *testing.T) {
	t.Parallel()

	ctx := testutil.Context(t, testutil.WaitShort)
	env := newJournalTestChatEnv(ctx, t, []codersdk.ChatMessagePart{
		codersdk.ChatMessageToolCall("call-race", "execute", json.RawMessage(`{"command":"sleep 5"}`)),
	})
	calls := []fantasy.ToolCallContent{
		{ToolCallID: "call-race", ToolName: "execute", Input: `{"command":"sleep 5"}`},
	}
	ids := chattool.ToolCallIDs(env.chat.ID, env.assistantMsgID, calls)
	callID := ids["call-race"]

	_, err := env.db.DispatchChatToolCall(ctx, database.DispatchChatToolCallParams{
		ID:             callID,
		MessageID:      env.assistantMsgID,
		ToolName:       "execute",
		RecoveryClass:  recoveryClassAgentDeduped,
		BudgetMs:       (15 * time.Minute).Milliseconds(),
		StartedAt:      time.Now().UTC(),
		ChatID:         env.chat.ID,
		RunnerID:       env.runnerID,
		HistoryVersion: env.chat.HistoryVersion,
	})
	require.NoError(t, err)

	// Open a transaction on connection 1 that claims completed rows (locking all open rows FOR UPDATE).
	// While tx1 holds that lock, connection 2 attempts CompleteChatToolCall.
	// Connection 2 must block until tx1 upserts 'canceled' and commits, and then update 0 rows
	// so no 'completed' row is ever stranded.
	claimLocked := make(chan struct{})
	releaseTx1 := make(chan struct{})
	tx1Done := make(chan error, 1)
	go func() {
		tx1Done <- env.db.InTx(func(tx database.Store) error {
			claimed, err := tx.ClaimCompletedChatToolCallsByMessage(ctx, database.ClaimCompletedChatToolCallsByMessageParams{
				ChatID:    env.chat.ID,
				MessageID: env.assistantMsgID,
			})
			if err != nil {
				return err
			}
			if len(claimed) != 0 {
				return xerrors.New("expected 0 completed rows before upsert")
			}
			close(claimLocked)
			<-releaseTx1
			return tx.UpsertCanceledChatToolCalls(ctx, database.UpsertCanceledChatToolCallsParams{
				IDs:        []uuid.UUID{callID},
				ChatID:     env.chat.ID,
				MessageID:  env.assistantMsgID,
				ToolNames:  []string{"execute"},
				CanceledAt: time.Now().UTC(),
			})
		}, nil)
	}()

	<-claimLocked

	completeDone := make(chan int64, 1)
	completeErr := make(chan error, 1)
	go func() {
		n, err := env.db.CompleteChatToolCall(ctx, database.CompleteChatToolCallParams{
			Status:      database.ChatToolCallStatusCompleted,
			Result:      json.RawMessage(`{"v":1,"response":{"content":"late"}}`),
			StartedAt:   time.Now().UTC(),
			CompletedAt: time.Now().UTC(),
			ID:          callID,
		})
		if err != nil {
			completeErr <- err
			return
		}
		completeDone <- n
	}()

	// Verify CompleteChatToolCall blocks while tx1 holds the FOR UPDATE lock on the dispatched row.
	select {
	case n := <-completeDone:
		t.Fatalf("CompleteChatToolCall must block until claim tx commits, got %d rows early", n)
	case err := <-completeErr:
		t.Fatalf("unexpected complete error: %v", err)
	case <-time.After(150 * time.Millisecond):
	}

	close(releaseTx1)
	require.NoError(t, <-tx1Done)
	select {
	case err := <-completeErr:
		require.NoError(t, err)
	case n := <-completeDone:
		require.Equal(t, int64(0), n, "late CompleteChatToolCall must update 0 rows after cancel commits")
	case <-ctx.Done():
		t.Fatal("timed out waiting for CompleteChatToolCall")
	}

	row, err := env.db.GetChatToolCallByID(ctx, callID)
	require.NoError(t, err)
	require.Equal(t, database.ChatToolCallStatusCanceled, row.Status)
	require.False(t, row.Result.Valid)
}

func TestExecuteResumesInHeadroomWindowWithZeroRemainingTimeout(t *testing.T) {
	t.Parallel()

	ctx := testutil.Context(t, testutil.WaitShort)
	dispatchedAt := time.Now().Add(-15 * time.Second)
	ctx = chattool.WithToolCallBudget(ctx, chattool.ToolCallBudget{
		DispatchedAt:         dispatchedAt,
		RemainingDeclared:    0, // Declared timeout elapsed; retrying inside 2m headroom window.
		HasRemainingDeclared: true,
	})

	var startCtxErr error
	var snapshotOpts *workspacesdk.ProcessOutputOptions
	fakeConn := &fakeHeadroomConn{
		onStart: func(c context.Context) {
			startCtxErr = c.Err()
		},
		onOutput: func(opts *workspacesdk.ProcessOutputOptions) (workspacesdk.ProcessOutputResponse, error) {
			snapshotOpts = opts
			return workspacesdk.ProcessOutputResponse{
				Output:  "partial progress\n",
				Running: true,
			}, nil
		},
	}

	tool := chattool.Execute(chattool.ExecuteOptions{
		GetWorkspaceConn: func(context.Context) (workspacesdk.AgentConn, error) {
			return fakeConn, nil
		},
	})
	resp, err := tool.Run(ctx, fantasy.ToolCall{
		ID:    "call-exec-headroom",
		Name:  chattool.ExecuteToolName,
		Input: `{"command":"sleep 60","timeout":"10s"}`,
	})
	require.NoError(t, err)
	require.NoError(t, startCtxErr, "StartProcess must NOT receive an already-expired 0s context")
	require.Nil(t, snapshotOpts, "headroom retry must take a non-blocking snapshot")

	var result workspacetools.ExecuteResult
	require.NoError(t, json.Unmarshal([]byte(resp.Content), &result))
	require.False(t, result.Success)
	require.Equal(t, -1, result.ExitCode)
	require.Equal(t, "proc-headroom", result.BackgroundProcessID)
	require.Equal(t, "partial progress\n", result.Output)
	require.Contains(t, result.Error, "command timed out after 10s")
	require.GreaterOrEqual(t, result.WallDurationMs, int64(14_000))
}

type fakeHeadroomConn struct {
	workspacesdk.AgentConn
	onStart  func(context.Context)
	onOutput func(*workspacesdk.ProcessOutputOptions) (workspacesdk.ProcessOutputResponse, error)
}

func (f *fakeHeadroomConn) StartProcess(ctx context.Context, _ workspacesdk.StartProcessRequest) (workspacesdk.StartProcessResponse, error) {
	if f.onStart != nil {
		f.onStart(ctx)
	}
	if ctx.Err() != nil {
		return workspacesdk.StartProcessResponse{}, ctx.Err()
	}
	return workspacesdk.StartProcessResponse{ID: "proc-headroom"}, nil
}

func (f *fakeHeadroomConn) ProcessOutput(_ context.Context, _ string, opts *workspacesdk.ProcessOutputOptions) (workspacesdk.ProcessOutputResponse, error) {
	return f.onOutput(opts)
}

func TestToolCallJournal_ReplayMissingMCPToolPreservesConfigIDAndResult(t *testing.T) {
	t.Parallel()

	ctx := testutil.Context(t, testutil.WaitShort)
	env := newJournalTestChatEnv(ctx, t, []codersdk.ChatMessagePart{
		codersdk.ChatMessageToolCall("call-gone", "gone_srv__action", json.RawMessage(`{}`)),
	})
	calls := []fantasy.ToolCallContent{
		{ToolCallID: "call-gone", ToolName: "gone_srv__action", Input: `{}`},
	}
	ids := chattool.ToolCallIDs(env.chat.ID, env.assistantMsgID, calls)
	mcpConfigID := uuid.New()

	// Seed completed receipt for gone_srv__action including its MCPServerConfigID.
	now := time.Now().UTC().Truncate(time.Microsecond)
	_, err := env.db.DispatchChatToolCall(ctx, database.DispatchChatToolCallParams{
		ID:             ids["call-gone"],
		MessageID:      env.assistantMsgID,
		ToolName:       "gone_srv__action",
		RecoveryClass:  recoveryClassAtMostOnce,
		BudgetMs:       (15 * time.Minute).Milliseconds(),
		StartedAt:      now,
		ChatID:         env.chat.ID,
		RunnerID:       env.runnerID,
		HistoryVersion: env.chat.HistoryVersion,
	})
	require.NoError(t, err)
	encoded, err := chatprompt.MarshalToolCallRecord(chatprompt.ToolCallRecord{
		Version:           chatprompt.ToolCallRecordVersion,
		Response:          fantasy.NewTextResponse(`{"done":true}`),
		MCPServerConfigID: mcpConfigID,
	})
	require.NoError(t, err)
	_, err = env.db.CompleteChatToolCall(ctx, database.CompleteChatToolCallParams{
		Status:      database.ChatToolCallStatusCompleted,
		Result:      json.RawMessage(encoded),
		StartedAt:   now,
		CompletedAt: now.Add(time.Second),
		ID:          ids["call-gone"],
	})
	require.NoError(t, err)

	// Retry with empty Tools and ActiveTools (MCP server disappeared).
	journal := newDBToolCallJournal(env.db, quartz.NewReal(), testutil.Logger(t), env.chat, env.runnerID, env.chat.HistoryVersion, env.assistantMsgID, ids, nil, 0, nil)
	step, err := chatloop.ExecuteLocalTools(ctx, chatloop.ExecuteLocalToolsOptions{
		Tools:       nil,
		ActiveTools: []string{"some_other_tool"},
		ToolCalls:   calls,
		Journal:     journal,
		Logger:      testutil.Logger(t),
		Clock:       quartz.NewReal(),
	})
	require.NoError(t, err)
	require.Len(t, step.Content, 1)
	tr, ok := fantasy.AsContentType[fantasy.ToolResultContent](step.Content[0])
	require.True(t, ok)
	txt, isTxt := tr.Result.(fantasy.ToolResultOutputContentText)
	require.True(t, isTxt, "completed MCP receipt must replay instead of returning Tool not found")
	require.JSONEq(t, `{"done":true}`, txt.Text)
	require.Equal(t, mcpConfigID, step.ToolResultMCPServerConfigID["call-gone"])

	// Confirm buildCommitStepMessages carries the recovered MCPServerConfigID into persisted rows.
	built, err := buildCommitStepMessages(buildCommitStepMessagesInput{
		modelConfigID: env.modelConfigID,
		step:          stepDataFromPersisted(step),
		logger:        testutil.Logger(t),
	})
	require.NoError(t, err)
	parts, err := chatprompt.ParseContent(database.ChatMessage{
		Content:        built.Messages[0].Content,
		ContentVersion: chatprompt.CurrentContentVersion,
	})
	require.NoError(t, err)
	require.Equal(t, mcpConfigID, parts[0].MCPServerConfigID.UUID)
}

func TestToolCallJournal_TransientDBErrorIsRetryableAndExpireCapsBilling(t *testing.T) {
	t.Parallel()

	ctx := testutil.Context(t, testutil.WaitShort)
	env := newJournalTestChatEnv(ctx, t, []codersdk.ChatMessagePart{
		codersdk.ChatMessageToolCall("call-retry", "read_file", json.RawMessage(`{}`)),
	})
	calls := []fantasy.ToolCallContent{
		{ToolCallID: "call-retry", ToolName: "read_file", Input: `{}`},
	}
	ids := chattool.ToolCallIDs(env.chat.ID, env.assistantMsgID, calls)

	// 1. Transient DB error during Complete returns taskRetryableError (not non-retryable).
	failingStore := &failCompleteStore{Store: env.db}
	journal := newDBToolCallJournal(failingStore, quartz.NewReal(), testutil.Logger(t), env.chat, env.runnerID, env.chat.HistoryVersion, env.assistantMsgID, ids, nil, 0, nil)
	_, err := chatloop.ExecuteLocalTools(ctx, chatloop.ExecuteLocalToolsOptions{
		Tools: []fantasy.AgentTool{&journalTestMCPTool{
			name: "read_file",
			run: func(_ context.Context, _ fantasy.ToolCall) (fantasy.ToolResponse, error) {
				return fantasy.NewTextResponse("ok"), nil
			},
		}},
		ToolCalls: calls,
		Journal:   journal,
		Logger:    testutil.Logger(t),
		Clock:     quartz.NewReal(),
	})
	require.Error(t, err)
	require.ErrorIs(t, err, errTaskRetryable, "transient journal DB error must unwrap to errTaskRetryable")

	// 2. expireOnResume stamps CompletedAt = StartedAt (0ms billed) so dead-pod
	// downtime past the deadline is never billed as active tool runtime.
	t0 := time.Date(2026, 6, 1, 10, 0, 0, 0, time.UTC)
	_, err = env.rawDB.ExecContext(ctx, `
		UPDATE chat_tool_calls
		SET started_at = $1, dispatched_at = $1, deadline_at = $2
		WHERE id = $3
	`, t0, t0.Add(15*time.Minute), ids["call-retry"])
	require.NoError(t, err)

	clk := quartz.NewMock(t)
	clk.Set(t0.Add(5 * time.Hour)) // Pod wakes up 5 hours later.
	journal2 := newDBToolCallJournal(env.db, clk, testutil.Logger(t), env.chat, env.runnerID, env.chat.HistoryVersion, env.assistantMsgID, ids, nil, 0, nil)
	step, err := chatloop.ExecuteLocalTools(ctx, chatloop.ExecuteLocalToolsOptions{
		Tools: []fantasy.AgentTool{&journalTestMCPTool{
			name: "read_file",
			run: func(_ context.Context, _ fantasy.ToolCall) (fantasy.ToolResponse, error) {
				t.Fatal("expired call must not run")
				return fantasy.ToolResponse{}, nil
			},
		}},
		ToolCalls: calls,
		Journal:   journal2,
		Logger:    testutil.Logger(t),
		Clock:     clk,
	})
	require.NoError(t, err)
	require.Equal(t, time.Duration(0), step.BatchRuntime, "expireOnResume must not bill dead-pod downtime")
}

type failCompleteStore struct {
	database.Store
}

func (*failCompleteStore) CompleteChatToolCall(_ context.Context, _ database.CompleteChatToolCallParams) (int64, error) {
	return 0, context.DeadlineExceeded
}

func TestComputerWaitDurationLargeOpenAIDesktopAndRecordPostgresRoundTrip(t *testing.T) {
	t.Parallel()

	// Large 1440x900+ OpenAI desktop coordinates must not invalidate wait durations.
	openAIInput := `{"actions":[{"type":"click","x":1400,"y":850,"button":"left"},{"type":"wait"},{"type":"wait"},{"type":"wait"}]}`
	require.Equal(t, 3*time.Second, computerWaitDuration(openAIInput))

	// Single-action overflow clamp must not wrap around.
	require.Equal(t, 300*time.Second, computerWaitDuration(`{"action":"wait","duration":999999999999999999}`))

	// Real Postgres JSONB round-trip with binary media, registered OpenAI provider
	// metadata, NUL bytes, and literal sentinel.
	ctx := testutil.Context(t, testutil.WaitShort)
	env := newJournalTestChatEnv(ctx, t, []codersdk.ChatMessagePart{
		codersdk.ChatMessageToolCall("call-media", "computer", json.RawMessage(`{"action":"screenshot"}`)),
	})
	callID := chattool.ToolCallID(env.chat.ID, env.assistantMsgID, "call-media")
	_, err := env.db.DispatchChatToolCall(ctx, database.DispatchChatToolCallParams{
		ID:             callID,
		MessageID:      env.assistantMsgID,
		ToolName:       "computer",
		RecoveryClass:  recoveryClassAgentDeduped,
		BudgetMs:       (5 * time.Minute).Milliseconds(),
		StartedAt:      time.Now().UTC(),
		ChatID:         env.chat.ID,
		RunnerID:       env.runnerID,
		HistoryVersion: env.chat.HistoryVersion,
	})
	require.NoError(t, err)

	pngBytes := []byte{0x89, 'P', 'N', 'G', 0x00, 0x01, 0x02}
	origMeta := fantasy.ProviderMetadata{
		fantasyopenai.Name: &fantasyopenai.ComputerCallOutputOptions{Detail: "original"},
	}
	origRec := chatprompt.ToolCallRecord{
		Version: chatprompt.ToolCallRecordVersion,
		Response: fantasy.ToolResponse{
			Type:      "image",
			Content:   "screen\x00with\uE000sentinel",
			Data:      pngBytes,
			MediaType: "image/png",
			Filename:  "shot.png",
		},
		ProviderMetadata: chatprompt.MarshalProviderMetadata(origMeta),
	}
	encoded, err := chatprompt.MarshalToolCallRecord(origRec)
	require.NoError(t, err)

	rows, err := env.db.CompleteChatToolCall(ctx, database.CompleteChatToolCallParams{
		Status:      database.ChatToolCallStatusCompleted,
		Result:      json.RawMessage(encoded),
		StartedAt:   time.Now().UTC(),
		CompletedAt: time.Now().UTC(),
		ID:          callID,
	})
	require.NoError(t, err)
	require.Equal(t, int64(1), rows)

	loaded, err := env.db.GetChatToolCallByID(ctx, callID)
	require.NoError(t, err)
	decoded, err := chatprompt.UnmarshalToolCallRecord(loaded.Result.RawMessage)
	require.NoError(t, err)
	require.Equal(t, pngBytes, decoded.Response.Data)
	require.Equal(t, "screen\x00with\uE000sentinel", decoded.Response.Content)
	rehydrated := chatprompt.UnmarshalProviderMetadata(testutil.Logger(t), decoded.ProviderMetadata)
	opts, ok := rehydrated[fantasyopenai.Name].(*fantasyopenai.ComputerCallOutputOptions)
	require.True(t, ok, "OpenAI ComputerCallOutputOptions must rehydrate via Fantasy registry")
	require.Equal(t, "original", opts.Detail)
}

func TestOwnedInterrupt_DeduplicatesBufferedAttachmentsAndClosesDynamicSibling(t *testing.T) {
	t.Parallel()

	ctx := testutil.Context(t, testutil.WaitShort)
	env := newJournalTestChatEnv(ctx, t, []codersdk.ChatMessagePart{
		codersdk.ChatMessageToolCall("call-attach", "attach_file", json.RawMessage(`{}`)),
		codersdk.ChatMessageToolCall("call-dyn", "client_dynamic_tool", json.RawMessage(`{}`)),
	})
	// Mark client_dynamic_tool as a dynamic tool on the chat.
	_, err := env.rawDB.ExecContext(ctx, `UPDATE chats SET dynamic_tools = '[{"name":"client_dynamic_tool"}]'::jsonb WHERE id = $1`, env.chat.ID)
	require.NoError(t, err)
	chat, err := env.db.GetChatByID(ctx, env.chat.ID)
	require.NoError(t, err)

	fileID := uuid.New()
	attachResp := chattool.WithAttachments(
		fantasy.NewTextResponse(`{"attached":true}`),
		chattool.AttachmentMetadata{FileID: fileID, MediaType: "text/plain", Name: "dup.txt"},
	)
	callID := chattool.ToolCallID(env.chat.ID, env.assistantMsgID, "call-attach")
	t0 := time.Now().UTC().Truncate(time.Microsecond)
	_, err = env.db.DispatchChatToolCall(ctx, database.DispatchChatToolCallParams{
		ID:             callID,
		MessageID:      env.assistantMsgID,
		ToolName:       "attach_file",
		RecoveryClass:  recoveryClassAtMostOnce,
		BudgetMs:       (15 * time.Minute).Milliseconds(),
		StartedAt:      t0,
		ChatID:         env.chat.ID,
		RunnerID:       env.runnerID,
		HistoryVersion: env.chat.HistoryVersion,
	})
	require.NoError(t, err)
	encoded, err := chatprompt.MarshalToolCallRecord(chatprompt.ToolCallRecord{
		Version:  chatprompt.ToolCallRecordVersion,
		Response: attachResp,
	})
	require.NoError(t, err)
	_, err = env.db.CompleteChatToolCall(ctx, database.CompleteChatToolCallParams{
		Status:      database.ChatToolCallStatusCompleted,
		Result:      json.RawMessage(encoded),
		StartedAt:   t0,
		CompletedAt: t0.Add(time.Second),
		ID:          callID,
	})
	require.NoError(t, err)

	// Simulate buffered file-only assistant partial message emitted by ExecuteLocalTools before CommitStep.
	dupFileRaw, err := chatprompt.MarshalParts([]codersdk.ChatMessagePart{
		codersdk.ChatMessageFile(fileID, "text/plain", "dup.txt"),
	})
	require.NoError(t, err)
	partialMessages := []chatstate.Message{{
		Role:           database.ChatMessageRoleAssistant,
		Content:        dupFileRaw,
		Visibility:     database.ChatMessageVisibilityBoth,
		ContentVersion: chatprompt.CurrentContentVersion,
	}}

	committedCancels, err := committedPendingLocalToolCancellationMessages(
		ctx, env.db, testutil.Logger(t), chat, t0.Add(2*time.Second),
		map[int]messagepartbuffer.ToolCompletion{}, nil,
	)
	require.NoError(t, err)

	filtered := dropFileOnlyAssistantMessages(partialMessages)
	require.Empty(t, filtered, "buffered file-only assistant message must be dropped when journal owns attachments")

	finalMsgs := append(slices.Clone(filtered), committedCancels...)
	// 0: single promoted assistant file row, 1: attach_file result, 2: dynamic tool cancellation, 3: usage row.
	require.Len(t, finalMsgs, 4)
	require.Equal(t, database.ChatMessageRoleAssistant, finalMsgs[0].Role)
	dynParts, err := chatprompt.ParseContent(database.ChatMessage{
		Content:        finalMsgs[2].Content,
		ContentVersion: chatprompt.CurrentContentVersion,
	})
	require.NoError(t, err)
	require.Equal(t, "call-dyn", dynParts[0].ToolCallID)
	require.True(t, dynParts[0].IsError)
}

func TestToolCallJournal_CompleteCASMissWinnerAndFenceLost(t *testing.T) {
	t.Parallel()

	ctx := testutil.Context(t, testutil.WaitShort)
	env := newJournalTestChatEnv(ctx, t, []codersdk.ChatMessagePart{
		codersdk.ChatMessageToolCall("call-win", "read_file", json.RawMessage(`{}`)),
		codersdk.ChatMessageToolCall("call-cancel", "read_file", json.RawMessage(`{}`)),
		codersdk.ChatMessageToolCall("call-lookup-stale", "read_file", json.RawMessage(`{}`)),
	})
	calls := []fantasy.ToolCallContent{
		{ToolCallID: "call-win", ToolName: "read_file", Input: `{}`},
		{ToolCallID: "call-cancel", ToolName: "read_file", Input: `{}`},
		{ToolCallID: "call-lookup-stale", ToolName: "read_file", Input: `{}`},
	}
	ids := chattool.ToolCallIDs(env.chat.ID, env.assistantMsgID, calls)

	// Case 1: Complete CAS-miss where a second worker already completed the row
	// -> returns winner's result AND bills winner's (StartedAt, CompletedAt) window.
	t.Run("CompleteCASMissReplaysWinner", func(t *testing.T) {
		t.Parallel()
		subCtx := testutil.Context(t, testutil.WaitShort)
		winCalls := calls[:1]
		clk := quartz.NewMock(t)
		localStart := time.Date(2026, 6, 1, 12, 0, 0, 0, time.UTC)
		clk.Set(localStart)
		winnerStart := localStart.Add(5 * time.Second)
		winnerEnd := localStart.Add(8 * time.Second)

		journal := newDBToolCallJournal(env.db, clk, testutil.Logger(t), env.chat, env.runnerID, env.chat.HistoryVersion, env.assistantMsgID, ids, nil, 0, nil)
		tool := &journalTestMCPTool{
			name: "read_file",
			run: func(runCtx context.Context, _ fantasy.ToolCall) (fantasy.ToolResponse, error) {
				// Simulate another worker winning the CAS with distinct billing timestamps.
				encoded, err := chatprompt.MarshalToolCallRecord(chatprompt.ToolCallRecord{
					Version:  chatprompt.ToolCallRecordVersion,
					Response: fantasy.NewTextResponse(`{"winner":"pod-b"}`),
				})
				require.NoError(t, err)
				n, err := env.db.CompleteChatToolCall(runCtx, database.CompleteChatToolCallParams{
					Status:      database.ChatToolCallStatusCompleted,
					Result:      json.RawMessage(encoded),
					StartedAt:   winnerStart,
					CompletedAt: winnerEnd,
					ID:          ids["call-win"],
				})
				require.NoError(t, err)
				require.Equal(t, int64(1), n)
				clk.Advance(20 * time.Second)
				return fantasy.NewTextResponse(`{"winner":"pod-a-stale"}`), nil
			},
		}
		step, err := chatloop.ExecuteLocalTools(subCtx, chatloop.ExecuteLocalToolsOptions{
			Tools:     []fantasy.AgentTool{tool},
			ToolCalls: winCalls,
			Journal:   journal,
			Logger:    testutil.Logger(t),
			Clock:     clk,
		})
		require.NoError(t, err)
		require.Len(t, step.Content, 1)
		tr, ok := fantasy.AsContentType[fantasy.ToolResultContent](step.Content[0])
		require.True(t, ok)
		txt, isTxt := tr.Result.(fantasy.ToolResultOutputContentText)
		require.True(t, isTxt)
		require.JSONEq(t, `{"winner":"pod-b"}`, txt.Text)
		require.Equal(t, 3*time.Second, step.BatchRuntime, "CAS-miss replay must bill winner's [StartedAt, CompletedAt] window (3s), not local runner's 20s")
	})

	// Case 2: Complete CAS-miss when row was canceled mid-flight -> returns FenceLost and aborts chatloop.
	t.Run("CompleteCASMissCanceledAbortsBatch", func(t *testing.T) {
		t.Parallel()
		subCtx := testutil.Context(t, testutil.WaitShort)
		cancelCalls := calls[1:2]
		journal := newDBToolCallJournal(env.db, quartz.NewReal(), testutil.Logger(t), env.chat, env.runnerID, env.chat.HistoryVersion, env.assistantMsgID, ids, nil, 0, nil)
		tool := &journalTestMCPTool{
			name: "read_file",
			run: func(runCtx context.Context, _ fantasy.ToolCall) (fantasy.ToolResponse, error) {
				require.NoError(t, env.db.UpsertCanceledChatToolCalls(runCtx, database.UpsertCanceledChatToolCallsParams{
					IDs:        []uuid.UUID{ids["call-cancel"]},
					ChatID:     env.chat.ID,
					MessageID:  env.assistantMsgID,
					ToolNames:  []string{"read_file"},
					CanceledAt: time.Now().UTC(),
				}))
				return fantasy.NewTextResponse(`{"late":"result"}`), nil
			},
		}
		_, err := chatloop.ExecuteLocalTools(subCtx, chatloop.ExecuteLocalToolsOptions{
			Tools:     []fantasy.AgentTool{tool},
			ToolCalls: cancelCalls,
			Journal:   journal,
			Logger:    testutil.Logger(t),
			Clock:     quartz.NewReal(),
		})
		require.ErrorIs(t, err, errTaskExpectedExit)
	})

	// Case 3: ResolveExisting when runner_id changed -> returns JournalActionFenceLost and aborts chatloop.
	t.Run("ResolveExistingStaleRunnerReturnsFenceLost", func(t *testing.T) {
		t.Parallel()
		subCtx := testutil.Context(t, testutil.WaitShort)
		callID := ids["call-lookup-stale"]
		now := time.Now().UTC().Truncate(time.Microsecond)
		_, err := env.db.DispatchChatToolCall(subCtx, database.DispatchChatToolCallParams{
			ID:             callID,
			MessageID:      env.assistantMsgID,
			ToolName:       "read_file",
			RecoveryClass:  recoveryClassReplayable,
			BudgetMs:       (15 * time.Minute).Milliseconds(),
			StartedAt:      now,
			ChatID:         env.chat.ID,
			RunnerID:       env.runnerID,
			HistoryVersion: env.chat.HistoryVersion,
		})
		require.NoError(t, err)
		encoded, err := chatprompt.MarshalToolCallRecord(chatprompt.ToolCallRecord{
			Version:  chatprompt.ToolCallRecordVersion,
			Response: fantasy.NewTextResponse(`{"done":true}`),
		})
		require.NoError(t, err)
		_, err = env.db.CompleteChatToolCall(subCtx, database.CompleteChatToolCallParams{
			Status:      database.ChatToolCallStatusCompleted,
			Result:      json.RawMessage(encoded),
			StartedAt:   now,
			CompletedAt: now.Add(time.Second),
			ID:          callID,
		})
		require.NoError(t, err)

		// Pass a stale runnerID that no longer matches chats.runner_id.
		staleJournal := newDBToolCallJournal(env.db, quartz.NewReal(), testutil.Logger(t), env.chat, uuid.New(), env.chat.HistoryVersion, env.assistantMsgID, ids, nil, 0, nil)
		_, err = chatloop.ExecuteLocalTools(subCtx, chatloop.ExecuteLocalToolsOptions{
			Tools:     nil,
			ToolCalls: calls[2:3],
			Journal:   staleJournal,
			Logger:    testutil.Logger(t),
			Clock:     quartz.NewReal(),
		})
		require.ErrorIs(t, err, errTaskExpectedExit)
	})
}

func TestToolCallJournal_ExpireOnResumeCASMiss(t *testing.T) {
	t.Parallel()

	t.Run("AnotherRunnerCompletedWins", func(t *testing.T) {
		t.Parallel()
		ctx := testutil.Context(t, testutil.WaitShort)
		env := newJournalTestChatEnv(ctx, t, []codersdk.ChatMessagePart{
			codersdk.ChatMessageToolCall("call-exp-win", "srv__mutate", json.RawMessage(`{}`)),
		})
		calls := []fantasy.ToolCallContent{{ToolCallID: "call-exp-win", ToolName: "srv__mutate", Input: `{}`}}
		ids := chattool.ToolCallIDs(env.chat.ID, env.assistantMsgID, calls)
		callID := ids["call-exp-win"]

		now := time.Now().UTC().Truncate(time.Microsecond)
		_, err := env.db.DispatchChatToolCall(ctx, database.DispatchChatToolCallParams{
			ID:             callID,
			MessageID:      env.assistantMsgID,
			ToolName:       "srv__mutate",
			RecoveryClass:  recoveryClassAtMostOnce,
			BudgetMs:       (15 * time.Minute).Milliseconds(),
			StartedAt:      now,
			ChatID:         env.chat.ID,
			RunnerID:       env.runnerID,
			HistoryVersion: env.chat.HistoryVersion,
		})
		require.NoError(t, err)

		// Inject a store wrapper whose CompleteChatToolCall lets another worker complete the row first.
		raceStore := &casMissOnCompleteStore{
			Store: env.db,
			beforeComplete: func(c context.Context) {
				encoded, err := chatprompt.MarshalToolCallRecord(chatprompt.ToolCallRecord{
					Version:  chatprompt.ToolCallRecordVersion,
					Response: fantasy.NewTextResponse(`{"actual":"winner"}`),
				})
				require.NoError(t, err)
				_, err = env.db.CompleteChatToolCall(c, database.CompleteChatToolCallParams{
					Status:      database.ChatToolCallStatusCompleted,
					Result:      json.RawMessage(encoded),
					StartedAt:   now,
					CompletedAt: now.Add(2 * time.Second),
					ID:          callID,
				})
				require.NoError(t, err)
			},
		}
		journal := newDBToolCallJournal(raceStore, quartz.NewReal(), testutil.Logger(t), env.chat, env.runnerID, env.chat.HistoryVersion, env.assistantMsgID, ids, nil, 0, nil)
		res, err := journal.Begin(ctx, calls[0], &journalTestMCPTool{name: "srv__mutate"}, now)
		require.NoError(t, err)
		require.Equal(t, chatloop.JournalActionReplay, res.Action)
		require.JSONEq(t, `{"actual":"winner"}`, res.Record.Response.Content)
	})

	t.Run("RowCanceledReturnsFenceLost", func(t *testing.T) {
		t.Parallel()
		ctx := testutil.Context(t, testutil.WaitShort)
		env := newJournalTestChatEnv(ctx, t, []codersdk.ChatMessagePart{
			codersdk.ChatMessageToolCall("call-exp-cancel", "srv__mutate", json.RawMessage(`{}`)),
		})
		calls := []fantasy.ToolCallContent{{ToolCallID: "call-exp-cancel", ToolName: "srv__mutate", Input: `{}`}}
		ids := chattool.ToolCallIDs(env.chat.ID, env.assistantMsgID, calls)
		callID := ids["call-exp-cancel"]

		now := time.Now().UTC().Truncate(time.Microsecond)
		_, err := env.db.DispatchChatToolCall(ctx, database.DispatchChatToolCallParams{
			ID:             callID,
			MessageID:      env.assistantMsgID,
			ToolName:       "srv__mutate",
			RecoveryClass:  recoveryClassAtMostOnce,
			BudgetMs:       (15 * time.Minute).Milliseconds(),
			StartedAt:      now,
			ChatID:         env.chat.ID,
			RunnerID:       env.runnerID,
			HistoryVersion: env.chat.HistoryVersion,
		})
		require.NoError(t, err)

		raceStore := &casMissOnCompleteStore{
			Store: env.db,
			beforeComplete: func(c context.Context) {
				require.NoError(t, env.db.UpsertCanceledChatToolCalls(c, database.UpsertCanceledChatToolCallsParams{
					IDs:        []uuid.UUID{callID},
					ChatID:     env.chat.ID,
					MessageID:  env.assistantMsgID,
					ToolNames:  []string{"srv__mutate"},
					CanceledAt: now.Add(time.Second),
				}))
			},
		}
		journal := newDBToolCallJournal(raceStore, quartz.NewReal(), testutil.Logger(t), env.chat, env.runnerID, env.chat.HistoryVersion, env.assistantMsgID, ids, nil, 0, nil)
		res, err := journal.Begin(ctx, calls[0], &journalTestMCPTool{name: "srv__mutate"}, now)
		require.NoError(t, err)
		require.Equal(t, chatloop.JournalActionFenceLost, res.Action)
		require.ErrorIs(t, res.FenceError, errTaskExpectedExit)
	})

	// Drive ResolveExisting through chatloop.ExecuteLocalTools for both stale-runner
	// fence loss (must leave live owner's dispatched row untouched) and CAS-miss.
	t.Run("ResolveExistingStaleRunnerLeavesDispatchedRowUntouched", func(t *testing.T) {
		t.Parallel()
		ctx := testutil.Context(t, testutil.WaitShort)
		env := newJournalTestChatEnv(ctx, t, []codersdk.ChatMessagePart{
			codersdk.ChatMessageToolCall("call-stale-dispatched", "srv__mutate", json.RawMessage(`{}`)),
		})
		calls := []fantasy.ToolCallContent{{ToolCallID: "call-stale-dispatched", ToolName: "srv__mutate", Input: `{}`}}
		ids := chattool.ToolCallIDs(env.chat.ID, env.assistantMsgID, calls)
		callID := ids["call-stale-dispatched"]

		now := time.Now().UTC().Truncate(time.Microsecond)
		_, err := env.db.DispatchChatToolCall(ctx, database.DispatchChatToolCallParams{
			ID:             callID,
			MessageID:      env.assistantMsgID,
			ToolName:       "srv__mutate",
			RecoveryClass:  recoveryClassAtMostOnce,
			BudgetMs:       (15 * time.Minute).Milliseconds(),
			StartedAt:      now,
			ChatID:         env.chat.ID,
			RunnerID:       env.runnerID,
			HistoryVersion: env.chat.HistoryVersion,
		})
		require.NoError(t, err)

		staleJournal := newDBToolCallJournal(env.db, quartz.NewReal(), testutil.Logger(t), env.chat, uuid.New(), env.chat.HistoryVersion, env.assistantMsgID, ids, nil, 0, nil)
		_, err = chatloop.ExecuteLocalTools(ctx, chatloop.ExecuteLocalToolsOptions{
			Tools:     nil,
			ToolCalls: calls,
			Journal:   staleJournal,
			Logger:    testutil.Logger(t),
			Clock:     quartz.NewReal(),
		})
		require.ErrorIs(t, err, errTaskExpectedExit)

		// Live owner's dispatched row must remain untouched.
		row, err := env.db.GetChatToolCallByID(ctx, callID)
		require.NoError(t, err)
		require.Equal(t, database.ChatToolCallStatusDispatched, row.Status)
	})

	t.Run("ResolveExistingCASMissThroughChatloop", func(t *testing.T) {
		t.Parallel()
		ctx := testutil.Context(t, testutil.WaitShort)
		env := newJournalTestChatEnv(ctx, t, []codersdk.ChatMessagePart{
			codersdk.ChatMessageToolCall("call-res-cas", "srv__mutate", json.RawMessage(`{}`)),
		})
		calls := []fantasy.ToolCallContent{{ToolCallID: "call-res-cas", ToolName: "srv__mutate", Input: `{}`}}
		ids := chattool.ToolCallIDs(env.chat.ID, env.assistantMsgID, calls)
		callID := ids["call-res-cas"]

		now := time.Now().UTC().Truncate(time.Microsecond)
		_, err := env.db.DispatchChatToolCall(ctx, database.DispatchChatToolCallParams{
			ID:             callID,
			MessageID:      env.assistantMsgID,
			ToolName:       "srv__mutate",
			RecoveryClass:  recoveryClassAtMostOnce,
			BudgetMs:       (15 * time.Minute).Milliseconds(),
			StartedAt:      now,
			ChatID:         env.chat.ID,
			RunnerID:       env.runnerID,
			HistoryVersion: env.chat.HistoryVersion,
		})
		require.NoError(t, err)

		raceStore := &casMissOnCompleteStore{
			Store: env.db,
			beforeComplete: func(c context.Context) {
				encoded, err := chatprompt.MarshalToolCallRecord(chatprompt.ToolCallRecord{
					Version:  chatprompt.ToolCallRecordVersion,
					Response: fantasy.NewTextResponse(`{"winner":"live-runner"}`),
				})
				require.NoError(t, err)
				_, err = env.db.CompleteChatToolCall(c, database.CompleteChatToolCallParams{
					Status:      database.ChatToolCallStatusCompleted,
					Result:      json.RawMessage(encoded),
					StartedAt:   now,
					CompletedAt: now.Add(3 * time.Second),
					ID:          callID,
				})
				require.NoError(t, err)
			},
		}
		journal := newDBToolCallJournal(raceStore, quartz.NewReal(), testutil.Logger(t), env.chat, env.runnerID, env.chat.HistoryVersion, env.assistantMsgID, ids, nil, 0, nil)
		step, err := chatloop.ExecuteLocalTools(ctx, chatloop.ExecuteLocalToolsOptions{
			Tools:     nil,
			ToolCalls: calls,
			Journal:   journal,
			Logger:    testutil.Logger(t),
			Clock:     quartz.NewReal(),
		})
		require.NoError(t, err)
		require.Len(t, step.Content, 1)
		tr, ok := fantasy.AsContentType[fantasy.ToolResultContent](step.Content[0])
		require.True(t, ok)
		txt, ok := tr.Result.(fantasy.ToolResultOutputContentText)
		require.True(t, ok)
		require.JSONEq(t, `{"winner":"live-runner"}`, txt.Text)
		require.Equal(t, 3*time.Second, step.BatchRuntime)
	})
}

type casMissOnCompleteStore struct {
	database.Store
	once           sync.Once
	beforeComplete func(context.Context)
}

func (s *casMissOnCompleteStore) CompleteChatToolCall(ctx context.Context, arg database.CompleteChatToolCallParams) (int64, error) {
	s.once.Do(func() {
		if s.beforeComplete != nil {
			s.beforeComplete(ctx)
		}
	})
	return s.Store.CompleteChatToolCall(ctx, arg)
}

func TestWaitToolsRemainingBudgetClampsAndSynthesizeWaitExpired(t *testing.T) {
	t.Parallel()

	t.Run("SynthesizeWaitExpiredResponses", func(t *testing.T) {
		t.Parallel()
		acpResp := synthesizeWaitExpiredResponse(fantasy.ToolCallContent{
			ToolName: "acp_wait_agent",
			Input:    `{"harness_id":"claude","session_id":"sess-1","working_directory":"/work"}`,
		})
		require.False(t, acpResp.IsError)
		require.Contains(t, acpResp.Content, `"timed_out":true`)
		require.Contains(t, acpResp.Content, `"session_id":"sess-1"`)
		userRes, err := chattool.UserResultFromMetadata(acpResp.Metadata)
		require.NoError(t, err)
		require.Contains(t, string(userRes), `"working_directory":"/work"`)

		procResp := synthesizeWaitExpiredResponse(fantasy.ToolCallContent{
			ToolName: "process_output",
			Input:    `{"process_id":"p1"}`,
		})
		require.False(t, procResp.IsError)
		var procExec workspacetools.ExecuteResult
		require.NoError(t, json.Unmarshal([]byte(procResp.Content), &procExec))
		require.True(t, procExec.Success)
		require.True(t, procExec.Running)

		defResp := synthesizeWaitExpiredResponse(fantasy.ToolCallContent{
			ToolName: "custom_wait",
			Input:    `{}`,
		})
		require.False(t, defResp.IsError)
		require.JSONEq(t, `{"timed_out":true}`, defResp.Content)
	})

	t.Run("ProcessOutputRemainingBudgetClamps", func(t *testing.T) {
		t.Parallel()
		ctx := testutil.Context(t, testutil.WaitShort)
		var gotOpts []*workspacesdk.ProcessOutputOptions
		var gotDeadlines []time.Duration
		conn := &fakeProcessOutputClampConn{
			onOutput: func(callCtx context.Context, opts *workspacesdk.ProcessOutputOptions) (workspacesdk.ProcessOutputResponse, error) {
				gotOpts = append(gotOpts, opts)
				if dl, ok := callCtx.Deadline(); ok {
					gotDeadlines = append(gotDeadlines, time.Until(dl))
				}
				return workspacesdk.ProcessOutputResponse{Output: "running...", Running: true}, nil
			},
		}
		tool := chattool.ProcessOutput(chattool.ProcessToolOptions{
			GetWorkspaceConn: func(context.Context) (workspacesdk.AgentConn, error) {
				return conn, nil
			},
		})

		// Zero remaining budget -> non-blocking snapshot (opts == nil).
		zeroCtx := chattool.WithToolCallBudget(ctx, chattool.ToolCallBudget{
			RemainingDeclared:    0,
			HasRemainingDeclared: true,
		})
		resp, err := tool.Run(zeroCtx, fantasy.ToolCall{
			ID:    "po-zero",
			Name:  "process_output",
			Input: `{"process_id":"p1","wait_timeout":"5m"}`,
		})
		require.NoError(t, err)
		require.False(t, resp.IsError)
		require.Len(t, gotOpts, 1)
		require.Nil(t, gotOpts[0], "0s remaining budget must issue non-blocking snapshot")

		// Partly-used remaining budget (2s) -> clamped below declared 5m.
		partialCtx := chattool.WithToolCallBudget(ctx, chattool.ToolCallBudget{
			RemainingDeclared:    2 * time.Second,
			HasRemainingDeclared: true,
		})
		resp, err = tool.Run(partialCtx, fantasy.ToolCall{
			ID:    "po-partial",
			Name:  "process_output",
			Input: `{"process_id":"p1","wait_timeout":"5m"}`,
		})
		require.NoError(t, err)
		require.False(t, resp.IsError)
		require.Len(t, gotOpts, 2)
		require.NotNil(t, gotOpts[1])
		require.True(t, gotOpts[1].Wait)
		require.NotEmpty(t, gotDeadlines)
		require.LessOrEqual(t, gotDeadlines[len(gotDeadlines)-1], 3*time.Second)
	})

	t.Run("ACPWaitRemainingBudgetClamps", func(t *testing.T) {
		t.Parallel()
		ctx := testutil.Context(t, testutil.WaitShort)
		ctx = chatloop.WithMessagePartPublisher(ctx, func(codersdk.ChatMessageRole, codersdk.ChatMessagePart) {})

		// Partly-used remaining budget (30s) clamps a declared 300s timeout to 30s.
		clk := quartz.NewMock(t)
		conn := agentconnmock.NewMockAgentConn(gomock.NewController(t))
		session := workspacesdk.ACPSession{
			ID:                 workspacesdk.ACPSessionID{HarnessSlug: "test", WorkingDirectory: "/work", SessionID: "s1"},
			HarnessDisplayName: "Assistant",
		}
		agentID := uuid.New()
		conn.EXPECT().AgentID().Return(agentID).AnyTimes()
		waitTrap := clk.Trap().AfterFunc("acp-wait")
		defer waitTrap.Close()

		conn.EXPECT().WatchACPSession(gomock.Any(), gomock.Any(), session.ID, gomock.Any()).DoAndReturn(
			func(watchCtx context.Context, _ slog.Logger, _ workspacesdk.ACPSessionID, _ workspacesdk.ACPReadOptions) (<-chan workspacesdk.ACPEvent, io.Closer, error) {
				ch := make(chan workspacesdk.ACPEvent, 1)
				ch <- acpSnapshot(uuid.New(), 1, workspacesdk.ACPSessionStatusRunning)
				go func() {
					<-watchCtx.Done()
					close(ch)
				}()
				return ch, io.NopCloser(nil), nil
			},
		).AnyTimes()

		toolset := acpToolset{
			clock:     clk,
			logger:    testutil.Logger(t),
			harnesses: []workspacesdk.ACPHarness{{Slug: "test", DisplayName: session.HarnessDisplayName}},
			resolve:   func(context.Context) (workspacesdk.AgentConn, error) { return conn, nil },
		}

		timeoutSec := 300
		partialCtx := chattool.WithToolCallBudget(ctx, chattool.ToolCallBudget{
			RemainingDeclared:    30 * time.Second,
			HasRemainingDeclared: true,
		})
		resCh := make(chan fantasy.ToolResponse, 1)
		errCh := make(chan error, 1)
		go func() {
			r, err := toolset.wait(partialCtx, acpWaitArgs{
				HarnessID:        session.ID.HarnessSlug,
				SessionID:        session.ID.SessionID,
				WorkingDirectory: session.ID.WorkingDirectory,
				TimeoutSeconds:   &timeoutSec,
			}, fantasy.ToolCall{ID: "acp-1", Name: "acp_wait_agent"})
			if err != nil {
				errCh <- err
				return
			}
			resCh <- r
		}()
		timerCall := waitTrap.MustWait(ctx)
		timerCall.MustRelease(ctx)
		require.Equal(t, 30*time.Second, timerCall.Duration, "acp_wait_agent must clamp timeout to remaining budget")
		clk.Advance(30 * time.Second).MustWait(ctx)

		select {
		case err := <-errCh:
			require.NoError(t, err)
		case r := <-resCh:
			require.Contains(t, r.Content, `"timed_out":true`)
		case <-ctx.Done():
			t.Fatal("timed out waiting for acp_wait_agent clamped timeout")
		}

		// Zero remaining budget -> immediate timeout without waiting 5m.
		zeroCtx := chattool.WithToolCallBudget(ctx, chattool.ToolCallBudget{
			RemainingDeclared:    0,
			HasRemainingDeclared: true,
		})
		zeroResCh := make(chan fantasy.ToolResponse, 1)
		zeroErrCh := make(chan error, 1)
		go func() {
			rZero, err := toolset.wait(zeroCtx, acpWaitArgs{
				HarnessID:        session.ID.HarnessSlug,
				SessionID:        session.ID.SessionID,
				WorkingDirectory: session.ID.WorkingDirectory,
				TimeoutSeconds:   &timeoutSec,
			}, fantasy.ToolCall{ID: "acp-0", Name: "acp_wait_agent"})
			if err != nil {
				zeroErrCh <- err
				return
			}
			zeroResCh <- rZero
		}()
		zeroCall := waitTrap.MustWait(ctx)
		require.Equal(t, time.Duration(0), zeroCall.Duration, "0s remaining budget must arm 0s timer")
		zeroCall.MustRelease(ctx)
		clk.Advance(0).MustWait(ctx)
		select {
		case err := <-zeroErrCh:
			require.NoError(t, err)
		case rZero := <-zeroResCh:
			require.Contains(t, rZero.Content, `"timed_out":true`)
		case <-ctx.Done():
			t.Fatal("timed out waiting for acp_wait_agent zero-budget timeout")
		}
	})

	t.Run("WaitAgentRemainingBudgetAndCheckSubagentImmediate", func(t *testing.T) {
		t.Parallel()
		ctx := testutil.Context(t, testutil.WaitShort)
		db, ps := dbtestutil.NewDB(t)
		user := dbgen.User(t, db, database.User{})
		org := dbgen.Organization(t, db, database.Organization{})
		dbgen.OrganizationMember(t, db, database.OrganizationMember{UserID: user.ID, OrganizationID: org.ID})
		dbgen.ChatProvider(t, db, database.ChatProvider{Provider: "openai", DisplayName: "OpenAI"})
		model := dbgen.ChatModelConfig(t, db, database.ChatModelConfig{
			Model:          "gpt-test",
			ContextLimit:   128000,
			OrganizationID: org.ID,
		})

		userRaw, err := chatprompt.MarshalParts([]codersdk.ChatMessagePart{codersdk.ChatMessageText("parent")})
		require.NoError(t, err)
		parentRes, err := chatstate.CreateChat(ctx, db, ps, chatstate.CreateChatInput{
			OrganizationID:    org.ID,
			OwnerID:           user.ID,
			LastModelConfigID: model.ID,
			Title:             "parent",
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

		childRes, err := chatstate.CreateChat(ctx, db, ps, chatstate.CreateChatInput{
			OrganizationID:    org.ID,
			OwnerID:           user.ID,
			ParentChatID:      uuid.NullUUID{UUID: parentRes.Chat.ID, Valid: true},
			RootChatID:        uuid.NullUUID{UUID: parentRes.Chat.ID, Valid: true},
			LastModelConfigID: model.ID,
			Title:             "child-running",
			ClientType:        database.ChatClientTypeUi,
			InitialStatus:     database.ChatStatusRunning,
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

		clk := quartz.NewMock(t)
		srv := &Server{
			db:     db,
			pubsub: ps,
			clock:  clk,
			logger: testutil.Logger(t),
		}
		tools, err := srv.subagentTools(ctx, func() database.Chat { return parentRes.Chat }, model.ID)
		require.NoError(t, err)
		var waitTool fantasy.AgentTool
		for _, tool := range tools {
			if tool.Info().Name == "wait_agent" {
				waitTool = tool
				break
			}
		}
		require.NotNil(t, waitTool)

		// 1. Zero remaining budget while child is still running -> immediate check returns timed_out=true.
		zeroCtx := chattool.WithToolCallBudget(ctx, chattool.ToolCallBudget{
			RemainingDeclared:    0,
			HasRemainingDeclared: true,
		})
		resp, err := waitTool.Run(zeroCtx, fantasy.ToolCall{
			ID:    "wait-0-running",
			Name:  "wait_agent",
			Input: `{"chat_id":"` + childRes.Chat.ID.String() + `","timeout_seconds":300}`,
		})
		require.NoError(t, err)
		require.False(t, resp.IsError)
		var res1 subagentAwaitResult
		require.NoError(t, json.Unmarshal([]byte(resp.Content), &res1))
		require.True(t, res1.TimedOut)
		require.Equal(t, "running", res1.Status)

		// 2. Partly-used remaining budget (45s) clamps declared 300s timer to 45s.
		awaitTrap := clk.Trap().NewTimer("chatd", "subagent_await")
		defer awaitTrap.Close()
		partialCtx := chattool.WithToolCallBudget(ctx, chattool.ToolCallBudget{
			RemainingDeclared:    45 * time.Second,
			HasRemainingDeclared: true,
		})
		waitResCh := make(chan fantasy.ToolResponse, 1)
		waitErrCh := make(chan error, 1)
		go func() {
			r, err := waitTool.Run(partialCtx, fantasy.ToolCall{
				ID:    "wait-partial",
				Name:  "wait_agent",
				Input: `{"chat_id":"` + childRes.Chat.ID.String() + `","timeout_seconds":300}`,
			})
			if err != nil {
				waitErrCh <- err
				return
			}
			waitResCh <- r
		}()
		timerCall := awaitTrap.MustWait(ctx)
		timerCall.MustRelease(ctx)
		require.Equal(t, 45*time.Second, timerCall.Duration, "wait_agent must clamp timeout to remaining budget")
		clk.Advance(45 * time.Second).MustWait(ctx)

		select {
		case err := <-waitErrCh:
			require.NoError(t, err)
		case r := <-waitResCh:
			var res2 subagentAwaitResult
			require.NoError(t, json.Unmarshal([]byte(r.Content), &res2))
			require.True(t, res2.TimedOut)
		case <-ctx.Done():
			t.Fatal("timed out waiting for clamped wait_agent")
		}

		// 3. Zero remaining budget when child has already finished -> immediate check returns report (not timed_out).
		assistantRaw, err := chatprompt.MarshalParts([]codersdk.ChatMessagePart{codersdk.ChatMessageText("child report")})
		require.NoError(t, err)
		childMachine := chatstate.NewChatMachine(db, ps, childRes.Chat.ID)
		_, err = childMachine.Update(ctx, func(tx *chatstate.Tx, _ database.Store, _ *chatstate.ChatSnapshot) error {
			if _, err := tx.Acquire(chatstate.AcquireInput{WorkerID: uuid.New(), RunnerID: uuid.New()}); err != nil {
				return err
			}
			if _, err := tx.CommitStep(chatstate.CommitStepInput{
				Messages: []chatstate.Message{{
					Role:           database.ChatMessageRoleAssistant,
					Content:        assistantRaw,
					Visibility:     database.ChatMessageVisibilityBoth,
					ContentVersion: chatprompt.CurrentContentVersion,
					ModelConfigID:  uuid.NullUUID{UUID: model.ID, Valid: true},
				}},
			}); err != nil {
				return err
			}
			_, err := tx.FinishTurn(chatstate.FinishTurnInput{})
			return err
		})
		require.NoError(t, err)

		respDone, err := waitTool.Run(zeroCtx, fantasy.ToolCall{
			ID:    "wait-0-done",
			Name:  "wait_agent",
			Input: `{"chat_id":"` + childRes.Chat.ID.String() + `","timeout_seconds":300}`,
		})
		require.NoError(t, err)
		require.False(t, respDone.IsError)
		var res3 subagentAwaitResult
		require.NoError(t, json.Unmarshal([]byte(respDone.Content), &res3))
		require.False(t, res3.TimedOut)
		require.Equal(t, "waiting", res3.Status)
		require.NotNil(t, res3.Report)
		require.Equal(t, "child report", *res3.Report)
	})
}

type fakeProcessOutputClampConn struct {
	workspacesdk.AgentConn
	onOutput func(context.Context, *workspacesdk.ProcessOutputOptions) (workspacesdk.ProcessOutputResponse, error)
}

func (f *fakeProcessOutputClampConn) ProcessOutput(ctx context.Context, _ string, opts *workspacesdk.ProcessOutputOptions) (workspacesdk.ProcessOutputResponse, error) {
	return f.onOutput(ctx, opts)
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

func TestToolCallJournal_MissingMCPDispatchedAtMostOnceResolvesInResolveExisting(t *testing.T) {
	t.Parallel()

	ctx := testutil.Context(t, testutil.WaitShort)
	env := newJournalTestChatEnv(ctx, t, []codersdk.ChatMessagePart{
		codersdk.ChatMessageToolCall("call-missing-mcp", "jira_create_issue", json.RawMessage(`{"title":"bug"}`)),
	})
	calls := []fantasy.ToolCallContent{
		{ToolCallID: "call-missing-mcp", ToolName: "jira_create_issue", Input: `{"title":"bug"}`},
	}
	ids := chattool.ToolCallIDs(env.chat.ID, env.assistantMsgID, calls)

	_, err := env.db.DispatchChatToolCall(ctx, database.DispatchChatToolCallParams{
		ID:             ids["call-missing-mcp"],
		MessageID:      env.assistantMsgID,
		ToolName:       "jira_create_issue",
		RecoveryClass:  recoveryClassAtMostOnce,
		BudgetMs:       (15 * time.Minute).Milliseconds(),
		StartedAt:      time.Now().UTC(),
		ChatID:         env.chat.ID,
		RunnerID:       env.runnerID,
		HistoryVersion: env.chat.HistoryVersion,
	})
	require.NoError(t, err)

	// Retry with NO tools registered (MCP server disappeared): ResolveExisting must
	// resolve the dispatched at_most_once row to the indeterminate error instead
	// of "Tool not active in this turn" / "Tool not found".
	journal := newDBToolCallJournal(env.db, quartz.NewReal(), testutil.Logger(t), env.chat, env.runnerID, env.chat.HistoryVersion, env.assistantMsgID, ids, nil, 0, nil)
	step, err := chatloop.ExecuteLocalTools(ctx, chatloop.ExecuteLocalToolsOptions{
		Tools:       nil,
		ActiveTools: []string{"read_file"},
		ToolCalls:   calls,
		Journal:     journal,
		Logger:      testutil.Logger(t),
		Clock:       quartz.NewReal(),
	})
	require.NoError(t, err)
	require.Len(t, step.Content, 1)
	tr, ok := fantasy.AsContentType[fantasy.ToolResultContent](step.Content[0])
	require.True(t, ok)
	errRes, isErr := tr.Result.(fantasy.ToolResultOutputContentError)
	require.True(t, isErr)
	require.Contains(t, errRes.Error.Error(), "started earlier and its result was not recorded")
	require.NotContains(t, errRes.Error.Error(), "Tool not active")
}

func TestToolCallJournal_AtMostOncePersistsOnTaskCancelAndSiblingTransientErrorDoesNotCancelSiblings(t *testing.T) {
	t.Parallel()

	// Part A: outer taskCtx cancellation persists an at_most_once tool that
	// already succeeded while leaving a swallowing execute call dispatched.
	t.Run("OuterCancelPersistsAtMostOnceNotExecute", func(t *testing.T) {
		t.Parallel()
		ctx := testutil.Context(t, testutil.WaitShort)
		env := newJournalTestChatEnv(ctx, t, []codersdk.ChatMessagePart{
			codersdk.ChatMessageToolCall("call-amo-ok", "message_agent", json.RawMessage(`{}`)),
			codersdk.ChatMessageToolCall("call-exec-cancel", "execute", json.RawMessage(`{"command":"sleep 10"}`)),
		})
		calls := []fantasy.ToolCallContent{
			{ToolCallID: "call-amo-ok", ToolName: "message_agent", Input: `{}`},
			{ToolCallID: "call-exec-cancel", ToolName: "execute", Input: `{"command":"sleep 10"}`},
		}
		ids := chattool.ToolCallIDs(env.chat.ID, env.assistantMsgID, calls)

		taskCtx, cancelTask := context.WithCancel(ctx)
		defer cancelTask()
		amoDispatched := make(chan struct{})
		execDispatched := make(chan struct{})
		go func() {
			<-amoDispatched
			<-execDispatched
			cancelTask()
		}()

		amoTool := &journalTestMCPTool{
			name: "message_agent",
			run: func(runCtx context.Context, _ fantasy.ToolCall) (fantasy.ToolResponse, error) {
				close(amoDispatched)
				<-runCtx.Done()
				// Side effect succeeded right as taskCtx canceled.
				return fantasy.NewTextResponse(`{"sent":true}`), nil
			},
		}
		execTool := &journalTestMCPTool{
			name: "execute",
			run: func(runCtx context.Context, _ fantasy.ToolCall) (fantasy.ToolResponse, error) {
				close(execDispatched)
				<-runCtx.Done()
				// Simulate execute swallowing ctx cancel as IsError=false ExecuteResult.
				return fantasy.NewTextResponse(`{"success":false,"error":"context canceled"}`), nil
			},
		}

		journal1 := newDBToolCallJournal(env.db, quartz.NewReal(), testutil.Logger(t), env.chat, env.runnerID, env.chat.HistoryVersion, env.assistantMsgID, ids, nil, 0, nil)
		_, err := chatloop.ExecuteLocalTools(taskCtx, chatloop.ExecuteLocalToolsOptions{
			Tools:     []fantasy.AgentTool{amoTool, execTool},
			ToolCalls: calls,
			Journal:   journal1,
			Logger:    testutil.Logger(t),
			Clock:     quartz.NewReal(),
		})
		require.ErrorIs(t, err, context.Canceled)

		amoRow, err := env.db.GetChatToolCallByID(ctx, ids["call-amo-ok"])
		require.NoError(t, err)
		require.Equal(t, database.ChatToolCallStatusCompleted, amoRow.Status)
		execRow, err := env.db.GetChatToolCallByID(ctx, ids["call-exec-cancel"])
		require.NoError(t, err)
		require.Equal(t, database.ChatToolCallStatusDispatched, execRow.Status)

		var amoReruns, execReruns atomic.Int32
		journal2 := newDBToolCallJournal(env.db, quartz.NewReal(), testutil.Logger(t), env.chat, env.runnerID, env.chat.HistoryVersion, env.assistantMsgID, ids, nil, 0, nil)
		step, err := chatloop.ExecuteLocalTools(ctx, chatloop.ExecuteLocalToolsOptions{
			Tools: []fantasy.AgentTool{
				&journalTestMCPTool{name: "message_agent", run: func(_ context.Context, _ fantasy.ToolCall) (fantasy.ToolResponse, error) {
					amoReruns.Add(1)
					return fantasy.NewTextResponse(`{"sent":"duplicate"}`), nil
				}},
				&journalTestMCPTool{name: "execute", run: func(_ context.Context, _ fantasy.ToolCall) (fantasy.ToolResponse, error) {
					execReruns.Add(1)
					return fantasy.NewTextResponse(`{"success":true,"output":"real"}`), nil
				}},
			},
			ToolCalls: calls,
			Journal:   journal2,
			Logger:    testutil.Logger(t),
			Clock:     quartz.NewReal(),
		})
		require.NoError(t, err)
		require.Equal(t, int32(0), amoReruns.Load(), "at_most_once call must replay its persisted success")
		require.Equal(t, int32(1), execReruns.Load(), "canceled execute must re-run on retry")

		trAmo, ok := fantasy.AsContentType[fantasy.ToolResultContent](step.Content[0])
		require.True(t, ok)
		txtAmo, ok := trAmo.Result.(fantasy.ToolResultOutputContentText)
		require.True(t, ok)
		require.JSONEq(t, `{"sent":true}`, txtAmo.Text)
	})

	// Part B: a sibling's transient Complete DB error must NOT cancel batchCtx
	// for an in-flight at_most_once sibling; the sibling finishes normally and
	// persists its completed receipt for replay on retry.
	t.Run("SiblingTransientDBErrorDoesNotCancelInFlightAtMostOnce", func(t *testing.T) {
		t.Parallel()
		ctx := testutil.Context(t, testutil.WaitShort)
		env := newJournalTestChatEnv(ctx, t, []codersdk.ChatMessagePart{
			codersdk.ChatMessageToolCall("call-sibling-fail", "read_file", json.RawMessage(`{}`)),
			codersdk.ChatMessageToolCall("call-amo-inflight", "message_agent", json.RawMessage(`{}`)),
		})
		calls := []fantasy.ToolCallContent{
			{ToolCallID: "call-sibling-fail", ToolName: "read_file", Input: `{}`},
			{ToolCallID: "call-amo-inflight", ToolName: "message_agent", Input: `{}`},
		}
		ids := chattool.ToolCallIDs(env.chat.ID, env.assistantMsgID, calls)

		amoStarted := make(chan struct{})
		siblingCompleteFailed := make(chan struct{})
		failOne := &failCompleteForIDStore{
			Store:  env.db,
			failID: ids["call-sibling-fail"],
			onFail: func() { close(siblingCompleteFailed) },
		}

		readTool := &journalTestMCPTool{
			name: "read_file",
			run: func(_ context.Context, _ fantasy.ToolCall) (fantasy.ToolResponse, error) {
				<-amoStarted
				return fantasy.NewTextResponse(`{"ok":true}`), nil
			},
		}
		amoTool := &journalTestMCPTool{
			name: "message_agent",
			run: func(runCtx context.Context, _ fantasy.ToolCall) (fantasy.ToolResponse, error) {
				close(amoStarted)
				select {
				case <-siblingCompleteFailed:
					// Give any erroneous cancelBatch() a chance to fire.
					if runCtx.Err() != nil {
						return fantasy.NewTextErrorResponse(runCtx.Err().Error()), nil
					}
					return fantasy.NewTextResponse(`{"sent":"uninterrupted"}`), nil
				case <-runCtx.Done():
					return fantasy.NewTextErrorResponse("unexpectedly canceled: " + runCtx.Err().Error()), nil
				}
			},
		}

		journal1 := newDBToolCallJournal(failOne, quartz.NewReal(), testutil.Logger(t), env.chat, env.runnerID, env.chat.HistoryVersion, env.assistantMsgID, ids, nil, 0, nil)
		_, err := chatloop.ExecuteLocalTools(ctx, chatloop.ExecuteLocalToolsOptions{
			Tools:     []fantasy.AgentTool{readTool, amoTool},
			ToolCalls: calls,
			Journal:   journal1,
			Logger:    testutil.Logger(t),
			Clock:     quartz.NewReal(),
		})
		require.ErrorIs(t, err, errTaskRetryable)

		amoRow, err := env.db.GetChatToolCallByID(ctx, ids["call-amo-inflight"])
		require.NoError(t, err)
		require.Equal(t, database.ChatToolCallStatusCompleted, amoRow.Status)

		var amoReruns atomic.Int32
		journal2 := newDBToolCallJournal(env.db, quartz.NewReal(), testutil.Logger(t), env.chat, env.runnerID, env.chat.HistoryVersion, env.assistantMsgID, ids, nil, 0, nil)
		step, err := chatloop.ExecuteLocalTools(ctx, chatloop.ExecuteLocalToolsOptions{
			Tools: []fantasy.AgentTool{
				&journalTestMCPTool{name: "read_file", run: func(_ context.Context, _ fantasy.ToolCall) (fantasy.ToolResponse, error) {
					return fantasy.NewTextResponse(`{"ok":true}`), nil
				}},
				&journalTestMCPTool{name: "message_agent", run: func(_ context.Context, _ fantasy.ToolCall) (fantasy.ToolResponse, error) {
					amoReruns.Add(1)
					return fantasy.NewTextResponse(`{"sent":"dup"}`), nil
				}},
			},
			ToolCalls: calls,
			Journal:   journal2,
			Logger:    testutil.Logger(t),
			Clock:     quartz.NewReal(),
		})
		require.NoError(t, err)
		require.Equal(t, int32(0), amoReruns.Load())
		trAmo, ok := fantasy.AsContentType[fantasy.ToolResultContent](step.Content[1])
		require.True(t, ok)
		txtAmo, ok := trAmo.Result.(fantasy.ToolResultOutputContentText)
		require.True(t, ok)
		require.JSONEq(t, `{"sent":"uninterrupted"}`, txtAmo.Text)
	})
}

func TestToolCallJournal_AtMostOnceSuccessAfterBudgetDeadlinePersistsCompleted(t *testing.T) {
	t.Parallel()

	ctx := testutil.Context(t, testutil.WaitShort)
	env := newJournalTestChatEnv(ctx, t, []codersdk.ChatMessagePart{
		codersdk.ChatMessageToolCall("call-amo-deadline", "message_agent", json.RawMessage(`{}`)),
	})
	calls := []fantasy.ToolCallContent{
		{ToolCallID: "call-amo-deadline", ToolName: "message_agent", Input: `{}`},
	}
	ids := chattool.ToolCallIDs(env.chat.ID, env.assistantMsgID, calls)

	clk := quartz.NewMock(t)
	timerTrap := clk.Trap().AfterFunc("chatloop", "tool-budget")
	defer timerTrap.Close()

	tool := &journalTestMCPTool{
		name: "message_agent",
		run: func(runCtx context.Context, _ fantasy.ToolCall) (fantasy.ToolResponse, error) {
			// Wait until the budget timer fires (ErrToolBudgetExceeded), then return real success.
			<-runCtx.Done()
			require.ErrorIs(t, context.Cause(runCtx), chatloop.ErrToolBudgetExceeded)
			return fantasy.NewTextResponse(`{"sent":"at-deadline"}`), nil
		},
	}

	journal := newDBToolCallJournal(env.db, clk, testutil.Logger(t), env.chat, env.runnerID, env.chat.HistoryVersion, env.assistantMsgID, ids, nil, 0, nil)
	stepCh := make(chan chatloop.PersistedStep, 1)
	errCh := make(chan error, 1)
	go func() {
		step, err := chatloop.ExecuteLocalTools(ctx, chatloop.ExecuteLocalToolsOptions{
			Tools:     []fantasy.AgentTool{tool},
			ToolCalls: calls,
			Journal:   journal,
			Logger:    testutil.Logger(t),
			Clock:     clk,
		})
		if err != nil {
			errCh <- err
			return
		}
		stepCh <- step
	}()

	timerCall := timerTrap.MustWait(ctx)
	timerCall.MustRelease(ctx)
	clk.Advance(timerCall.Duration).MustWait(ctx)

	select {
	case err := <-errCh:
		require.NoError(t, err)
	case step := <-stepCh:
		require.Len(t, step.Content, 1)
		tr, ok := fantasy.AsContentType[fantasy.ToolResultContent](step.Content[0])
		require.True(t, ok)
		txt, ok := tr.Result.(fantasy.ToolResultOutputContentText)
		require.True(t, ok, "at_most_once non-error return after LocalDeadline must persist real success, not expiry")
		require.JSONEq(t, `{"sent":"at-deadline"}`, txt.Text)
	case <-ctx.Done():
		t.Fatal("timed out waiting for ExecuteLocalTools")
	}

	row, err := env.db.GetChatToolCallByID(ctx, ids["call-amo-deadline"])
	require.NoError(t, err)
	require.Equal(t, database.ChatToolCallStatusCompleted, row.Status)
}

type failCompleteForIDStore struct {
	database.Store
	failID uuid.UUID
	once   sync.Once
	onFail func()
}

func (s *failCompleteForIDStore) CompleteChatToolCall(ctx context.Context, arg database.CompleteChatToolCallParams) (int64, error) {
	if arg.ID == s.failID {
		if s.onFail != nil {
			s.once.Do(s.onFail)
		}
		return 0, context.DeadlineExceeded
	}
	return s.Store.CompleteChatToolCall(ctx, arg)
}

func TestToolCallJournal_ExpiryCancelBehaviorExecuteVsWriteAndEdit(t *testing.T) {
	t.Parallel()

	ctx := testutil.Context(t, testutil.WaitShort)
	agentID := uuid.New()
	env := newJournalTestChatEnv(ctx, t, []codersdk.ChatMessagePart{
		codersdk.ChatMessageToolCall("call-exec", "execute", json.RawMessage(`{"command":"sleep 999","timeout":"1s"}`)),
		codersdk.ChatMessageToolCall("call-edit-done", "edit_files", json.RawMessage(`{}`)),
		codersdk.ChatMessageToolCall("call-write-not-run", "write_file", json.RawMessage(`{}`)),
	})
	env.chat.AgentID = uuid.NullUUID{UUID: agentID, Valid: true}

	calls := []fantasy.ToolCallContent{
		{ToolCallID: "call-exec", ToolName: "execute", Input: `{"command":"sleep 999","timeout":"1s"}`},
		{ToolCallID: "call-edit-done", ToolName: "edit_files", Input: `{}`},
		{ToolCallID: "call-write-not-run", ToolName: "write_file", Input: `{}`},
	}
	ids := chattool.ToolCallIDs(env.chat.ID, env.assistantMsgID, calls)

	conn := agentconnmock.NewMockAgentConn(gomock.NewController(t))
	conn.EXPECT().SetExtraHeaders(gomock.Any()).AnyTimes()
	// execute MUST NOT call CancelToolCall on budget expiry.
	conn.EXPECT().CancelToolCall(gomock.Any(), ids["call-exec"]).Times(0)
	// edit_files with Received=true returns its real FileEditResponse.
	editBody, err := json.Marshal(workspacesdk.FileEditResponse{
		Files: []workspacesdk.FileEditResult{{Path: "main.go"}},
	})
	require.NoError(t, err)
	conn.EXPECT().CancelToolCall(gomock.Any(), ids["call-edit-done"]).Return(workspacesdk.CancelToolCallResponse{
		Received:    true,
		Status:      http.StatusOK,
		ContentType: "application/json",
		Body:        editBody,
	}, nil).Times(1)
	// write_file with Received=false must NOT be trusted as "no changes were made"
	// because the agent may have restarted or expired the entry after running it.
	conn.EXPECT().CancelToolCall(gomock.Any(), ids["call-write-not-run"]).Return(workspacesdk.CancelToolCallResponse{
		Received: false,
	}, nil).Times(1)

	journal := newDBToolCallJournal(
		env.db, quartz.NewReal(), testutil.Logger(t), env.chat, env.runnerID, env.chat.HistoryVersion, env.assistantMsgID, ids, nil, 0,
		func(context.Context, uuid.UUID) (workspacesdk.AgentConn, func(), error) {
			return conn, func() {}, nil
		},
	)

	respExec := journal.synthesizeExpiredResponse(ctx, calls[0], ids["call-exec"], recoveryClassAgentDeduped, 2*time.Minute, expiryReasonBudgetExceeded)
	require.False(t, respExec.IsError)
	var execPayload workspacetools.ExecuteResult
	require.NoError(t, json.Unmarshal([]byte(respExec.Content), &execPayload))
	require.Equal(t, ids["call-exec"].String(), execPayload.BackgroundProcessID)

	respEdit := journal.synthesizeExpiredResponse(ctx, calls[1], ids["call-edit-done"], recoveryClassAgentDeduped, 15*time.Minute, expiryReasonBudgetExceeded)
	require.False(t, respEdit.IsError)
	require.Contains(t, respEdit.Content, "main.go")

	respWrite := journal.synthesizeExpiredResponse(ctx, calls[2], ids["call-write-not-run"], recoveryClassAgentDeduped, 15*time.Minute, expiryReasonBudgetExceeded)
	require.True(t, respWrite.IsError)
	require.Contains(t, respWrite.Content, "exceeded its time budget")
	require.Contains(t, respWrite.Content, "operation may have completed")
	require.NotContains(t, respWrite.Content, "no changes were made")
}

func TestToolCallJournal_ResumeDoesNotBillPriorAttemptDowntime(t *testing.T) {
	t.Parallel()

	ctx := testutil.Context(t, testutil.WaitShort)
	env := newJournalTestChatEnv(ctx, t, []codersdk.ChatMessagePart{
		codersdk.ChatMessageToolCall("call-res", "read_file", json.RawMessage(`{}`)),
	})
	calls := []fantasy.ToolCallContent{
		{ToolCallID: "call-res", ToolName: "read_file", Input: `{}`},
	}
	ids := chattool.ToolCallIDs(env.chat.ID, env.assistantMsgID, calls)

	// Seed a dispatched row whose first attempt started 10 minutes ago, still within budget.
	t0 := time.Now().UTC().Add(-10 * time.Minute).Truncate(time.Microsecond)
	_, err := env.db.DispatchChatToolCall(ctx, database.DispatchChatToolCallParams{
		ID:             ids["call-res"],
		MessageID:      env.assistantMsgID,
		ToolName:       "read_file",
		RecoveryClass:  recoveryClassReplayable,
		BudgetMs:       (15 * time.Minute).Milliseconds(),
		StartedAt:      t0,
		ChatID:         env.chat.ID,
		RunnerID:       env.runnerID,
		HistoryVersion: env.chat.HistoryVersion,
	})
	require.NoError(t, err)

	clk := quartz.NewMock(t)
	resumeAt := t0.Add(10 * time.Minute)
	clk.Set(resumeAt)

	journal := newDBToolCallJournal(env.db, clk, testutil.Logger(t), env.chat, env.runnerID, env.chat.HistoryVersion, env.assistantMsgID, ids, nil, 0, nil)
	step, err := chatloop.ExecuteLocalTools(ctx, chatloop.ExecuteLocalToolsOptions{
		Tools: []fantasy.AgentTool{&journalTestMCPTool{
			name: "read_file",
			run: func(_ context.Context, _ fantasy.ToolCall) (fantasy.ToolResponse, error) {
				clk.Advance(2 * time.Second)
				return fantasy.NewTextResponse("ok"), nil
			},
		}},
		ToolCalls: calls,
		Journal:   journal,
		Logger:    testutil.Logger(t),
		Clock:     clk,
	})
	require.NoError(t, err)
	require.Equal(t, 2*time.Second, step.BatchRuntime, "resumed call must bill only this attempt's 2s runtime, not 10m downtime")

	// A subsequent replay of the completed row must also see the persisted
	// resumed started_at (2s), not the stale 10m2s first-attempt window.
	journalReplay := newDBToolCallJournal(env.db, clk, testutil.Logger(t), env.chat, env.runnerID, env.chat.HistoryVersion, env.assistantMsgID, ids, nil, 0, nil)
	stepReplay, err := chatloop.ExecuteLocalTools(ctx, chatloop.ExecuteLocalToolsOptions{
		Tools:     nil,
		ToolCalls: calls,
		Journal:   journalReplay,
		Logger:    testutil.Logger(t),
		Clock:     clk,
	})
	require.NoError(t, err)
	require.Equal(t, 2*time.Second, stepReplay.BatchRuntime, "replay after resumed completion must also bill 2s, not 10m2s")

	// ClosePendingToolCalls claiming the same completed receipt must also bill 2s.
	closedMsgs, err := chatstate.ClosePendingToolCalls(ctx, env.db, testutil.Logger(t), chatstate.ClosePendingToolCallsInput{
		Chat:           env.chat,
		MessageID:      env.assistantMsgID,
		Calls:          calls,
		Reason:         "interrupted",
		ClosedAt:       resumeAt.Add(30 * time.Second),
		BillDispatched: false,
	})
	require.NoError(t, err)
	var billedMs int64
	for _, m := range closedMsgs {
		if m.RuntimeMs.Valid {
			billedMs = m.RuntimeMs.Int64
		}
	}
	require.Equal(t, int64(2000), billedMs, "ClosePendingToolCalls must bill resumed 2s runtime, not 10m2s")
}

func TestToolCallJournal_UnownedInterruptBillsOnlyCompletedAndDistinguishesDispatchedAtMostOnce(t *testing.T) {
	t.Parallel()

	ctx := testutil.Context(t, testutil.WaitShort)
	env := newJournalTestChatEnv(ctx, t, []codersdk.ChatMessagePart{
		codersdk.ChatMessageToolCall("call-done", "read_file", json.RawMessage(`{}`)),
		codersdk.ChatMessageToolCall("call-disp-exec", "execute", json.RawMessage(`{"command":"sleep 10"}`)),
		codersdk.ChatMessageToolCall("call-disp-amo", "message_agent", json.RawMessage(`{}`)),
		codersdk.ChatMessageToolCall("call-undispatched", "save_memory", json.RawMessage(`{}`)),
	})
	calls := []fantasy.ToolCallContent{
		{ToolCallID: "call-done", ToolName: "read_file", Input: `{}`},
		{ToolCallID: "call-disp-exec", ToolName: "execute", Input: `{"command":"sleep 10"}`},
		{ToolCallID: "call-disp-amo", ToolName: "message_agent", Input: `{}`},
		{ToolCallID: "call-undispatched", ToolName: "save_memory", Input: `{}`},
	}
	ids := chattool.ToolCallIDs(env.chat.ID, env.assistantMsgID, calls)

	t0 := time.Now().UTC().Add(-5 * time.Minute).Truncate(time.Microsecond)
	// 1. call-done: completed in 4s.
	_, err := env.db.DispatchChatToolCall(ctx, database.DispatchChatToolCallParams{
		ID: ids["call-done"], MessageID: env.assistantMsgID, ToolName: "read_file",
		RecoveryClass: recoveryClassReplayable, BudgetMs: (15 * time.Minute).Milliseconds(),
		StartedAt: t0, ChatID: env.chat.ID, RunnerID: env.runnerID, HistoryVersion: env.chat.HistoryVersion,
	})
	require.NoError(t, err)
	encodedDone, err := chatprompt.MarshalToolCallRecord(chatprompt.ToolCallRecord{
		Version:  chatprompt.ToolCallRecordVersion,
		Response: fantasy.NewTextResponse(`{"done":true}`),
	})
	require.NoError(t, err)
	_, err = env.db.CompleteChatToolCall(ctx, database.CompleteChatToolCallParams{
		Status: database.ChatToolCallStatusCompleted, Result: json.RawMessage(encodedDone),
		StartedAt: t0, CompletedAt: t0.Add(4 * time.Second), ID: ids["call-done"],
	})
	require.NoError(t, err)

	// 2. call-disp-exec: still dispatched from 5m ago (must NOT be billed on unowned interrupt!).
	_, err = env.db.DispatchChatToolCall(ctx, database.DispatchChatToolCallParams{
		ID: ids["call-disp-exec"], MessageID: env.assistantMsgID, ToolName: "execute",
		RecoveryClass: recoveryClassAgentDeduped, BudgetMs: (15 * time.Minute).Milliseconds(),
		StartedAt: t0, ChatID: env.chat.ID, RunnerID: env.runnerID, HistoryVersion: env.chat.HistoryVersion,
	})
	require.NoError(t, err)

	// 3. call-disp-amo: dispatched at_most_once (must get InterruptedAtMostOnceToolMessage).
	_, err = env.db.DispatchChatToolCall(ctx, database.DispatchChatToolCallParams{
		ID: ids["call-disp-amo"], MessageID: env.assistantMsgID, ToolName: "message_agent",
		RecoveryClass: recoveryClassAtMostOnce, BudgetMs: (15 * time.Minute).Milliseconds(),
		StartedAt: t0, ChatID: env.chat.ID, RunnerID: env.runnerID, HistoryVersion: env.chat.HistoryVersion,
	})
	require.NoError(t, err)

	// 4. call-undispatched: no journal row (must get generic interrupted message).

	// Release ownership and run unowned Interrupt.
	machine := chatstate.NewChatMachine(env.db, env.ps, env.chat.ID).WithLogger(testutil.Logger(t))
	_, err = machine.Update(ctx, func(tx *chatstate.Tx, _ database.Store, _ *chatstate.ChatSnapshot) error {
		_, err := tx.Abandon(chatstate.AbandonInput{})
		return err
	})
	require.NoError(t, err)
	_, err = machine.Update(ctx, func(tx *chatstate.Tx, _ database.Store, _ *chatstate.ChatSnapshot) error {
		_, err := tx.Interrupt(chatstate.InterruptInput{})
		return err
	})
	require.NoError(t, err)

	msgs, err := env.db.GetChatMessagesForPromptByChatID(ctx, env.chat.ID)
	require.NoError(t, err)

	var (
		gotDone         string
		gotDispExec     string
		gotDispAmo      string
		gotUndispatched string
		gotBilledMs     int64
		usageRowCount   int
	)
	for _, m := range msgs {
		if m.ID <= env.assistantMsgID {
			continue
		}
		parts, err := chatprompt.ParseContent(m)
		require.NoError(t, err)
		for _, p := range parts {
			switch p.Type {
			case codersdk.ChatMessagePartTypeToolResult:
				switch p.ToolCallID {
				case "call-done":
					gotDone = string(p.Result)
				case "call-disp-exec":
					gotDispExec = string(p.Result)
				case "call-disp-amo":
					gotDispAmo = string(p.Result)
				case "call-undispatched":
					gotUndispatched = string(p.Result)
				}
			case chatprompt.ToolBatchUsagePartType:
				usageRowCount++
				gotBilledMs = m.RuntimeMs.Int64
			}
		}
	}
	require.JSONEq(t, `{"done":true}`, gotDone)
	require.Contains(t, gotDispExec, "Tool execution interrupted")
	require.Contains(t, gotDispAmo, chatprompt.InterruptedAtMostOnceToolMessage)
	require.Contains(t, gotUndispatched, "Tool execution interrupted")
	require.NotContains(t, gotUndispatched, "may have completed")
	require.Equal(t, 1, usageRowCount)
	require.Equal(t, int64(4000), gotBilledMs, "unowned interrupt must bill only completed row (4s), not 5m dead-runner dispatched row")
}

func TestToolCallJournal_InterruptedResumedCallBillsOnlyResumedAttempt(t *testing.T) {
	t.Parallel()

	ctx := testutil.Context(t, testutil.WaitShort)
	env := newJournalTestChatEnv(ctx, t, []codersdk.ChatMessagePart{
		codersdk.ChatMessageToolCall("call-res-int", "read_file", json.RawMessage(`{}`)),
	})
	calls := []fantasy.ToolCallContent{
		{ToolCallID: "call-res-int", ToolName: "read_file", Input: `{}`},
	}
	ids := chattool.ToolCallIDs(env.chat.ID, env.assistantMsgID, calls)

	// Seed a dispatched row from an earlier attempt at t0 (15m budget).
	t0 := time.Now().UTC().Add(-10 * time.Minute).Truncate(time.Microsecond)
	_, err := env.db.DispatchChatToolCall(ctx, database.DispatchChatToolCallParams{
		ID:             ids["call-res-int"],
		MessageID:      env.assistantMsgID,
		ToolName:       "read_file",
		RecoveryClass:  recoveryClassReplayable,
		BudgetMs:       (15 * time.Minute).Milliseconds(),
		StartedAt:      t0,
		ChatID:         env.chat.ID,
		RunnerID:       env.runnerID,
		HistoryVersion: env.chat.HistoryVersion,
	})
	require.NoError(t, err)

	// Resume at t0 + 10m; DispatchChatToolCall must atomically persist resumed started_at.
	resumeAt := t0.Add(10 * time.Minute)
	clk := quartz.NewMock(t)
	clk.Set(resumeAt)
	journal := newDBToolCallJournal(env.db, clk, testutil.Logger(t), env.chat, env.runnerID, env.chat.HistoryVersion, env.assistantMsgID, ids, nil, 0, nil)
	beginRes, err := journal.Begin(ctx, calls[0], &journalTestMCPTool{name: "read_file"}, resumeAt)
	require.NoError(t, err)
	require.Equal(t, chatloop.JournalActionRun, beginRes.Action)
	require.Equal(t, resumeAt, beginRes.StartedAt.UTC())

	// Verify DB row already carries resumeAt BEFORE Complete is ever called.
	row, err := env.db.GetChatToolCallByID(ctx, ids["call-res-int"])
	require.NoError(t, err)
	require.Equal(t, database.ChatToolCallStatusDispatched, row.Status)
	require.Equal(t, resumeAt, row.StartedAt.UTC())

	// Owned interrupt 1 minute after resume (without Complete) must bill 60s, not 11m.
	interruptedAt := resumeAt.Add(time.Minute)
	closedMsgs, err := chatstate.ClosePendingToolCalls(ctx, env.db, testutil.Logger(t), chatstate.ClosePendingToolCallsInput{
		Chat:           env.chat,
		MessageID:      env.assistantMsgID,
		Calls:          calls,
		Reason:         interruptedToolResultErrorMessage,
		ClosedAt:       interruptedAt,
		BillDispatched: true,
	})
	require.NoError(t, err)
	var billedMs int64
	for _, m := range closedMsgs {
		if m.RuntimeMs.Valid {
			billedMs = m.RuntimeMs.Int64
		}
	}
	require.Equal(t, int64(60_000), billedMs, "owned interrupt on resumed call must bill 1m resumed attempt, not 11m total")
}

func TestToolCallJournal_FenceLossCancelsInFlightSibling(t *testing.T) {
	t.Parallel()

	ctx := testutil.Context(t, testutil.WaitShort)
	env := newJournalTestChatEnv(ctx, t, []codersdk.ChatMessagePart{
		codersdk.ChatMessageToolCall("call-fence", "read_file", json.RawMessage(`{}`)),
		codersdk.ChatMessageToolCall("call-sibling", "read_file", json.RawMessage(`{}`)),
	})
	calls := []fantasy.ToolCallContent{
		{ToolCallID: "call-fence", ToolName: "read_file", Input: `{}`},
		{ToolCallID: "call-sibling", ToolName: "read_file", Input: `{}`},
	}
	ids := chattool.ToolCallIDs(env.chat.ID, env.assistantMsgID, calls)

	siblingRunning := make(chan struct{})
	siblingCanceled := make(chan error, 1)

	tool := &journalTestMCPTool{
		name: "read_file",
		run: func(runCtx context.Context, call fantasy.ToolCall) (fantasy.ToolResponse, error) {
			if call.ID == "call-sibling" {
				close(siblingRunning)
				<-runCtx.Done()
				siblingCanceled <- runCtx.Err()
				return fantasy.NewTextErrorResponse(runCtx.Err().Error()), nil
			}
			// Wait until sibling is running, then tombstone call-fence so Complete hits FenceLost.
			<-siblingRunning
			require.NoError(t, env.db.UpsertCanceledChatToolCalls(ctx, database.UpsertCanceledChatToolCallsParams{
				IDs:        []uuid.UUID{ids["call-fence"]},
				ChatID:     env.chat.ID,
				MessageID:  env.assistantMsgID,
				ToolNames:  []string{"read_file"},
				CanceledAt: time.Now().UTC(),
			}))
			return fantasy.NewTextResponse(`{"done":true}`), nil
		},
	}

	journal := newDBToolCallJournal(env.db, quartz.NewReal(), testutil.Logger(t), env.chat, env.runnerID, env.chat.HistoryVersion, env.assistantMsgID, ids, nil, 0, nil)
	_, err := chatloop.ExecuteLocalTools(ctx, chatloop.ExecuteLocalToolsOptions{
		Tools:     []fantasy.AgentTool{tool},
		ToolCalls: calls,
		Journal:   journal,
		Logger:    testutil.Logger(t),
		Clock:     quartz.NewReal(),
	})
	require.ErrorIs(t, err, errTaskExpectedExit)
	require.NoError(t, ctx.Err(), "sibling must be canceled by fence loss, not outer test context timeout")
	siblingErr := testutil.TryReceive(ctx, t, siblingCanceled)
	require.ErrorIs(t, siblingErr, context.Canceled)
}

func TestToolCallJournal_OwnedInterruptAgentCancelReceivedSemantics(t *testing.T) {
	t.Parallel()

	ctx := testutil.Context(t, testutil.WaitShort)
	env := newJournalTestChatEnv(ctx, t, []codersdk.ChatMessagePart{
		codersdk.ChatMessageToolCall("call-disp-not-rec", "write_file", json.RawMessage(`{}`)),
		codersdk.ChatMessageToolCall("call-disp-rec", "edit_files", json.RawMessage(`{}`)),
		codersdk.ChatMessageToolCall("call-undisp-not-rec", "write_file", json.RawMessage(`{}`)),
	})
	calls := []fantasy.ToolCallContent{
		{ToolCallID: "call-disp-not-rec", ToolName: "write_file", Input: `{}`},
		{ToolCallID: "call-disp-rec", ToolName: "edit_files", Input: `{}`},
		{ToolCallID: "call-undisp-not-rec", ToolName: "write_file", Input: `{}`},
	}
	ids := chattool.ToolCallIDs(env.chat.ID, env.assistantMsgID, calls)

	t0 := time.Now().UTC().Add(-time.Minute).Truncate(time.Microsecond)
	for _, item := range []struct {
		id   string
		name string
	}{
		{"call-disp-not-rec", "write_file"},
		{"call-disp-rec", "edit_files"},
	} {
		_, err := env.db.DispatchChatToolCall(ctx, database.DispatchChatToolCallParams{
			ID:             ids[item.id],
			MessageID:      env.assistantMsgID,
			ToolName:       item.name,
			RecoveryClass:  recoveryClassAgentDeduped,
			BudgetMs:       (15 * time.Minute).Milliseconds(),
			StartedAt:      t0,
			ChatID:         env.chat.ID,
			RunnerID:       env.runnerID,
			HistoryVersion: env.chat.HistoryVersion,
		})
		require.NoError(t, err)
	}

	msgs, err := chatstate.ClosePendingToolCalls(ctx, env.db, testutil.Logger(t), chatstate.ClosePendingToolCallsInput{
		Chat:      env.chat,
		MessageID: env.assistantMsgID,
		Calls:     calls,
		Reason:    interruptedToolResultErrorMessage,
		ClosedAt:  t0.Add(time.Minute),
		AgentCanceled: map[string]chatstate.AgentCancelResult{
			"call-disp-not-rec": {
				Response: fantasy.NewTextErrorResponse("tool call was canceled before it ran; no changes were made"),
				Received: false,
			},
			"call-disp-rec": {
				Response: fantasy.NewTextResponse(`{"ok":true,"files":[{"path":"a.go"}]}`),
				Received: true,
			},
			"call-undisp-not-rec": {
				Response: fantasy.NewTextErrorResponse("tool call was canceled before it ran; no changes were made"),
				Received: false,
			},
		},
		BillDispatched: true,
	})
	require.NoError(t, err)

	results := make(map[string]string, 3)
	for _, m := range msgs {
		parts, err := chatprompt.ParseContent(database.ChatMessage{
			Content:        m.Content,
			ContentVersion: m.ContentVersion,
		})
		require.NoError(t, err)
		for _, p := range parts {
			if p.Type == codersdk.ChatMessagePartTypeToolResult {
				results[p.ToolCallID] = string(p.Result)
			}
		}
	}

	// Dispatched call with Received=false must NOT falsely claim "no changes were made".
	require.Contains(t, results["call-disp-not-rec"], chatprompt.InterruptedAtMostOnceToolMessage)
	require.NotContains(t, results["call-disp-not-rec"], "no changes were made")
	// Dispatched call with Received=true preserves authoritative agent response.
	require.Contains(t, results["call-disp-rec"], "a.go")
	// Undispatched call with Received=false keeps "canceled before it ran; no changes were made".
	require.Contains(t, results["call-undisp-not-rec"], "no changes were made")
}
