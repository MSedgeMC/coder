package chatd

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"net/http"
	"strings"
	"sync"
	"time"

	"charm.land/fantasy"
	"github.com/google/uuid"
	"github.com/sqlc-dev/pqtype"
	"golang.org/x/xerrors"

	"cdr.dev/slog/v3"
	"github.com/coder/coder/v2/coderd/database"
	"github.com/coder/coder/v2/coderd/x/chatd/chatadvisor"
	"github.com/coder/coder/v2/coderd/x/chatd/chatloop"
	openaicomputeruse "github.com/coder/coder/v2/coderd/x/chatd/chatopenai/computeruse"
	"github.com/coder/coder/v2/coderd/x/chatd/chatprompt"
	"github.com/coder/coder/v2/coderd/x/chatd/chattool"
	"github.com/coder/coder/v2/codersdk/toolsdk/workspacetools"
	"github.com/coder/coder/v2/codersdk/workspacesdk"
	"github.com/coder/quartz"
)

const (
	recoveryClassWait         = "wait"
	recoveryClassAgentDeduped = "agent_deduped"
	recoveryClassReplayable   = "replayable"
	recoveryClassAtMostOnce   = chatprompt.ToolCallRecoveryClassAtMostOnce

	// Per-call durability budgets and headroom.
	defaultToolBudget  = 15 * time.Minute
	toolBudgetHeadroom = 2 * time.Minute
	// Covers workspace build (10m) + agent connect (2m) + startup scripts (10m)
	// plus headroom.
	workspaceCreateStartBudget = 25 * time.Minute
	// Covers waiting on an in-progress build (10m) + stop build (10m) plus headroom.
	workspaceStopBudget = 22 * time.Minute
	// Floor for desktop actions with no explicit wait.
	computerMinBudget = 5 * time.Minute
	// Added to stream silence timeout for advisor model calls.
	advisorHeadroom = 5 * time.Minute
	// Bounds detached DB/agent writes during completion, expiry, and cancel.
	journalPersistTimeout = 5 * time.Second
	// Caps duration arithmetic so large user-supplied timeouts cannot overflow
	// int64 nanoseconds or Postgres interval bounds.
	maxBudgetDuration = 24 * time.Hour * 365
	// Mirrors chattool.computerUseMaxDurationSeconds (300s) in milliseconds.
	computerUseMaxDurationMillis = 300 * 1000
)

type readOnlyMCPTool interface {
	IsReadOnlyMCPTool() bool
}

type mcpServerConfigTool interface {
	MCPServerConfigID() uuid.UUID
}

// clampSecondsToDuration safely converts an integer number of seconds into a
// positive time.Duration without overflowing int64 nanoseconds.
func clampSecondsToDuration(seconds int) time.Duration {
	if seconds <= 0 {
		return 0
	}
	maxSeconds := int64(maxBudgetDuration / time.Second)
	if int64(seconds) >= maxSeconds {
		return maxBudgetDuration
	}
	return time.Duration(seconds) * time.Second
}

func safeAddDuration(a, b time.Duration) time.Duration {
	if a <= 0 {
		if b <= 0 {
			return 0
		}
		return min(b, maxBudgetDuration)
	}
	if b <= 0 {
		return min(a, maxBudgetDuration)
	}
	if a >= maxBudgetDuration || b >= maxBudgetDuration || a > math.MaxInt64-b {
		return maxBudgetDuration
	}
	return min(a+b, maxBudgetDuration)
}

func classifyToolRecovery(toolName string, tool fantasy.AgentTool) string {
	switch toolName {
	case "wait_agent", "acp_wait_agent", "process_output":
		return recoveryClassWait
	case chattool.ExecuteToolName,
		chattool.WriteFileToolName,
		chattool.EditFilesToolName,
		"process_signal",
		"acp_spawn_agent",
		"acp_message_agent",
		"acp_interrupt_agent",
		"computer":
		return recoveryClassAgentDeduped
	case "read_file",
		"process_list",
		"list_templates",
		"read_template",
		"read_skill",
		"read_skill_file",
		"read_memory",
		"list_agents",
		listSubagentModelsToolName,
		"ask_user_question",
		"open_preview",
		chatadvisor.ToolName,
		"create_workspace",
		"start_workspace",
		"stop_workspace":
		return recoveryClassReplayable
	case spawnAgentToolName,
		"message_agent",
		"interrupt_agent",
		"attach_file",
		"propose_plan",
		"save_memory",
		"delete_memory",
		"consolidate_memory":
		return recoveryClassAtMostOnce
	}
	if _, ok := tool.(*chattool.WorkspaceMCPTool); ok {
		return recoveryClassAgentDeduped
	}
	if ro, ok := tool.(readOnlyMCPTool); ok {
		if ro.IsReadOnlyMCPTool() {
			return recoveryClassReplayable
		}
		return recoveryClassAtMostOnce
	}
	return recoveryClassAtMostOnce
}

func deriveToolCallBudget(toolName, rawInput string, streamSilenceTimeout time.Duration) (budget time.Duration, hasDeclared bool) {
	switch toolName {
	case chattool.ExecuteToolName:
		var args chattool.ExecuteArgs
		if err := json.Unmarshal([]byte(rawInput), &args); err != nil {
			return defaultToolBudget, false
		}
		background := args.RunInBackground != nil && *args.RunInBackground
		trimmed := strings.TrimSpace(args.Command)
		if !background && strings.HasSuffix(trimmed, "&") && !strings.HasSuffix(trimmed, "&&") && !strings.HasSuffix(trimmed, "|&") {
			background = true
		}
		if background {
			return defaultToolBudget, false
		}
		declared := workspacetools.DefaultExecuteTimeout
		if args.Timeout != nil {
			if parsed, err := time.ParseDuration(*args.Timeout); err == nil && parsed > 0 {
				declared = min(parsed, maxBudgetDuration)
			}
		}
		return safeAddDuration(declared, toolBudgetHeadroom), true

	case "process_output":
		var args chattool.ProcessOutputArgs
		if err := json.Unmarshal([]byte(rawInput), &args); err != nil {
			return safeAddDuration(workspacetools.DefaultProcessOutputWait, toolBudgetHeadroom), true
		}
		declared := workspacetools.DefaultProcessOutputWait
		if args.WaitTimeout != nil {
			if parsed, err := time.ParseDuration(*args.WaitTimeout); err == nil {
				if parsed < 0 {
					declared = 0
				} else {
					declared = min(parsed, maxBudgetDuration)
				}
			}
		}
		return safeAddDuration(declared, toolBudgetHeadroom), true

	case "wait_agent":
		var args waitAgentArgs
		if err := json.Unmarshal([]byte(rawInput), &args); err != nil {
			return safeAddDuration(defaultSubagentWaitTimeout, toolBudgetHeadroom), true
		}
		declared := defaultSubagentWaitTimeout
		if args.TimeoutSeconds != nil && *args.TimeoutSeconds > 0 {
			declared = clampSecondsToDuration(*args.TimeoutSeconds)
		}
		return safeAddDuration(declared, toolBudgetHeadroom), true

	case "acp_wait_agent":
		var args acpWaitArgs
		if err := json.Unmarshal([]byte(rawInput), &args); err != nil {
			return safeAddDuration(defaultACPWaitTimeout, toolBudgetHeadroom), true
		}
		declared := defaultACPWaitTimeout
		if args.TimeoutSeconds != nil {
			if *args.TimeoutSeconds <= 0 {
				declared = 0
			} else {
				declared = clampSecondsToDuration(*args.TimeoutSeconds)
			}
		}
		return safeAddDuration(declared, toolBudgetHeadroom), true

	case "create_workspace", "start_workspace":
		return workspaceCreateStartBudget, false

	case "stop_workspace":
		return workspaceStopBudget, false

	case "computer":
		waitTotal := computerWaitDuration(rawInput)
		budget := safeAddDuration(waitTotal, toolBudgetHeadroom)
		if budget < computerMinBudget {
			budget = computerMinBudget
		}
		return budget, false

	case chatadvisor.ToolName:
		silence := streamSilenceTimeout
		if silence <= 0 {
			silence = chatloop.DefaultStreamSilenceTimeout
		}
		budget := safeAddDuration(silence, advisorHeadroom)
		if budget < defaultToolBudget {
			budget = defaultToolBudget
		}
		return budget, false

	default:
		return defaultToolBudget, false
	}
}

func computerWaitDuration(rawInput string) time.Duration {
	var single struct {
		Action   string `json:"action"`
		Duration int64  `json:"duration"`
	}
	if err := json.Unmarshal([]byte(rawInput), &single); err == nil && single.Duration > 0 {
		switch single.Action {
		case "wait", "hold_key":
			// Clamp seconds before multiplying to avoid int64 overflow.
			secs := min(single.Duration, int64(computerUseMaxDurationMillis/1000))
			return time.Duration(secs) * time.Second
		}
	}
	if parsed, err := openaicomputeruse.ParseInput(rawInput); err == nil && parsed != nil {
		// Sum wait actions directly without desktop geometry bounds checks so
		// larger desktops (e.g., 1440x900+) keep their wait budget.
		var total time.Duration
		for _, a := range parsed.Actions {
			if a.Type == "wait" {
				total = safeAddDuration(total, time.Second)
			}
		}
		return total
	}
	return 0
}

type journalCallState struct {
	id            uuid.UUID
	recoveryClass string
	budget        time.Duration
	mcpConfigID   uuid.UUID
	startedAt     time.Time
}

type dbToolCallJournal struct {
	store                database.Store
	clock                quartz.Clock
	logger               slog.Logger
	chat                 database.Chat
	runnerID             uuid.UUID
	historyVersion       int64
	messageID            int64
	toolCallIDs          map[string]uuid.UUID
	toolNameToConfigID   map[string]uuid.UUID
	streamSilenceTimeout time.Duration
	agentConnFn          func(context.Context, uuid.UUID) (workspacesdk.AgentConn, func(), error)

	mu    sync.Mutex
	calls map[string]journalCallState
}

func newDBToolCallJournal(
	store database.Store,
	clock quartz.Clock,
	logger slog.Logger,
	chat database.Chat,
	runnerID uuid.UUID,
	historyVersion int64,
	messageID int64,
	toolCallIDs map[string]uuid.UUID,
	toolNameToConfigID map[string]uuid.UUID,
	streamSilenceTimeout time.Duration,
	agentConnFn func(context.Context, uuid.UUID) (workspacesdk.AgentConn, func(), error),
) *dbToolCallJournal {
	if clock == nil {
		clock = quartz.NewReal()
	}
	return &dbToolCallJournal{
		store:                store,
		clock:                clock,
		logger:               logger,
		chat:                 chat,
		runnerID:             runnerID,
		historyVersion:       historyVersion,
		messageID:            messageID,
		toolCallIDs:          toolCallIDs,
		toolNameToConfigID:   toolNameToConfigID,
		streamSilenceTimeout: streamSilenceTimeout,
		agentConnFn:          agentConnFn,
		calls:                make(map[string]journalCallState, len(toolCallIDs)),
	}
}

// ResolveExisting checks whether tc already has a journal row that resolves
// without running the tool: completed/expired rows replay, committed/canceled
// rows report fence loss, and dispatched rows that must not re-run
// (at_most_once or past deadline_at) expire immediately. It verifies the
// runner's chat fence before replaying or expiring so a stale runner cannot
// reuse another runner's receipts or mutate a row after losing ownership.
func (j *dbToolCallJournal) ResolveExisting(
	ctx context.Context,
	tc fantasy.ToolCallContent,
) (chatloop.JournalBeginResult, bool, error) {
	callID, ok := j.toolCallIDs[tc.ToolCallID]
	if !ok || callID == uuid.Nil {
		return chatloop.JournalBeginResult{}, false, nil
	}
	existing, err := j.store.GetChatToolCallByID(ctx, callID)
	if errors.Is(err, sql.ErrNoRows) {
		return chatloop.JournalBeginResult{}, false, nil
	}
	if err != nil {
		return chatloop.JournalBeginResult{}, false, taskRetryableError{err: xerrors.Errorf("lookup chat tool call: %w", err)}
	}
	switch existing.Status {
	case database.ChatToolCallStatusCompleted, database.ChatToolCallStatusExpired:
		if fenceRes, lost, err := j.verifyChatFence(ctx, "replay"); err != nil {
			return chatloop.JournalBeginResult{}, false, err
		} else if lost {
			return fenceRes, true, nil
		}
		if existing.ToolName != tc.ToolName {
			return chatloop.JournalBeginResult{}, false, xerrors.Errorf(
				"chat tool call %s name mismatch: persisted %q, requested %q",
				callID, existing.ToolName, tc.ToolName,
			)
		}
		return replayResultFromRow(existing.Result, existing.StartedAt, existing.CompletedAt), true, nil
	case database.ChatToolCallStatusDispatched:
		reason, mustExpire := dispatchedExpiryReason(existing.RecoveryClass, existing.DeadlineAt, existing.DbNow)
		if !mustExpire {
			return chatloop.JournalBeginResult{}, false, nil
		}
		if fenceRes, lost, err := j.verifyChatFence(ctx, "resume expiry"); err != nil {
			return chatloop.JournalBeginResult{}, false, err
		} else if lost {
			return fenceRes, true, nil
		}
		if existing.ToolName != tc.ToolName {
			return chatloop.JournalBeginResult{}, false, xerrors.Errorf(
				"chat tool call %s name mismatch: persisted %q, requested %q",
				callID, existing.ToolName, tc.ToolName,
			)
		}
		persistedBudget := existing.DeadlineAt.Sub(existing.DispatchedAt)
		if persistedBudget <= 0 {
			persistedBudget, _ = deriveToolCallBudget(tc.ToolName, tc.Input, j.streamSilenceTimeout)
		}
		mcpConfigID := j.toolNameToConfigID[tc.ToolName]
		res, err := j.expireOnResume(ctx, tc, callID, existing.RecoveryClass, existing.StartedAt, persistedBudget, mcpConfigID, reason)
		if err != nil {
			return chatloop.JournalBeginResult{}, false, err
		}
		return res, true, nil
	case database.ChatToolCallStatusCanceled, database.ChatToolCallStatusCommitted:
		return chatloop.JournalBeginResult{
			Action:     chatloop.JournalActionFenceLost,
			FenceError: errors.Join(errTaskExpectedExit, xerrors.Errorf("tool call already %s", existing.Status)),
		}, true, nil
	default:
		return chatloop.JournalBeginResult{}, false, nil
	}
}

func dispatchedExpiryReason(recoveryClass string, deadlineAt, dbNow time.Time) (toolExpiryReason, bool) {
	switch {
	case recoveryClass == recoveryClassAtMostOnce:
		return expiryReasonAtMostOnceResume, true
	case !deadlineAt.After(dbNow):
		return expiryReasonBudgetExceeded, true
	default:
		return 0, false
	}
}

func (j *dbToolCallJournal) verifyChatFence(ctx context.Context, op string) (chatloop.JournalBeginResult, bool, error) {
	chat, err := j.store.GetChatByID(ctx, j.chat.ID)
	if errors.Is(err, sql.ErrNoRows) {
		return chatloop.JournalBeginResult{
			Action:     chatloop.JournalActionFenceLost,
			FenceError: errors.Join(errTaskExpectedExit, xerrors.New("tool call chat missing")),
		}, true, nil
	}
	if err != nil {
		return chatloop.JournalBeginResult{}, false, taskRetryableError{err: xerrors.Errorf("verify chat fence for %s: %w", op, err)}
	}
	if chat.Status != database.ChatStatusRunning ||
		chat.Archived ||
		!chat.RunnerID.Valid || chat.RunnerID.UUID != j.runnerID ||
		chat.HistoryVersion != j.historyVersion {
		return chatloop.JournalBeginResult{
			Action:     chatloop.JournalActionFenceLost,
			FenceError: errors.Join(errTaskExpectedExit, xerrors.Errorf("tool call %s fence lost", op)),
		}, true, nil
	}
	return chatloop.JournalBeginResult{}, false, nil
}

func (j *dbToolCallJournal) Begin(
	ctx context.Context,
	tc fantasy.ToolCallContent,
	tool fantasy.AgentTool,
	startedAt time.Time,
) (chatloop.JournalBeginResult, error) {
	callID, ok := j.toolCallIDs[tc.ToolCallID]
	if !ok || callID == uuid.Nil {
		j.logger.Warn(ctx, "skipping tool call journal for call without unique ID",
			slog.F("chat_id", j.chat.ID),
			slog.F("tool_name", tc.ToolName),
			slog.F("tool_call_id", tc.ToolCallID),
		)
		return chatloop.JournalBeginResult{Action: chatloop.JournalActionSkip}, nil
	}

	recoveryClass := classifyToolRecovery(tc.ToolName, tool)
	budget, hasDeclared := deriveToolCallBudget(tc.ToolName, tc.Input, j.streamSilenceTimeout)
	mcpConfigID := j.mcpConfigIDFor(tc.ToolName, tool)

	if startedAt.IsZero() {
		startedAt = j.clock.Now().UTC()
	}

	budgetMs := max(int64(1), budget.Milliseconds())
	row, err := j.store.DispatchChatToolCall(ctx, database.DispatchChatToolCallParams{
		ID:             callID,
		MessageID:      j.messageID,
		ToolName:       tc.ToolName,
		RecoveryClass:  recoveryClass,
		BudgetMs:       budgetMs,
		StartedAt:      startedAt,
		ChatID:         j.chat.ID,
		RunnerID:       j.runnerID,
		HistoryVersion: j.historyVersion,
	})
	if errors.Is(err, sql.ErrNoRows) {
		// DispatchChatToolCall atomically checks the FOR SHARE chat fence and
		// returns either the inserted row or the existing row. Zero rows
		// unambiguously means the fence did not hold.
		return chatloop.JournalBeginResult{
			Action:     chatloop.JournalActionFenceLost,
			FenceError: errors.Join(errTaskExpectedExit, xerrors.New("tool call dispatch fence lost")),
		}, nil
	}
	if err != nil {
		return chatloop.JournalBeginResult{}, taskRetryableError{err: xerrors.Errorf("dispatch chat tool call: %w", err)}
	}
	if row.ToolName != tc.ToolName {
		return chatloop.JournalBeginResult{}, xerrors.Errorf(
			"chat tool call %s name mismatch: persisted %q, requested %q",
			callID, row.ToolName, tc.ToolName,
		)
	}

	if row.Inserted {
		j.recordCallState(tc.ToolCallID, journalCallState{
			id:            callID,
			recoveryClass: recoveryClass,
			budget:        budget,
			mcpConfigID:   mcpConfigID,
			startedAt:     row.StartedAt,
		})
		remaining := row.DeadlineAt.Sub(row.DbNow)
		return j.buildRunResult(ctx, runResultTiming{
			dispatchedAt:      row.DispatchedAt,
			deadlineAt:        row.DeadlineAt,
			dbNow:             row.DbNow,
			startedAt:         row.StartedAt,
			remaining:         remaining,
			hasDeclared:       hasDeclared,
			persistIfCanceled: recoveryClass == recoveryClassAtMostOnce,
		}), nil
	}

	persistedBudget := row.DeadlineAt.Sub(row.DispatchedAt)
	if persistedBudget <= 0 {
		persistedBudget = budget
	}
	j.recordCallState(tc.ToolCallID, journalCallState{
		id:            callID,
		recoveryClass: row.RecoveryClass,
		budget:        persistedBudget,
		mcpConfigID:   mcpConfigID,
		startedAt:     row.StartedAt,
	})

	switch row.Status {
	case database.ChatToolCallStatusCompleted, database.ChatToolCallStatusExpired:
		return replayResultFromRow(row.Result, row.StartedAt, row.CompletedAt), nil

	case database.ChatToolCallStatusCanceled, database.ChatToolCallStatusCommitted:
		return chatloop.JournalBeginResult{
			Action:     chatloop.JournalActionFenceLost,
			FenceError: errors.Join(errTaskExpectedExit, xerrors.Errorf("tool call already %s", row.Status)),
		}, nil

	case database.ChatToolCallStatusDispatched:
		if reason, mustExpire := dispatchedExpiryReason(row.RecoveryClass, row.DeadlineAt, row.DbNow); mustExpire {
			return j.expireOnResume(ctx, tc, callID, row.RecoveryClass, row.StartedAt, persistedBudget, mcpConfigID, reason)
		}
		remaining := row.DeadlineAt.Sub(row.DbNow)
		// Use this runner's current clock for billing so downtime between a
		// crashed attempt and resume is not billed as active runtime, and store
		// it in call state so CompleteChatToolCall persists it atomically.
		// DispatchedAt still reflects the original dispatch for execute's
		// WallDurationMs.
		resumeStartedAt := j.clock.Now().UTC()
		j.recordCallState(tc.ToolCallID, journalCallState{
			id:            callID,
			recoveryClass: row.RecoveryClass,
			budget:        persistedBudget,
			mcpConfigID:   mcpConfigID,
			startedAt:     resumeStartedAt,
		})
		return j.buildRunResult(ctx, runResultTiming{
			dispatchedAt:      row.DispatchedAt,
			deadlineAt:        row.DeadlineAt,
			dbNow:             row.DbNow,
			startedAt:         resumeStartedAt,
			remaining:         remaining,
			hasDeclared:       hasDeclared,
			persistIfCanceled: row.RecoveryClass == recoveryClassAtMostOnce,
		}), nil

	default:
		return chatloop.JournalBeginResult{}, xerrors.Errorf("unexpected chat tool call status: %s", row.Status)
	}
}

func (j *dbToolCallJournal) Complete(ctx context.Context, input chatloop.JournalCompleteInput) (chatloop.JournalCompleteResult, error) {
	state, ok := j.callState(input.Call.ToolCallID)
	if !ok {
		return chatloop.JournalCompleteResult{}, xerrors.Errorf("missing journal call state for %s", input.Call.ToolCallID)
	}

	targetStatus := database.ChatToolCallStatusCompleted
	resp := input.Response
	providerMeta := input.ProviderMetadata

	if input.BudgetExpired {
		targetStatus = database.ChatToolCallStatusExpired
		resp = j.synthesizeExpiredResponse(ctx, input.Call, state.id, state.recoveryClass, state.budget, expiryReasonBudgetExceeded)
		providerMeta = nil
	}

	record := chatprompt.ToolCallRecord{
		Version:           chatprompt.ToolCallRecordVersion,
		Response:          resp,
		ProviderMetadata:  providerMeta,
		MCPServerConfigID: state.mcpConfigID,
	}
	encoded, err := chatprompt.MarshalToolCallRecord(record)
	if err != nil {
		return chatloop.JournalCompleteResult{}, xerrors.Errorf("marshal tool call record: %w", err)
	}

	completedAt := input.CompletedAt
	if completedAt.IsZero() {
		completedAt = j.clock.Now().UTC()
	}
	startedAt := state.startedAt
	if startedAt.IsZero() {
		startedAt = completedAt
	}

	persistCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), journalPersistTimeout)
	defer cancel()

	rows, err := j.store.CompleteChatToolCall(persistCtx, database.CompleteChatToolCallParams{
		Status:      targetStatus,
		Result:      json.RawMessage(encoded),
		StartedAt:   startedAt,
		CompletedAt: completedAt,
		ID:          state.id,
	})
	if err != nil {
		return chatloop.JournalCompleteResult{}, taskRetryableError{err: xerrors.Errorf("complete chat tool call: %w", err)}
	}
	if rows == 1 {
		return chatloop.JournalCompleteResult{
			Record:      record,
			StartedAt:   startedAt,
			CompletedAt: completedAt,
		}, nil
	}

	// CAS updated 0 rows: re-read to see if another worker finalized the call
	// or if it was already canceled or committed.
	existing, err := j.store.GetChatToolCallByID(persistCtx, state.id)
	if err != nil {
		return chatloop.JournalCompleteResult{}, taskRetryableError{err: xerrors.Errorf("reload chat tool call after CAS miss: %w", err)}
	}
	switch existing.Status {
	case database.ChatToolCallStatusCompleted, database.ChatToolCallStatusExpired:
		winRec, decErr := decodeRecordFromNullJSON(existing.Result)
		var winCompletedAt time.Time
		if existing.CompletedAt.Valid {
			winCompletedAt = existing.CompletedAt.Time
		}
		return chatloop.JournalCompleteResult{
			Replay:      true,
			Record:      winRec,
			DecodeError: decErr,
			StartedAt:   existing.StartedAt,
			CompletedAt: winCompletedAt,
		}, nil
	case database.ChatToolCallStatusCanceled, database.ChatToolCallStatusCommitted:
		return chatloop.JournalCompleteResult{
			FenceLost:  true,
			FenceError: errors.Join(errTaskExpectedExit, xerrors.Errorf("tool call already %s", existing.Status)),
		}, nil
	default:
		return chatloop.JournalCompleteResult{}, xerrors.Errorf("unexpected status %s after complete CAS miss", existing.Status)
	}
}

type toolExpiryReason uint8

const (
	expiryReasonBudgetExceeded toolExpiryReason = iota
	expiryReasonAtMostOnceResume
)

type runResultTiming struct {
	dispatchedAt      time.Time
	deadlineAt        time.Time
	dbNow             time.Time
	startedAt         time.Time
	remaining         time.Duration
	hasDeclared       bool
	persistIfCanceled bool
}

func (j *dbToolCallJournal) expireOnResume(
	ctx context.Context,
	tc fantasy.ToolCallContent,
	callID uuid.UUID,
	recoveryClass string,
	startedAt time.Time,
	budget time.Duration,
	mcpConfigID uuid.UUID,
	reason toolExpiryReason,
) (chatloop.JournalBeginResult, error) {
	resp := j.synthesizeExpiredResponse(ctx, tc, callID, recoveryClass, budget, reason)
	record := chatprompt.ToolCallRecord{
		Version:           chatprompt.ToolCallRecordVersion,
		Response:          resp,
		MCPServerConfigID: mcpConfigID,
	}
	encoded, err := chatprompt.MarshalToolCallRecord(record)
	if err != nil {
		return chatloop.JournalBeginResult{}, xerrors.Errorf("marshal expired tool call record: %w", err)
	}
	// Expired-on-resume calls bill zero runtime because execution did not run
	// on this attempt and any abandoned runner duration is unobserved.
	completedAt := startedAt
	if completedAt.IsZero() {
		completedAt = j.clock.Now().UTC()
	}

	persistCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), journalPersistTimeout)
	defer cancel()

	rows, err := j.store.CompleteChatToolCall(persistCtx, database.CompleteChatToolCallParams{
		Status:      database.ChatToolCallStatusExpired,
		Result:      json.RawMessage(encoded),
		StartedAt:   completedAt,
		CompletedAt: completedAt,
		ID:          callID,
	})
	if err != nil {
		return chatloop.JournalBeginResult{}, taskRetryableError{err: xerrors.Errorf("expire chat tool call: %w", err)}
	}
	if rows == 1 {
		return chatloop.JournalBeginResult{
			Action:      chatloop.JournalActionReplay,
			Record:      record,
			StartedAt:   completedAt,
			CompletedAt: completedAt,
		}, nil
	}

	existing, err := j.store.GetChatToolCallByID(persistCtx, callID)
	if err != nil {
		return chatloop.JournalBeginResult{}, taskRetryableError{err: xerrors.Errorf("reload chat tool call after expire CAS miss: %w", err)}
	}
	switch existing.Status {
	case database.ChatToolCallStatusCompleted, database.ChatToolCallStatusExpired:
		return replayResultFromRow(existing.Result, existing.StartedAt, existing.CompletedAt), nil
	case database.ChatToolCallStatusCanceled, database.ChatToolCallStatusCommitted:
		return chatloop.JournalBeginResult{
			Action:     chatloop.JournalActionFenceLost,
			FenceError: errors.Join(errTaskExpectedExit, xerrors.Errorf("tool call already %s", existing.Status)),
		}, nil
	default:
		return chatloop.JournalBeginResult{}, xerrors.Errorf("unexpected status %s after expire CAS miss", existing.Status)
	}
}

func (j *dbToolCallJournal) buildRunResult(
	ctx context.Context,
	timing runResultTiming,
) chatloop.JournalBeginResult {
	localNow := j.clock.Now()
	localDeadline := localNow.Add(timing.remaining)
	budgetCtx := chattool.ToolCallBudget{
		DispatchedAt: timing.dispatchedAt,
	}
	if timing.hasDeclared {
		remainingDeclared := timing.deadlineAt.Add(-toolBudgetHeadroom).Sub(timing.dbNow)
		if remainingDeclared < 0 {
			remainingDeclared = 0
		}
		budgetCtx.RemainingDeclared = remainingDeclared
		budgetCtx.HasRemainingDeclared = true
	}
	return chatloop.JournalBeginResult{
		Action:            chatloop.JournalActionRun,
		CallContext:       chattool.WithToolCallBudget(ctx, budgetCtx),
		LocalDeadline:     localDeadline,
		StartedAt:         timing.startedAt,
		PersistIfCanceled: timing.persistIfCanceled,
	}
}

func (j *dbToolCallJournal) synthesizeExpiredResponse(
	ctx context.Context,
	tc fantasy.ToolCallContent,
	callID uuid.UUID,
	recoveryClass string,
	budget time.Duration,
	reason toolExpiryReason,
) fantasy.ToolResponse {
	if reason == expiryReasonAtMostOnceResume {
		return fantasy.NewTextErrorResponse(fmt.Sprintf(
			"tool call %s started earlier and its result was not recorded; the operation may still be running or may have completed. Verify current state before retrying.",
			tc.ToolName,
		))
	}

	if recoveryClass == recoveryClassWait {
		return synthesizeWaitExpiredResponse(tc)
	}

	// Do not SIGKILL execute on budget expiry: live execute timeouts leave the
	// process running so the model can inspect or wait on it with process_output.
	if tc.ToolName == chattool.ExecuteToolName {
		msg := fmt.Sprintf(
			"tool call %s exceeded its time budget (%s); operation may have completed or partially applied side effects. Check process %s with process_output or verify workspace state before retrying.",
			tc.ToolName, budget.Round(time.Second), callID.String(),
		)
		payload := workspacetools.ExecuteResult{
			Success:             false,
			ExitCode:            -1,
			Error:               msg,
			BackgroundProcessID: callID.String(),
		}
		// Match workspacetools.Execute / chattool.CancelToolCall: return a
		// top-level ExecuteResult JSON object (not double-wrapped inside
		// {"error": "..."}) so UI renderers can associate background_process_id.
		data, err := json.Marshal(payload)
		if err == nil {
			return fantasy.NewTextResponse(string(data))
		}
		return fantasy.NewTextErrorResponse(msg)
	}

	// For write_file and edit_files, attempt an agent cancel and keep the
	// agent's response only when the agent still has a record of the call
	// (received == true). If received == false (e.g., agent restarted or
	// expired the record), fall back to the indeterminate budget-exceeded
	// message instead of claiming no changes were made.
	if chattool.CanCancelToolCall(tc.ToolName) {
		if resp, ok := j.bestEffortCancelOnAgent(ctx, callID, tc.ToolName); ok {
			return resp
		}
	}

	return fantasy.NewTextErrorResponse(fmt.Sprintf(
		"tool call %s exceeded its time budget (%s); operation may have completed or partially applied side effects. Verify current state before retrying.",
		tc.ToolName, budget.Round(time.Second),
	))
}

func synthesizeWaitExpiredResponse(tc fantasy.ToolCallContent) fantasy.ToolResponse {
	switch tc.ToolName {
	case "wait_agent":
		var args waitAgentArgs
		if err := json.Unmarshal([]byte(tc.Input), &args); err != nil {
			args = waitAgentArgs{}
		}
		return toolJSONResponse(subagentAwaitResult{
			ChatID:   strings.TrimSpace(args.ChatID),
			Status:   "running",
			TimedOut: true,
		})
	case "acp_wait_agent":
		var args acpWaitArgs
		if err := json.Unmarshal([]byte(tc.Input), &args); err != nil {
			args = acpWaitArgs{}
		}
		model := map[string]any{
			"session_id": strings.TrimSpace(args.SessionID),
			"harness_id": strings.TrimSpace(args.HarnessID),
			"status":     string(workspacesdk.ACPSessionStatusRunning),
			"timed_out":  true,
			"response":   "",
		}
		user := map[string]any{
			"session_id":        strings.TrimSpace(args.SessionID),
			"harness_id":        strings.TrimSpace(args.HarnessID),
			"working_directory": strings.TrimSpace(args.WorkingDirectory),
			"status":            string(workspacesdk.ACPSessionStatusRunning),
			"timed_out":         true,
			"messages":          []any{},
		}
		return chattool.WithUserResult(toolJSONResponse(model), user)
	case "process_output":
		return toolJSONResponse(workspacetools.ExecuteResult{
			Success: true,
			Running: true,
			Note:    "process is still running",
		})
	default:
		return toolJSONResponse(map[string]any{"timed_out": true})
	}
}

func (j *dbToolCallJournal) bestEffortCancelOnAgent(ctx context.Context, callID uuid.UUID, toolName string) (fantasy.ToolResponse, bool) {
	if j.agentConnFn == nil || !j.chat.AgentID.Valid {
		return fantasy.ToolResponse{}, false
	}
	cancelCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), journalPersistTimeout)
	defer cancel()
	conn, release, err := j.agentConnFn(cancelCtx, j.chat.AgentID.UUID)
	if err != nil {
		j.logger.Warn(cancelCtx, "dial agent to cancel expired tool call",
			slog.F("chat_id", j.chat.ID),
			slog.F("tool_name", toolName),
			slog.Error(err),
		)
		return fantasy.ToolResponse{}, false
	}
	defer release()
	conn.SetExtraHeaders(http.Header{workspacesdk.CoderChatIDHeader: {j.chat.ID.String()}})
	resp, received, err := chattool.CancelToolCallWithStatus(cancelCtx, conn, callID, toolName)
	if err != nil {
		j.logger.Warn(cancelCtx, "cancel expired tool call on agent",
			slog.F("chat_id", j.chat.ID),
			slog.F("tool_name", toolName),
			slog.Error(err),
		)
		return fantasy.ToolResponse{}, false
	}
	if !received {
		return fantasy.ToolResponse{}, false
	}
	return resp, true
}

func replayResultFromRow(raw pqtype.NullRawMessage, startedAt time.Time, completedAt sql.NullTime) chatloop.JournalBeginResult {
	rec, decErr := decodeRecordFromNullJSON(raw)
	var done time.Time
	if completedAt.Valid {
		done = completedAt.Time
	}
	return chatloop.JournalBeginResult{
		Action:      chatloop.JournalActionReplay,
		Record:      rec,
		DecodeError: decErr,
		StartedAt:   startedAt,
		CompletedAt: done,
	}
}

func decodeRecordFromNullJSON(raw pqtype.NullRawMessage) (chatprompt.ToolCallRecord, error) {
	if !raw.Valid || len(raw.RawMessage) == 0 {
		return chatprompt.ToolCallRecord{}, xerrors.New("persisted tool call result is empty")
	}
	return chatprompt.UnmarshalToolCallRecord(raw.RawMessage)
}

func (j *dbToolCallJournal) mcpConfigIDFor(toolName string, tool fantasy.AgentTool) uuid.UUID {
	if t, ok := tool.(mcpServerConfigTool); ok {
		if id := t.MCPServerConfigID(); id != uuid.Nil {
			return id
		}
	}
	if len(j.toolNameToConfigID) > 0 {
		return j.toolNameToConfigID[toolName]
	}
	return uuid.Nil
}

func (j *dbToolCallJournal) recordCallState(providerCallID string, state journalCallState) {
	j.mu.Lock()
	defer j.mu.Unlock()
	j.calls[providerCallID] = state
}

func (j *dbToolCallJournal) callState(providerCallID string) (journalCallState, bool) {
	j.mu.Lock()
	defer j.mu.Unlock()
	state, ok := j.calls[providerCallID]
	return state, ok
}
