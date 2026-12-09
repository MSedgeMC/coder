package chatloop

import (
	"context"
	"encoding/json"
	"time"

	"charm.land/fantasy"
	"golang.org/x/xerrors"

	"github.com/coder/coder/v2/coderd/x/chatd/chatprompt"
)

// ErrToolBudgetExceeded is the context cause attached to a per-call deadline
// context created by ExecuteLocalTools when the call's durable budget expires.
var ErrToolBudgetExceeded = xerrors.New("tool call budget exceeded")

// JournalBeginAction selects how toolBatch proceeds for a single tool call.
type JournalBeginAction uint8

const (
	// JournalActionSkip executes the tool normally without journaling.
	JournalActionSkip JournalBeginAction = iota
	// JournalActionRun executes the tool within the returned deadline and
	// context, then reports completion or expiry to the journal.
	JournalActionRun
	// JournalActionReplay uses the already-persisted result without calling
	// tool.Run or re-truncating.
	JournalActionReplay
	// JournalActionFenceLost aborts the batch because this runner no longer
	// owns the chat or history version.
	JournalActionFenceLost
)

// JournalBeginResult is returned by ToolCallJournal.Begin.
type JournalBeginResult struct {
	Action JournalBeginAction
	// CallContext, when non-nil for JournalActionRun, replaces the call
	// context passed to tool.Run (for example carrying durable budget metadata).
	CallContext context.Context
	// LocalDeadline, when non-zero for JournalActionRun, bounds tool.Run via
	// context.WithDeadlineCause(..., ErrToolBudgetExceeded).
	LocalDeadline time.Time
	// StartedAt is the call's durable start timestamp (runner clock).
	StartedAt time.Time
	// CompletedAt is the call's durable completion timestamp on replay.
	CompletedAt time.Time
	// Record holds the persisted outcome when Action == JournalActionReplay.
	Record chatprompt.ToolCallRecord
	// DecodeError is set when Action == JournalActionReplay and the persisted
	// record could not be decoded (e.g. unknown future version).
	DecodeError error
	// FenceError optionally explains Action == JournalActionFenceLost.
	FenceError error
}

// JournalCompleteInput is passed to ToolCallJournal.Complete after a tool call
// finishes cleanly or hits its per-call budget deadline.
type JournalCompleteInput struct {
	Call             fantasy.ToolCallContent
	Response         fantasy.ToolResponse
	ProviderMetadata json.RawMessage
	CompletedAt      time.Time
	BudgetExpired    bool
}

// JournalCompleteResult is returned by ToolCallJournal.Complete.
type JournalCompleteResult struct {
	// Replay is true when another worker already finalized the call and
	// Record/CompletedAt carry the winning outcome to use instead.
	Replay      bool
	Record      chatprompt.ToolCallRecord
	DecodeError error
	CompletedAt time.Time
	// FenceLost is true when the call was already canceled or committed.
	FenceLost  bool
	FenceError error
}

// ToolCallJournal is the DB-free persistence seam for durable local tool-call
// execution inside ExecuteLocalTools.
type ToolCallJournal interface {
	Begin(ctx context.Context, tc fantasy.ToolCallContent, tool fantasy.AgentTool, startedAt time.Time) (JournalBeginResult, error)
	Complete(ctx context.Context, input JournalCompleteInput) (JournalCompleteResult, error)
}
