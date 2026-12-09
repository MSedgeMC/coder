package chatloop

import (
	"context"
	"encoding/json"
	"time"

	"charm.land/fantasy"
	"golang.org/x/xerrors"

	"github.com/coder/coder/v2/coderd/x/chatd/chatprompt"
)

// ErrToolBudgetExceeded is the context cause attached when a tool call's
// durable budget expires.
var ErrToolBudgetExceeded = xerrors.New("tool call budget exceeded")

// JournalBeginAction selects how a tool batch proceeds for a single tool call.
type JournalBeginAction uint8

const (
	// JournalActionSkip executes the tool normally without journaling.
	JournalActionSkip JournalBeginAction = iota
	// JournalActionRun executes the tool with the returned context and
	// deadline, then reports completion or expiry to the journal.
	JournalActionRun
	// JournalActionReplay uses the persisted result without running the tool
	// or re-truncating.
	JournalActionReplay
	// JournalActionFenceLost aborts the batch because this runner no longer
	// owns the chat or history version.
	JournalActionFenceLost
)

// JournalBeginResult is returned by ToolCallJournal.Begin.
type JournalBeginResult struct {
	Action JournalBeginAction
	// CallContext, when non-nil for JournalActionRun, replaces the context
	// passed to tool.Run.
	CallContext context.Context
	// LocalDeadline, when non-zero for JournalActionRun, cancels the call
	// context with ErrToolBudgetExceeded when reached.
	LocalDeadline time.Time
	// StartedAt is the call's durable start timestamp (runner clock).
	StartedAt time.Time
	// CompletedAt is the call's durable completion timestamp on replay.
	CompletedAt time.Time
	// PersistIfCanceled reports whether a non-error tool response should still
	// be persisted via Complete when the outer context is canceled as tool.Run
	// returns. Used for tools whose non-error return proves the side effect
	// completed.
	PersistIfCanceled bool
	// Record holds the persisted outcome when Action == JournalActionReplay.
	Record chatprompt.ToolCallRecord
	// DecodeError is set when Action == JournalActionReplay and the persisted
	// record could not be decoded (e.g., unknown future version).
	DecodeError error
	// FenceError optionally explains Action == JournalActionFenceLost.
	FenceError error
}

// JournalCompleteInput is passed to ToolCallJournal.Complete after a tool call
// finishes or exceeds its per-call budget.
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
	// Record/StartedAt/CompletedAt carry the winning outcome.
	Replay      bool
	Record      chatprompt.ToolCallRecord
	DecodeError error
	StartedAt   time.Time
	CompletedAt time.Time
	// FenceLost is true when the call was already canceled or committed.
	FenceLost  bool
	FenceError error
}

// ToolCallJournal is the persistence seam for durable local tool-call
// execution.
//
// ResolveExisting runs before tool activation and registry checks to inspect
// any existing row for tc. Under the runner's chat fence it replays completed
// or expired rows, reports JournalActionFenceLost for committed/canceled rows
// or fence loss, and resolves dispatched rows that must not run again
// (at_most_once or past deadline_at) by persisting an expired receipt. It
// returns (zero, false, nil) only when no row exists or the row is a still-
// valid resumable dispatched row.
type ToolCallJournal interface {
	ResolveExisting(ctx context.Context, tc fantasy.ToolCallContent) (JournalBeginResult, bool, error)
	Begin(ctx context.Context, tc fantasy.ToolCallContent, tool fantasy.AgentTool, startedAt time.Time) (JournalBeginResult, error)
	Complete(ctx context.Context, input JournalCompleteInput) (JournalCompleteResult, error)
}
