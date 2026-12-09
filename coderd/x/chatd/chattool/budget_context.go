package chattool

import (
	"context"
	"time"
)

type toolCallBudgetContextKey struct{}

// ToolCallBudget carries per-call durable timing metadata for a tool
// invocation.
type ToolCallBudget struct {
	// DispatchedAt is the database timestamp of the call's first dispatch.
	DispatchedAt time.Time
	// RemainingDeclared is the remaining declared wait or command duration
	// (deadline_at - headroom - db_now). It may be zero or negative when only
	// headroom remains.
	RemainingDeclared time.Duration
	// HasRemainingDeclared reports whether RemainingDeclared is set.
	HasRemainingDeclared bool
}

// WithToolCallBudget attaches durable tool-call budget metadata to ctx.
func WithToolCallBudget(ctx context.Context, budget ToolCallBudget) context.Context {
	return context.WithValue(ctx, toolCallBudgetContextKey{}, budget)
}

// ToolCallBudgetFromContext returns the durable tool-call budget metadata
// attached to ctx, if any.
func ToolCallBudgetFromContext(ctx context.Context) (ToolCallBudget, bool) {
	if ctx == nil {
		return ToolCallBudget{}, false
	}
	budget, ok := ctx.Value(toolCallBudgetContextKey{}).(ToolCallBudget)
	return budget, ok
}
