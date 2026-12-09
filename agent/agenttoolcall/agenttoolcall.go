// Package agenttoolcall deduplicates chat tool call requests and cancels
// tool calls.
package agenttoolcall

import (
	"bytes"
	"context"
	"io"
	"net/http"
	"sync"
	"time"

	"github.com/go-chi/chi/v5"
	"github.com/google/uuid"

	"github.com/coder/coder/v2/agent/agentchat"
	"github.com/coder/coder/v2/coderd/httpapi"
	"github.com/coder/coder/v2/codersdk"
	"github.com/coder/coder/v2/codersdk/workspacesdk"
	"github.com/coder/quartz"
)

// forgetAfter is how long an entry is kept after its last request or
// cancel. chatd resends unresolved tool calls on every retry, which keeps
// their entries.
const forgetAfter = time.Hour

// maxSavedBodyBytes caps the response body retained per completed entry to
// prevent large tool responses from growing agent memory without bound.
const maxSavedBodyBytes = 4 << 20

// maxTotalSavedBodyBytes caps aggregate retained response bytes across all
// completed entries in the table (up to 8 max-sized entries).
const maxTotalSavedBodyBytes = 32 << 20

type key struct {
	chatID uuid.UUID
	id     uuid.UUID
}

type entry struct {
	expiresAt time.Time
	seq       uint64 // monotonic completion order for evicting oldest retained bodies under aggregate budget
	evicted   bool
	running   bool
	canceled  bool
	aborted   bool
	cancelRun context.CancelFunc
	done      chan struct{} // closed once resp is set or entry is aborted; nil if a cancel created the entry
	resp      workspacesdk.CancelToolCallResponse
}

// Option configures a Table.
type Option func(*Table)

// WithDetach sets the predicate deciding which requests run detached from the
// first caller's request cancellation. When nil, requests are not detached.
func WithDetach(fn func(*http.Request) bool) Option {
	return func(t *Table) {
		t.detach = fn
	}
}

// WithMaxSavedBodyBytes overrides the per-entry and aggregate retained body
// byte budgets. Non-positive values keep the defaults.
func WithMaxSavedBodyBytes(perEntry, total int) Option {
	return func(t *Table) {
		if perEntry > 0 {
			t.maxSavedBodyBytes = perEntry
		}
		if total > 0 {
			t.maxTotalSavedBodyBytes = total
		}
	}
}

// Table remembers tool calls by chat ID and tool call ID.
type Table struct {
	agentCtx               context.Context
	clock                  quartz.Clock
	cancel                 func(ctx context.Context, chatID, id uuid.UUID)
	detach                 func(*http.Request) bool
	maxSavedBodyBytes      int
	maxTotalSavedBodyBytes int
	mu                     sync.Mutex
	entries                map[key]*entry
	savedBodyBytes         int
	completedSeq           uint64
	beforeRunHook          func() // test-only hook invoked after inserting an entry and before checking e.canceled
	onWaitHook             func() // test-only hook invoked just before a duplicate caller blocks on e.done
	onCancelMarkedHook     func() // test-only hook invoked after handleCancel marks e.canceled and unlocks t.mu
}

// New returns a Table that calls cancel to stop work a canceled tool call
// left running, such as a process. agentCtx bounds detached handler runs to the
// agent's lifetime.
func New(agentCtx context.Context, clock quartz.Clock, cancel func(ctx context.Context, chatID, id uuid.UUID), opts ...Option) *Table {
	if agentCtx == nil {
		agentCtx = context.Background()
	}
	t := &Table{
		agentCtx:               agentCtx,
		clock:                  clock,
		cancel:                 cancel,
		maxSavedBodyBytes:      maxSavedBodyBytes,
		maxTotalSavedBodyBytes: maxTotalSavedBodyBytes,
		entries:                make(map[key]*entry),
	}
	for _, opt := range opts {
		if opt != nil {
			opt(t)
		}
	}
	return t
}

// add stores e under k and deletes expired completed entries. t.mu must be held.
func (t *Table) add(k key, e *entry) {
	now := t.clock.Now()
	e.expiresAt = now.Add(forgetAfter)
	for oldKey, old := range t.entries {
		if !old.running && now.After(old.expiresAt) {
			t.savedBodyBytes -= len(old.resp.Body)
			delete(t.entries, oldKey)
		}
	}
	t.entries[k] = e
}

func (t *Table) shouldDetach(r *http.Request) bool {
	if t.detach == nil {
		return false
	}
	return t.detach(r)
}

// responseRecorder captures a handler's response while distinguishing handlers
// that return without writing a header from handlers that write 200 OK.
// It does not implement Unwrap or http.Flusher: write-deadline middlewares run
// before Table.Middleware on the real ResponseWriter, and streaming endpoints
// do not carry Coder-Tool-Call-Id.
type responseRecorder struct {
	header      http.Header
	body        bytes.Buffer
	status      int
	wroteHeader bool
}

func newResponseRecorder() *responseRecorder {
	return &responseRecorder{header: make(http.Header)}
}

func (r *responseRecorder) Header() http.Header {
	return r.header
}

func (r *responseRecorder) WriteHeader(code int) {
	if r.wroteHeader {
		return
	}
	r.status = code
	r.wroteHeader = true
}

func (r *responseRecorder) Write(p []byte) (int, error) {
	if !r.wroteHeader {
		r.WriteHeader(http.StatusOK)
	}
	return r.body.Write(p)
}

func (r *responseRecorder) savedResponse() workspacesdk.CancelToolCallResponse {
	return workspacesdk.CancelToolCallResponse{
		Received:    true,
		Status:      r.status,
		ContentType: r.header.Get("Content-Type"),
		Body:        r.body.Bytes(),
	}
}

// errorTrackingReader wraps the outermost request body before any handler
// applies http.MaxBytesReader, recording non-EOF transport read errors.
type errorTrackingReader struct {
	io.ReadCloser
	readErr error
}

func (r *errorTrackingReader) Read(p []byte) (int, error) {
	n, err := r.ReadCloser.Read(p)
	if err != nil && err != io.EOF && r.readErr == nil {
		r.readErr = err
	}
	return n, err
}

// Middleware runs each tool call request once and responds to repeats
// with the saved response, or with 409 if the tool call was canceled.
func (t *Table) Middleware(next http.Handler) http.Handler {
	return http.HandlerFunc(func(rw http.ResponseWriter, r *http.Request) {
		ctx := r.Context()
		chat, _ := agentchat.FromContext(ctx)
		if chat.ToolCallID == uuid.Nil {
			next.ServeHTTP(rw, r)
			return
		}
		k := key{chatID: chat.ID, id: chat.ToolCallID}

		for {
			if ctx.Err() != nil {
				return
			}
			t.mu.Lock()
			e, found := t.entries[k]
			canceled := found && e.canceled
			if found {
				e.expiresAt = t.clock.Now().Add(forgetAfter)
			} else {
				e = &entry{running: true, done: make(chan struct{})}
				t.add(k, e)
			}
			t.mu.Unlock()

			if canceled {
				httpapi.Write(ctx, rw, http.StatusConflict, codersdk.Response{
					Message: "Tool call was canceled.",
				})
				return
			}
			if !found {
				aborted, firstResp, rec := t.run(k, e, next, r)
				if aborted {
					// Return the handler's error response rather than looping on a broken body reader.
					if ctx.Err() != nil {
						return
					}
					if rec.wroteHeader {
						writeSavedResponse(rw, rec.header.Get("Content-Type"), rec.status, rec.body.Bytes())
						return
					}
					httpapi.Write(ctx, rw, http.StatusBadRequest, codersdk.Response{
						Message: "Incomplete request body.",
					})
					return
				}
				if firstResp.Received {
					if ctx.Err() != nil {
						return
					}
					writeSavedResponse(rw, firstResp.ContentType, firstResp.Status, firstResp.Body)
					return
				}
			}
			if found && t.onWaitHook != nil {
				t.onWaitHook()
			}
			select {
			case <-e.done:
			case <-ctx.Done():
				return
			}
			t.mu.Lock()
			aborted := e.aborted
			resp := e.resp
			t.mu.Unlock()
			if aborted {
				continue
			}
			if !resp.Received {
				httpapi.Write(ctx, rw, http.StatusConflict, codersdk.Response{
					Message: "Tool call was canceled.",
				})
				return
			}
			writeSavedResponse(rw, resp.ContentType, resp.Status, resp.Body)
			return
		}
	})
}

func writeSavedResponse(rw http.ResponseWriter, contentType string, status int, body []byte) {
	if contentType != "" {
		rw.Header().Set("Content-Type", contentType)
	}
	rw.WriteHeader(status)
	//nolint:errcheck // The status header is already committed; nothing to report if the peer disconnected.
	_, _ = rw.Write(body)
}

func syntheticResponse(ctx context.Context, status int, msg string) workspacesdk.CancelToolCallResponse {
	rec := newResponseRecorder()
	httpapi.Write(context.WithoutCancel(ctx), rec, status, codersdk.Response{
		Message: msg,
	})
	return rec.savedResponse()
}

// run executes next and saves its response in e. It returns aborted=true if the
// request was dropped due to an incomplete body upload without cancellation,
// and firstResp when the full response for the first caller differs from the
// compact entry retained in the table (for example, when the body exceeded the
// retention budget).
func (t *Table) run(k key, e *entry, next http.Handler, r *http.Request) (aborted bool, firstResp workspacesdk.CancelToolCallResponse, rec *responseRecorder) {
	baseCtx := r.Context()
	if t.shouldDetach(r) {
		baseCtx = context.WithoutCancel(baseCtx)
	}
	runCtx, cancelRun := context.WithCancel(baseCtx)
	stopAgent := context.AfterFunc(t.agentCtx, cancelRun)
	defer stopAgent()
	defer cancelRun()

	if hook := t.beforeRunHook; hook != nil {
		hook()
	}

	t.mu.Lock()
	if e.canceled {
		// Short-circuit before calling next, since handlers may apply side
		// effects without checking ctx.Err() first.
		e.running = false
		e.expiresAt = t.clock.Now().Add(forgetAfter)
		e.resp = workspacesdk.CancelToolCallResponse{}
		t.mu.Unlock()
		close(e.done)
		return false, workspacesdk.CancelToolCallResponse{}, nil
	}
	e.cancelRun = cancelRun
	t.mu.Unlock()

	req := r.Clone(runCtx)
	var bodyTracker *errorTrackingReader
	if req.Body != nil {
		bodyTracker = &errorTrackingReader{ReadCloser: req.Body}
		req.Body = bodyTracker
	}

	rec = newResponseRecorder()
	finished := false
	defer func() {
		var resp workspacesdk.CancelToolCallResponse
		dropEntry := false
		switch {
		case !finished:
			resp = syntheticResponse(runCtx, http.StatusInternalServerError,
				"Tool call failed with an internal error. Its outcome is unknown.")
		case bodyTracker != nil && bodyTracker.readErr != nil && (!rec.wroteHeader || rec.status >= http.StatusBadRequest):
			dropEntry = true
		case runCtx.Err() != nil && (!rec.wroteHeader || rec.status >= http.StatusBadRequest):
			// The request was interrupted before returning a 2xx response. Cache
			// an explicit indeterminate conflict instead of a raw 502/500/408 so a
			// retry does not misread an ambiguous side effect as a clean failure.
			resp = syntheticResponse(runCtx, http.StatusConflict,
				"Tool call was interrupted before it finished. Its outcome is unknown.")
		case !rec.wroteHeader:
			resp = syntheticResponse(runCtx, http.StatusInternalServerError,
				"Tool call returned without writing a response. Its outcome is unknown.")
		default:
			resp = rec.savedResponse()
		}

		t.mu.Lock()
		e.running = false
		e.cancelRun = nil
		e.expiresAt = t.clock.Now().Add(forgetAfter)
		if dropEntry {
			if e.canceled {
				// Keep the canceled tombstone with Received: false so retries return 409.
				e.resp = workspacesdk.CancelToolCallResponse{}
			} else {
				if t.entries[k] == e {
					delete(t.entries, k)
				}
				e.aborted = true
				aborted = true
			}
		} else {
			t.completedSeq++
			e.seq = t.completedSeq
			cachedResp := resp
			if len(resp.Body) > t.maxSavedBodyBytes {
				// Return the full response to the first caller while retaining
				// a compact terminal receipt so repeats never re-execute the
				// call and agent memory stays bounded.
				firstResp = resp
				cachedResp = syntheticResponse(runCtx, http.StatusConflict,
					"Tool call completed, but its response was too large to retain for replay.")
				e.evicted = true
			} else if t.savedBodyBytes+len(resp.Body) > t.maxTotalSavedBodyBytes {
				t.evictOldestBodiesLocked(runCtx, len(resp.Body))
				if t.savedBodyBytes+len(resp.Body) > t.maxTotalSavedBodyBytes {
					firstResp = resp
					cachedResp = syntheticResponse(runCtx, http.StatusConflict,
						"Tool call completed, but its response was too large to retain for replay.")
					e.evicted = true
				}
			}
			e.resp = cachedResp
			t.savedBodyBytes += len(cachedResp.Body)
		}
		t.mu.Unlock()
		close(e.done)
	}()

	next.ServeHTTP(rec, req)
	finished = true
	return false, workspacesdk.CancelToolCallResponse{}, rec
}

// evictOldestBodiesLocked replaces the oldest completed entries' retained
// bodies with compact terminal receipts until adding incomingBytes fits within
// t.maxTotalSavedBodyBytes (or no further shrinkable entries remain). Entries
// stay in t.entries so repeats never re-execute completed tool calls.
// t.mu must be held.
func (t *Table) evictOldestBodiesLocked(ctx context.Context, incomingBytes int) {
	evictedResp := syntheticResponse(ctx, http.StatusConflict,
		"Tool call completed, but its response was evicted from the replay cache.")
	evictedSize := len(evictedResp.Body)
	for t.savedBodyBytes+incomingBytes > t.maxTotalSavedBodyBytes {
		var oldest *entry
		for _, candidate := range t.entries {
			if candidate.running || candidate.evicted || !candidate.resp.Received {
				continue
			}
			if len(candidate.resp.Body) <= evictedSize {
				continue
			}
			if oldest == nil || candidate.seq < oldest.seq {
				oldest = candidate
			}
		}
		if oldest == nil {
			return
		}
		t.savedBodyBytes -= len(oldest.resp.Body)
		oldest.resp = evictedResp
		oldest.evicted = true
		t.savedBodyBytes += evictedSize
	}
}

// Routes returns the handler for POST /{id}/cancel.
func (t *Table) Routes() http.Handler {
	r := chi.NewRouter()
	r.Post("/{id}/cancel", t.handleCancel)
	return r
}

// handleCancel marks the tool call canceled, waits for its request, stops
// its work, and responds with the saved response. It calls t.cancel even
// without an entry, because a process can outlive its entry.
func (t *Table) handleCancel(rw http.ResponseWriter, r *http.Request) {
	ctx := r.Context()
	id, err := uuid.Parse(chi.URLParam(r, "id"))
	if err != nil {
		httpapi.Write(ctx, rw, http.StatusBadRequest, codersdk.Response{
			Message: "Invalid tool call ID.",
			Detail:  err.Error(),
		})
		return
	}
	chat, _ := agentchat.FromContext(ctx)
	k := key{chatID: chat.ID, id: id}

	t.mu.Lock()
	e, found := t.entries[k]
	var cancelRun context.CancelFunc
	if found {
		e.canceled = true
		e.expiresAt = t.clock.Now().Add(forgetAfter)
		cancelRun = e.cancelRun
	} else {
		e = &entry{canceled: true}
		t.add(k, e)
	}
	t.mu.Unlock()

	if cancelRun != nil {
		cancelRun()
	}
	if hook := t.onCancelMarkedHook; hook != nil {
		hook()
	}

	if e.done == nil {
		t.cancel(ctx, chat.ID, id)
		httpapi.Write(ctx, rw, http.StatusOK, workspacesdk.CancelToolCallResponse{})
		return
	}
	// Wait so that t.cancel also stops a process the request is still
	// starting.
	select {
	case <-e.done:
	case <-ctx.Done():
		return
	}
	t.mu.Lock()
	resp := e.resp
	t.mu.Unlock()
	t.cancel(ctx, chat.ID, id)
	httpapi.Write(ctx, rw, http.StatusOK, resp)
}
