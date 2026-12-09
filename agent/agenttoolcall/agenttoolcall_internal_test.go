package agenttoolcall

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/go-chi/chi/v5"
	"github.com/google/uuid"
	"github.com/stretchr/testify/require"

	"github.com/coder/coder/v2/agent/agentchat"
	"github.com/coder/coder/v2/coderd/httpapi"
	"github.com/coder/coder/v2/codersdk"
	"github.com/coder/coder/v2/codersdk/workspacesdk"
	"github.com/coder/coder/v2/testutil"
	"github.com/coder/quartz"
)

type gatedErrorBody struct {
	data    []byte
	err     error
	blocked chan struct{}
	read    bool
}

func (r *gatedErrorBody) Read(p []byte) (int, error) {
	if !r.read && len(r.data) > 0 {
		r.read = true
		return copy(p, r.data), nil
	}
	if r.blocked != nil {
		<-r.blocked
	}
	return 0, r.err
}

func (*gatedErrorBody) Close() error { return nil }

func TestPreStartCancelShortCircuitsHandler(t *testing.T) {
	t.Parallel()
	ctx := testutil.Context(t, testutil.WaitShort)
	clock := quartz.NewMock(t)

	var cancelHookCalls atomic.Int64
	table := New(ctx, clock, func(context.Context, uuid.UUID, uuid.UUID) {
		cancelHookCalls.Add(1)
	}, WithDetach(func(*http.Request) bool { return true }))

	beforeRunEntered := make(chan struct{}, 1)
	releaseBeforeRun := make(chan struct{})
	var releaseOnce sync.Once
	release := func() { releaseOnce.Do(func() { close(releaseBeforeRun) }) }
	t.Cleanup(release)

	cancelMarked := make(chan struct{}, 1)
	table.beforeRunHook = func() {
		beforeRunEntered <- struct{}{}
		<-releaseBeforeRun
	}
	table.onCancelMarkedHook = func() {
		cancelMarked <- struct{}{}
	}

	var handlerRuns atomic.Int64
	r := chi.NewRouter()
	r.Use(agentchat.Middleware, table.Middleware)
	r.Post("/api/v0/write-file", func(rw http.ResponseWriter, req *http.Request) {
		handlerRuns.Add(1)
		httpapi.Write(req.Context(), rw, http.StatusOK, codersdk.Response{Message: "written"})
	})
	r.Mount("/api/v0/tool-calls", table.Routes())

	chatID, id := uuid.New(), uuid.New()
	firstDone := make(chan *httptest.ResponseRecorder, 1)
	go func() {
		req := httptest.NewRequestWithContext(ctx, http.MethodPost, "/api/v0/write-file", strings.NewReader("data"))
		req.Header.Set(workspacesdk.CoderChatIDHeader, chatID.String())
		req.Header.Set(workspacesdk.CoderToolCallIDHeader, id.String())
		rw := httptest.NewRecorder()
		r.ServeHTTP(rw, req)
		firstDone <- rw
	}()

	testutil.RequireReceive(ctx, t, beforeRunEntered)

	type cancelResult struct {
		status int
		resp   workspacesdk.CancelToolCallResponse
		err    error
	}
	cancelDone := make(chan cancelResult, 1)
	go func() {
		req := httptest.NewRequestWithContext(ctx, http.MethodPost, "/api/v0/tool-calls/"+id.String()+"/cancel", nil)
		req.Header.Set(workspacesdk.CoderChatIDHeader, chatID.String())
		rw := httptest.NewRecorder()
		r.ServeHTTP(rw, req)
		var resp workspacesdk.CancelToolCallResponse
		err := json.NewDecoder(rw.Body).Decode(&resp)
		cancelDone <- cancelResult{status: rw.Code, resp: resp, err: err}
	}()

	// Wait until handleCancel has marked e.canceled before releasing run().
	testutil.RequireReceive(ctx, t, cancelMarked)
	release()

	firstResp := testutil.RequireReceive(ctx, t, firstDone)
	require.Equal(t, http.StatusConflict, firstResp.Code)
	cancelRes := testutil.RequireReceive(ctx, t, cancelDone)
	require.Equal(t, http.StatusOK, cancelRes.status)
	require.NoError(t, cancelRes.err)
	require.False(t, cancelRes.resp.Received)
	require.Zero(t, handlerRuns.Load(), "handler must not run when canceled before start")
	require.EqualValues(t, 1, cancelHookCalls.Load())
}

func TestAlreadyCanceledWaiterAfterUploadAbortNeverStartsFresh(t *testing.T) {
	t.Parallel()
	ctx := testutil.Context(t, testutil.WaitShort)
	clock := quartz.NewMock(t)
	table := New(ctx, clock, func(context.Context, uuid.UUID, uuid.UUID) {}, WithDetach(func(*http.Request) bool { return true }))

	waiterReady := make(chan struct{}, 1)
	table.onWaitHook = func() {
		waiterReady <- struct{}{}
	}

	var runs atomic.Int64
	startedFirst := make(chan struct{}, 1)
	releaseFirst := make(chan struct{})
	var releaseOnce sync.Once
	release := func() { releaseOnce.Do(func() { close(releaseFirst) }) }
	t.Cleanup(release)

	r := chi.NewRouter()
	r.Use(agentchat.Middleware, table.Middleware)
	r.Post("/api/v0/write-file", func(rw http.ResponseWriter, req *http.Request) {
		n := runs.Add(1)
		if n == 1 {
			startedFirst <- struct{}{}
		}
		_, err := io.ReadAll(req.Body)
		if err != nil {
			httpapi.Write(req.Context(), rw, http.StatusBadRequest, codersdk.Response{Message: "read failed"})
			return
		}
		httpapi.Write(req.Context(), rw, http.StatusOK, codersdk.Response{Message: "ok"})
	})

	chatID, id := uuid.New(), uuid.New()
	firstDone := make(chan *httptest.ResponseRecorder, 1)
	go func() {
		req := httptest.NewRequestWithContext(ctx, http.MethodPost, "/api/v0/write-file", &gatedErrorBody{
			data:    []byte("partial"),
			err:     io.ErrUnexpectedEOF,
			blocked: releaseFirst,
		})
		req.Header.Set(workspacesdk.CoderChatIDHeader, chatID.String())
		req.Header.Set(workspacesdk.CoderToolCallIDHeader, id.String())
		rw := httptest.NewRecorder()
		r.ServeHTTP(rw, req)
		firstDone <- rw
	}()

	testutil.RequireReceive(ctx, t, startedFirst)

	waiterCtx, cancelWaiter := context.WithCancel(ctx)
	waiterDone := make(chan struct{}, 1)
	go func() {
		req := httptest.NewRequestWithContext(waiterCtx, http.MethodPost, "/api/v0/write-file", strings.NewReader("complete"))
		req.Header.Set(workspacesdk.CoderChatIDHeader, chatID.String())
		req.Header.Set(workspacesdk.CoderToolCallIDHeader, id.String())
		rw := httptest.NewRecorder()
		r.ServeHTTP(rw, req)
		waiterDone <- struct{}{}
	}()

	// Ensure the waiter has attached to e before canceling it and aborting the first request.
	testutil.RequireReceive(ctx, t, waiterReady)
	cancelWaiter()
	release()

	testutil.RequireReceive(ctx, t, firstDone)
	testutil.RequireReceive(ctx, t, waiterDone)
	require.EqualValues(t, 1, runs.Load(), "canceled waiter must never claim a fresh run after upload abort")
}

func TestMidBodyUploadDropAndWaiterRetryDeterministic(t *testing.T) {
	t.Parallel()
	ctx := testutil.Context(t, testutil.WaitShort)
	clock := quartz.NewMock(t)
	table := New(ctx, clock, func(context.Context, uuid.UUID, uuid.UUID) {}, WithDetach(func(*http.Request) bool { return true }))

	waiterReady := make(chan struct{}, 2)
	table.onWaitHook = func() {
		waiterReady <- struct{}{}
	}

	var runs atomic.Int64
	startedFirst := make(chan struct{}, 1)
	releaseFirst := make(chan struct{})
	var releaseOnce sync.Once
	release := func() { releaseOnce.Do(func() { close(releaseFirst) }) }
	t.Cleanup(release)

	r := chi.NewRouter()
	r.Use(agentchat.Middleware, table.Middleware)
	r.Post("/api/v0/write-file", func(rw http.ResponseWriter, req *http.Request) {
		n := runs.Add(1)
		if n == 1 {
			startedFirst <- struct{}{}
		}
		data, err := io.ReadAll(req.Body)
		if err != nil {
			httpapi.Write(req.Context(), rw, http.StatusBadRequest, codersdk.Response{
				Message: "read body failed",
				Detail:  err.Error(),
			})
			return
		}
		httpapi.Write(req.Context(), rw, http.StatusOK, codersdk.Response{Message: string(data)})
	})

	chatID, id := uuid.New(), uuid.New()
	firstDone := make(chan *httptest.ResponseRecorder, 1)
	go func() {
		req := httptest.NewRequestWithContext(ctx, http.MethodPost, "/api/v0/write-file", &gatedErrorBody{
			data:    []byte("partial"),
			err:     io.ErrUnexpectedEOF,
			blocked: releaseFirst,
		})
		req.Header.Set(workspacesdk.CoderChatIDHeader, chatID.String())
		req.Header.Set(workspacesdk.CoderToolCallIDHeader, id.String())
		rw := httptest.NewRecorder()
		r.ServeHTTP(rw, req)
		firstDone <- rw
	}()
	testutil.RequireReceive(ctx, t, startedFirst)

	// Start two concurrent waiters and confirm both enter the wait path before aborting the first request.
	waiterDone := make(chan *httptest.ResponseRecorder, 2)
	for range 2 {
		go func() {
			req := httptest.NewRequestWithContext(ctx, http.MethodPost, "/api/v0/write-file", strings.NewReader("complete-body"))
			req.Header.Set(workspacesdk.CoderChatIDHeader, chatID.String())
			req.Header.Set(workspacesdk.CoderToolCallIDHeader, id.String())
			rw := httptest.NewRecorder()
			r.ServeHTTP(rw, req)
			waiterDone <- rw
		}()
	}
	testutil.RequireReceive(ctx, t, waiterReady)
	testutil.RequireReceive(ctx, t, waiterReady)

	release()
	firstResp := testutil.RequireReceive(ctx, t, firstDone)
	require.Equal(t, http.StatusBadRequest, firstResp.Code)

	for range 2 {
		resp := testutil.RequireReceive(ctx, t, waiterDone)
		require.Equal(t, http.StatusOK, resp.Code)
		var body codersdk.Response
		require.NoError(t, json.Unmarshal(resp.Body.Bytes(), &body))
		require.Equal(t, "complete-body", body.Message)
	}
	require.EqualValues(t, 2, runs.Load())
}

func TestMidBodyUploadWithConcurrentCancelDeterministic(t *testing.T) {
	t.Parallel()
	ctx := testutil.Context(t, testutil.WaitShort)
	clock := quartz.NewMock(t)
	table := New(ctx, clock, func(context.Context, uuid.UUID, uuid.UUID) {}, WithDetach(func(*http.Request) bool { return true }))

	cancelMarked := make(chan struct{}, 1)
	table.onCancelMarkedHook = func() {
		cancelMarked <- struct{}{}
	}

	var runs atomic.Int64
	started := make(chan struct{}, 1)
	releaseCh := make(chan struct{})
	var releaseOnce sync.Once
	release := func() { releaseOnce.Do(func() { close(releaseCh) }) }
	t.Cleanup(release)

	r := chi.NewRouter()
	r.Use(agentchat.Middleware, table.Middleware)
	r.Post("/api/v0/write-file", func(rw http.ResponseWriter, req *http.Request) {
		runs.Add(1)
		started <- struct{}{}
		_, err := io.ReadAll(req.Body)
		if err != nil {
			httpapi.Write(context.WithoutCancel(req.Context()), rw, http.StatusBadRequest, codersdk.Response{Message: "read failed"})
			return
		}
		httpapi.Write(req.Context(), rw, http.StatusOK, codersdk.Response{Message: "ok"})
	})
	r.Mount("/api/v0/tool-calls", table.Routes())

	chatID, id := uuid.New(), uuid.New()
	firstDone := make(chan *httptest.ResponseRecorder, 1)
	go func() {
		req := httptest.NewRequestWithContext(ctx, http.MethodPost, "/api/v0/write-file", &gatedErrorBody{
			data:    []byte("partial"),
			err:     io.ErrUnexpectedEOF,
			blocked: releaseCh,
		})
		req.Header.Set(workspacesdk.CoderChatIDHeader, chatID.String())
		req.Header.Set(workspacesdk.CoderToolCallIDHeader, id.String())
		rw := httptest.NewRecorder()
		r.ServeHTTP(rw, req)
		firstDone <- rw
	}()

	testutil.RequireReceive(ctx, t, started)

	type cancelResult struct {
		status int
		resp   workspacesdk.CancelToolCallResponse
		err    error
	}
	cancelDone := make(chan cancelResult, 1)
	go func() {
		req := httptest.NewRequestWithContext(ctx, http.MethodPost, "/api/v0/tool-calls/"+id.String()+"/cancel", nil)
		req.Header.Set(workspacesdk.CoderChatIDHeader, chatID.String())
		rw := httptest.NewRecorder()
		r.ServeHTTP(rw, req)
		var resp workspacesdk.CancelToolCallResponse
		err := json.NewDecoder(rw.Body).Decode(&resp)
		cancelDone <- cancelResult{status: rw.Code, resp: resp, err: err}
	}()

	// Wait deterministically for handleCancel to mark e.canceled before letting the upload fail.
	testutil.RequireReceive(ctx, t, cancelMarked)
	release()

	firstResp := testutil.RequireReceive(ctx, t, firstDone)
	require.Equal(t, http.StatusConflict, firstResp.Code)
	cancelRes := testutil.RequireReceive(ctx, t, cancelDone)
	require.Equal(t, http.StatusOK, cancelRes.status)
	require.NoError(t, cancelRes.err)
	require.False(t, cancelRes.resp.Received)

	// Later retries still get 409 Conflict and never re-run.
	req := httptest.NewRequestWithContext(ctx, http.MethodPost, "/api/v0/write-file", strings.NewReader("retry"))
	req.Header.Set(workspacesdk.CoderChatIDHeader, chatID.String())
	req.Header.Set(workspacesdk.CoderToolCallIDHeader, id.String())
	rw := httptest.NewRecorder()
	r.ServeHTTP(rw, req)
	require.Equal(t, http.StatusConflict, rw.Code)
	require.EqualValues(t, 1, runs.Load())
}

func TestAggregateBodyBudgetEvictsOldestAndPreservesSmallEntries(t *testing.T) {
	t.Parallel()
	ctx := testutil.Context(t, testutil.WaitShort)
	clock := quartz.NewMock(t)
	table := New(ctx, clock, func(context.Context, uuid.UUID, uuid.UUID) {},
		WithMaxSavedBodyBytes(256, 300),
	)

	var runs atomic.Int64
	r := chi.NewRouter()
	r.Use(agentchat.Middleware, table.Middleware)
	r.Post("/api/v0/mcp/call-tool", func(rw http.ResponseWriter, req *http.Request) {
		runs.Add(1)
		body, err := io.ReadAll(req.Body)
		if err != nil {
			httpapi.Write(req.Context(), rw, http.StatusBadRequest, codersdk.Response{Message: err.Error()})
			return
		}
		httpapi.Write(req.Context(), rw, http.StatusOK, codersdk.Response{Message: string(body)})
	})

	chatID := uuid.New()
	post := func(id uuid.UUID, msg string) *httptest.ResponseRecorder {
		req := httptest.NewRequestWithContext(ctx, http.MethodPost, "/api/v0/mcp/call-tool", strings.NewReader(msg))
		req.Header.Set(workspacesdk.CoderChatIDHeader, chatID.String())
		req.Header.Set(workspacesdk.CoderToolCallIDHeader, id.String())
		rw := httptest.NewRecorder()
		r.ServeHTTP(rw, req)
		return rw
	}

	// Entry 1 (~220 bytes JSON) fits under per-entry (256) and aggregate (300).
	id1 := uuid.New()
	msg1 := strings.Repeat("a", 200)
	rw := post(id1, msg1)
	require.Equal(t, http.StatusOK, rw.Code)

	// Entry 2 (~120 bytes JSON) pushes aggregate past 300: evicts entry 1's body
	// while retaining entry 2's full response.
	id2 := uuid.New()
	msg2 := strings.Repeat("b", 100)
	rw = post(id2, msg2)
	require.Equal(t, http.StatusOK, rw.Code)

	// Small entry 3 (like StartProcess) also fits and keeps its full response.
	id3 := uuid.New()
	rw = post(id3, "proc-123")
	require.Equal(t, http.StatusOK, rw.Code)

	// Retry of entry 3 gets its real 200 OK body, not an eviction error.
	rw = post(id3, "ignored")
	require.Equal(t, http.StatusOK, rw.Code)
	var resp3 codersdk.Response
	require.NoError(t, json.Unmarshal(rw.Body.Bytes(), &resp3))
	require.Equal(t, "proc-123", resp3.Message)

	// Retry of evicted entry 1 still does NOT re-execute the handler.
	rw = post(id1, "ignored")
	require.Equal(t, http.StatusConflict, rw.Code)
	var resp1 codersdk.Response
	require.NoError(t, json.Unmarshal(rw.Body.Bytes(), &resp1))
	require.Contains(t, resp1.Message, "evicted from the replay cache")
	require.EqualValues(t, 3, runs.Load())

	table.mu.Lock()
	require.LessOrEqual(t, table.savedBodyBytes, 300)
	table.mu.Unlock()

	// Advancing past forgetAfter and adding a new entry reclaims expired bytes.
	clock.Advance(forgetAfter + time.Second)
	id4 := uuid.New()
	rw = post(id4, "after-expiry")
	require.Equal(t, http.StatusOK, rw.Code)

	table.mu.Lock()
	require.Len(t, table.entries, 1)
	require.Equal(t, len(table.entries[key{chatID: chatID, id: id4}].resp.Body), table.savedBodyBytes)
	table.mu.Unlock()
}
