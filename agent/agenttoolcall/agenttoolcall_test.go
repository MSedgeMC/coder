package agenttoolcall_test

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/go-chi/chi/v5"
	"github.com/google/uuid"
	"github.com/stretchr/testify/require"

	"cdr.dev/slog/v3/sloggers/slogtest"
	"github.com/coder/coder/v2/agent/agentchat"
	"github.com/coder/coder/v2/agent/agenttoolcall"
	"github.com/coder/coder/v2/coderd/httpapi"
	"github.com/coder/coder/v2/codersdk"
	"github.com/coder/coder/v2/codersdk/workspacesdk"
	"github.com/coder/coder/v2/httpmw"
	"github.com/coder/coder/v2/testutil"
	"github.com/coder/quartz"
)

// Per-route behavior is tested through the real agent in
// agent.TestAgent_ToolCall.

type canceledCall struct {
	chatID       uuid.UUID
	id           uuid.UUID
	runsFinished int64 // runs finished when cancel was called
}

// testServer serves /run and /panic behind a Table and reports the Table's
// cancel calls on canceled.
type testServer struct {
	clock         *quartz.Mock
	handler       http.Handler
	runs          atomic.Int64
	finished      atomic.Int64
	canceled      chan canceledCall
	entered       chan struct{} // receives when a run starts
	cancelEntered chan struct{} // receives when a cancel arrives, before the Table handles it
	block         chan struct{} // if set, runs wait until it is closed
}

func newTestServer(t *testing.T) *testServer {
	s := &testServer{
		clock:         quartz.NewMock(t),
		canceled:      make(chan canceledCall, 10),
		entered:       make(chan struct{}, 10),
		cancelEntered: make(chan struct{}, 10),
	}
	table := agenttoolcall.New(t.Context(), s.clock, func(_ context.Context, chatID, id uuid.UUID) {
		s.canceled <- canceledCall{chatID: chatID, id: id, runsFinished: s.finished.Load()}
	})
	r := chi.NewRouter()
	r.Use(httpmw.Recover(slogtest.Make(t, &slogtest.Options{IgnoreErrors: true})), agentchat.Middleware, table.Middleware)
	r.Post("/run", func(rw http.ResponseWriter, r *http.Request) {
		n := s.runs.Add(1)
		s.entered <- struct{}{}
		if s.block != nil {
			<-s.block
		}
		httpapi.Write(r.Context(), rw, http.StatusCreated, codersdk.Response{Message: strconv.FormatInt(n, 10)})
		s.finished.Add(1)
	})
	r.Post("/panic", func(http.ResponseWriter, *http.Request) {
		s.runs.Add(1)
		panic("handler panic")
	})
	cancels := table.Routes()
	r.Mount("/tool-calls", http.HandlerFunc(func(rw http.ResponseWriter, r *http.Request) {
		s.cancelEntered <- struct{}{}
		cancels.ServeHTTP(rw, r)
	}))
	s.handler = r
	return s
}

func (s *testServer) do(ctx context.Context, path string, chatID, id uuid.UUID) *httptest.ResponseRecorder {
	req := httptest.NewRequestWithContext(ctx, http.MethodPost, path, nil)
	req.Header.Set(workspacesdk.CoderChatIDHeader, chatID.String())
	if id != uuid.Nil {
		req.Header.Set(workspacesdk.CoderToolCallIDHeader, id.String())
	}
	rw := httptest.NewRecorder()
	s.handler.ServeHTTP(rw, req)
	return rw
}

func (s *testServer) cancel(ctx context.Context, t *testing.T, chatID, id uuid.UUID) workspacesdk.CancelToolCallResponse {
	t.Helper()
	rw := s.do(ctx, "/tool-calls/"+id.String()+"/cancel", chatID, uuid.Nil)
	require.Equal(t, http.StatusOK, rw.Code)
	var resp workspacesdk.CancelToolCallResponse
	require.NoError(t, json.NewDecoder(rw.Body).Decode(&resp))
	return resp
}

func message(t *testing.T, body []byte) string {
	t.Helper()
	var resp codersdk.Response
	require.NoError(t, json.Unmarshal(body, &resp))
	return resp.Message
}

func TestMiddleware(t *testing.T) {
	t.Parallel()

	chatA, chatB := uuid.New(), uuid.New()
	tests := []struct {
		name        string
		before      func(ctx context.Context, t *testing.T, s *testServer, id uuid.UUID)
		path        string
		wantCode    int
		wantMessage string
		wantRuns    int64
	}{
		{
			name: "OtherChatsDoNotShare",
			before: func(ctx context.Context, t *testing.T, s *testServer, id uuid.UUID) {
				s.do(ctx, "/run", chatB, id)
				s.cancel(ctx, t, chatB, id)
			},
			path:     "/run",
			wantCode: http.StatusCreated, wantMessage: "2", wantRuns: 2,
		},
		{
			name: "ForgottenAfterOneHour",
			before: func(ctx context.Context, _ *testing.T, s *testServer, id uuid.UUID) {
				s.do(ctx, "/run", chatA, id)
				s.clock.Advance(time.Hour + time.Second)
				// Expired entries are deleted only when an entry is added.
				s.do(ctx, "/run", chatA, uuid.New())
			},
			path:     "/run",
			wantCode: http.StatusCreated, wantMessage: "3", wantRuns: 3,
		},
		{
			name: "RepeatKeepsRecord",
			before: func(ctx context.Context, _ *testing.T, s *testServer, id uuid.UUID) {
				s.do(ctx, "/run", chatA, id)
				s.clock.Advance(50 * time.Minute)
				s.do(ctx, "/run", chatA, id)
				s.clock.Advance(20 * time.Minute)
				s.do(ctx, "/run", chatA, uuid.New())
			},
			path:     "/run",
			wantCode: http.StatusCreated, wantMessage: "1", wantRuns: 2,
		},
		{
			name: "CancelKeepsRecord",
			before: func(ctx context.Context, t *testing.T, s *testServer, id uuid.UUID) {
				s.cancel(ctx, t, chatA, id)
				s.clock.Advance(50 * time.Minute)
				s.cancel(ctx, t, chatA, id)
				s.clock.Advance(20 * time.Minute)
				s.do(ctx, "/run", chatA, uuid.New())
			},
			path:     "/run",
			wantCode: http.StatusConflict, wantMessage: "canceled", wantRuns: 1,
		},
		{
			name: "RefusedRequestKeepsRecord",
			before: func(ctx context.Context, t *testing.T, s *testServer, id uuid.UUID) {
				s.cancel(ctx, t, chatA, id)
				s.clock.Advance(50 * time.Minute)
				s.do(ctx, "/run", chatA, id)
				s.clock.Advance(20 * time.Minute)
				s.do(ctx, "/run", chatA, uuid.New())
			},
			path:     "/run",
			wantCode: http.StatusConflict, wantMessage: "canceled", wantRuns: 1,
		},
		{
			name: "RepeatAfterPanicGetsUnknownOutcome",
			before: func(ctx context.Context, _ *testing.T, s *testServer, id uuid.UUID) {
				s.do(ctx, "/panic", chatA, id)
			},
			path:     "/panic",
			wantCode: http.StatusInternalServerError, wantMessage: "outcome is unknown", wantRuns: 1,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			ctx := testutil.Context(t, testutil.WaitShort)
			s := newTestServer(t)
			id := uuid.New()
			tc.before(ctx, t, s, id)
			rw := s.do(ctx, tc.path, chatA, id)
			require.Equal(t, tc.wantCode, rw.Code)
			require.Contains(t, message(t, rw.Body.Bytes()), tc.wantMessage)
			require.Equal(t, tc.wantRuns, s.runs.Load())
		})
	}
}

func TestConcurrentRequestsRunOnce(t *testing.T) {
	t.Parallel()
	ctx := testutil.Context(t, testutil.WaitShort)
	s := newTestServer(t)
	s.block = make(chan struct{})
	chatID, id := uuid.New(), uuid.New()

	const requests = 10
	results := make(chan *httptest.ResponseRecorder, requests)
	for range requests {
		go func() { results <- s.do(ctx, "/run", chatID, id) }()
	}
	testutil.RequireReceive(ctx, t, s.entered)
	close(s.block)
	for range requests {
		rw := testutil.RequireReceive(ctx, t, results)
		require.Equal(t, http.StatusCreated, rw.Code)
		require.Equal(t, "1", message(t, rw.Body.Bytes()))
	}
	require.EqualValues(t, 1, s.runs.Load())
}

func TestCancel(t *testing.T) {
	t.Parallel()

	t.Run("NoRecord", func(t *testing.T) {
		t.Parallel()
		ctx := testutil.Context(t, testutil.WaitShort)
		s := newTestServer(t)
		chatID, id := uuid.New(), uuid.New()

		require.False(t, s.cancel(ctx, t, chatID, id).Received)
		c := testutil.RequireReceive(ctx, t, s.canceled)
		require.Equal(t, chatID, c.chatID)
		require.Equal(t, id, c.id)
		require.Equal(t, http.StatusConflict, s.do(ctx, "/run", chatID, id).Code)
		require.Zero(t, s.runs.Load())
	})

	t.Run("DuringRun", func(t *testing.T) {
		t.Parallel()
		ctx := testutil.Context(t, testutil.WaitShort)
		s := newTestServer(t)
		s.block = make(chan struct{})
		chatID, id := uuid.New(), uuid.New()

		runDone := make(chan *httptest.ResponseRecorder, 1)
		go func() { runDone <- s.do(ctx, "/run", chatID, id) }()
		testutil.RequireReceive(ctx, t, s.entered)
		cancelDone := make(chan workspacesdk.CancelToolCallResponse, 1)
		go func() {
			rw := s.do(ctx, "/tool-calls/"+id.String()+"/cancel", chatID, uuid.Nil)
			var resp workspacesdk.CancelToolCallResponse
			_ = json.NewDecoder(rw.Body).Decode(&resp)
			cancelDone <- resp
		}()
		// The cancel may mark the call before or after the run finishes;
		// the assertions hold either way.
		testutil.RequireReceive(ctx, t, s.cancelEntered)
		close(s.block)

		run := testutil.RequireReceive(ctx, t, runDone)
		resp := testutil.RequireReceive(ctx, t, cancelDone)
		require.True(t, resp.Received)
		require.Equal(t, run.Code, resp.Status)
		require.Equal(t, run.Body.Bytes(), resp.Body)
		c := testutil.RequireReceive(ctx, t, s.canceled)
		require.EqualValues(t, 1, c.runsFinished, "the cancel hook runs after the run, so a process still starting is stopped")
	})
}

// failingBodyReader returns data first, then an explicit transport error.
type failingBodyReader struct {
	data    []byte
	err     error
	blocked chan struct{} // optional gate before returning err
	read    bool
}

func (r *failingBodyReader) Read(p []byte) (int, error) {
	if !r.read && len(r.data) > 0 {
		r.read = true
		n := copy(p, r.data)
		return n, nil
	}
	if r.blocked != nil {
		<-r.blocked
	}
	return 0, r.err
}

func (*failingBodyReader) Close() error { return nil }

func TestPostBodyDisconnectOnDetachedRouteCaches2xx(t *testing.T) {
	t.Parallel()
	ctx := testutil.Context(t, testutil.WaitShort)
	clock := quartz.NewMock(t)
	table := agenttoolcall.New(ctx, clock, func(context.Context, uuid.UUID, uuid.UUID) {},
		agenttoolcall.WithDetach(func(r *http.Request) bool { return r.URL.Path == "/api/v0/edit-files" }),
	)

	var runs atomic.Int64
	bodyRead := make(chan struct{}, 1)
	release := make(chan struct{})
	r := chi.NewRouter()
	r.Use(agentchat.Middleware, table.Middleware)
	r.Post("/api/v0/edit-files", func(rw http.ResponseWriter, req *http.Request) {
		runs.Add(1)
		body, err := io.ReadAll(req.Body)
		require.NoError(t, err)
		bodyRead <- struct{}{}
		<-release
		// Detached context must still be alive after the first caller disconnects.
		require.NoError(t, req.Context().Err())
		httpapi.Write(req.Context(), rw, http.StatusOK, codersdk.Response{Message: "edited:" + string(body)})
	})

	chatID, id := uuid.New(), uuid.New()
	caller1Ctx, cancelCaller1 := context.WithCancel(ctx)
	firstDone := make(chan *httptest.ResponseRecorder, 1)
	go func() {
		req := httptest.NewRequestWithContext(caller1Ctx, http.MethodPost, "/api/v0/edit-files", strings.NewReader("payload"))
		req.Header.Set(workspacesdk.CoderChatIDHeader, chatID.String())
		req.Header.Set(workspacesdk.CoderToolCallIDHeader, id.String())
		rw := httptest.NewRecorder()
		r.ServeHTTP(rw, req)
		firstDone <- rw
	}()

	testutil.RequireReceive(ctx, t, bodyRead)
	// First caller disconnects after uploading the body.
	cancelCaller1()
	close(release)
	testutil.RequireReceive(ctx, t, firstDone)

	// Retry must receive the cached 200 OK without re-running.
	req := httptest.NewRequestWithContext(ctx, http.MethodPost, "/api/v0/edit-files", strings.NewReader("payload"))
	req.Header.Set(workspacesdk.CoderChatIDHeader, chatID.String())
	req.Header.Set(workspacesdk.CoderToolCallIDHeader, id.String())
	rw := httptest.NewRecorder()
	r.ServeHTTP(rw, req)
	require.Equal(t, http.StatusOK, rw.Code)
	require.Equal(t, "edited:payload", message(t, rw.Body.Bytes()))
	require.EqualValues(t, 1, runs.Load())
}

func TestDeterministic413And400AreCached(t *testing.T) {
	t.Parallel()
	ctx := testutil.Context(t, testutil.WaitShort)
	clock := quartz.NewMock(t)
	table := agenttoolcall.New(ctx, clock, func(context.Context, uuid.UUID, uuid.UUID) {})

	var runs atomic.Int64
	r := chi.NewRouter()
	r.Use(agentchat.Middleware, table.Middleware)
	r.Post("/api/v0/edit-files", func(rw http.ResponseWriter, req *http.Request) {
		runs.Add(1)
		var payload map[string]any
		if !httpapi.ReadLimit(req.Context(), rw, req, 16, &payload) {
			return
		}
		httpapi.Write(req.Context(), rw, http.StatusOK, codersdk.Response{Message: "ok"})
	})

	chatID := uuid.New()
	for _, tc := range []struct {
		name     string
		body     string
		wantCode int
	}{
		{name: "Oversized413", body: `{"data":"0123456789abcdef0123456789"}`, wantCode: http.StatusRequestEntityTooLarge},
		{name: "Malformed400", body: `{"bad":`, wantCode: http.StatusBadRequest},
	} {
		id := uuid.New()
		before := runs.Load()
		for range 2 {
			req := httptest.NewRequestWithContext(ctx, http.MethodPost, "/api/v0/edit-files", strings.NewReader(tc.body))
			req.Header.Set(workspacesdk.CoderChatIDHeader, chatID.String())
			req.Header.Set(workspacesdk.CoderToolCallIDHeader, id.String())
			rw := httptest.NewRecorder()
			r.ServeHTTP(rw, req)
			require.Equal(t, tc.wantCode, rw.Code, tc.name)
		}
		require.Equal(t, before+1, runs.Load(), tc.name)
	}
}

func TestUnwrittenResponseNeverCaches200(t *testing.T) {
	t.Parallel()
	ctx := testutil.Context(t, testutil.WaitShort)
	clock := quartz.NewMock(t)
	table := agenttoolcall.New(ctx, clock, func(context.Context, uuid.UUID, uuid.UUID) {})

	var runs atomic.Int64
	started := make(chan struct{}, 1)
	r := chi.NewRouter()
	r.Use(agentchat.Middleware, table.Middleware)
	r.Post("/api/v0/desktop/action", func(_ http.ResponseWriter, req *http.Request) {
		runs.Add(1)
		started <- struct{}{}
		<-req.Context().Done()
		// Return early without calling WriteHeader or Write.
	})

	chatID, id := uuid.New(), uuid.New()
	reqCtx, cancel := context.WithCancel(ctx)
	done := make(chan *httptest.ResponseRecorder, 1)
	go func() {
		req := httptest.NewRequestWithContext(reqCtx, http.MethodPost, "/api/v0/desktop/action", bytes.NewReader([]byte(`{}`)))
		req.Header.Set(workspacesdk.CoderChatIDHeader, chatID.String())
		req.Header.Set(workspacesdk.CoderToolCallIDHeader, id.String())
		rw := httptest.NewRecorder()
		r.ServeHTTP(rw, req)
		done <- rw
	}()
	testutil.RequireReceive(ctx, t, started)
	cancel()
	testutil.RequireReceive(ctx, t, done)

	// Retry must observe a non-2xx JSON response, never an empty 200.
	req := httptest.NewRequestWithContext(ctx, http.MethodPost, "/api/v0/desktop/action", bytes.NewReader([]byte(`{}`)))
	req.Header.Set(workspacesdk.CoderChatIDHeader, chatID.String())
	req.Header.Set(workspacesdk.CoderToolCallIDHeader, id.String())
	rw := httptest.NewRecorder()
	r.ServeHTTP(rw, req)
	require.Equal(t, http.StatusConflict, rw.Code)
	require.Contains(t, message(t, rw.Body.Bytes()), "interrupted")
	require.EqualValues(t, 1, runs.Load())
}

func TestRunningEntryNotEvictedAfterForgetAfter(t *testing.T) {
	t.Parallel()
	ctx := testutil.Context(t, testutil.WaitShort)
	s := newTestServer(t)
	s.block = make(chan struct{})

	chatID, longID := uuid.New(), uuid.New()
	longDone := make(chan *httptest.ResponseRecorder, 1)
	go func() { longDone <- s.do(ctx, "/run", chatID, longID) }()
	testutil.RequireReceive(ctx, t, s.entered)

	// Advance past forgetAfter (1h) and add another entry to trigger eviction.
	s.clock.Advance(time.Hour + time.Minute)
	otherDone := make(chan *httptest.ResponseRecorder, 1)
	go func() { otherDone <- s.do(ctx, "/run", chatID, uuid.New()) }()
	testutil.RequireReceive(ctx, t, s.entered)

	// A concurrent duplicate of longID must wait on the running entry rather than start a third run.
	dupDone := make(chan *httptest.ResponseRecorder, 1)
	go func() { dupDone <- s.do(ctx, "/run", chatID, longID) }()

	close(s.block)
	longResp := testutil.RequireReceive(ctx, t, longDone)
	dupResp := testutil.RequireReceive(ctx, t, dupDone)
	testutil.RequireReceive(ctx, t, otherDone)
	require.Equal(t, longResp.Code, dupResp.Code)
	require.Equal(t, longResp.Body.Bytes(), dupResp.Body.Bytes())
	require.EqualValues(t, 2, s.runs.Load())
}

func TestHandleCancelCancelsDetachedHandler(t *testing.T) {
	t.Parallel()
	ctx := testutil.Context(t, testutil.WaitShort)
	clock := quartz.NewMock(t)
	var hookCalled atomic.Bool
	table := agenttoolcall.New(ctx, clock, func(context.Context, uuid.UUID, uuid.UUID) {
		hookCalled.Store(true)
	}, agenttoolcall.WithDetach(func(*http.Request) bool { return true }))

	started := make(chan struct{}, 1)
	handlerCanceled := make(chan error, 1)
	r := chi.NewRouter()
	r.Use(agentchat.Middleware, table.Middleware)
	r.Post("/api/v0/processes/start", func(rw http.ResponseWriter, req *http.Request) {
		started <- struct{}{}
		<-req.Context().Done()
		handlerCanceled <- req.Context().Err()
		httpapi.Write(context.WithoutCancel(req.Context()), rw, http.StatusConflict, codersdk.Response{Message: "stopped"})
	})
	r.Mount("/api/v0/tool-calls", table.Routes())

	chatID, id := uuid.New(), uuid.New()
	runDone := make(chan *httptest.ResponseRecorder, 1)
	go func() {
		req := httptest.NewRequestWithContext(ctx, http.MethodPost, "/api/v0/processes/start", nil)
		req.Header.Set(workspacesdk.CoderChatIDHeader, chatID.String())
		req.Header.Set(workspacesdk.CoderToolCallIDHeader, id.String())
		rw := httptest.NewRecorder()
		r.ServeHTTP(rw, req)
		runDone <- rw
	}()

	testutil.RequireReceive(ctx, t, started)

	cancelReq := httptest.NewRequestWithContext(ctx, http.MethodPost, "/api/v0/tool-calls/"+id.String()+"/cancel", nil)
	cancelReq.Header.Set(workspacesdk.CoderChatIDHeader, chatID.String())
	cancelRW := httptest.NewRecorder()
	r.ServeHTTP(cancelRW, cancelReq)

	require.Equal(t, http.StatusOK, cancelRW.Code)
	require.ErrorIs(t, testutil.RequireReceive(ctx, t, handlerCanceled), context.Canceled)
	require.True(t, hookCalled.Load())
	testutil.RequireReceive(ctx, t, runDone)
}

func TestNonDetachedRoutesCancelOnCallerDisconnect(t *testing.T) {
	t.Parallel()
	for _, tc := range []struct {
		path   string
		status int
		msg    string
	}{
		{path: "/api/v0/mcp/call-tool", status: http.StatusBadGateway, msg: "MCP tool call failed: context canceled"},
		{path: "/api/v0/desktop/action", status: http.StatusInternalServerError, msg: "Left click failed: context canceled"},
	} {
		t.Run(tc.path, func(t *testing.T) {
			t.Parallel()
			ctx := testutil.Context(t, testutil.WaitShort)
			clock := quartz.NewMock(t)
			table := agenttoolcall.New(ctx, clock, func(context.Context, uuid.UUID, uuid.UUID) {})

			var runs atomic.Int64
			started := make(chan struct{}, 1)
			handlerErr := make(chan error, 1)
			r := chi.NewRouter()
			r.Use(agentchat.Middleware, table.Middleware)
			r.Post(tc.path, func(rw http.ResponseWriter, req *http.Request) {
				runs.Add(1)
				started <- struct{}{}
				<-req.Context().Done()
				handlerErr <- req.Context().Err()
				httpapi.Write(context.WithoutCancel(req.Context()), rw, tc.status, codersdk.Response{Message: tc.msg})
			})

			chatID, id := uuid.New(), uuid.New()
			reqCtx, cancel := context.WithCancel(ctx)
			done := make(chan *httptest.ResponseRecorder, 1)
			go func() {
				req := httptest.NewRequestWithContext(reqCtx, http.MethodPost, tc.path, strings.NewReader(`{}`))
				req.Header.Set(workspacesdk.CoderChatIDHeader, chatID.String())
				req.Header.Set(workspacesdk.CoderToolCallIDHeader, id.String())
				rw := httptest.NewRecorder()
				r.ServeHTTP(rw, req)
				done <- rw
			}()

			testutil.RequireReceive(ctx, t, started)
			cancel()
			require.True(t, errors.Is(testutil.RequireReceive(ctx, t, handlerErr), context.Canceled))
			testutil.RequireReceive(ctx, t, done)

			// Retry receives an indeterminate 409 Conflict instead of the raw
			// 502/500 error, and never re-runs the handler.
			retryReq := httptest.NewRequestWithContext(ctx, http.MethodPost, tc.path, strings.NewReader(`{}`))
			retryReq.Header.Set(workspacesdk.CoderChatIDHeader, chatID.String())
			retryReq.Header.Set(workspacesdk.CoderToolCallIDHeader, id.String())
			retryRW := httptest.NewRecorder()
			r.ServeHTTP(retryRW, retryReq)
			require.Equal(t, http.StatusConflict, retryRW.Code)
			require.Contains(t, message(t, retryRW.Body.Bytes()), "outcome is unknown")
			require.EqualValues(t, 1, runs.Load())
		})
	}
}

func TestAbortedUnwrittenResponseWritesExplicit400(t *testing.T) {
	t.Parallel()
	ctx := testutil.Context(t, testutil.WaitShort)
	clock := quartz.NewMock(t)
	table := agenttoolcall.New(ctx, clock, func(context.Context, uuid.UUID, uuid.UUID) {})

	var runs atomic.Int64
	r := chi.NewRouter()
	r.Use(agentchat.Middleware, table.Middleware)
	r.Post("/api/v0/write-file", func(rw http.ResponseWriter, req *http.Request) {
		runs.Add(1)
		if _, err := io.ReadAll(req.Body); err != nil {
			// Return without writing any header or body.
			return
		}
		httpapi.Write(req.Context(), rw, http.StatusOK, codersdk.Response{Message: "ok"})
	})

	chatID, id := uuid.New(), uuid.New()
	req := httptest.NewRequestWithContext(ctx, http.MethodPost, "/api/v0/write-file", &failingBodyReader{
		data: []byte("partial"),
		err:  io.ErrUnexpectedEOF,
	})
	req.Header.Set(workspacesdk.CoderChatIDHeader, chatID.String())
	req.Header.Set(workspacesdk.CoderToolCallIDHeader, id.String())
	rw := httptest.NewRecorder()
	r.ServeHTTP(rw, req)
	require.Equal(t, http.StatusBadRequest, rw.Code)
	require.Contains(t, message(t, rw.Body.Bytes()), "Incomplete request body")

	// Entry was dropped, so a clean retry runs fresh and succeeds.
	retryReq := httptest.NewRequestWithContext(ctx, http.MethodPost, "/api/v0/write-file", strings.NewReader("full"))
	retryReq.Header.Set(workspacesdk.CoderChatIDHeader, chatID.String())
	retryReq.Header.Set(workspacesdk.CoderToolCallIDHeader, id.String())
	retryRW := httptest.NewRecorder()
	r.ServeHTTP(retryRW, retryReq)
	require.Equal(t, http.StatusOK, retryRW.Code)
	require.EqualValues(t, 2, runs.Load())
}

func TestUnwrittenResponseWithLiveContextSynthesizes500(t *testing.T) {
	t.Parallel()
	ctx := testutil.Context(t, testutil.WaitShort)
	clock := quartz.NewMock(t)
	table := agenttoolcall.New(ctx, clock, func(context.Context, uuid.UUID, uuid.UUID) {})

	var runs atomic.Int64
	r := chi.NewRouter()
	r.Use(agentchat.Middleware, table.Middleware)
	r.Post("/api/v0/edit-files", func(http.ResponseWriter, *http.Request) {
		runs.Add(1)
		// Return early with a live context and no WriteHeader/Write.
	})

	chatID, id := uuid.New(), uuid.New()
	for range 2 {
		req := httptest.NewRequestWithContext(ctx, http.MethodPost, "/api/v0/edit-files", strings.NewReader(`{}`))
		req.Header.Set(workspacesdk.CoderChatIDHeader, chatID.String())
		req.Header.Set(workspacesdk.CoderToolCallIDHeader, id.String())
		rw := httptest.NewRecorder()
		r.ServeHTTP(rw, req)
		require.Equal(t, http.StatusInternalServerError, rw.Code)
		require.Contains(t, message(t, rw.Body.Bytes()), "outcome is unknown")
	}
	require.EqualValues(t, 1, runs.Load())
}

func TestAgentShutdownCancelsDetachedHandler(t *testing.T) {
	t.Parallel()
	ctx := testutil.Context(t, testutil.WaitShort)
	agentCtx, stopAgent := context.WithCancel(ctx)
	defer stopAgent()

	clock := quartz.NewMock(t)
	table := agenttoolcall.New(agentCtx, clock, func(context.Context, uuid.UUID, uuid.UUID) {},
		agenttoolcall.WithDetach(func(*http.Request) bool { return true }),
	)

	started := make(chan struct{}, 1)
	handlerErr := make(chan error, 1)
	r := chi.NewRouter()
	r.Use(agentchat.Middleware, table.Middleware)
	r.Post("/api/v0/edit-files", func(rw http.ResponseWriter, req *http.Request) {
		started <- struct{}{}
		<-req.Context().Done()
		handlerErr <- req.Context().Err()
		httpapi.Write(context.WithoutCancel(req.Context()), rw, http.StatusServiceUnavailable, codersdk.Response{Message: "shutdown"})
	})

	chatID, id := uuid.New(), uuid.New()
	callerCtx, cancelCaller := context.WithCancel(ctx)
	done := make(chan *httptest.ResponseRecorder, 1)
	go func() {
		req := httptest.NewRequestWithContext(callerCtx, http.MethodPost, "/api/v0/edit-files", strings.NewReader(`{}`))
		req.Header.Set(workspacesdk.CoderChatIDHeader, chatID.String())
		req.Header.Set(workspacesdk.CoderToolCallIDHeader, id.String())
		rw := httptest.NewRecorder()
		r.ServeHTTP(rw, req)
		done <- rw
	}()

	testutil.RequireReceive(ctx, t, started)
	// Caller disconnect does not stop the detached handler; agent shutdown does.
	cancelCaller()
	stopAgent()

	require.ErrorIs(t, testutil.RequireReceive(ctx, t, handlerErr), context.Canceled)
	testutil.RequireReceive(ctx, t, done)
}

func TestOversizedSavedResponseReturnsFullFirstBodyAndDoesNotRerun(t *testing.T) {
	t.Parallel()
	ctx := testutil.Context(t, testutil.WaitShort)
	clock := quartz.NewMock(t)
	table := agenttoolcall.New(ctx, clock, func(context.Context, uuid.UUID, uuid.UUID) {},
		agenttoolcall.WithMaxSavedBodyBytes(256, 512),
	)

	largePayload := strings.Repeat("x", 1024)
	var runs atomic.Int64
	r := chi.NewRouter()
	r.Use(agentchat.Middleware, table.Middleware)
	r.Post("/api/v0/mcp/call-tool", func(rw http.ResponseWriter, req *http.Request) {
		runs.Add(1)
		httpapi.Write(req.Context(), rw, http.StatusOK, codersdk.Response{Message: largePayload})
	})

	chatID, id := uuid.New(), uuid.New()
	// First caller receives the full 1 KiB payload.
	req1 := httptest.NewRequestWithContext(ctx, http.MethodPost, "/api/v0/mcp/call-tool", strings.NewReader(`{}`))
	req1.Header.Set(workspacesdk.CoderChatIDHeader, chatID.String())
	req1.Header.Set(workspacesdk.CoderToolCallIDHeader, id.String())
	rw1 := httptest.NewRecorder()
	r.ServeHTTP(rw1, req1)
	require.Equal(t, http.StatusOK, rw1.Code)
	require.Equal(t, largePayload, message(t, rw1.Body.Bytes()))
	require.EqualValues(t, 1, runs.Load())

	// Retry does not re-execute the handler and receives the compact 409 receipt.
	req2 := httptest.NewRequestWithContext(ctx, http.MethodPost, "/api/v0/mcp/call-tool", strings.NewReader(`{}`))
	req2.Header.Set(workspacesdk.CoderChatIDHeader, chatID.String())
	req2.Header.Set(workspacesdk.CoderToolCallIDHeader, id.String())
	rw2 := httptest.NewRecorder()
	r.ServeHTTP(rw2, req2)
	require.Equal(t, http.StatusConflict, rw2.Code)
	require.Contains(t, message(t, rw2.Body.Bytes()), "too large to retain")
	require.EqualValues(t, 1, runs.Load())
}
