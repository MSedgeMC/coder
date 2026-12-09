package agent

import (
	"context"
	"encoding/json"
	"net"
	"net/http"
	"strings"
	"sync"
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
	"github.com/coder/coder/v2/coderd/tracing"
	"github.com/coder/coder/v2/codersdk"
	"github.com/coder/coder/v2/codersdk/workspacesdk"
	"github.com/coder/coder/v2/testutil"
	"github.com/coder/quartz"
)

func TestShouldDetachToolCallAllowlist(t *testing.T) {
	t.Parallel()

	cases := []struct {
		method string
		path   string
		want   bool
	}{
		{http.MethodPost, "/api/v0/write-file", true},
		{http.MethodPost, "//api/v0/write-file", true},
		{http.MethodPost, "/api/v0/edit-files", true},
		{http.MethodPost, "/api/v0/processes/start", true},
		{http.MethodPost, "/api/v0/processes/abc-123/signal", true},
		{http.MethodPost, "/api/v0/acp/sessions", true},
		{http.MethodPost, "/api/v0/acp/sessions/session/messages", true},
		{http.MethodPost, "/api/v0/acp/sessions/session/interrupt", true},
		{http.MethodPost, "/api/v0/desktop/action", false},
		{http.MethodPost, "//api/v0/desktop/action", false},
		{http.MethodPost, "/api/v0/mcp/call-tool", false},
		{http.MethodPost, "/api/v0/future-route", false},
		{http.MethodGet, "/api/v0/write-file", false},
		{http.MethodPost, "/api/v0/processes//signal", false},
		{http.MethodPost, "/api/v0/processes/a/b/signal", false},
	}
	for _, tc := range cases {
		req, err := http.NewRequestWithContext(t.Context(), tc.method, "http://agent"+tc.path, nil)
		require.NoError(t, err)
		require.Equal(t, tc.want, shouldDetachToolCall(req), "%s %s", tc.method, tc.path)
	}
}

func TestWriteDeadlineMiddleware_RealTCP(t *testing.T) {
	t.Parallel()

	ctx := testutil.Context(t, testutil.WaitShort)
	logger := slogtest.Make(t, nil)
	clock := quartz.NewReal()

	const (
		serverWriteTimeout = 80 * time.Millisecond
		handlerDelay       = 200 * time.Millisecond
	)

	var mcpRuns, desktopRuns atomic.Int64
	mcpEntered := make(chan struct{}, 1)
	desktopEntered := make(chan struct{}, 1)
	writeFileEntered := make(chan struct{}, 1)

	mcpRelease := make(chan struct{})
	desktopRelease := make(chan struct{})
	writeFileRelease := make(chan struct{})
	var mcpOnce, desktopOnce, writeOnce sync.Once
	releaseAll := func() {
		mcpOnce.Do(func() { close(mcpRelease) })
		desktopOnce.Do(func() { close(desktopRelease) })
		writeOnce.Do(func() { close(writeFileRelease) })
	}
	t.Cleanup(releaseAll)

	table := agenttoolcall.New(ctx, clock, func(context.Context, uuid.UUID, uuid.UUID) {},
		agenttoolcall.WithDetach(shouldDetachToolCall),
	)

	// Match production ordering in apiHandler: StatusWriterMiddleware wraps rw
	// before writeDeadlineMiddleware, which runs before table.Middleware.
	r := chi.NewRouter()
	r.Use(
		tracing.StatusWriterMiddleware,
		agentchat.Middleware,
		writeDeadlineMiddleware(logger),
		table.Middleware,
	)
	r.Post("/api/v0/mcp/call-tool", func(rw http.ResponseWriter, req *http.Request) {
		mcpRuns.Add(1)
		mcpEntered <- struct{}{}
		<-mcpRelease
		httpapi.Write(req.Context(), rw, http.StatusOK, codersdk.Response{Message: "mcp-ok"})
	})
	r.Post("/api/v0/desktop/action", func(rw http.ResponseWriter, req *http.Request) {
		desktopRuns.Add(1)
		desktopEntered <- struct{}{}
		<-desktopRelease
		httpapi.Write(req.Context(), rw, http.StatusOK, codersdk.Response{Message: "desktop-ok"})
	})
	r.Post("/api/v0/slow-default", func(rw http.ResponseWriter, req *http.Request) {
		time.Sleep(handlerDelay)
		httpapi.Write(req.Context(), rw, http.StatusOK, codersdk.Response{Message: "slow-default"})
	})
	r.Post("/api/v0/write-file", func(rw http.ResponseWriter, req *http.Request) {
		writeFileEntered <- struct{}{}
		<-writeFileRelease
		httpapi.Write(context.WithoutCancel(req.Context()), rw, http.StatusOK, codersdk.Response{Message: "write-done"})
	})
	r.Mount("/api/v0/tool-calls", table.Routes())

	ln, err := (&net.ListenConfig{}).Listen(ctx, "tcp", "127.0.0.1:0")
	require.NoError(t, err)
	srv := &http.Server{
		Handler:           r,
		ReadHeaderTimeout: testutil.WaitShort,
		WriteTimeout:      serverWriteTimeout,
	}
	go func() { _ = srv.Serve(ln) }()
	t.Cleanup(func() {
		releaseAll()
		_ = srv.Close()
		_ = ln.Close()
	})

	baseURL := "http://" + ln.Addr().String()
	client := &http.Client{Timeout: testutil.WaitShort}
	chatID := uuid.New()

	doPost := func(path string, toolCallID uuid.UUID) (*http.Response, error) {
		req, err := http.NewRequestWithContext(ctx, http.MethodPost, baseURL+path, strings.NewReader(`{}`))
		require.NoError(t, err)
		req.Header.Set(workspacesdk.CoderChatIDHeader, chatID.String())
		if toolCallID != uuid.Nil {
			req.Header.Set(workspacesdk.CoderToolCallIDHeader, toolCallID.String())
		}
		return client.Do(req)
	}

	// Verify the short WriteTimeout actually kills routes without an extension.
	//nolint:bodyclose // Error expected when server closes conn on write timeout.
	resp, err := doPost("/api/v0/slow-default", uuid.Nil)
	if err == nil {
		_ = resp.Body.Close()
	}
	require.Error(t, err, "route without deadline extension should fail under short WriteTimeout")

	// MCP call-tool and desktop action exceed serverWriteTimeout on both the first call and an overlapping duplicate.
	for _, tc := range []struct {
		name    string
		path    string
		wantMsg string
		runs    *atomic.Int64
		entered chan struct{}
		release func()
	}{
		{
			name:    "mcp",
			path:    "/api/v0/mcp/call-tool",
			wantMsg: "mcp-ok",
			runs:    &mcpRuns,
			entered: mcpEntered,
			release: func() { mcpOnce.Do(func() { close(mcpRelease) }) },
		},
		{
			name:    "desktop",
			path:    "/api/v0/desktop/action",
			wantMsg: "desktop-ok",
			runs:    &desktopRuns,
			entered: desktopEntered,
			release: func() { desktopOnce.Do(func() { close(desktopRelease) }) },
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			id := uuid.New()
			type result struct {
				status int
				msg    string
				err    error
			}
			firstCh := make(chan result, 1)
			go func() {
				res, err := doPost(tc.path, id)
				if err != nil {
					firstCh <- result{err: err}
					return
				}
				defer res.Body.Close()
				var body codersdk.Response
				err = json.NewDecoder(res.Body).Decode(&body)
				firstCh <- result{status: res.StatusCode, msg: body.Message, err: err}
			}()

			// Wait until the first request is inside the handler, then launch the overlapping retry.
			testutil.RequireReceive(ctx, t, tc.entered)
			retryCh := make(chan result, 1)
			go func() {
				res, err := doPost(tc.path, id)
				if err != nil {
					retryCh <- result{err: err}
					return
				}
				defer res.Body.Close()
				var body codersdk.Response
				err = json.NewDecoder(res.Body).Decode(&body)
				retryCh <- result{status: res.StatusCode, msg: body.Message, err: err}
			}()

			// Hold both requests past serverWriteTimeout before releasing.
			time.Sleep(handlerDelay)
			tc.release()

			for _, ch := range []chan result{firstCh, retryCh} {
				got := testutil.RequireReceive(ctx, t, ch)
				require.NoError(t, got.err)
				require.Equal(t, http.StatusOK, got.status)
				require.Equal(t, tc.wantMsg, got.msg)
			}
			require.EqualValues(t, 1, tc.runs.Load())
		})
	}

	// /api/v0/tool-calls/{id}/cancel waiting on an in-flight call past serverWriteTimeout succeeds.
	t.Run("cancel", func(t *testing.T) {
		id := uuid.New()
		go func() {
			//nolint:bodyclose // Response may fail due to write timeout on write-file; we check cancel.
			res, err := doPost("/api/v0/write-file", id)
			if err == nil {
				_ = res.Body.Close()
			}
		}()
		testutil.RequireReceive(ctx, t, writeFileEntered)

		cancelCh := make(chan workspacesdk.CancelToolCallResponse, 1)
		cancelErrCh := make(chan error, 1)
		go func() {
			res, err := doPost("/api/v0/tool-calls/"+id.String()+"/cancel", uuid.Nil)
			if err != nil {
				cancelErrCh <- err
				return
			}
			defer res.Body.Close()
			require.Equal(t, http.StatusOK, res.StatusCode)
			var cancelResp workspacesdk.CancelToolCallResponse
			if err := json.NewDecoder(res.Body).Decode(&cancelResp); err != nil {
				cancelErrCh <- err
				return
			}
			cancelCh <- cancelResp
		}()

		// Hold write-file past serverWriteTimeout so cancel must rely on its extended deadline.
		time.Sleep(handlerDelay)
		writeOnce.Do(func() { close(writeFileRelease) })

		select {
		case err := <-cancelErrCh:
			require.NoError(t, err)
		case cancelResp := <-cancelCh:
			require.True(t, cancelResp.Received)
			require.Equal(t, http.StatusOK, cancelResp.Status)
		case <-ctx.Done():
			t.Fatal(ctx.Err())
		}
	})
}
