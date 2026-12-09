package agent

import (
	"context"
	"encoding/json"
	"net"
	"net/http"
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
	"github.com/coder/coder/v2/testutil"
	"github.com/coder/quartz"
)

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
	writeFileEntered := make(chan struct{}, 1)
	table := agenttoolcall.New(ctx, clock, func(context.Context, uuid.UUID, uuid.UUID) {})

	r := chi.NewRouter()
	r.Use(
		agentchat.Middleware,
		writeDeadlineMiddleware(logger),
		table.Middleware,
	)
	r.Post("/api/v0/mcp/call-tool", func(rw http.ResponseWriter, req *http.Request) {
		mcpRuns.Add(1)
		time.Sleep(handlerDelay)
		httpapi.Write(req.Context(), rw, http.StatusOK, codersdk.Response{Message: "mcp-ok"})
	})
	r.Post("/api/v0/desktop/action", func(rw http.ResponseWriter, req *http.Request) {
		desktopRuns.Add(1)
		time.Sleep(handlerDelay)
		httpapi.Write(req.Context(), rw, http.StatusOK, codersdk.Response{Message: "desktop-ok"})
	})
	r.Post("/api/v0/slow-default", func(rw http.ResponseWriter, req *http.Request) {
		time.Sleep(handlerDelay)
		httpapi.Write(req.Context(), rw, http.StatusOK, codersdk.Response{Message: "slow-default"})
	})
	r.Post("/api/v0/write-file", func(rw http.ResponseWriter, req *http.Request) {
		writeFileEntered <- struct{}{}
		time.Sleep(handlerDelay)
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

	// MCP call-tool and desktop action exceed serverWriteTimeout on both first call and concurrent retry.
	for _, tc := range []struct {
		name    string
		path    string
		wantMsg string
		runs    *atomic.Int64
	}{
		{name: "mcp", path: "/api/v0/mcp/call-tool", wantMsg: "mcp-ok", runs: &mcpRuns},
		{name: "desktop", path: "/api/v0/desktop/action", wantMsg: "desktop-ok", runs: &desktopRuns},
	} {
		t.Run(tc.name, func(t *testing.T) {
			id := uuid.New()
			type result struct {
				status int
				msg    string
				err    error
			}
			ch := make(chan result, 2)
			for range 2 {
				go func() {
					res, err := doPost(tc.path, id)
					if err != nil {
						ch <- result{err: err}
						return
					}
					defer res.Body.Close()
					var body codersdk.Response
					err = json.NewDecoder(res.Body).Decode(&body)
					ch <- result{status: res.StatusCode, msg: body.Message, err: err}
				}()
			}
			for range 2 {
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
		res, err := doPost("/api/v0/tool-calls/"+id.String()+"/cancel", uuid.Nil)
		require.NoError(t, err)
		defer res.Body.Close()
		require.Equal(t, http.StatusOK, res.StatusCode)
		var cancelResp workspacesdk.CancelToolCallResponse
		require.NoError(t, json.NewDecoder(res.Body).Decode(&cancelResp))
		require.True(t, cancelResp.Received)
		require.Equal(t, http.StatusOK, cancelResp.Status)
	})
}
