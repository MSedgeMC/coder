package agent

import (
	"context"
	"encoding/json"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/go-chi/chi/v5"
	"github.com/google/uuid"
	"github.com/modelcontextprotocol/go-sdk/mcp"
	"github.com/prometheus/client_golang/prometheus"
	"github.com/spf13/afero"
	"github.com/stretchr/testify/require"

	"cdr.dev/slog/v3/sloggers/slogtest"
	"github.com/coder/coder/v2/agent/agentchat"
	"github.com/coder/coder/v2/agent/agentcontextconfig"
	"github.com/coder/coder/v2/agent/agentexec"
	"github.com/coder/coder/v2/agent/agentfiles"
	"github.com/coder/coder/v2/agent/agentgit"
	"github.com/coder/coder/v2/agent/agentpreview"
	"github.com/coder/coder/v2/agent/agentproc"
	"github.com/coder/coder/v2/agent/agenttoolcall"
	"github.com/coder/coder/v2/agent/usershell"
	"github.com/coder/coder/v2/agent/x/agentacp"
	"github.com/coder/coder/v2/agent/x/agentdesktop"
	"github.com/coder/coder/v2/agent/x/agentmcp"
	"github.com/coder/coder/v2/coderd/httpapi"
	"github.com/coder/coder/v2/coderd/tracing"
	"github.com/coder/coder/v2/codersdk"
	"github.com/coder/coder/v2/codersdk/workspacesdk"
	"github.com/coder/coder/v2/testutil"
	"github.com/coder/quartz"
)

func waitWallDelay(ctx context.Context, d time.Duration) {
	timer := time.NewTimer(d)
	defer timer.Stop()
	select {
	case <-timer.C:
	case <-ctx.Done():
	}
}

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
		waitWallDelay(req.Context(), handlerDelay)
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

	doPost := func(reqCtx context.Context, path string, toolCallID uuid.UUID) (*http.Response, error) {
		req, err := http.NewRequestWithContext(reqCtx, http.MethodPost, baseURL+path, strings.NewReader(`{}`))
		if err != nil {
			return nil, err
		}
		req.Header.Set(workspacesdk.CoderChatIDHeader, chatID.String())
		if toolCallID != uuid.Nil {
			req.Header.Set(workspacesdk.CoderToolCallIDHeader, toolCallID.String())
		}
		return client.Do(req)
	}

	// Verify the short WriteTimeout actually kills routes without an extension.
	//nolint:bodyclose // Error expected when server closes conn on write timeout.
	resp, err := doPost(ctx, "/api/v0/slow-default", uuid.Nil)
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
			t.Parallel()
			subCtx := testutil.Context(t, testutil.WaitShort)
			id := uuid.New()
			type result struct {
				status int
				msg    string
				err    error
			}
			firstCh := make(chan result, 1)
			go func() {
				res, err := doPost(subCtx, tc.path, id)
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
			testutil.RequireReceive(subCtx, t, tc.entered)
			retryCh := make(chan result, 1)
			go func() {
				res, err := doPost(subCtx, tc.path, id)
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
			waitWallDelay(subCtx, handlerDelay)
			tc.release()

			for _, ch := range []chan result{firstCh, retryCh} {
				got := testutil.RequireReceive(subCtx, t, ch)
				require.NoError(t, got.err)
				require.Equal(t, http.StatusOK, got.status)
				require.Equal(t, tc.wantMsg, got.msg)
			}
			require.EqualValues(t, 1, tc.runs.Load())
		})
	}

	// /api/v0/tool-calls/{id}/cancel waiting on an in-flight call past serverWriteTimeout succeeds.
	t.Run("cancel", func(t *testing.T) {
		t.Parallel()
		subCtx := testutil.Context(t, testutil.WaitShort)
		id := uuid.New()
		go func() {
			//nolint:bodyclose // Response may fail due to write timeout on write-file; we check cancel.
			res, err := doPost(subCtx, "/api/v0/write-file", id)
			if err == nil {
				_ = res.Body.Close()
			}
		}()
		testutil.RequireReceive(subCtx, t, writeFileEntered)

		type cancelResult struct {
			status int
			resp   workspacesdk.CancelToolCallResponse
			err    error
		}
		cancelCh := make(chan cancelResult, 1)
		go func() {
			res, err := doPost(subCtx, "/api/v0/tool-calls/"+id.String()+"/cancel", uuid.Nil)
			if err != nil {
				cancelCh <- cancelResult{err: err}
				return
			}
			defer res.Body.Close()
			var cancelResp workspacesdk.CancelToolCallResponse
			err = json.NewDecoder(res.Body).Decode(&cancelResp)
			cancelCh <- cancelResult{status: res.StatusCode, resp: cancelResp, err: err}
		}()

		// Hold write-file past serverWriteTimeout so cancel must rely on its extended deadline.
		waitWallDelay(subCtx, handlerDelay)
		writeOnce.Do(func() { close(writeFileRelease) })

		got := testutil.RequireReceive(subCtx, t, cancelCh)
		require.NoError(t, got.err)
		require.Equal(t, http.StatusOK, got.status)
		require.True(t, got.resp.Received)
		require.Equal(t, http.StatusOK, got.resp.Status)
	})
}

// stubDesktop is a minimal agentdesktop.Desktop for exercising production
// agent.apiHandler wiring over real TCP.
type stubDesktop struct {
	onClick func(ctx context.Context) error
}

func (*stubDesktop) Start(context.Context) (agentdesktop.DisplayConfig, error) {
	return agentdesktop.DisplayConfig{Width: 1280, Height: 720}, nil
}

func (*stubDesktop) VNCConn(context.Context) (net.Conn, error) {
	return nil, agentdesktop.ErrDesktopClosed
}

func (*stubDesktop) Screenshot(context.Context, agentdesktop.ScreenshotOptions) (agentdesktop.ScreenshotResult, error) {
	return agentdesktop.ScreenshotResult{}, nil
}
func (*stubDesktop) Move(context.Context, int, int) error { return nil }
func (s *stubDesktop) Click(ctx context.Context, _, _ int, _ agentdesktop.MouseButton) error {
	if s.onClick != nil {
		return s.onClick(ctx)
	}
	return nil
}

func (*stubDesktop) DoubleClick(context.Context, int, int, agentdesktop.MouseButton) error {
	return nil
}
func (*stubDesktop) ButtonDown(context.Context, agentdesktop.MouseButton) error { return nil }
func (*stubDesktop) ButtonUp(context.Context, agentdesktop.MouseButton) error   { return nil }
func (*stubDesktop) Scroll(context.Context, int, int, int, int) error           { return nil }
func (*stubDesktop) Drag(context.Context, int, int, int, int) error             { return nil }
func (*stubDesktop) KeyPress(context.Context, string) error                     { return nil }
func (*stubDesktop) KeyDown(context.Context, string) error                      { return nil }
func (*stubDesktop) KeyUp(context.Context, string) error                        { return nil }
func (*stubDesktop) Type(context.Context, string) error                         { return nil }
func (*stubDesktop) CursorPosition(context.Context) (x, y int, err error)       { return 0, 0, nil }
func (*stubDesktop) RecordActivity()                                            {}
func (*stubDesktop) StartRecording(context.Context, string) error               { return nil }
func (*stubDesktop) StopRecording(context.Context, string) (*agentdesktop.RecordingArtifact, error) {
	return nil, agentdesktop.ErrUnknownRecording
}
func (*stubDesktop) Close() error { return nil }

// TestAPIHandler_ProductionMiddlewareWiring exercises agent.apiHandler directly
// over a real TCP server with a short WriteTimeout so regressions in production
// middleware ordering, write-deadline coverage, or WithDetach wiring fail here.
func TestAPIHandler_ProductionMiddlewareWiring(t *testing.T) {
	t.Parallel()

	ctx := testutil.Context(t, testutil.WaitLong)
	logger := slogtest.Make(t, nil)
	clock := quartz.NewReal()

	const (
		serverWriteTimeout = 80 * time.Millisecond
		handlerDelay       = 200 * time.Millisecond
	)

	// Start a real streamable HTTP MCP server whose tool waits past serverWriteTimeout.
	mcpSrv := mcp.NewServer(&mcp.Implementation{Name: "slow", Version: "1.0.0"}, nil)
	mcpSrv.AddTool(&mcp.Tool{
		Name:        "slow",
		InputSchema: map[string]any{"type": "object"},
	}, func(toolCtx context.Context, _ *mcp.CallToolRequest) (*mcp.CallToolResult, error) {
		waitWallDelay(toolCtx, handlerDelay)
		if err := toolCtx.Err(); err != nil {
			return nil, err
		}
		return &mcp.CallToolResult{
			Content: []mcp.Content{&mcp.TextContent{Text: "mcp-slow-ok"}},
		}, nil
	})
	mcpHTTP := httptest.NewServer(mcp.NewStreamableHTTPHandler(func(*http.Request) *mcp.Server { return mcpSrv }, nil))
	t.Cleanup(mcpHTTP.Close)

	mcpCfgPath := filepath.Join(t.TempDir(), "mcp.json")
	cfgBytes, err := json.Marshal(map[string]any{
		"mcpServers": map[string]any{
			"slow": map[string]any{
				"type": "http",
				"url":  mcpHTTP.URL,
			},
		},
	})
	require.NoError(t, err)
	require.NoError(t, os.WriteFile(mcpCfgPath, cfgBytes, 0o600))

	mcpMgr := agentmcp.NewManager(ctx, logger.Named("mcp"), agentexec.DefaultExecer, nil, nil, nil, nil)
	t.Cleanup(func() { _ = mcpMgr.Close() })
	require.NoError(t, mcpMgr.Reload(ctx, []string{mcpCfgPath}))

	desktopEntered := make(chan struct{}, 4)
	desktopCtxErr := make(chan error, 2)
	desktopMode := atomic.Int32{} // 0: wait handlerDelay & succeed; 1: block until ctx.Done(); 2: wait handlerDelay ignoring cancel
	desktop := &stubDesktop{
		onClick: func(clickCtx context.Context) error {
			desktopEntered <- struct{}{}
			switch desktopMode.Load() {
			case 1:
				<-clickCtx.Done()
				desktopCtxErr <- clickCtx.Err()
				return clickCtx.Err()
			case 2:
				waitWallDelay(ctx, handlerDelay)
				return nil
			default:
				waitWallDelay(clickCtx, handlerDelay)
				return clickCtx.Err()
			}
		},
	}

	fs := afero.NewMemMapFs()
	pathStore := agentgit.NewPathStore()
	procAPI := agentproc.NewAPI(logger.Named("processes"), agentexec.DefaultExecer, fs, pathStore, nil, nil, nil)
	acpMgr := agentacp.NewManager(ctx, agentacp.Options{
		Logger:     logger.Named("acp"),
		Clock:      clock,
		Execer:     agentexec.DefaultExecer,
		Filesystem: fs,
	})
	t.Cleanup(func() { _ = acpMgr.Close() })

	a := &agent{
		logger:             logger,
		clock:              clock,
		prometheusRegistry: prometheus.NewRegistry(),
		filesAPI:           agentfiles.NewAPI(logger.Named("files"), fs, pathStore),
		gitAPI:             agentgit.NewAPI(logger.Named("git"), pathStore),
		processAPI:         procAPI,
		previewAPI:         agentpreview.NewAPI(),
		toolCalls:          newAgentToolCalls(ctx, clock, procAPI.CancelToolCall),
		desktopAPI:         agentdesktop.NewAPI(logger.Named("desktop"), desktop, clock),
		mcpManager:         mcpMgr,
		mcpAPI:             agentmcp.NewAPI(mcpMgr),
		acpManager:         acpMgr,
		acpAPI:             agentacp.NewAPI(acpMgr),
		contextConfigAPI:   agentcontextconfig.NewAPI(nil, agentcontextconfig.Config{}),
	}

	upgrader := &httpUpgrader{}
	srv := httptest.NewUnstartedServer(a.apiHandler(upgrader))
	srv.Config.ReadHeaderTimeout = testutil.WaitShort
	srv.Config.WriteTimeout = serverWriteTimeout
	srv.Start()
	t.Cleanup(srv.Close)

	client := &http.Client{Timeout: testutil.WaitShort}
	chatID := uuid.New()

	// 1. Real /api/v0/mcp/call-tool exceeds serverWriteTimeout and succeeds via writeDeadlineMiddleware.
	mcpBody, err := json.Marshal(workspacesdk.CallMCPToolRequest{ToolName: "slow__slow"})
	require.NoError(t, err)
	mcpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, srv.URL+"/api/v0/mcp/call-tool", strings.NewReader(string(mcpBody)))
	require.NoError(t, err)
	mcpReq.Header.Set("Content-Type", "application/json")
	mcpReq.Header.Set(workspacesdk.CoderChatIDHeader, chatID.String())
	mcpReq.Header.Set(workspacesdk.CoderToolCallIDHeader, uuid.NewString())
	mcpRes, err := client.Do(mcpReq)
	require.NoError(t, err)
	defer mcpRes.Body.Close()
	require.Equal(t, http.StatusOK, mcpRes.StatusCode)
	var mcpResp workspacesdk.CallMCPToolResponse
	require.NoError(t, json.NewDecoder(mcpRes.Body).Decode(&mcpResp))
	require.Len(t, mcpResp.Content, 1)
	require.Equal(t, "mcp-slow-ok", mcpResp.Content[0].Text)

	// 2. Real /api/v0/desktop/action exceeds serverWriteTimeout and succeeds via writeDeadlineMiddleware.
	clickBody := `{"action":"left_click","coordinate":[10,20]}`
	desktopReq, err := http.NewRequestWithContext(ctx, http.MethodPost, srv.URL+"/api/v0/desktop/action", strings.NewReader(clickBody))
	require.NoError(t, err)
	desktopReq.Header.Set("Content-Type", "application/json")
	desktopReq.Header.Set(workspacesdk.CoderChatIDHeader, chatID.String())
	desktopReq.Header.Set(workspacesdk.CoderToolCallIDHeader, uuid.NewString())
	desktopRes, err := client.Do(desktopReq)
	require.NoError(t, err)
	defer desktopRes.Body.Close()
	require.Equal(t, http.StatusOK, desktopRes.StatusCode)
	testutil.RequireReceive(ctx, t, desktopEntered)

	// 3. Real /api/v0/desktop/action is NOT detached: canceling caller #1 cancels Click immediately.
	desktopMode.Store(1)
	cancelCtx, cancelDesktop := context.WithCancel(ctx)
	desktopErrCh := make(chan error, 1)
	go func() {
		req, reqErr := http.NewRequestWithContext(cancelCtx, http.MethodPost, srv.URL+"/api/v0/desktop/action", strings.NewReader(clickBody))
		if reqErr != nil {
			desktopErrCh <- reqErr
			return
		}
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set(workspacesdk.CoderChatIDHeader, chatID.String())
		req.Header.Set(workspacesdk.CoderToolCallIDHeader, uuid.NewString())
		//nolint:bodyclose // Request is canceled before response arrives.
		res, doErr := client.Do(req)
		if res != nil {
			_ = res.Body.Close()
		}
		desktopErrCh <- doErr
	}()
	testutil.RequireReceive(ctx, t, desktopEntered)
	cancelDesktop()
	require.ErrorIs(t, testutil.RequireReceive(ctx, t, desktopCtxErr), context.Canceled)
	require.Error(t, testutil.RequireReceive(ctx, t, desktopErrCh))

	// 4. Real /api/v0/tool-calls/{id}/cancel extends write deadline when waiting on an in-flight call.
	// Use a desktop click that ignores ctx.Done() until handlerDelay passes so
	// cancel must genuinely block longer than serverWriteTimeout.
	desktopMode.Store(2)
	cancelTargetID := uuid.New()
	inFlightDone := make(chan error, 1)
	go func() {
		req, reqErr := http.NewRequestWithContext(ctx, http.MethodPost, srv.URL+"/api/v0/desktop/action", strings.NewReader(clickBody))
		if reqErr != nil {
			inFlightDone <- reqErr
			return
		}
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set(workspacesdk.CoderChatIDHeader, chatID.String())
		req.Header.Set(workspacesdk.CoderToolCallIDHeader, cancelTargetID.String())
		//nolint:bodyclose // Closed immediately below.
		res, doErr := client.Do(req)
		if res != nil {
			_ = res.Body.Close()
		}
		inFlightDone <- doErr
	}()
	testutil.RequireReceive(ctx, t, desktopEntered)
	cancelReq, err := http.NewRequestWithContext(ctx, http.MethodPost, srv.URL+"/api/v0/tool-calls/"+cancelTargetID.String()+"/cancel", nil)
	require.NoError(t, err)
	cancelReq.Header.Set(workspacesdk.CoderChatIDHeader, chatID.String())
	cancelRes, err := client.Do(cancelReq)
	require.NoError(t, err)
	defer cancelRes.Body.Close()
	require.Equal(t, http.StatusOK, cancelRes.StatusCode)
	require.NoError(t, testutil.RequireReceive(ctx, t, inFlightDone))

	// 5. Real /api/v0/acp/sessions IS detached: ACP checks r.Context().Err(),
	// so if newAgentToolCalls failed to detach /api/v0/acp/sessions, canceling
	// caller #1 while UpdateEnv is blocked would cancel Create and cache a 409
	// indeterminate response instead of ACP's real 503 Unavailable.
	acpHome := t.TempDir()
	acpWorkDir := t.TempDir()
	acpFS := afero.NewOsFs()
	require.NoError(t, os.MkdirAll(filepath.Join(acpHome, ".coder", "acp"), 0o750))
	require.NoError(t, os.WriteFile(
		filepath.Join(acpHome, ".coder", "acp", "test-harness.json"),
		[]byte(`{"command":"false"}`),
		0o600,
	))

	var acpBlockUpdate atomic.Bool
	acpEntered := make(chan struct{}, 1)
	acpRelease := make(chan struct{})
	var acpReleaseOnce sync.Once
	releaseACP := func() { acpReleaseOnce.Do(func() { close(acpRelease) }) }
	t.Cleanup(releaseACP)

	acpDetachMgr := agentacp.NewManager(ctx, agentacp.Options{
		Logger:     logger.Named("acp-detach"),
		Clock:      clock,
		Execer:     agentexec.DefaultExecer,
		Filesystem: acpFS,
		EnvInfo:    staticEnvInfo{homeDir: acpHome},
		WorkingDir: func() string { return acpWorkDir },
		UpdateEnv: func(env []string) ([]string, error) {
			if acpBlockUpdate.Load() {
				acpEntered <- struct{}{}
				<-acpRelease
			}
			return env, nil
		},
	})
	t.Cleanup(func() { _ = acpDetachMgr.Close() })
	require.NoError(t, acpDetachMgr.Reload(ctx))
	acpBlockUpdate.Store(true)

	a.acpManager = acpDetachMgr
	a.acpAPI = agentacp.NewAPI(acpDetachMgr)

	acpSrv := httptest.NewUnstartedServer(a.apiHandler(upgrader))
	acpSrv.Config.ReadHeaderTimeout = testutil.WaitShort
	acpSrv.Config.WriteTimeout = serverWriteTimeout
	acpSrv.Start()
	t.Cleanup(acpSrv.Close)

	acpToolID := uuid.New()
	acpPayload, err := json.Marshal(workspacesdk.ACPCreateSessionRequest{
		HarnessSlug:      "test-harness",
		WorkingDirectory: acpWorkDir,
	})
	require.NoError(t, err)
	acpCancelCtx, cancelACP := context.WithCancel(ctx)
	acpDone := make(chan error, 1)
	go func() {
		req, reqErr := http.NewRequestWithContext(acpCancelCtx, http.MethodPost, acpSrv.URL+"/api/v0/acp/sessions", strings.NewReader(string(acpPayload)))
		if reqErr != nil {
			acpDone <- reqErr
			return
		}
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set(workspacesdk.CoderChatIDHeader, chatID.String())
		req.Header.Set(workspacesdk.CoderToolCallIDHeader, acpToolID.String())
		//nolint:bodyclose // Request is canceled before response arrives.
		res, doErr := client.Do(req)
		if res != nil {
			_ = res.Body.Close()
		}
		acpDone <- doErr
	}()
	testutil.RequireReceive(ctx, t, acpEntered)
	cancelACP()
	require.Error(t, testutil.RequireReceive(ctx, t, acpDone))
	releaseACP()

	// Retry with the same tool call ID receives ACP's real 503 Service Unavailable
	// (harness command exited) rather than 409 interrupted, proving Create ran to
	// completion on a detached context.
	retryReq, err := http.NewRequestWithContext(ctx, http.MethodPost, acpSrv.URL+"/api/v0/acp/sessions", strings.NewReader(string(acpPayload)))
	require.NoError(t, err)
	retryReq.Header.Set("Content-Type", "application/json")
	retryReq.Header.Set(workspacesdk.CoderChatIDHeader, chatID.String())
	retryReq.Header.Set(workspacesdk.CoderToolCallIDHeader, acpToolID.String())
	retryRes, err := client.Do(retryReq)
	require.NoError(t, err)
	defer retryRes.Body.Close()
	require.Equal(t, http.StatusServiceUnavailable, retryRes.StatusCode)
}

type staticEnvInfo struct {
	usershell.SystemEnvInfo
	homeDir string
}

var _ usershell.EnvInfoer = staticEnvInfo{}

func (s staticEnvInfo) HomeDir() (string, error) { return s.homeDir, nil }
