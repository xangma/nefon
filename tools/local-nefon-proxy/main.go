package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"log"
	"net/http"
	"net/http/httputil"
	"net/url"
	"os"
	"os/exec"
	"os/signal"
	"strings"
	"sync"
	"syscall"
	"time"
)

type stringList []string

func (s *stringList) String() string {
	return strings.Join(*s, ",")
}

func (s *stringList) Set(val string) error {
	*s = append(*s, val)
	return nil
}

type nefonState int

const (
	stateUnloaded nefonState = iota
	stateStarting
	stateLoaded
	stateStopping
)

func (s nefonState) String() string {
	switch s {
	case stateStarting:
		return "starting"
	case stateLoaded:
		return "loaded"
	case stateStopping:
		return "stopping"
	default:
		return "unloaded"
	}
}

type config struct {
	ListenAddr     string
	LlamaURL       string
	NefonURL       string
	NefonBin       string
	NefonArgs      []string
	NefonWorkdir   string
	NefonLogPath   string
	NefonModelID   string
	NefonAliases   []string
	CPUOnlyModels  []string
	IdleTimeout    time.Duration
	StartupTimeout time.Duration
	StopDrainWait  time.Duration
}

type childProcess interface {
	Wait() error
	Stop()
}

type execChild struct {
	cmd    *exec.Cmd
	logf   *os.File
	waitCh chan error
	once   sync.Once
	err    error
}

func (c *execChild) Wait() error {
	err := <-c.waitCh
	c.once.Do(func() {
		c.err = err
		if c.logf != nil {
			_ = c.logf.Close()
		}
	})
	return c.err
}

func (c *execChild) Stop() {
	stopChildProcess(c.cmd, c.waitCh)
	if c.logf != nil {
		_ = c.logf.Close()
	}
}

type processStarter func(ctx context.Context, cfg config) (childProcess, error)

func defaultProcessStarter(_ context.Context, cfg config) (childProcess, error) {
	if cfg.NefonBin == "" {
		return nil, errors.New("nefon binary path is empty")
	}
	cmd := exec.Command(cfg.NefonBin, cfg.NefonArgs...)
	if cfg.NefonWorkdir != "" {
		cmd.Dir = cfg.NefonWorkdir
	}
	configureChildProcess(cmd)
	var logf *os.File
	if cfg.NefonLogPath != "" {
		f, err := os.OpenFile(cfg.NefonLogPath, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
		if err != nil {
			return nil, fmt.Errorf("open nefon log: %w", err)
		}
		logf = f
		cmd.Stdout = f
		cmd.Stderr = f
	} else {
		cmd.Stdout = os.Stdout
		cmd.Stderr = os.Stderr
	}
	if err := cmd.Start(); err != nil {
		if logf != nil {
			_ = logf.Close()
		}
		return nil, err
	}
	assignChildOnStart(cmd)
	waitCh := make(chan error, 1)
	go func() {
		waitCh <- cmd.Wait()
		close(waitCh)
	}()
	return &execChild{cmd: cmd, logf: logf, waitCh: waitCh}, nil
}

type proxyServer struct {
	cfg           config
	llamaURL      *url.URL
	nefonURL      *url.URL
	llamaProxy    *httputil.ReverseProxy
	nefonProxy    *httputil.ReverseProxy
	httpClient    *http.Client
	startChild    processStarter
	createdAtUnix int64

	nefonSet   map[string]struct{}
	cpuOnlySet map[string]struct{}

	mu         sync.Mutex
	state      nefonState
	child      childProcess
	inFlight   int
	lastUsed   time.Time
	startDone  chan struct{}
	startErr   error
	stopDone   chan struct{}
	idleNotify chan struct{}
}

func newProxyServer(cfg config, starter processStarter) (*proxyServer, error) {
	llamaU, err := url.Parse(cfg.LlamaURL)
	if err != nil {
		return nil, fmt.Errorf("parse llama-url: %w", err)
	}
	nefonU, err := url.Parse(cfg.NefonURL)
	if err != nil {
		return nil, fmt.Errorf("parse nefon-url: %w", err)
	}
	if starter == nil {
		starter = defaultProcessStarter
	}
	nefonSet := make(map[string]struct{})
	if cfg.NefonModelID != "" {
		nefonSet[cfg.NefonModelID] = struct{}{}
	}
	for _, a := range cfg.NefonAliases {
		a = strings.TrimSpace(a)
		if a != "" {
			nefonSet[a] = struct{}{}
		}
	}
	cpuSet := make(map[string]struct{})
	for _, m := range cfg.CPUOnlyModels {
		m = strings.TrimSpace(m)
		if m != "" {
			cpuSet[m] = struct{}{}
		}
	}

	lp := httputil.NewSingleHostReverseProxy(llamaU)
	lp.FlushInterval = -1
	np := httputil.NewSingleHostReverseProxy(nefonU)
	np.FlushInterval = -1

	s := &proxyServer{
		cfg:           cfg,
		llamaURL:      llamaU,
		nefonURL:      nefonU,
		llamaProxy:    lp,
		nefonProxy:    np,
		httpClient:    &http.Client{Timeout: 5 * time.Second},
		startChild:    starter,
		createdAtUnix: time.Now().Unix(),
		nefonSet:      nefonSet,
		cpuOnlySet:    cpuSet,
		idleNotify:    make(chan struct{}, 1),
	}
	lp.ErrorHandler = func(w http.ResponseWriter, r *http.Request, err error) {
		writeJSONError(w, http.StatusBadGateway, fmt.Sprintf("upstream llama-router error: %v", err))
	}
	np.ErrorHandler = func(w http.ResponseWriter, r *http.Request, err error) {
		writeJSONError(w, http.StatusBadGateway, fmt.Sprintf("upstream nefon error: %v", err))
	}
	return s, nil
}

func (s *proxyServer) isNefonModel(model string) bool {
	model = strings.TrimSpace(model)
	if model == "" {
		_, ok := s.nefonSet["default"]
		return ok
	}
	_, ok := s.nefonSet[model]
	return ok
}

func (s *proxyServer) isCPUOnlyModel(model string) bool {
	model = strings.TrimSpace(model)
	if model == "" {
		return false
	}
	_, ok := s.cpuOnlySet[model]
	return ok
}

func (s *proxyServer) unloadLlamaGPUModels(ctx context.Context) error {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, strings.TrimRight(s.cfg.LlamaURL, "/")+"/v1/models", nil)
	if err != nil {
		return err
	}
	resp, err := s.httpClient.Do(req)
	if err != nil {
		// llama-router may be temporarily restarting or unused; log and proceed.
		log.Printf("warning: failed to list llama-router models before starting nefon: %v", err)
		return nil
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil
	}
	var payload struct {
		Data []struct {
			ID     string `json:"id"`
			Status struct {
				Value string `json:"value"`
			} `json:"status"`
		} `json:"data"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&payload); err != nil {
		return nil
	}
	for _, m := range payload.Data {
		if m.Status.Value == "unloaded" || m.Status.Value == "" {
			continue
		}
		if s.isCPUOnlyModel(m.ID) {
			continue
		}
		body, _ := json.Marshal(map[string]string{"model": m.ID})
		ureq, err := http.NewRequestWithContext(ctx, http.MethodPost, strings.TrimRight(s.cfg.LlamaURL, "/")+"/models/unload", bytes.NewReader(body))
		if err != nil {
			continue
		}
		ureq.Header.Set("Content-Type", "application/json")
		uresp, uerr := s.httpClient.Do(ureq)
		if uerr != nil {
			log.Printf("warning: unload %s on llama-router failed: %v", m.ID, uerr)
			continue
		}
		_ = uresp.Body.Close()
		log.Printf("unloaded llama-router GPU model %q before starting nefon", m.ID)
	}
	return nil
}

func (s *proxyServer) waitNefonHealth(ctx context.Context, exited <-chan error) error {
	healthURL := strings.TrimRight(s.cfg.NefonURL, "/") + "/health"
	ticker := time.NewTicker(250 * time.Millisecond)
	defer ticker.Stop()

	for {
		select {
		case err, ok := <-exited:
			if !ok {
				err = errors.New("nefon exited unexpectedly during startup")
			}
			return fmt.Errorf("nefon exited during startup: %v", err)
		case <-ctx.Done():
			return ctx.Err()
		case <-ticker.C:
			hctx, cancel := context.WithTimeout(ctx, 2*time.Second)
			req, err := http.NewRequestWithContext(hctx, http.MethodGet, healthURL, nil)
			if err != nil {
				cancel()
				continue
			}
			resp, err := s.httpClient.Do(req)
			cancel()
			if err == nil {
				_ = resp.Body.Close()
				if resp.StatusCode == http.StatusOK {
					return nil
				}
			}
		}
	}
}

func (s *proxyServer) acquireNefonSlot(ctx context.Context) (func(), error) {
	for {
		s.mu.Lock()
		switch s.state {
		case stateLoaded:
			s.inFlight++
			s.lastUsed = time.Now()
			s.mu.Unlock()
			return s.releaseNefonSlot, nil

		case stateStarting:
			ch := s.startDone
			s.mu.Unlock()
			select {
			case <-ch:
				continue
			case <-ctx.Done():
				return nil, ctx.Err()
			}

		case stateStopping:
			ch := s.stopDone
			s.mu.Unlock()
			select {
			case <-ch:
				continue
			case <-ctx.Done():
				return nil, ctx.Err()
			}

		case stateUnloaded:
			s.state = stateStarting
			startDone := make(chan struct{})
			s.startDone = startDone
			s.startErr = nil
			s.mu.Unlock()

			startCtx, cancel := context.WithTimeout(ctx, s.cfg.StartupTimeout)
			_ = s.unloadLlamaGPUModels(startCtx)
			child, err := s.startChild(startCtx, s.cfg)
			var exited chan error
			if err == nil {
				exited = make(chan error, 1)
				go func() {
					werr := child.Wait()
					exited <- werr
					close(exited)
					s.handleChildUnexpectedExit(child, werr)
				}()
				err = s.waitNefonHealth(startCtx, exited)
				if err != nil {
					child.Stop()
				}
			}
			cancel()

			s.mu.Lock()
			if err != nil {
				s.state = stateUnloaded
				s.child = nil
				s.startErr = err
				close(startDone)
				s.mu.Unlock()
				return nil, err
			}
			s.state = stateLoaded
			s.child = child
			s.inFlight++
			s.lastUsed = time.Now()
			close(startDone)
			s.mu.Unlock()
			return s.releaseNefonSlot, nil
		}
	}
}

func (s *proxyServer) releaseNefonSlot() {
	s.mu.Lock()
	if s.inFlight > 0 {
		s.inFlight--
	}
	s.lastUsed = time.Now()
	if s.inFlight == 0 {
		select {
		case s.idleNotify <- struct{}{}:
		default:
		}
	}
	s.mu.Unlock()
}

func (s *proxyServer) handleChildUnexpectedExit(child childProcess, err error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.child == child && s.state == stateLoaded {
		log.Printf("nefon process exited unexpectedly: %v", err)
		s.state = stateUnloaded
		s.child = nil
	}
}

func (s *proxyServer) stopNefon(ctx context.Context, reason string) error {
	for {
		s.mu.Lock()
		switch s.state {
		case stateUnloaded:
			s.mu.Unlock()
			return nil
		case stateStarting:
			ch := s.startDone
			s.mu.Unlock()
			select {
			case <-ch:
				continue
			case <-ctx.Done():
				return ctx.Err()
			}
		case stateStopping:
			ch := s.stopDone
			s.mu.Unlock()
			select {
			case <-ch:
				continue
			case <-ctx.Done():
				return ctx.Err()
			}
		case stateLoaded:
			s.state = stateStopping
			stopDone := make(chan struct{})
			s.stopDone = stopDone
			child := s.child
			s.mu.Unlock()

			drainCtx, cancel := context.WithTimeout(ctx, s.cfg.StopDrainWait)
			for {
				s.mu.Lock()
				busy := s.inFlight
				s.mu.Unlock()
				if busy == 0 {
					break
				}
				select {
				case <-s.idleNotify:
				case <-drainCtx.Done():
					cancel()
					s.mu.Lock()
					if s.state == stateStopping {
						s.state = stateLoaded
					}
					close(stopDone)
					s.mu.Unlock()
					return fmt.Errorf("timeout waiting for %d in-flight nefon requests to finish", busy)
				case <-time.After(100 * time.Millisecond):
				}
			}
			cancel()

			log.Printf("stopping nefon (%s)", reason)
			if child != nil {
				child.Stop()
			}

			s.mu.Lock()
			s.state = stateUnloaded
			s.child = nil
			close(stopDone)
			s.mu.Unlock()
			return nil
		}
	}
}

func (s *proxyServer) runIdleReaper(stopCh <-chan struct{}) {
	if s.cfg.IdleTimeout <= 0 {
		return
	}
	ticker := time.NewTicker(15 * time.Second)
	defer ticker.Stop()
	for {
		select {
		case <-stopCh:
			return
		case <-ticker.C:
			s.mu.Lock()
			shouldStop := s.state == stateLoaded && s.inFlight == 0 && time.Since(s.lastUsed) >= s.cfg.IdleTimeout
			s.mu.Unlock()
			if shouldStop {
				ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
				_ = s.stopNefon(ctx, fmt.Sprintf("idle timeout %s", s.cfg.IdleTimeout))
				cancel()
			}
		}
	}
}

func (s *proxyServer) nefonStatusString() string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.state.String()
}

func (s *proxyServer) handleHealth(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}
	s.mu.Lock()
	st := s.state.String()
	inf := s.inFlight
	s.mu.Unlock()

	llamaOK := false
	ctx, cancel := context.WithTimeout(r.Context(), 2*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, strings.TrimRight(s.cfg.LlamaURL, "/")+"/health", nil)
	if err == nil {
		resp, derr := s.httpClient.Do(req)
		if derr == nil {
			_ = resp.Body.Close()
			llamaOK = resp.StatusCode == http.StatusOK
		}
	}

	writeJSON(w, http.StatusOK, map[string]any{
		"status": "ok",
		"nefon": map[string]any{
			"state":     st,
			"in_flight": inf,
			"model_id":  s.cfg.NefonModelID,
			"aliases":   s.cfg.NefonAliases,
		},
		"llama_router": map[string]any{
			"reachable": llamaOK,
		},
	})
}

func (s *proxyServer) handleModels(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}
	ctx, cancel := context.WithTimeout(r.Context(), 5*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, strings.TrimRight(s.cfg.LlamaURL, "/")+r.URL.Path, nil)
	if err != nil {
		writeJSONError(w, http.StatusInternalServerError, err.Error())
		return
	}

	var merged []map[string]any
	resp, err := s.httpClient.Do(req)
	if err == nil {
		defer resp.Body.Close()
		var upstream struct {
			Data []map[string]any `json:"data"`
		}
		if resp.StatusCode == http.StatusOK && json.NewDecoder(resp.Body).Decode(&upstream) == nil {
			for _, item := range upstream.Data {
				id, _ := item["id"].(string)
				if _, isNefon := s.nefonSet[id]; isNefon {
					continue
				}
				merged = append(merged, item)
			}
		}
	}

	st := "unloaded"
	if s.nefonStatusString() == "loaded" {
		st = "loaded"
	}
	merged = append(merged, map[string]any{
		"id":       s.cfg.NefonModelID,
		"aliases":  s.cfg.NefonAliases,
		"tags":     []string{},
		"object":   "model",
		"owned_by": "nefon",
		"created":  s.createdAtUnix,
		"status": map[string]any{
			"value": st,
		},
	})

	writeJSON(w, http.StatusOK, map[string]any{
		"object": "list",
		"data":   merged,
	})
}

func readBodyLimited(r *http.Request, limit int64) ([]byte, error) {
	defer r.Body.Close()
	data, err := io.ReadAll(io.LimitReader(r.Body, limit+1))
	if err != nil {
		return nil, err
	}
	if int64(len(data)) > limit {
		return nil, errors.New("request body too large")
	}
	return data, nil
}

func extractModelName(body []byte) string {
	var parsed struct {
		Model string `json:"model"`
	}
	if len(body) == 0 {
		return ""
	}
	_ = json.Unmarshal(body, &parsed)
	return strings.TrimSpace(parsed.Model)
}

func cloneRequestWithBody(r *http.Request, body []byte) *http.Request {
	req := r.Clone(r.Context())
	req.Body = io.NopCloser(bytes.NewReader(body))
	req.ContentLength = int64(len(body))
	req.GetBody = func() (io.ReadCloser, error) {
		return io.NopCloser(bytes.NewReader(body)), nil
	}
	return req
}

func (s *proxyServer) handleModelControl(w http.ResponseWriter, r *http.Request, load bool) {
	if r.Method != http.MethodPost {
		writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}
	body, err := readBodyLimited(r, 1<<20)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, err.Error())
		return
	}
	model := extractModelName(body)
	if model != "" && s.isNefonModel(model) {
		if load {
			release, err := s.acquireNefonSlot(r.Context())
			if err != nil {
				writeJSONError(w, http.StatusServiceUnavailable, fmt.Sprintf("failed to load nefon: %v", err))
				return
			}
			release()
			writeJSON(w, http.StatusOK, map[string]any{"success": true, "model": model})
			return
		}
		if err := s.stopNefon(r.Context(), "explicit /models/unload"); err != nil {
			writeJSONError(w, http.StatusConflict, err.Error())
			return
		}
		writeJSON(w, http.StatusOK, map[string]any{"success": true, "model": model})
		return
	}

	if load && !s.isCPUOnlyModel(model) {
		if err := s.stopNefon(r.Context(), "llama-router /models/load "+model); err != nil {
			writeJSONError(w, http.StatusConflict, err.Error())
			return
		}
	}
	s.llamaProxy.ServeHTTP(w, cloneRequestWithBody(r, body))
}

func (s *proxyServer) handleInference(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}
	body, err := readBodyLimited(r, 64<<20)
	if err != nil {
		writeJSONError(w, http.StatusBadRequest, err.Error())
		return
	}
	model := extractModelName(body)
	if s.isNefonModel(model) {
		release, err := s.acquireNefonSlot(r.Context())
		if err != nil {
			writeJSONError(w, http.StatusServiceUnavailable, fmt.Sprintf("nefon unavailable: %v", err))
			return
		}
		defer release()
		s.nefonProxy.ServeHTTP(w, cloneRequestWithBody(r, body))
		return
	}

	if !s.isCPUOnlyModel(model) {
		if err := s.stopNefon(r.Context(), "llama-router request for "+model); err != nil {
			writeJSONError(w, http.StatusConflict, err.Error())
			return
		}
	}
	s.llamaProxy.ServeHTTP(w, cloneRequestWithBody(r, body))
}

func (s *proxyServer) handleAnthropicMessages(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}
	release, err := s.acquireNefonSlot(r.Context())
	if err != nil {
		writeJSONError(w, http.StatusServiceUnavailable, fmt.Sprintf("nefon unavailable: %v", err))
		return
	}
	defer release()
	s.nefonProxy.ServeHTTP(w, r)
}

func (s *proxyServer) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	switch r.URL.Path {
	case "/health":
		s.handleHealth(w, r)
	case "/v1/models", "/models":
		s.handleModels(w, r)
	case "/models/load":
		s.handleModelControl(w, r, true)
	case "/models/unload":
		s.handleModelControl(w, r, false)
	case "/v1/chat/completions", "/v1/completions", "/v1/embeddings":
		s.handleInference(w, r)
	case "/v1/messages", "/v1/messages/count_tokens":
		s.handleAnthropicMessages(w, r)
	default:
		s.llamaProxy.ServeHTTP(w, r)
	}
}

func writeJSON(w http.ResponseWriter, code int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	_ = json.NewEncoder(w).Encode(v)
}

func writeJSONError(w http.ResponseWriter, code int, msg string) {
	writeJSON(w, code, map[string]any{
		"error": map[string]any{
			"message": msg,
			"type":    "proxy_error",
		},
	})
}

func main() {
	var cfg config
	var nefonArgs stringList
	var nefonArgsJSON string
	var aliasesCSV string
	var cpuOnlyCSV string

	flag.StringVar(&cfg.ListenAddr, "listen", "127.0.0.1:8001", "HTTP listen address")
	flag.StringVar(&cfg.LlamaURL, "llama-url", "http://127.0.0.1:8011", "Upstream llama-router URL")
	flag.StringVar(&cfg.NefonURL, "nefon-url", "http://127.0.0.1:8012", "Upstream nefon-serve URL")
	flag.StringVar(&cfg.NefonBin, "nefon-bin", "", "Path to nefon-serve executable")
	flag.Var(&nefonArgs, "nefon-arg", "Argument passed to nefon-serve (repeatable)")
	flag.StringVar(&nefonArgsJSON, "nefon-args-json", "", "JSON array of arguments passed to nefon-serve")
	flag.StringVar(&cfg.NefonWorkdir, "nefon-workdir", "", "Working directory for nefon-serve")
	flag.StringVar(&cfg.NefonLogPath, "nefon-log", "", "Log file path for nefon-serve stdout/stderr")
	flag.StringVar(&cfg.NefonModelID, "nefon-model-id", "qwen4", "Primary model ID served by nefon")
	flag.StringVar(&aliasesCSV, "nefon-aliases", "qwen4-35b-a3b,default", "Comma-separated aliases served by nefon")
	flag.StringVar(&cpuOnlyCSV, "cpu-only-models", "clef-flash,qwen3-embedding-0.6b", "Comma-separated CPU-only models that do not require stopping nefon")
	flag.DurationVar(&cfg.IdleTimeout, "idle-timeout", 300*time.Second, "Stop nefon-serve after idle duration (0 disables)")
	flag.DurationVar(&cfg.StartupTimeout, "startup-timeout", 120*time.Second, "Max wait for nefon-serve /health on cold start")
	flag.DurationVar(&cfg.StopDrainWait, "stop-drain-wait", 30*time.Second, "Max wait for in-flight requests before stopping nefon")
	flag.Parse()

	if nefonArgsJSON != "" {
		if err := json.Unmarshal([]byte(nefonArgsJSON), &cfg.NefonArgs); err != nil {
			log.Fatalf("invalid --nefon-args-json: %v", err)
		}
	}
	cfg.NefonArgs = append(cfg.NefonArgs, nefonArgs...)
	if aliasesCSV != "" {
		cfg.NefonAliases = strings.Split(aliasesCSV, ",")
	}
	if cpuOnlyCSV != "" {
		cfg.CPUOnlyModels = strings.Split(cpuOnlyCSV, ",")
	}

	srv, err := newProxyServer(cfg, nil)
	if err != nil {
		log.Fatalf("init proxy: %v", err)
	}

	stopReaper := make(chan struct{})
	go srv.runIdleReaper(stopReaper)

	httpSrv := &http.Server{
		Addr:              cfg.ListenAddr,
		Handler:           srv,
		ReadHeaderTimeout: 30 * time.Second,
	}

	sigCh := make(chan os.Signal, 2)
	signal.Notify(sigCh, os.Interrupt, syscall.SIGTERM)
	go func() {
		sig := <-sigCh
		log.Printf("received signal %v, shutting down", sig)
		close(stopReaper)
		ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
		_ = httpSrv.Shutdown(ctx)
		_ = srv.stopNefon(ctx, "proxy shutdown")
		cancel()
	}()

	log.Printf("local-nefon-proxy listening on %s (llama=%s, nefon=%s, idle=%s)",
		cfg.ListenAddr, cfg.LlamaURL, cfg.NefonURL, cfg.IdleTimeout)
	if err := httpSrv.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
		log.Fatalf("listen: %v", err)
	}
}
