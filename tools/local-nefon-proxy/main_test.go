package main

import (
	"bytes"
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
)

type fakeChild struct {
	waitCh   chan error
	stopOnce sync.Once
	onStop   func()
}

func (f *fakeChild) Wait() error {
	return <-f.waitCh
}

func (f *fakeChild) Stop() {
	f.stopOnce.Do(func() {
		if f.onStop != nil {
			f.onStop()
		}
		close(f.waitCh)
	})
}

func TestProxyRoutingLifecycleAndSSE(t *testing.T) {
	var llamaLoaded atomic.Bool
	llamaLoaded.Store(true)
	var llamaUnloads atomic.Int32
	var llamaChats atomic.Int32

	llamaSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/health":
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(`{"status":"ok"}`))
		case "/v1/models":
			st := "unloaded"
			if llamaLoaded.Load() {
				st = "loaded"
			}
			_ = json.NewEncoder(w).Encode(map[string]any{
				"object": "list",
				"data": []any{
					map[string]any{"id": "qwen4", "status": map[string]any{"value": "unloaded"}},
					map[string]any{"id": "qwen3.8", "status": map[string]any{"value": st}},
					map[string]any{"id": "clef-flash", "status": map[string]any{"value": "loaded"}},
				},
			})
		case "/models/unload":
			var body map[string]string
			_ = json.NewDecoder(r.Body).Decode(&body)
			if body["model"] == "qwen3.8" {
				llamaLoaded.Store(false)
				llamaUnloads.Add(1)
			}
			_ = json.NewEncoder(w).Encode(map[string]any{"success": true})
		case "/v1/chat/completions":
			llamaChats.Add(1)
			_ = json.NewEncoder(w).Encode(map[string]any{"backend": "llama", "ok": true})
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer llamaSrv.Close()

	var nefonAlive atomic.Bool
	var nefonRequests atomic.Int32
	nefonSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !nefonAlive.Load() {
			http.Error(w, "not running", http.StatusServiceUnavailable)
			return
		}
		switch r.URL.Path {
		case "/health":
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(`{"status":"ok"}`))
		case "/v1/chat/completions":
			nefonRequests.Add(1)
			body, _ := io.ReadAll(r.Body)
			if strings.Contains(string(body), `"stream":true`) {
				w.Header().Set("Content-Type", "text/event-stream")
				fl, _ := w.(http.Flusher)
				_, _ = w.Write([]byte("data: {\"chunk\":1}\n\n"))
				if fl != nil {
					fl.Flush()
				}
				_, _ = w.Write([]byte("data: [DONE]\n\n"))
				if fl != nil {
					fl.Flush()
				}
				return
			}
			_ = json.NewEncoder(w).Encode(map[string]any{"backend": "nefon", "ok": true})
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer nefonSrv.Close()

	var startCount atomic.Int32
	var stopCount atomic.Int32
	starter := func(ctx context.Context, _ config) (childProcess, error) {
		startCount.Add(1)
		time.Sleep(80 * time.Millisecond)
		nefonAlive.Store(true)
		return &fakeChild{
			waitCh: make(chan error, 1),
			onStop: func() {
				nefonAlive.Store(false)
				stopCount.Add(1)
			},
		}, nil
	}

	cfg := config{
		LlamaURL:       llamaSrv.URL,
		NefonURL:       nefonSrv.URL,
		NefonModelID:   "qwen4",
		NefonAliases:   []string{"qwen4-35b-a3b", "default"},
		CPUOnlyModels:  []string{"clef-flash", "qwen3-embedding-0.6b"},
		IdleTimeout:    150 * time.Millisecond,
		StartupTimeout: 5 * time.Second,
		StopDrainWait:  2 * time.Second,
	}
	p, err := newProxyServer(cfg, starter)
	if err != nil {
		t.Fatal(err)
	}
	front := httptest.NewServer(p)
	defer front.Close()

	// 1. /v1/models merges qwen4 (unloaded) and filters stale qwen4 from llama-router.
	resp, err := http.Get(front.URL + "/v1/models")
	if err != nil {
		t.Fatal(err)
	}
	var modelsResp struct {
		Data []struct {
			ID     string `json:"id"`
			Status struct {
				Value string `json:"value"`
			} `json:"status"`
		} `json:"data"`
	}
	_ = json.NewDecoder(resp.Body).Decode(&modelsResp)
	_ = resp.Body.Close()
	qwen4Count := 0
	for _, m := range modelsResp.Data {
		if m.ID == "qwen4" {
			qwen4Count++
			if m.Status.Value != "unloaded" {
				t.Fatalf("expected qwen4 unloaded initially, got %s", m.Status.Value)
			}
		}
	}
	if qwen4Count != 1 {
		t.Fatalf("expected exactly 1 qwen4 entry, got %d", qwen4Count)
	}

	// 2. Concurrent cold-start requests for qwen4 and default coalesce into 1 nefon start
	//    and unload llama-router's GPU model (qwen3.8), leaving CPU-only clef-flash alone.
	var wg sync.WaitGroup
	for _, m := range []string{"qwen4", "default", "qwen4-35b-a3b"} {
		wg.Add(1)
		go func(model string) {
			defer wg.Done()
			r, err := http.Post(front.URL+"/v1/chat/completions", "application/json",
				bytes.NewBufferString(`{"model":"`+model+`","messages":[]}`))
			if err != nil {
				t.Errorf("post %s: %v", model, err)
				return
			}
			defer r.Body.Close()
			if r.StatusCode != 200 {
				t.Errorf("status %s: %d", model, r.StatusCode)
			}
		}(m)
	}
	wg.Wait()
	if startCount.Load() != 1 {
		t.Fatalf("expected 1 coalesced nefon start, got %d", startCount.Load())
	}
	if llamaUnloads.Load() != 1 {
		t.Fatalf("expected 1 llama GPU unload, got %d", llamaUnloads.Load())
	}

	// 3. Streaming SSE passes through cleanly.
	sresp, err := http.Post(front.URL+"/v1/chat/completions", "application/json",
		bytes.NewBufferString(`{"model":"qwen4","stream":true}`))
	if err != nil {
		t.Fatal(err)
	}
	sbody, _ := io.ReadAll(sresp.Body)
	_ = sresp.Body.Close()
	if !strings.Contains(string(sbody), "[DONE]") {
		t.Fatalf("missing [DONE] in SSE body: %q", string(sbody))
	}

	// 4. CPU-only model routes to llama WITHOUT stopping nefon.
	cresp, err := http.Post(front.URL+"/v1/chat/completions", "application/json",
		bytes.NewBufferString(`{"model":"clef-flash","messages":[]}`))
	if err != nil {
		t.Fatal(err)
	}
	_ = cresp.Body.Close()
	if stopCount.Load() != 0 {
		t.Fatalf("CPU-only model should not stop nefon, got stopCount=%d", stopCount.Load())
	}

	// 5. GPU llama model stops nefon before forwarding.
	gresp, err := http.Post(front.URL+"/v1/chat/completions", "application/json",
		bytes.NewBufferString(`{"model":"qwen3.8","messages":[]}`))
	if err != nil {
		t.Fatal(err)
	}
	_ = gresp.Body.Close()
	if stopCount.Load() != 1 {
		t.Fatalf("GPU llama model should stop nefon, got stopCount=%d", stopCount.Load())
	}
	if llamaChats.Load() != 2 {
		t.Fatalf("expected 2 llama chats, got %d", llamaChats.Load())
	}

	// 6. Explicit /models/load and /models/unload for qwen4.
	lresp, err := http.Post(front.URL+"/models/load", "application/json",
		bytes.NewBufferString(`{"model":"qwen4"}`))
	if err != nil {
		t.Fatal(err)
	}
	_ = lresp.Body.Close()
	if startCount.Load() != 2 {
		t.Fatalf("expected startCount=2 after /models/load, got %d", startCount.Load())
	}
	uresp, err := http.Post(front.URL+"/models/unload", "application/json",
		bytes.NewBufferString(`{"model":"qwen4"}`))
	if err != nil {
		t.Fatal(err)
	}
	_ = uresp.Body.Close()
	if stopCount.Load() != 2 {
		t.Fatalf("expected stopCount=2 after /models/unload, got %d", stopCount.Load())
	}
}

func TestIsNefonModelOmittedDefault(t *testing.T) {
	withDefault := &proxyServer{
		nefonSet: map[string]struct{}{
			"qwen4":   {},
			"default": {},
		},
	}
	if !withDefault.isNefonModel("") {
		t.Fatal("expected omitted model to route to nefon when 'default' alias is configured")
	}
	if !withDefault.isNefonModel("  ") {
		t.Fatal("expected whitespace-only model to route to nefon when 'default' alias is configured")
	}

	withoutDefault := &proxyServer{
		nefonSet: map[string]struct{}{
			"qwen4":         {},
			"qwen4-35b-a3b": {},
		},
	}
	if withoutDefault.isNefonModel("") {
		t.Fatal("expected omitted model NOT to route to nefon when 'default' alias is omitted")
	}
	if !withoutDefault.isNefonModel("qwen4") {
		t.Fatal("expected explicit qwen4 model to route to nefon")
	}
}
