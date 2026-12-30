package server

import (
	"bufio"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/prakartii/Slipstream/internal/engine"
	"github.com/prakartii/Slipstream/internal/enginetest"
)

func TestDashboardPage(t *testing.T) {
	s := start(t, engine.FakeConfig{}, 8, Options{})
	resp, err := http.Get(s.url + "/dashboard")
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	body, _ := io.ReadAll(resp.Body)
	if resp.StatusCode != 200 || !strings.HasPrefix(resp.Header.Get("Content-Type"), "text/html") {
		t.Fatalf("status %d, type %q", resp.StatusCode, resp.Header.Get("Content-Type"))
	}
	// The content security policy forbids loading anything from elsewhere.
	for _, external := range []string{"src=\"http", "href=\"http", "@import"} {
		if strings.Contains(string(body), external) {
			t.Errorf("page refers to an external resource: %q", external)
		}
	}
}

// nextSnapshot reads one event from a dashboard stream.
func nextSnapshot(t *testing.T, r *bufio.Reader) snapshot {
	t.Helper()
	for {
		line, err := r.ReadString('\n')
		if err != nil {
			t.Fatalf("stream ended: %v", err)
		}
		if data, ok := strings.CutPrefix(strings.TrimSpace(line), "data: "); ok {
			var s snapshot
			if err := json.Unmarshal([]byte(data), &s); err != nil {
				t.Fatalf("decode %q: %v", data, err)
			}
			return s
		}
	}
}

// The stream reports the engine's real state as it changes.
func TestDashboardEvents(t *testing.T) {
	s := start(t, engine.FakeConfig{}, 8, Options{ModelName: "tiny", DashboardInterval: 5 * time.Millisecond})
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	req, _ := http.NewRequestWithContext(ctx, http.MethodGet, s.url+"/dashboard/events", nil)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	r := bufio.NewReader(resp.Body)

	first := nextSnapshot(t, r)
	if first.Model != "tiny" || first.GeneratedTokens != 0 || first.BlocksFree == 0 {
		t.Fatalf("first snapshot %+v", first)
	}
	decode(t, post(t, context.Background(), s.url+"/v1/completions",
		`{"prompt":"a","max_tokens":7,"ignore_eos":true}`), 200)
	enginetest.WaitIdle(t, s.eng)
	for {
		if next := nextSnapshot(t, r); next.GeneratedTokens == 7 {
			return
		}
	}
}

// An open dashboard must not delay shutdown.
func TestShutdownEndsDashboardStreams(t *testing.T) {
	url, shutdown, served := serve(t, engine.FakeConfig{}, Options{ShutdownGrace: time.Minute})
	resp, err := http.Get(url + "/dashboard/events")
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	r := bufio.NewReader(resp.Body)
	nextSnapshot(t, r)
	shutdown()
	waitServed(t, served) // gives up long before the grace period would end
	if _, err := io.Copy(io.Discard, r); err != nil {
		t.Errorf("stream was not ended cleanly: %v", err)
	}
}
