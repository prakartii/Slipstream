package server

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"math/rand"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/prakartii/Slipstream/internal/engine"
	"github.com/prakartii/Slipstream/internal/enginetest"
	"github.com/prakartii/Slipstream/internal/sched"
	"github.com/prakartii/Slipstream/internal/tokenizer"
)

// newScheduler returns a continuous-batching engine small enough that requests
// queue, are preempted and are turned away.
func newScheduler(t *testing.T, fc engine.FakeConfig) (engine.Engine, *engine.Fake) {
	t.Helper()
	fake := engine.NewFake(fc)
	eng, err := sched.New(fake, sched.Config{
		MaxBatch: 8, BlockSize: 4, Blocks: 40, MaxQueue: 16, PrefixCache: true, PrefillChunk: 8,
	})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(eng.Close)
	return eng, fake
}

// Many clients at once: some finish, some cancel, some hang up in the middle of
// a stream, some send rubbish. Completed answers must be right and nothing may
// be left behind.
func TestStressClientsAndDisconnects(t *testing.T) {
	eng, fake := newScheduler(t, engine.FakeConfig{SeqLen: 96, PerCall: 200 * time.Microsecond})
	tok := tokenizer.NewBytes()
	hs := httptest.NewServer(New(eng, tok, Options{}).Handler())
	defer hs.Close()
	s := testServer{url: hs.URL, eng: eng, fake: fake, tok: tok}

	clients, rounds := 40, 8
	if testing.Short() {
		rounds = 2
	}
	var (
		wg       sync.WaitGroup
		mu       sync.Mutex
		outcomes = map[string]int{}
	)
	record := func(what string) {
		mu.Lock()
		outcomes[what]++
		mu.Unlock()
	}
	for c := 0; c < clients; c++ {
		wg.Add(1)
		go func(c int) {
			defer wg.Done()
			rng := rand.New(rand.NewSource(int64(c)))
			for r := 0; r < rounds; r++ {
				prompt := "shared prefix " + strings.Repeat("x", rng.Intn(20)) + fmt.Sprint(c%5)
				n := 1 + rng.Intn(40)
				behaviour := rng.Intn(4)
				stream := behaviour == 2
				body := fmt.Sprintf(`{"prompt":%q,"max_tokens":%d,"temperature":0,"ignore_eos":true,"stream":%t}`, prompt, n, stream)
				if behaviour == 3 {
					body = body[:rng.Intn(len(body))]
				}

				ctx, cancel := context.WithCancel(context.Background())
				if behaviour == 1 {
					time.AfterFunc(time.Duration(rng.Intn(5000))*time.Microsecond, cancel)
				}
				req, err := http.NewRequestWithContext(ctx, http.MethodPost, s.url+"/v1/completions", strings.NewReader(body))
				if err != nil {
					t.Error(err)
					cancel()
					return
				}
				resp, err := http.DefaultClient.Do(req)
				if err != nil {
					if behaviour != 1 {
						t.Errorf("client %d: %v", c, err)
					}
					record("cancelled")
					cancel()
					continue
				}
				switch {
				case stream:
					// Read a little, then hang up.
					_, _ = io.ReadFull(resp.Body, make([]byte, rng.Intn(600)))
					record("hung up")
				case behaviour == 3:
					if resp.StatusCode != http.StatusBadRequest {
						t.Errorf("truncated body %q: status %d", body, resp.StatusCode)
					}
					record("rejected body")
				case resp.StatusCode == http.StatusTooManyRequests:
					record("queue full")
				default:
					data, err := io.ReadAll(resp.Body)
					if err != nil {
						if behaviour != 1 {
							t.Errorf("client %d: read: %v", c, err)
						}
						break
					}
					var got response
					if err := json.Unmarshal(data, &got); err != nil || resp.StatusCode != http.StatusOK {
						t.Errorf("client %d: status %d: %s", c, resp.StatusCode, data)
						break
					}
					if want := asJSON(t, s.expected(prompt, n)); *got.Choices[0].Text != want {
						t.Errorf("client %d: prompt %q: text %q, want %q", c, prompt, *got.Choices[0].Text, want)
					}
					record("completed")
				}
				resp.Body.Close()
				cancel()
			}
		}(c)
	}
	wg.Wait()
	enginetest.WaitIdle(t, eng)
	stats := eng.Stats()
	t.Logf("outcomes %v, preemptions %d, finished %v", outcomes, stats.Preemptions, stats.Finished)
	if outcomes["completed"] == 0 {
		t.Error("no request completed")
	}
}

// asJSON is s as a client sees it: invalid UTF-8 does not survive encoding.
func asJSON(t *testing.T, s string) string {
	b, err := json.Marshal(s)
	if err != nil {
		t.Error(err)
	}
	var out string
	if err := json.Unmarshal(b, &out); err != nil {
		t.Error(err)
	}
	return out
}

// Shutting down in the middle of a load must end every stream properly and
// release the engine.
func TestShutdownUnderLoad(t *testing.T) {
	eng, _ := newScheduler(t, engine.FakeConfig{SeqLen: 96, PerCall: 2 * time.Millisecond})
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	ctx, shutdown := context.WithCancel(context.Background())
	defer shutdown()
	served := make(chan error, 1)
	srv := New(eng, tokenizer.NewBytes(), Options{ShutdownGrace: 30 * time.Millisecond})
	go func() { served <- srv.Serve(ctx, l) }()

	var wg sync.WaitGroup
	streams := make([]*http.Response, 20)
	for i := range streams {
		streams[i] = post(t, context.Background(), "http://"+l.Addr().String()+"/v1/completions",
			`{"prompt":"hello","max_tokens":80,"ignore_eos":true,"stream":true}`)
	}
	for _, resp := range streams {
		wg.Add(1)
		go func(resp *http.Response) {
			defer wg.Done()
			data, err := io.ReadAll(resp.Body)
			if err != nil || !strings.HasSuffix(string(data), "data: [DONE]\n\n") {
				t.Errorf("stream not terminated: %v, %.200q", err, data)
			}
		}(resp)
	}
	shutdown()
	wg.Wait()
	waitServed(t, served)
	enginetest.WaitIdle(t, eng)
}

// Bytes that are not valid HTTP, or a request abandoned half way, must not
// disturb the server.
func TestMalformedHTTP(t *testing.T) {
	s := start(t, engine.FakeConfig{}, 8, Options{})
	addr := strings.TrimPrefix(s.url, "http://")
	for _, raw := range []string{
		"\x00\x01\x02\x03\r\n\r\n",
		"POST /v1/completions HTTP/9.9\r\n\r\n",
		"POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Length: -1\r\n\r\n",
		"POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Length: 100\r\n\r\n{\"prompt\":",
		"POST /v1/completions HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\nzz\r\n",
		"GET /health HTTP/1.1\r\n",
	} {
		conn, err := net.Dial("tcp", addr)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := io.WriteString(conn, raw); err != nil {
			t.Errorf("%q: %v", raw, err)
		}
		// Half-close so the server sees the end of the input.
		_ = conn.(*net.TCPConn).CloseWrite()
		_ = conn.SetReadDeadline(time.Now().Add(10 * time.Second))
		reply, err := io.ReadAll(conn)
		if err != nil {
			t.Errorf("%q: reading the reply: %v", raw, err)
		}
		if strings.HasPrefix(string(reply), "HTTP/1.1 200") {
			t.Errorf("%q was accepted: %q", raw, reply)
		}
		conn.Close()
	}
	decode(t, post(t, context.Background(), s.url+"/v1/completions", `{"prompt":"a","max_tokens":2}`), 200)
	enginetest.WaitIdle(t, s.eng)
}
