package server

import (
	"bufio"
	"context"
	"encoding/json"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/prakartii/Slipstream/internal/baseline"
	"github.com/prakartii/Slipstream/internal/engine"
	"github.com/prakartii/Slipstream/internal/enginetest"
	"github.com/prakartii/Slipstream/internal/tokenizer"
)

type testServer struct {
	url  string
	eng  engine.Engine
	fake *engine.Fake
	tok  *tokenizer.Tokenizer
}

func newEngine(t testing.TB, b engine.Backend, maxQueue int) engine.Engine {
	t.Helper()
	e, err := baseline.New(b, baseline.Config{MaxQueue: maxQueue})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(e.Close)
	return e
}

func start(t *testing.T, fc engine.FakeConfig, maxQueue int, opts Options) testServer {
	t.Helper()
	fake := engine.NewFake(fc)
	eng := newEngine(t, fake, maxQueue)
	tok := tokenizer.NewBytes()
	hs := httptest.NewServer(New(eng, tok, opts).Handler())
	t.Cleanup(hs.Close)
	return testServer{url: hs.URL, eng: eng, fake: fake, tok: tok}
}

// expected is the text a greedy completion of prompt should have.
func (s testServer) expected(prompt string, n int) string {
	ids := s.tok.Encode(prompt)
	out := s.fake.Reference(ids, n)
	var sb strings.Builder
	prev := ids[len(ids)-1]
	for _, id := range out {
		sb.WriteString(s.tok.Piece(prev, id))
		prev = id
	}
	return sb.String()
}

func post(t *testing.T, ctx context.Context, url, body string) *http.Response {
	t.Helper()
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, url, strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { resp.Body.Close() })
	return resp
}

func decode(t *testing.T, resp *http.Response, wantStatus int) response {
	t.Helper()
	body, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatal(err)
	}
	if resp.StatusCode != wantStatus {
		t.Fatalf("status %d, want %d: %s", resp.StatusCode, wantStatus, body)
	}
	var r response
	if err := json.Unmarshal(body, &r); err != nil {
		t.Fatalf("decode %q: %v", body, err)
	}
	return r
}

// events reads a server-sent-event stream up to and including [DONE].
func events(t *testing.T, resp *http.Response) []string {
	t.Helper()
	if ct := resp.Header.Get("Content-Type"); ct != "text/event-stream" {
		body, _ := io.ReadAll(resp.Body)
		t.Fatalf("status %d, content type %q: %s", resp.StatusCode, ct, body)
	}
	var out []string
	sc := bufio.NewScanner(resp.Body)
	for sc.Scan() {
		line := sc.Text()
		if line == "" {
			continue
		}
		data, ok := strings.CutPrefix(line, "data: ")
		if !ok {
			t.Fatalf("unexpected line %q", line)
		}
		out = append(out, data)
		if data == "[DONE]" {
			return out
		}
	}
	t.Fatalf("stream ended without [DONE]: %v", out)
	return nil
}

func TestCompletion(t *testing.T) {
	s := start(t, engine.FakeConfig{}, 8, Options{})
	r := decode(t, post(t, context.Background(), s.url+"/v1/completions",
		`{"prompt":"hello","max_tokens":12,"temperature":0}`), 200)
	if r.Object != "text_completion" || len(r.Choices) != 1 || *r.Choices[0].FinishReason != "length" {
		t.Fatalf("response %+v", r)
	}
	if got, want := *r.Choices[0].Text, s.expected("hello", 12); got != want {
		t.Errorf("text %q, want %q", got, want)
	}
	prompt := len(s.tok.Encode("hello"))
	if r.Usage.PromptTokens != prompt || r.Usage.CompletionTokens != 12 || r.Usage.TotalTokens != prompt+12 {
		t.Errorf("usage %+v", r.Usage)
	}
}

func TestTokenArrayPrompt(t *testing.T) {
	s := start(t, engine.FakeConfig{}, 8, Options{})
	ids, _ := json.Marshal(s.tok.Encode("hello"))
	r := decode(t, post(t, context.Background(), s.url+"/v1/completions",
		`{"prompt":`+string(ids)+`,"max_tokens":5,"temperature":0}`), 200)
	if got, want := *r.Choices[0].Text, s.expected("hello", 5); got != want {
		t.Errorf("text %q, want %q", got, want)
	}
}

func TestStreaming(t *testing.T) {
	s := start(t, engine.FakeConfig{}, 8, Options{})
	lines := events(t, post(t, context.Background(), s.url+"/v1/completions",
		`{"prompt":"hi","max_tokens":10,"temperature":0,"stream":true,"stream_options":{"include_usage":true}}`))
	var text strings.Builder
	var finish string
	var u *usage
	for _, line := range lines[:len(lines)-1] {
		var r response
		if err := json.Unmarshal([]byte(line), &r); err != nil {
			t.Fatal(err)
		}
		if r.Usage != nil {
			u = r.Usage
			continue
		}
		text.WriteString(*r.Choices[0].Text)
		if f := r.Choices[0].FinishReason; f != nil {
			finish = *f
		}
	}
	if got, want := text.String(), s.expected("hi", 10); got != want {
		t.Errorf("text %q, want %q", got, want)
	}
	if finish != "length" || u == nil || u.CompletionTokens != 10 {
		t.Errorf("finish %q, usage %+v", finish, u)
	}
	if len(lines) < 10 {
		t.Errorf("only %d events: tokens were not streamed one by one", len(lines))
	}
}

func TestChat(t *testing.T) {
	s := start(t, engine.FakeConfig{}, 8, Options{})
	body := `{"messages":[{"role":"system","content":"a"},{"role":"user","content":"b"}],"max_tokens":8,"temperature":0`
	want := s.expected("a\nb", 8)

	r := decode(t, post(t, context.Background(), s.url+"/v1/chat/completions", body+`}`), 200)
	if r.Object != "chat.completion" || r.Choices[0].Message.Role != "assistant" || r.Choices[0].Message.Content != want {
		t.Errorf("response %+v, want content %q", r.Choices[0].Message, want)
	}

	lines := events(t, post(t, context.Background(), s.url+"/v1/chat/completions", body+`,"stream":true}`))
	var content strings.Builder
	for i, line := range lines[:len(lines)-1] {
		var r response
		if err := json.Unmarshal([]byte(line), &r); err != nil {
			t.Fatal(err)
		}
		if i == 0 && r.Choices[0].Delta.Role != "assistant" {
			t.Errorf("first chunk %s", line)
		}
		content.WriteString(r.Choices[0].Delta.Content)
	}
	if content.String() != want {
		t.Errorf("streamed %q, want %q", content.String(), want)
	}
}

func TestStopString(t *testing.T) {
	s := start(t, engine.FakeConfig{}, 8, Options{})
	full := s.expected("hello", 60)
	stop := full[20:23]
	want := full[:strings.Index(full, stop)]
	reqBody, _ := json.Marshal(map[string]any{"prompt": "hello", "max_tokens": 60, "temperature": 0, "stop": stop})

	r := decode(t, post(t, context.Background(), s.url+"/v1/completions", string(reqBody)), 200)
	if *r.Choices[0].Text != want || *r.Choices[0].FinishReason != "stop" {
		t.Errorf("text %q (%s), want %q (stop)", *r.Choices[0].Text, *r.Choices[0].FinishReason, want)
	}
	// The sequence was retired at the stop string, not run to max_tokens.
	if r.Usage.CompletionTokens >= 60 {
		t.Errorf("generated %d tokens", r.Usage.CompletionTokens)
	}
}

func TestSamplingSeeds(t *testing.T) {
	s := start(t, engine.FakeConfig{}, 8, Options{})
	ask := func(body string) string {
		return *decode(t, post(t, context.Background(), s.url+"/v1/completions", body), 200).Choices[0].Text
	}
	// The fake's distribution is effectively one-hot, so this checks that
	// sampling parameters are accepted rather than the randomness itself.
	const body = `{"prompt":"x","max_tokens":6,"temperature":1,"top_p":0.9,"top_k":5,"seed":3}`
	first, second := ask(body), ask(body)
	if first != second {
		t.Error("same seed, different text")
	}
}

func TestBadRequests(t *testing.T) {
	s := start(t, engine.FakeConfig{SeqLen: 64}, 8, Options{MaxTokens: 32, MaxBodyBytes: 4096})
	cases := []struct {
		path, body string
		status     int
	}{
		{"completions", ``, 400},
		{"completions", `{`, 400},
		{"completions", `[]`, 400},
		{"completions", `{"prompt":"a"} {}`, 400},
		{"completions", `{}`, 400},
		{"completions", `{"prompt":null}`, 400},
		{"completions", `{"prompt":5}`, 400},
		{"completions", `{"prompt":[]}`, 400},
		{"completions", `{"prompt":[999999]}`, 400},
		{"completions", `{"prompt":["a","b"]}`, 400},
		{"completions", `{"prompt":"a","max_tokens":0}`, 400},
		{"completions", `{"prompt":"a","max_tokens":33}`, 400},
		{"completions", `{"prompt":"` + strings.Repeat("a", 100) + `"}`, 400},
		{"completions", `{"prompt":"a","n":2}`, 400},
		{"completions", `{"prompt":"a","logprobs":3}`, 400},
		{"completions", `{"prompt":"a","temperature":-1}`, 400},
		{"completions", `{"prompt":"a","top_p":2}`, 400},
		{"completions", `{"prompt":"a","top_k":-2}`, 400},
		{"completions", `{"prompt":"a","stop":["1","2","3","4","5"]}`, 400},
		{"completions", `{"prompt":"a","stop":""}`, 400},
		{"completions", `{"prompt":"a","stop":7}`, 400},
		{"completions", `{"prompt":"` + strings.Repeat("a", 5000) + `"}`, 413},
		{"chat/completions", `{"messages":[]}`, 400},
		{"chat/completions", `{"messages":[{"role":"robot","content":"a"}]}`, 400},
		{"chat/completions", `{"messages":[{"role":"user","content":"a"}],"max_completion_tokens":0}`, 400},
	}
	for _, c := range cases {
		resp := post(t, context.Background(), s.url+"/v1/"+c.path, c.body)
		var e errorBody
		if err := json.NewDecoder(resp.Body).Decode(&e); err != nil || resp.StatusCode != c.status || e.Error.Message == "" {
			t.Errorf("%s %.60s: status %d (want %d), error %q", c.path, c.body, resp.StatusCode, c.status, e.Error.Message)
		}
	}
	resp, err := http.Get(s.url + "/v1/completions")
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusMethodNotAllowed {
		t.Errorf("GET status %d", resp.StatusCode)
	}
}

// Disconnecting must cancel the generation and free its blocks.
func TestClientDisconnect(t *testing.T) {
	s := start(t, engine.FakeConfig{PerCall: 2 * time.Millisecond}, 8, Options{})
	for _, stream := range []string{"true", "false"} {
		ctx, cancel := context.WithCancel(context.Background())
		body := `{"prompt":"a","max_tokens":500,"ignore_eos":true,"stream":` + stream + `}`
		req, _ := http.NewRequestWithContext(ctx, http.MethodPost, s.url+"/v1/completions", strings.NewReader(body))
		start := s.eng.Stats().GeneratedTokens
		done := make(chan struct{})
		go func() {
			defer close(done)
			resp, err := http.DefaultClient.Do(req)
			if err == nil {
				_, _ = io.Copy(io.Discard, resp.Body)
				resp.Body.Close()
			}
		}()
		deadline := time.Now().Add(10 * time.Second)
		for s.eng.Stats().GeneratedTokens < start+5 {
			if time.Now().After(deadline) {
				t.Fatal("generation did not start")
			}
			time.Sleep(time.Millisecond)
		}
		before := s.eng.Stats().Finished[engine.FinishCancelled]
		cancel()
		<-done
		enginetest.WaitIdle(t, s.eng)
		if got := s.eng.Stats().Finished[engine.FinishCancelled]; got != before+1 {
			t.Errorf("stream=%s: %d cancelled, want %d", stream, got, before+1)
		}
	}
}

func TestRequestTimeout(t *testing.T) {
	s := start(t, engine.FakeConfig{PerCall: 5 * time.Millisecond}, 8, Options{RequestTimeout: 40 * time.Millisecond})
	decode(t, post(t, context.Background(), s.url+"/v1/completions", `{"prompt":"a","max_tokens":400}`), 504)
	lines := events(t, post(t, context.Background(), s.url+"/v1/completions", `{"prompt":"a","max_tokens":400,"stream":true}`))
	if !strings.Contains(lines[len(lines)-2], "timed out") {
		t.Errorf("last event %q", lines[len(lines)-2])
	}
	enginetest.WaitIdle(t, s.eng)
}

func TestQueueFull(t *testing.T) {
	s := start(t, engine.FakeConfig{PerCall: 5 * time.Millisecond}, 1, Options{})
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	statuses := make(chan int, 6)
	for i := 0; i < 6; i++ {
		go func() {
			req, _ := http.NewRequestWithContext(ctx, http.MethodPost, s.url+"/v1/completions",
				strings.NewReader(`{"prompt":"a","max_tokens":400,"stream":true,"ignore_eos":true}`))
			resp, err := http.DefaultClient.Do(req)
			if err != nil {
				statuses <- 0
				return
			}
			statuses <- resp.StatusCode
			_, _ = io.Copy(io.Discard, resp.Body)
			resp.Body.Close()
		}()
	}
	// One runs and one waits; the other four are turned away at once.
	rejected := 0
	for i := 0; i < 6; i++ {
		if <-statuses == http.StatusTooManyRequests {
			rejected++
		}
	}
	if rejected != 4 {
		t.Errorf("%d requests rejected, want 4", rejected)
	}
}

func TestHealthAndModels(t *testing.T) {
	s := start(t, engine.FakeConfig{}, 8, Options{ModelName: "tiny"})
	for path, want := range map[string]string{"/health": `"ok"`, "/v1/models": `"tiny"`} {
		resp, err := http.Get(s.url + path)
		if err != nil {
			t.Fatal(err)
		}
		body, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
		if resp.StatusCode != 200 || !strings.Contains(string(body), want) {
			t.Errorf("%s: %d %s", path, resp.StatusCode, body)
		}
	}
}

func serve(t *testing.T, fc engine.FakeConfig, opts Options) (url string, shutdown context.CancelFunc, served <-chan error) {
	t.Helper()
	eng := newEngine(t, engine.NewFake(fc), 8)
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)
	done := make(chan error, 1)
	go func() { done <- New(eng, tokenizer.NewBytes(), opts).Serve(ctx, l) }()
	return "http://" + l.Addr().String(), cancel, done
}

func waitServed(t *testing.T, served <-chan error) {
	t.Helper()
	select {
	case err := <-served:
		if err != nil {
			t.Errorf("Serve: %v", err)
		}
	case <-time.After(20 * time.Second):
		t.Fatal("server did not shut down")
	}
}

// Shutdown lets a running request finish if it can within the grace period.
func TestGracefulShutdownDrains(t *testing.T) {
	url, shutdown, served := serve(t, engine.FakeConfig{PerCall: 2 * time.Millisecond}, Options{})
	resp := post(t, context.Background(), url+"/v1/completions", `{"prompt":"a","max_tokens":100,"stream":true,"ignore_eos":true}`)
	shutdown()
	lines := events(t, resp)
	if !strings.Contains(lines[len(lines)-2], `"finish_reason":"length"`) {
		t.Errorf("request was cut short: %q", lines[len(lines)-2])
	}
	waitServed(t, served)
	if _, err := http.Get(url + "/health"); err == nil {
		t.Error("server still accepting connections")
	}
}

// Past the grace period, running requests are cancelled and told so.
func TestShutdownCancelsAfterGrace(t *testing.T) {
	url, shutdown, served := serve(t, engine.FakeConfig{PerCall: 10 * time.Millisecond}, Options{ShutdownGrace: 50 * time.Millisecond})
	resp := post(t, context.Background(), url+"/v1/completions", `{"prompt":"a","max_tokens":500,"stream":true,"ignore_eos":true}`)
	shutdown()
	lines := events(t, resp)
	if !strings.Contains(lines[len(lines)-2], "error") {
		t.Errorf("last event %q", lines[len(lines)-2])
	}
	waitServed(t, served)
}

func TestMetrics(t *testing.T) {
	s := start(t, engine.FakeConfig{}, 8, Options{})
	decode(t, post(t, context.Background(), s.url+"/v1/completions", `{"prompt":"a","max_tokens":5,"temperature":0}`), 200)
	post(t, context.Background(), s.url+"/v1/completions", `{`)
	enginetest.WaitIdle(t, s.eng)

	resp, err := http.Get(s.url + "/metrics")
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	body, _ := io.ReadAll(resp.Body)
	if ct := resp.Header.Get("Content-Type"); !strings.HasPrefix(ct, "text/plain") {
		t.Errorf("content type %q", ct)
	}
	for _, line := range []string{
		`slipstream_http_responses_total{code="200"} 1`,
		`slipstream_http_responses_total{code="400"} 1`,
		`slipstream_sequences_finished_total{reason="length"} 1`,
		`slipstream_generated_tokens_total 5`,
		`slipstream_kv_blocks{state="used"} 0`,
		`slipstream_time_to_first_token_seconds_count 1`,
		`slipstream_inter_token_seconds_count 4`,
		`slipstream_request_duration_seconds_count 1`,
	} {
		if !strings.Contains(string(body), "\n"+line+"\n") {
			t.Errorf("missing %q in:\n%s", line, body)
		}
	}
}
