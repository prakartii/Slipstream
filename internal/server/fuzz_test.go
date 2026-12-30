package server

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/prakartii/Slipstream/internal/engine"
	"github.com/prakartii/Slipstream/internal/tokenizer"
)

// fuzzEndpoint sends arbitrary bodies to one endpoint. Whatever arrives, the
// handler must not panic, must answer with an expected status, and must answer
// in well-formed JSON or a terminated event stream.
func fuzzEndpoint(f *testing.F, path string, seeds []string) {
	for _, s := range seeds {
		f.Add(s)
	}
	eng := newEngine(f, engine.NewFake(engine.FakeConfig{SeqLen: 64}), 8)
	h := New(eng, tokenizer.NewBytes(), Options{MaxBodyBytes: 4096}).Handler()

	f.Fuzz(func(t *testing.T, body string) {
		req := httptest.NewRequest(http.MethodPost, path, strings.NewReader(body))
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)

		out := rec.Body.String()
		switch rec.Code {
		case http.StatusOK:
			if rec.Header().Get("Content-Type") == "text/event-stream" {
				if !strings.HasSuffix(out, "data: [DONE]\n\n") {
					t.Fatalf("unterminated stream for %q: %q", body, out)
				}
				return
			}
		case http.StatusBadRequest, http.StatusRequestEntityTooLarge:
		default:
			t.Fatalf("status %d for %q: %s", rec.Code, body, out)
		}
		if !json.Valid(rec.Body.Bytes()) {
			t.Fatalf("status %d with invalid JSON for %q: %q", rec.Code, body, out)
		}
	})
}

func FuzzCompletionRequest(f *testing.F) {
	fuzzEndpoint(f, "/v1/completions", []string{
		`{"prompt":"a","max_tokens":4}`,
		`{"prompt":[1,70,71],"stream":true,"stream_options":{"include_usage":true}}`,
		`{"prompt":"a","stop":["x","yz"],"temperature":0.5,"top_p":0.9,"top_k":3,"seed":7}`,
		`{"prompt":[-1],"stop":"a"}`,
		`{"prompt":[2147483648],"stop":"a"}`,
		`{"prompt":"a","max_tokens":9223372036854775807}`,
		`{"prompt":"a","temperature":1e-60,"top_p":1e-60}`,
		`{"prompt":"a","top_k":2000000000}`,
		`{"prompt":"\ud800","ignore_eos":true}`,
		`{"prompt":[],"stop":"a"}`,
		`null`,
		`{`,
	})
}

func FuzzChatRequest(f *testing.F) {
	fuzzEndpoint(f, "/v1/chat/completions", []string{
		`{"messages":[{"role":"user","content":"hi"}]}`,
		`{"messages":[{"role":"system","content":""},{"role":"user","content":""}],"stream":true}`,
		`{"messages":[{"role":"user","content":"a"}],"max_completion_tokens":-1}`,
		`{"messages":null}`,
		`{"messages":[{}]}`,
	})
}
