package server

import (
	"context"
	"net/http/httptest"
	"os"
	"strings"
	"testing"

	"github.com/prakartii/Slipstream/internal/model"
	"github.com/prakartii/Slipstream/internal/tokenizer"
)

func endToEnd(t *testing.T, m *model.Model, tok *tokenizer.Tokenizer) response {
	t.Helper()
	eng := newEngine(t, m.NewRunner(nil), 8)
	hs := httptest.NewServer(New(eng, tok, Options{}).Handler())
	t.Cleanup(hs.Close)
	r := decode(t, post(t, context.Background(), hs.URL+"/v1/completions",
		`{"prompt":"Once upon a time","max_tokens":20,"temperature":0}`), 200)
	lines := events(t, post(t, context.Background(), hs.URL+"/v1/completions",
		`{"prompt":"Once upon a time","max_tokens":20,"temperature":0,"stream":true}`))
	if len(lines) < 3 {
		t.Errorf("stream had %d events", len(lines))
	}
	return r
}

// The real forward pass behind the HTTP API, with random weights so that it
// needs no download.
func TestEndToEndRandomModel(t *testing.T) {
	tok := tokenizer.NewBytes()
	m, err := model.NewRandom(model.Config{Dim: 32, HiddenDim: 48, Layers: 2, Heads: 4, KVHeads: 2,
		VocabSize: tok.VocabSize(), SeqLen: 64}, 1)
	if err != nil {
		t.Fatal(err)
	}
	if r := endToEnd(t, m, tok); r.Usage.CompletionTokens == 0 {
		t.Errorf("no tokens: %+v", r)
	}
}

func TestEndToEndTinyStories(t *testing.T) {
	const path = "../../models/stories260K.bin"
	if _, err := os.Stat(path); err != nil {
		t.Skip("stories260K.bin not downloaded; see scripts/fetch_model")
	}
	m, err := model.Load(path)
	if err != nil {
		t.Fatal(err)
	}
	tok, err := tokenizer.Load("../../models/tok512.bin", m.Config().VocabSize)
	if err != nil {
		t.Fatal(err)
	}
	// The same greedy text llama2.c produces (see the model package's golden
	// tokens).
	r := endToEnd(t, m, tok)
	const want = ", there was a little girl named Lily. She loved to play"
	if got := *r.Choices[0].Text; !strings.HasPrefix(got, want) {
		t.Errorf("text %q, want prefix %q", got, want)
	}
}
