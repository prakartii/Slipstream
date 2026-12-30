package loadgen

import (
	"context"
	"net/http"
	"net/http/httptest"
	"reflect"
	"testing"

	"github.com/prakartii/Slipstream/internal/engine"
	"github.com/prakartii/Slipstream/internal/sched"
	"github.com/prakartii/Slipstream/internal/server"
	"github.com/prakartii/Slipstream/internal/tokenizer"
)

func TestWorkload(t *testing.T) {
	w := Workload{Kind: Shared, PromptTokens: 20, PrefixTokens: 12, Prefixes: 2, MaxTokens: 4, Seed: 1}
	if err := w.Validate(); err != nil {
		t.Fatal(err)
	}
	a, b, c := w.Prompt(0), w.Prompt(1), w.Prompt(2)
	if len(a) != 20 || a[0] != 1 || !reflect.DeepEqual(a, w.Prompt(0)) {
		t.Fatalf("prompt %v", a)
	}
	if !reflect.DeepEqual(a[:12], c[:12]) || reflect.DeepEqual(a[:12], b[:12]) || reflect.DeepEqual(a[12:], c[12:]) {
		t.Error("requests 0 and 2 should share a prefix and nothing else; 1 should have another")
	}
	w.Kind = Unique
	if reflect.DeepEqual(w.Prompt(0)[:12], w.Prompt(2)[:12]) {
		t.Error("unique prompts share a prefix")
	}
	for _, bad := range []Workload{
		{Kind: "x", PromptTokens: 5, MaxTokens: 1},
		{Kind: Unique, PromptTokens: 1, MaxTokens: 1},
		{Kind: Shared, PromptTokens: 5, MaxTokens: 1, Prefixes: 1, PrefixTokens: 5},
	} {
		if bad.Validate() == nil {
			t.Errorf("%+v accepted", bad)
		}
	}
}

// The load generator against the real server and scheduler.
func TestHTTPAgainstServer(t *testing.T) {
	// The workload's token ids are beyond the byte tokenizer's vocabulary, so
	// give the fake model a larger one through a wrapper.
	eng, err := sched.New(wideVocab{engine.NewFake(engine.FakeConfig{})}, sched.Config{PrefixCache: true})
	if err != nil {
		t.Fatal(err)
	}
	defer eng.Close()
	hs := httptest.NewServer(server.New(eng, tokenizer.NewBytes(), server.Options{}).Handler())
	defer hs.Close()

	w := Workload{Kind: Shared, PromptTokens: 40, PrefixTokens: 32, Prefixes: 1, MaxTokens: 6, Seed: 2}
	records, wall := Run(context.Background(), Schedule{Requests: 5, Concurrency: 1}, HTTP(http.DefaultClient, hs.URL, w))
	s := Summarize(records, wall, nil)
	if s.Errors != 0 || s.OutputTokens != 30 || s.PromptTokens != 200 || s.CachedTokens != 4*32 {
		t.Fatalf("summary %+v, first record %+v", s, records[0])
	}
	if len(records[0].InterToken) != 5 || records[0].TTFT <= 0 || records[0].Total < records[0].TTFT {
		t.Errorf("record %+v", records[0])
	}

	w.MaxTokens = 10000
	records, _ = Run(context.Background(), Schedule{Requests: 1, Concurrency: 1}, HTTP(http.DefaultClient, hs.URL, w))
	if records[0].Error == "" {
		t.Error("expected the server's rejection to be recorded")
	}
}
