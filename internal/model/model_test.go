package model

import (
	"bytes"
	"math"
	"testing"

	"github.com/prakartii/Slipstream/internal/kv"
	"github.com/prakartii/Slipstream/internal/sampler"
	"github.com/prakartii/Slipstream/internal/tensor"
)

var testConfig = Config{Dim: 32, HiddenDim: 48, Layers: 3, Heads: 4, KVHeads: 2, VocabSize: 61, SeqLen: 64}

func testModel(t testing.TB, cfg Config) *Model {
	t.Helper()
	m, err := NewRandom(cfg, 1)
	if err != nil {
		t.Fatal(err)
	}
	return m
}

func newCache(m *Model) kv.Cache {
	c := m.Config()
	return kv.NewContiguous(c.Layers, c.KVDim(), c.SeqLen)
}

// forwardOne runs a single segment and returns a copy of its logits.
func forwardOne(t testing.TB, r *Runner, cache kv.Cache, pos int, tokens ...int) []float32 {
	t.Helper()
	out, err := r.Forward([]Segment{{Cache: cache, Pos: pos, Tokens: tokens}})
	if err != nil {
		t.Fatal(err)
	}
	return append([]float32(nil), out[0]...)
}

func generate(t testing.TB, m *Model, pool *tensor.Pool, prompt []int, n int) []int {
	t.Helper()
	return generateWith(t, m, pool, newCache(m), prompt, n)
}

// generateWith decodes greedily using the given cache. Block tables are
// extended as the sequence grows.
func generateWith(t testing.TB, m *Model, pool *tensor.Pool, cache kv.Cache, prompt []int, n int) []int {
	t.Helper()
	r := m.NewRunner(pool)
	extend := func(more int) {
		if tb, ok := cache.(*kv.Table); ok {
			if err := tb.Extend(more); err != nil {
				t.Fatal(err)
			}
		}
	}
	extend(len(prompt))
	logits := forwardOne(t, r, cache, 0, prompt...)
	pos := len(prompt)
	var out []int
	for len(out) < n {
		tok := sampler.Argmax(logits)
		out = append(out, tok)
		extend(1)
		logits = forwardOne(t, r, cache, pos, tok)
		pos++
	}
	return out
}

func equalBits(a, b []float32) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if math.Float32bits(a[i]) != math.Float32bits(b[i]) {
			return false
		}
	}
	return true
}

func TestGreedyIsDeterministicAcrossPoolSizes(t *testing.T) {
	m := testModel(t, testConfig)
	prompt := []int{1, 5, 9, 2}
	want := generate(t, m, nil, prompt, 20)
	for _, size := range []int{1, 2, 7} {
		pool := tensor.NewPool(size)
		got := generate(t, m, pool, prompt, 20)
		pool.Close()
		for i := range want {
			if got[i] != want[i] {
				t.Fatalf("pool size %d: tokens %v, want %v", size, got, want)
			}
		}
	}
}

// Feeding a prompt at once, in pieces or one token at a time must give the
// same logits.
func TestPrefillMatchesIncrementalDecode(t *testing.T) {
	m := testModel(t, testConfig)
	prompt := []int{1, 7, 3, 3, 9, 22, 40, 11, 6, 2, 8}
	r := m.NewRunner(nil)
	want := forwardOne(t, r, newCache(m), 0, prompt...)

	cache := newCache(m)
	var got []float32
	for i, tok := range prompt {
		got = forwardOne(t, r, cache, i, tok)
	}
	if !equalBits(got, want) {
		t.Error("token-by-token logits differ from a single prefill")
	}

	cache = newCache(m)
	forwardOne(t, r, cache, 0, prompt[:4]...)
	forwardOne(t, r, cache, 4, prompt[4:9]...)
	if got = forwardOne(t, r, cache, 9, prompt[9:]...); !equalBits(got, want) {
		t.Error("chunked prefill logits differ from a single prefill")
	}
}

// A sequence must not be affected by what else is in its batch.
func TestBatchedMatchesSolo(t *testing.T) {
	m := testModel(t, testConfig)
	pool := tensor.NewPool(4)
	defer pool.Close()
	r := m.NewRunner(pool)
	seqs := [][]int{{1, 2, 3}, {4}, {5, 6, 7, 8, 9, 10}, {11, 12}}

	var segs []Segment
	for _, s := range seqs {
		segs = append(segs, Segment{Cache: newCache(m), Tokens: s})
	}
	batched, err := r.Forward(segs)
	if err != nil {
		t.Fatal(err)
	}
	for i, s := range seqs {
		solo := forwardOne(t, m.NewRunner(nil), newCache(m), 0, s...)
		if !equalBits(batched[i], solo) {
			t.Errorf("sequence %d: batched logits differ from solo", i)
		}
	}
}

// Skipping the logits of some segments must not change the others.
func TestNoLogits(t *testing.T) {
	m := testModel(t, testConfig)
	r := m.NewRunner(nil)
	want := forwardOne(t, r, newCache(m), 0, 5, 6, 7)

	cache := newCache(m)
	out, err := r.Forward([]Segment{
		{Cache: cache, Tokens: []int{5, 6}, NoLogits: true},
		{Cache: newCache(m), Tokens: []int{5, 6, 7}},
	})
	if err != nil {
		t.Fatal(err)
	}
	if out[0] != nil || !equalBits(out[1], want) {
		t.Fatal("wrong logits with a skipped segment")
	}
	if got := forwardOne(t, r, cache, 2, 7); !equalBits(got, want) {
		t.Error("the skipped segment did not fill its cache")
	}
}

func TestForwardRejectsBadSegments(t *testing.T) {
	m := testModel(t, testConfig)
	r := m.NewRunner(nil)
	cache := newCache(m)
	for name, seg := range map[string]Segment{
		"empty":          {Cache: cache},
		"negative pos":   {Cache: cache, Pos: -1, Tokens: []int{1}},
		"past the end":   {Cache: cache, Pos: testConfig.SeqLen, Tokens: []int{1}},
		"unknown token":  {Cache: cache, Tokens: []int{testConfig.VocabSize}},
		"negative token": {Cache: cache, Tokens: []int{-1}},
	} {
		if _, err := r.Forward([]Segment{seg}); err == nil {
			t.Errorf("%s: expected an error", name)
		}
	}
	if out, err := r.Forward(nil); err != nil || out != nil {
		t.Errorf("empty batch: %v, %v", out, err)
	}
}

func TestCheckpointRoundTrip(t *testing.T) {
	for _, shared := range []bool{true, false} {
		cfg := testConfig
		cfg.SharedOutput = shared
		m := testModel(t, cfg)
		var buf bytes.Buffer
		if err := m.Write(&buf); err != nil {
			t.Fatal(err)
		}
		loaded, err := Read(bytes.NewReader(buf.Bytes()), int64(buf.Len()))
		if err != nil {
			t.Fatal(err)
		}
		if loaded.Config() != cfg {
			t.Fatalf("config = %+v, want %+v", loaded.Config(), cfg)
		}
		a := forwardOne(t, m.NewRunner(nil), newCache(m), 0, 1, 2, 3)
		b := forwardOne(t, loaded.NewRunner(nil), newCache(loaded), 0, 1, 2, 3)
		if !equalBits(a, b) {
			t.Fatalf("shared=%v: loaded model gives different logits", shared)
		}
		if _, err := Read(bytes.NewReader(buf.Bytes()), int64(buf.Len()-4)); err == nil {
			t.Error("wrong size: expected an error")
		}
	}
}

func TestConfigValidate(t *testing.T) {
	bad := []func(*Config){
		func(c *Config) { c.Dim = 0 },
		func(c *Config) { c.Dim = 33 },
		func(c *Config) { c.Heads = 32 }, // head size 1
		func(c *Config) { c.KVHeads = 3 },
		func(c *Config) { c.VocabSize = 1 << 30 },
	}
	for i, mutate := range bad {
		c := testConfig
		mutate(&c)
		if c.Validate() == nil {
			t.Errorf("case %d: expected an error for %+v", i, c)
		}
	}
}
