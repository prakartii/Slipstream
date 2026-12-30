package sched

import (
	"math"
	"math/rand"
	"os"
	"reflect"
	"sync"
	"testing"

	"github.com/prakartii/Slipstream/internal/engine"
	"github.com/prakartii/Slipstream/internal/enginetest"
	"github.com/prakartii/Slipstream/internal/model"
)

// sharedPrefixRequests share one of a few long prefixes, followed by a short
// tail of their own.
func sharedPrefixRequests(vocab, n, prefixLen int, seed int64) []engine.Request {
	rng := rand.New(rand.NewSource(seed))
	token := func() int { return 3 + rng.Intn(vocab-3) }
	prefixes := make([][]int, 2)
	for i := range prefixes {
		prefixes[i] = []int{1}
		for len(prefixes[i]) < prefixLen {
			prefixes[i] = append(prefixes[i], token())
		}
	}
	reqs := make([]engine.Request, n)
	for i := range reqs {
		prompt := append([]int(nil), prefixes[rng.Intn(2)]...)
		for l := rng.Intn(8); l > 0; l-- {
			prompt = append(prompt, token())
		}
		reqs[i] = engine.Request{Prompt: prompt, MaxTokens: 1 + rng.Intn(20), IgnoreEOS: true}
	}
	return reqs
}

// capture records the logits behind every sampled token.
func capture(s *Scheduler) (logits map[string][]float32, mu *sync.Mutex) {
	logits, mu = map[string][]float32{}, &sync.Mutex{}
	s.observe = func(history []int, l []float32) {
		mu.Lock()
		defer mu.Unlock()
		logits[key(history)] = append([]float32(nil), l...)
	}
	return logits, mu
}

// cacheOnOff runs the same requests, in two waves so that the second can hit
// what the first computed, with the prefix cache on and off. Tokens and logits
// must be the same.
func cacheOnOff(t *testing.T, m *model.Model, cfg Config, reqs []engine.Request) engine.Stats {
	t.Helper()
	run := func(cached bool) ([]enginetest.Result, map[string][]float32, engine.Stats) {
		c := cfg
		c.PrefixCache = cached
		s := newChecked(t, m.NewRunner(nil), c)
		logits, mu := capture(s)
		half := len(reqs) / 2
		results := append(runAll(t, s, reqs[:half]), runAll(t, s, reqs[half:])...)
		enginetest.WaitIdle(t, s)
		mu.Lock()
		defer mu.Unlock()
		return results, logits, s.Stats()
	}
	want, wantLogits, _ := run(false)
	got, gotLogits, stats := run(true)

	cachedTokens := 0
	for i := range reqs {
		if !reflect.DeepEqual(got[i].Tokens, want[i].Tokens) {
			t.Errorf("request %d: with cache %v, without %v", i, got[i].Tokens, want[i].Tokens)
		}
		cachedTokens += got[i].Final.CachedTokens
		if got[i].Final.CachedTokens >= len(reqs[i].Prompt) {
			t.Errorf("request %d: %d of %d prompt tokens cached", i, got[i].Final.CachedTokens, len(reqs[i].Prompt))
		}
	}
	if cachedTokens == 0 || int64(cachedTokens) != stats.PrefixHitTokens {
		t.Errorf("final events report %d cached tokens, stats %d", cachedTokens, stats.PrefixHitTokens)
	}
	worst := 0.0
	for k, w := range wantLogits {
		g, ok := gotLogits[k]
		if !ok {
			t.Fatal("a sequence seen without the cache is missing with it")
		}
		for j := range w {
			worst = math.Max(worst, math.Abs(float64(g[j]-w[j])))
		}
	}
	if worst > 1e-4 {
		t.Errorf("largest logit difference %g", worst)
	}
	t.Logf("%d positions, largest logit difference %g; %d of %d looked-up tokens cached, %d evictions, %d preemptions",
		len(wantLogits), worst, stats.PrefixHitTokens, stats.PrefixLookupTokens, stats.PrefixEvictions, stats.Preemptions)
	return stats
}

func TestPrefixCacheDoesNotChangeOutput(t *testing.T) {
	m, err := model.NewRandom(smallModel, 11)
	if err != nil {
		t.Fatal(err)
	}
	reqs := sharedPrefixRequests(smallModel.VocabSize, 24, 30, 4)
	t.Run("roomy pool", func(t *testing.T) {
		cacheOnOff(t, m, Config{MaxBatch: 8, BlockSize: 8}, reqs)
	})
	t.Run("tight pool", func(t *testing.T) {
		s := cacheOnOff(t, m, Config{MaxBatch: 8, BlockSize: 4, Blocks: 24}, reqs)
		if s.PrefixEvictions == 0 || s.Preemptions == 0 {
			t.Errorf("expected eviction and preemption, got %d and %d", s.PrefixEvictions, s.Preemptions)
		}
	})
}

func TestPrefixCacheTinyStories(t *testing.T) {
	const path = "../../models/stories260K.bin"
	if _, err := os.Stat(path); err != nil {
		t.Skip("stories260K.bin not downloaded; see scripts/fetch_model")
	}
	m, err := model.Load(path)
	if err != nil {
		t.Fatal(err)
	}
	cacheOnOff(t, m, Config{MaxBatch: 8}, sharedPrefixRequests(m.Config().VocabSize, 16, 40, 5))
}

// A repeated prompt reuses everything but the last token, which needs a copy of
// the block it sits in. The first request's blocks must be left intact.
func TestRepeatedPromptCopiesOnWrite(t *testing.T) {
	fake := engine.NewFake(engine.FakeConfig{})
	s := newChecked(t, fake, Config{BlockSize: 4, PrefixCache: true})
	prompt := enginetest.Prompt(1, 16) // exactly four blocks
	for round := 0; round < 3; round++ {
		got := enginetest.Collect(t, submit(t, s, engine.Request{Prompt: prompt, MaxTokens: 10}))
		if !reflect.DeepEqual(got.Tokens, fake.Reference(prompt, 10)) {
			t.Fatalf("round %d: tokens %v", round, got.Tokens)
		}
		want := 0
		if round > 0 {
			want = 15
		}
		if got.Final.CachedTokens != want {
			t.Errorf("round %d: %d cached tokens, want %d", round, got.Final.CachedTokens, want)
		}
	}
	enginetest.WaitIdle(t, s)
	if st := s.Stats(); st.BlocksCached == 0 || st.BlocksCached+st.BlocksFree != s.cfg.Blocks {
		t.Errorf("stats %+v", st)
	}
}

// Identical prompts admitted together compute duplicate blocks, which must be
// merged, not leaked.
func TestConcurrentIdenticalPromptsShareBlocks(t *testing.T) {
	fake := engine.NewFake(engine.FakeConfig{})
	s := newChecked(t, fake, Config{BlockSize: 4, PrefixCache: true})
	prompt := enginetest.Prompt(2, 40)
	reqs := make([]engine.Request, 8)
	for i := range reqs {
		reqs[i] = engine.Request{Prompt: prompt, MaxTokens: 5}
	}
	for i, r := range runAll(t, s, reqs) {
		if !reflect.DeepEqual(r.Tokens, fake.Reference(prompt, 5)) {
			t.Errorf("request %d: tokens %v", i, r.Tokens)
		}
	}
	enginetest.WaitIdle(t, s)
	// 40 prompt tokens and 4 generated are 11 blocks, however many asked.
	if got := s.Stats().BlocksCached; got != 11 {
		t.Errorf("%d blocks cached, want 11", got)
	}
}
