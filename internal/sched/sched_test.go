package sched

import (
	"context"
	"errors"
	"math"
	"math/rand"
	"os"
	"reflect"
	"sync"
	"testing"
	"time"

	"github.com/prakartii/Slipstream/internal/baseline"
	"github.com/prakartii/Slipstream/internal/engine"
	"github.com/prakartii/Slipstream/internal/enginetest"
	"github.com/prakartii/Slipstream/internal/kv"
	"github.com/prakartii/Slipstream/internal/model"
	"github.com/prakartii/Slipstream/internal/sampler"
	"github.com/prakartii/Slipstream/internal/tensor"
)

func newSched(t testing.TB, b engine.Backend, cfg Config) *Scheduler {
	t.Helper()
	s, err := New(b, cfg)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(s.Close)
	return s
}

// newChecked returns a scheduler that verifies the block pool's bookkeeping
// after every iteration.
func newChecked(t testing.TB, b engine.Backend, cfg Config) *Scheduler {
	t.Helper()
	s, err := newScheduler(b, cfg)
	if err != nil {
		t.Fatal(err)
	}
	s.check = func() {
		var held []kv.BlockID
		if s.cache != nil {
			held = s.cache.Blocks()
		}
		for _, seq := range s.running {
			held = append(held, seq.table.Blocks()...)
		}
		for _, seq := range s.waiting {
			if seq.table != nil {
				t.Error("a waiting sequence holds blocks")
			}
		}
		if err := s.blocks.CheckInvariants(held); err != nil {
			t.Error(err)
		}
		if len(s.running) > s.cfg.MaxBatch {
			t.Errorf("batch of %d exceeds the maximum", len(s.running))
		}
	}
	go s.loop()
	t.Cleanup(s.Close)
	return s
}

func TestEngineContract(t *testing.T) {
	for name, cached := range map[string]bool{"plain": false, "prefix cache": true} {
		t.Run(name, func(t *testing.T) {
			enginetest.Run(t, func(t testing.TB, b engine.Backend, maxQueue int) engine.Engine {
				return newChecked(t, b, Config{MaxQueue: maxQueue, PrefixCache: cached})
			})
		})
	}
}

func submit(t testing.TB, e engine.Engine, r engine.Request) <-chan engine.Event {
	t.Helper()
	ch, err := e.Submit(context.Background(), r)
	if err != nil {
		t.Fatal(err)
	}
	return ch
}

// runAll submits every request at once and collects the generated tokens.
func runAll(t testing.TB, e engine.Engine, reqs []engine.Request) []enginetest.Result {
	t.Helper()
	streams := make([]<-chan engine.Event, len(reqs))
	for i, r := range reqs {
		streams[i] = submit(t, e, r)
	}
	out := make([]enginetest.Result, len(reqs))
	for i, ch := range streams {
		out[i] = enginetest.Collect(t, ch)
	}
	return out
}

func TestBatchesSequencesTogether(t *testing.T) {
	var mu sync.Mutex
	largest := 0
	fake := engine.NewFake(engine.FakeConfig{PerCall: time.Millisecond, OnForward: func(s []model.Segment) error {
		mu.Lock()
		defer mu.Unlock()
		if len(s) > largest {
			largest = len(s)
		}
		return nil
	}})
	s := newChecked(t, fake, Config{MaxBatch: 4})
	var reqs []engine.Request
	for i := 0; i < 12; i++ {
		reqs = append(reqs, engine.Request{Prompt: enginetest.Prompt(int64(i), 5), MaxTokens: 20})
	}
	for i, r := range runAll(t, s, reqs) {
		if !reflect.DeepEqual(r.Tokens, fake.Reference(reqs[i].Prompt, 20)) {
			t.Errorf("request %d: wrong tokens", i)
		}
	}
	mu.Lock()
	defer mu.Unlock()
	if largest != 4 {
		t.Errorf("largest batch %d, want 4", largest)
	}
}

// recorder keeps the logits computed for each distinct sequence.
type recorder struct {
	engine.Backend
	mu     sync.Mutex
	tokens map[kv.Cache][]int
	logits map[string][]float32 // keyed by the whole sequence so far
}

func record(b engine.Backend) *recorder {
	return &recorder{Backend: b, tokens: map[kv.Cache][]int{}, logits: map[string][]float32{}}
}

func key(tokens []int) string {
	b := make([]byte, 0, 2*len(tokens))
	for _, t := range tokens {
		b = append(b, byte(t), byte(t>>8))
	}
	return string(b)
}

func (r *recorder) Forward(segments []model.Segment) ([][]float32, error) {
	out, err := r.Backend.Forward(segments)
	r.mu.Lock()
	defer r.mu.Unlock()
	for i, s := range segments {
		history := append(r.tokens[s.Cache][:s.Pos], s.Tokens...)
		r.tokens[s.Cache] = history
		if out[i] != nil {
			r.logits[key(history)] = append([]float32(nil), out[i]...)
		}
	}
	return out, err
}

// compareWithSolo runs the same requests through the scheduler (batched) and
// the naive engine (alone), and requires equal tokens and logits.
func compareWithSolo(t *testing.T, m *model.Model, cfg Config, reqs []engine.Request) *Scheduler {
	t.Helper()
	pool := tensor.NewPool(4)
	t.Cleanup(pool.Close)

	soloRec := record(m.NewRunner(pool))
	solo, err := baseline.New(soloRec, baseline.Config{})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(solo.Close)
	batchedRec := record(m.NewRunner(pool))
	batched := newChecked(t, batchedRec, cfg)

	want := runAll(t, solo, reqs)
	got := runAll(t, batched, reqs)
	for i := range reqs {
		if !reflect.DeepEqual(got[i].Tokens, want[i].Tokens) {
			t.Errorf("request %d: batched tokens %v, solo %v", i, got[i].Tokens, want[i].Tokens)
		}
	}

	compared, worst := 0, 0.0
	for k, w := range soloRec.logits {
		g, ok := batchedRec.logits[k]
		if !ok {
			continue
		}
		compared++
		for j := range w {
			worst = math.Max(worst, math.Abs(float64(g[j]-w[j])))
		}
	}
	if compared < len(reqs) {
		t.Errorf("only %d positions compared", compared)
	}
	if worst > 1e-4 {
		t.Errorf("largest logit difference %g", worst)
	}
	t.Logf("compared logits at %d positions, largest difference %g", compared, worst)
	return batched
}

func mixedRequests(vocab int, n int, seed int64) []engine.Request {
	rng := rand.New(rand.NewSource(seed))
	reqs := make([]engine.Request, n)
	for i := range reqs {
		prompt := []int{1}
		for l := rng.Intn(30); l > 0; l-- {
			prompt = append(prompt, 3+rng.Intn(vocab-3))
		}
		reqs[i] = engine.Request{Prompt: prompt, MaxTokens: 1 + rng.Intn(24), IgnoreEOS: true}
		if i%3 == 0 { // some requests sample, with their own seed
			reqs[i].Sampling = sampler.Params{Temperature: 0.9, TopP: 0.95, Seed: int64(i)}
		}
	}
	return reqs
}

var smallModel = model.Config{Dim: 32, HiddenDim: 48, Layers: 3, Heads: 4, KVHeads: 2, VocabSize: 97, SeqLen: 64}

func TestBatchedMatchesSolo(t *testing.T) {
	m, err := model.NewRandom(smallModel, 7)
	if err != nil {
		t.Fatal(err)
	}
	compareWithSolo(t, m, Config{MaxBatch: 8}, mixedRequests(smallModel.VocabSize, 24, 1))
}

// A pool far too small for the batch forces preemption and recomputation,
// which must not change any output, sampled ones included.
func TestPreemptionPreservesOutput(t *testing.T) {
	m, err := model.NewRandom(smallModel, 7)
	if err != nil {
		t.Fatal(err)
	}
	s := compareWithSolo(t, m, Config{MaxBatch: 8, BlockSize: 4, Blocks: 16}, mixedRequests(smallModel.VocabSize, 24, 2))
	enginetest.WaitIdle(t, s)
	if n := s.Stats().Preemptions; n == 0 {
		t.Error("the test did not cause any preemption")
	} else {
		t.Logf("%d preemptions", n)
	}
}

func TestBatchedMatchesSoloTinyStories(t *testing.T) {
	const path = "../../models/stories260K.bin"
	if _, err := os.Stat(path); err != nil {
		t.Skip("stories260K.bin not downloaded; see scripts/fetch_model")
	}
	m, err := model.Load(path)
	if err != nil {
		t.Fatal(err)
	}
	compareWithSolo(t, m, Config{MaxBatch: 8, Blocks: 40}, mixedRequests(m.Config().VocabSize, 16, 3))
}

func TestRejectsRequestThatCannotFit(t *testing.T) {
	s := newSched(t, engine.NewFake(engine.FakeConfig{}), Config{BlockSize: 4, Blocks: 4})
	_, err := s.Submit(context.Background(), engine.Request{Prompt: enginetest.Prompt(1, 8), MaxTokens: 10})
	if !errors.Is(err, engine.ErrInvalidRequest) {
		t.Fatalf("err = %v", err)
	}
	// 8 prompt tokens and 9 generated need exactly 16 positions.
	got := enginetest.Collect(t, submit(t, s, engine.Request{Prompt: enginetest.Prompt(1, 8), MaxTokens: 9}))
	if len(got.Tokens) != 9 {
		t.Errorf("got %d tokens", len(got.Tokens))
	}
}

// A long request must finish even though short ones keep arriving and the pool
// is contended.
func TestNoStarvation(t *testing.T) {
	fake := engine.NewFake(engine.FakeConfig{})
	s := newChecked(t, fake, Config{MaxBatch: 4, BlockSize: 8, Blocks: 24, MaxQueue: 10000})

	ctx, cancel := context.WithCancel(context.Background())
	var wg sync.WaitGroup
	wg.Add(1)
	go func() {
		defer wg.Done()
		for i := 0; ctx.Err() == nil; i++ {
			ch, err := s.Submit(ctx, engine.Request{Prompt: enginetest.Prompt(int64(i), 12), MaxTokens: 8})
			if err != nil {
				time.Sleep(time.Millisecond)
				continue
			}
			go func() {
				for range ch {
				}
			}()
			if s.Stats().Waiting > 50 {
				time.Sleep(time.Millisecond)
			}
		}
	}()

	time.Sleep(20 * time.Millisecond) // let a backlog build
	prompt := enginetest.Prompt(99, 100)
	long := enginetest.Collect(t, submit(t, s, engine.Request{Prompt: prompt, MaxTokens: 80}))
	cancel()
	wg.Wait()
	if !reflect.DeepEqual(long.Tokens, fake.Reference(prompt, 80)) {
		t.Errorf("long request: %d tokens, %+v", len(long.Tokens), long.Final)
	}
	enginetest.WaitIdle(t, s)
}

// Requests are admitted in arrival order.
func TestAdmissionIsFirstComeFirstServed(t *testing.T) {
	var mu sync.Mutex
	var order []int
	seen := map[kv.Cache]bool{}
	fake := engine.NewFake(engine.FakeConfig{PerCall: time.Millisecond, OnForward: func(segs []model.Segment) error {
		mu.Lock()
		defer mu.Unlock()
		for _, s := range segs {
			if !seen[s.Cache] {
				seen[s.Cache] = true
				order = append(order, len(s.Tokens))
			}
		}
		return nil
	}})
	s := newSched(t, fake, Config{MaxBatch: 2})
	var reqs []engine.Request
	for i := 0; i < 8; i++ { // prompt length identifies the request
		reqs = append(reqs, engine.Request{Prompt: enginetest.Prompt(1, 2+i), MaxTokens: 5})
	}
	runAll(t, s, reqs)
	mu.Lock()
	defer mu.Unlock()
	if want := []int{2, 3, 4, 5, 6, 7, 8, 9}; !reflect.DeepEqual(order, want) {
		t.Errorf("admission order %v", order)
	}
}

func TestBackendErrorFailsBatchAndRecovers(t *testing.T) {
	boom := errors.New("boom")
	var mu sync.Mutex
	fail := true
	fake := engine.NewFake(engine.FakeConfig{OnForward: func([]model.Segment) error {
		mu.Lock()
		defer mu.Unlock()
		if fail {
			return boom
		}
		return nil
	}})
	s := newChecked(t, fake, Config{})
	got := enginetest.Collect(t, submit(t, s, engine.Request{Prompt: enginetest.Prompt(1, 4), MaxTokens: 3}))
	if got.Final.Finish != engine.FinishError || !errors.Is(got.Final.Err, boom) {
		t.Fatalf("final %+v", got.Final)
	}
	enginetest.WaitIdle(t, s)
	mu.Lock()
	fail = false
	mu.Unlock()
	got = enginetest.Collect(t, submit(t, s, engine.Request{Prompt: enginetest.Prompt(1, 4), MaxTokens: 3}))
	if len(got.Tokens) != 3 {
		t.Errorf("after the error: %+v", got.Final)
	}
}

// TestStress throws random concurrent requests and cancellations at a small
// pool. Every response that completes must equal the reference, and no block
// may be lost.
func TestStress(t *testing.T) {
	rounds := 12
	if testing.Short() {
		rounds = 1
	}
	for round := 0; round < rounds; round++ {
		rng := rand.New(rand.NewSource(int64(round)))
		fake := engine.NewFake(engine.FakeConfig{PerCall: time.Duration(rng.Intn(200)) * time.Microsecond, EOSAt: 100})
		cfg := Config{MaxBatch: 1 + rng.Intn(16), BlockSize: 1 + rng.Intn(16), MaxQueue: 1000}
		cfg.Blocks = (96+cfg.BlockSize-1)/cfg.BlockSize + rng.Intn(60)
		cfg.PrefixCache = round%2 == 1
		if round%3 != 0 {
			cfg.PrefillChunk = 1 + rng.Intn(24)
		}
		if round%4 >= 2 {
			cfg.Policy, cfg.MaxSkips = ShortestPromptFirst, 1+rng.Intn(20)
		}
		s := newChecked(t, fake, cfg)

		var wg sync.WaitGroup
		for c := 0; c < 120; c++ {
			// A few seeds, so that prompts often share prefixes.
			prompt := enginetest.Prompt(int64(rng.Intn(6)), 1+rng.Intn(48))
			maxTokens := 1 + rng.Intn(48)
			var cancelAfter time.Duration = -1
			if rng.Intn(3) == 0 {
				cancelAfter = time.Duration(rng.Intn(4000)) * time.Microsecond
			}
			if rng.Intn(4) == 0 {
				time.Sleep(time.Duration(rng.Intn(300)) * time.Microsecond)
			}
			wg.Add(1)
			go func() {
				defer wg.Done()
				ctx, cancel := context.WithCancel(context.Background())
				defer cancel()
				if cancelAfter >= 0 {
					timer := time.AfterFunc(cancelAfter, cancel)
					defer timer.Stop()
				}
				ch, err := s.Submit(ctx, engine.Request{Prompt: prompt, MaxTokens: maxTokens})
				if err != nil {
					t.Error(err)
					return
				}
				got := enginetest.Collect(t, ch)
				want := fake.Reference(prompt, maxTokens)
				if got.Final.Finish == engine.FinishCancelled {
					if cancelAfter < 0 {
						t.Error("cancelled without being asked")
					}
					if len(got.Tokens) < len(want) {
						want = want[:len(got.Tokens)]
					}
				}
				if len(got.Tokens) != len(want) || (len(want) > 0 && !reflect.DeepEqual(got.Tokens, want)) {
					t.Errorf("round %d: finish %s, tokens %v, want %v", round, got.Final.Finish, got.Tokens, want)
				}
			}()
		}
		wg.Wait()
		enginetest.WaitIdle(t, s)
		s.Close()
		st := s.Stats()
		var finished int64
		for _, n := range st.Finished {
			finished += n
		}
		if finished != 120 {
			t.Errorf("round %d: %d requests finished, want 120", round, finished)
		}
		t.Logf("round %d: chunk %d, %v", round, cfg.PrefillChunk, cfg.Policy)
		t.Logf("round %d: batch %d, block %d x %d, cache %v, %d preemptions, %d cached tokens, %d evictions, finished %v",
			round, cfg.MaxBatch, cfg.BlockSize, cfg.Blocks, cfg.PrefixCache, st.Preemptions, st.PrefixHitTokens, st.PrefixEvictions, st.Finished)
	}
}
