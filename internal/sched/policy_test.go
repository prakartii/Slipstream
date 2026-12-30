package sched

import (
	"context"
	"reflect"
	"sync"
	"testing"

	"github.com/prakartii/Slipstream/internal/engine"
	"github.com/prakartii/Slipstream/internal/enginetest"
	"github.com/prakartii/Slipstream/internal/kv"
	"github.com/prakartii/Slipstream/internal/model"
)

// gate is a fake backend whose first forward pass blocks until released, so a
// test can queue requests while the scheduler is busy and then watch the order
// in which it takes them.
type gate struct {
	*engine.Fake
	release chan struct{}

	mu       sync.Mutex
	admitted []int // prompt length of each sequence, in order of first batch
	seen     map[kv.Cache]bool
}

func newGate() *gate {
	g := &gate{release: make(chan struct{}), seen: map[kv.Cache]bool{}}
	var once sync.Once
	g.Fake = engine.NewFake(engine.FakeConfig{OnForward: func(segs []model.Segment) error {
		once.Do(func() { <-g.release })
		g.mu.Lock()
		defer g.mu.Unlock()
		for _, s := range segs {
			if !g.seen[s.Cache] {
				g.seen[s.Cache] = true
				g.admitted = append(g.admitted, len(s.Tokens))
			}
		}
		return nil
	}})
	return g
}

// admissionOrder queues prompts of the given lengths behind a blocked first
// request and returns the order in which they ran.
func admissionOrder(t *testing.T, cfg Config, lengths []int) []int {
	t.Helper()
	g := newGate()
	cfg.MaxBatch = 1
	s := newSched(t, g, cfg)
	first := submit(t, s, engine.Request{Prompt: enginetest.Prompt(0, 1), MaxTokens: 1})
	var streams []<-chan engine.Event
	for _, n := range lengths {
		streams = append(streams, submit(t, s, engine.Request{Prompt: enginetest.Prompt(1, n), MaxTokens: 1}))
	}
	close(g.release)
	for _, ch := range append(streams, first) {
		enginetest.Collect(t, ch)
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.admitted[1:]
}

func TestPolicies(t *testing.T) {
	lengths := []int{30, 5, 20, 10, 5}
	if got := admissionOrder(t, Config{}, lengths); !reflect.DeepEqual(got, lengths) {
		t.Errorf("fcfs order %v", got)
	}
	if got, want := admissionOrder(t, Config{Policy: ShortestPromptFirst}, lengths), []int{5, 5, 10, 20, 30}; !reflect.DeepEqual(got, want) {
		t.Errorf("spf order %v, want %v", got, want)
	}
}

// Shortest-prompt-first must not starve a long prompt behind short ones.
func TestShortestPromptFirstAges(t *testing.T) {
	got := admissionOrder(t, Config{Policy: ShortestPromptFirst, MaxSkips: 3}, []int{40, 2, 3, 4, 5, 6, 7})
	if want := []int{2, 3, 4, 40, 5, 6, 7}; !reflect.DeepEqual(got, want) {
		t.Errorf("order %v, want %v", got, want)
	}
}

func TestParsePolicy(t *testing.T) {
	for _, p := range []Policy{FCFS, ShortestPromptFirst} {
		if got, err := ParsePolicy(p.String()); err != nil || got != p {
			t.Errorf("ParsePolicy(%q) = %v, %v", p.String(), got, err)
		}
	}
	if _, err := ParsePolicy("lifo"); err == nil {
		t.Error("expected an error")
	}
}

// With a chunk size, no iteration computes more prompt tokens than that, a
// decoding sequence keeps advancing while a long prompt is prefilled, and the
// output is unchanged.
func TestChunkedPrefill(t *testing.T) {
	const chunk = 8
	var mu sync.Mutex
	var batches [][]int // token count of each segment
	started := make(chan struct{})
	var once sync.Once
	proceed := make(chan struct{})
	fake := engine.NewFake(engine.FakeConfig{OnForward: func(segs []model.Segment) error {
		mu.Lock()
		var b []int
		for _, s := range segs {
			b = append(b, len(s.Tokens))
		}
		batches = append(batches, b)
		n := len(batches)
		mu.Unlock()
		if n == 3 { // the short request is now decoding
			once.Do(func() { close(started) })
			<-proceed
		}
		return nil
	}})
	s := newChecked(t, fake, Config{PrefillChunk: chunk})

	short, long := enginetest.Prompt(1, 3), enginetest.Prompt(2, 100)
	a := submit(t, s, engine.Request{Prompt: short, MaxTokens: 30})
	<-started
	b, err := s.Submit(context.Background(), engine.Request{Prompt: long, MaxTokens: 5})
	if err != nil {
		t.Fatal(err)
	}
	close(proceed)

	if got := enginetest.Collect(t, b); !reflect.DeepEqual(got.Tokens, fake.Reference(long, 5)) {
		t.Errorf("long prompt: tokens %v", got.Tokens)
	}
	if got := enginetest.Collect(t, a); !reflect.DeepEqual(got.Tokens, fake.Reference(short, 30)) {
		t.Errorf("short prompt: tokens %v", got.Tokens)
	}

	mu.Lock()
	defer mu.Unlock()
	together := 0
	for i, batch := range batches {
		prefill := 0
		for _, n := range batch {
			if n > 1 {
				prefill += n
			}
		}
		if prefill > chunk {
			t.Errorf("iteration %d prefilled %d tokens", i, prefill)
		}
		if len(batch) == 2 && batch[0] == 1 && batch[1] == chunk {
			together++
		}
	}
	// 100 tokens in chunks of 8 is 12 full chunks and one of 4.
	if together != 12 {
		t.Errorf("%d iterations decoded and prefilled together, want 12", together)
	}
}

// prefillOrder queues prompts behind a blocked request and reports which
// sequence (by prompt length) finished prefilling first, second and so on.
func prefillOrder(t *testing.T, cfg Config, lengths []int) []int {
	t.Helper()
	var mu sync.Mutex
	var finished []int
	prompts := map[kv.Cache]int{}
	release := make(chan struct{})
	var once sync.Once
	fake := engine.NewFake(engine.FakeConfig{OnForward: func(segs []model.Segment) error {
		once.Do(func() { <-release })
		mu.Lock()
		defer mu.Unlock()
		for _, s := range segs {
			prompts[s.Cache] = s.Pos + len(s.Tokens)
			if !s.NoLogits {
				finished = append(finished, prompts[s.Cache])
			}
		}
		return nil
	}})
	s := newChecked(t, fake, cfg)
	streams := []<-chan engine.Event{submit(t, s, engine.Request{Prompt: enginetest.Prompt(0, 1), MaxTokens: 1})}
	for _, n := range lengths {
		streams = append(streams, submit(t, s, engine.Request{Prompt: enginetest.Prompt(1, n), MaxTokens: 1}))
	}
	close(release)
	for _, ch := range streams {
		enginetest.Collect(t, ch)
	}
	mu.Lock()
	defer mu.Unlock()
	return finished[1:]
}

// The policy also orders the prefill budget: first come first served makes a
// short prompt wait for a long one ahead of it, shortest first does not.
func TestPolicyOrdersPrefillBudget(t *testing.T) {
	lengths := []int{60, 6, 30}
	if got := prefillOrder(t, Config{PrefillChunk: 8}, lengths); !reflect.DeepEqual(got, []int{60, 6, 30}) {
		t.Errorf("fcfs finished %v", got)
	}
	if got := prefillOrder(t, Config{PrefillChunk: 8, Policy: ShortestPromptFirst}, lengths); !reflect.DeepEqual(got, []int{6, 30, 60}) {
		t.Errorf("spf finished %v", got)
	}
	// With aging after one missed iteration, the long prompt is not put off
	// until the others are done.
	got := prefillOrder(t, Config{PrefillChunk: 8, Policy: ShortestPromptFirst, MaxSkips: 1}, []int{16, 8, 8, 8, 8, 8})
	if got[len(got)-1] == 16 {
		t.Errorf("aging did not help: finished %v", got)
	}
}
