// Package enginetest holds the behaviour every engine.Engine must have, as a
// test suite run by each implementation over the fake backend.
package enginetest

import (
	"context"
	"errors"
	"math/rand"
	"reflect"
	"sync"
	"testing"
	"time"

	"github.com/prakartii/Slipstream/internal/engine"
	"github.com/prakartii/Slipstream/internal/tokenizer"
)

// Factory builds the engine under test over a backend, with room for at least
// maxQueue waiting requests.
type Factory func(t testing.TB, backend engine.Backend, maxQueue int) engine.Engine

// Result is a fully consumed response.
type Result struct {
	Tokens []int
	Final  engine.Event
}

// Collect reads a response to its end, checking the stream's shape.
func Collect(t testing.TB, events <-chan engine.Event) Result {
	t.Helper()
	var r Result
	timeout := time.After(30 * time.Second)
	for {
		select {
		case ev, ok := <-events:
			if !ok {
				if r.Final.Finish == "" {
					t.Error("stream closed without a final event")
				}
				return r
			}
			if r.Final.Finish != "" {
				t.Errorf("event after the final one: %+v", ev)
			}
			if ev.HasToken {
				r.Tokens = append(r.Tokens, ev.Token)
			}
			if ev.Finish != "" {
				r.Final = ev
			}
		case <-timeout:
			t.Fatal("timed out waiting for a response")
		}
	}
}

func submit(t testing.TB, e engine.Engine, ctx context.Context, r engine.Request) <-chan engine.Event {
	t.Helper()
	ch, err := e.Submit(ctx, r)
	if err != nil {
		t.Fatalf("Submit: %v", err)
	}
	return ch
}

// Prompt returns a deterministic prompt of n tokens starting with BOS.
func Prompt(seed int64, n int) []int {
	rng := rand.New(rand.NewSource(seed))
	p := []int{tokenizer.BOS}
	for len(p) < n {
		p = append(p, 259+rng.Intn(95))
	}
	return p
}

// WaitIdle waits until the engine has no work and has released every KV block.
func WaitIdle(t testing.TB, e engine.Engine) {
	t.Helper()
	deadline := time.Now().Add(20 * time.Second)
	for {
		s := e.Stats()
		if s.Running == 0 && s.Waiting == 0 && s.BlocksUsed == 0 {
			return
		}
		if time.Now().After(deadline) {
			t.Fatalf("engine did not become idle: %d running, %d waiting, %d blocks used", s.Running, s.Waiting, s.BlocksUsed)
		}
		time.Sleep(time.Millisecond)
	}
}

// Run exercises the Engine contract.
func Run(t *testing.T, newEngine Factory) {
	fake := engine.NewFake(engine.FakeConfig{})

	t.Run("greedy output", func(t *testing.T) {
		e := newEngine(t, fake, 64)
		defer e.Close()
		for i, n := range []int{1, 2, 17, 100} {
			prompt := Prompt(int64(i), n)
			got := Collect(t, submit(t, e, context.Background(), engine.Request{Prompt: prompt, MaxTokens: 40}))
			if want := fake.Reference(prompt, 40); !reflect.DeepEqual(got.Tokens, want) {
				t.Errorf("prompt of %d: tokens %v, want %v", n, got.Tokens, want)
			}
			if got.Final.Finish != engine.FinishLength || got.Final.CompletionTokens != 40 {
				t.Errorf("prompt of %d: final event %+v", n, got.Final)
			}
		}
		WaitIdle(t, e)
		s := e.Stats()
		if s.GeneratedTokens != 160 || s.Finished[engine.FinishLength] != 4 {
			t.Errorf("stats: generated %d, finished %v", s.GeneratedTokens, s.Finished)
		}
	})

	t.Run("end of sequence", func(t *testing.T) {
		f := engine.NewFake(engine.FakeConfig{EOSAt: 9})
		e := newEngine(t, f, 64)
		defer e.Close()
		req := engine.Request{Prompt: Prompt(1, 4), MaxTokens: 30}
		got := Collect(t, submit(t, e, context.Background(), req))
		if len(got.Tokens) != 5 || got.Final.Finish != engine.FinishStop || got.Final.CompletionTokens != 5 {
			t.Errorf("got %d tokens, final %+v", len(got.Tokens), got.Final)
		}
		req.IgnoreEOS = true
		got = Collect(t, submit(t, e, context.Background(), req))
		if len(got.Tokens) != 30 || got.Final.Finish != engine.FinishLength {
			t.Errorf("ignoring EOS: got %d tokens, final %+v", len(got.Tokens), got.Final)
		}
		WaitIdle(t, e)
	})

	t.Run("stop function", func(t *testing.T) {
		e := newEngine(t, fake, 64)
		defer e.Close()
		var seen []int
		got := Collect(t, submit(t, e, context.Background(), engine.Request{
			Prompt: Prompt(2, 6), MaxTokens: 30,
			Stop: func(tok int) bool { seen = append(seen, tok); return len(seen) == 3 },
		}))
		if len(got.Tokens) != 3 || got.Final.Finish != engine.FinishStop || !reflect.DeepEqual(seen, got.Tokens) {
			t.Errorf("tokens %v, stop saw %v, final %+v", got.Tokens, seen, got.Final)
		}
		WaitIdle(t, e)
	})

	t.Run("invalid requests", func(t *testing.T) {
		e := newEngine(t, fake, 64)
		defer e.Close()
		for name, r := range map[string]engine.Request{
			"empty prompt":  {MaxTokens: 1},
			"no tokens":     {Prompt: Prompt(1, 3)},
			"too long":      {Prompt: Prompt(1, 500), MaxTokens: 13},
			"huge max":      {Prompt: Prompt(1, 3), MaxTokens: int(^uint(0) >> 1)},
			"unknown token": {Prompt: []int{1 << 20}, MaxTokens: 1},
		} {
			if _, err := e.Submit(context.Background(), r); !errors.Is(err, engine.ErrInvalidRequest) {
				t.Errorf("%s: err = %v", name, err)
			}
		}
	})

	t.Run("cancel running and queued", func(t *testing.T) {
		e := newEngine(t, engine.NewFake(engine.FakeConfig{PerCall: time.Millisecond}), 64)
		defer e.Close()
		ctx, cancel := context.WithCancel(context.Background())
		var streams []<-chan engine.Event
		for i := 0; i < 4; i++ {
			streams = append(streams, submit(t, e, ctx, engine.Request{Prompt: Prompt(int64(i), 10), MaxTokens: 500}))
		}
		if ev := <-streams[0]; !ev.HasToken {
			t.Fatalf("first event %+v", ev)
		}
		cancel()
		for i, ch := range streams {
			if got := Collect(t, ch); got.Final.Finish != engine.FinishCancelled {
				t.Errorf("stream %d ended with %+v", i, got.Final)
			}
		}
		WaitIdle(t, e)
		// The engine still serves afterwards.
		prompt := Prompt(9, 5)
		got := Collect(t, submit(t, e, context.Background(), engine.Request{Prompt: prompt, MaxTokens: 3}))
		if !reflect.DeepEqual(got.Tokens, fake.Reference(prompt, 3)) {
			t.Errorf("after cancel: tokens %v", got.Tokens)
		}
	})

	t.Run("queue full", func(t *testing.T) {
		e := newEngine(t, engine.NewFake(engine.FakeConfig{PerCall: 5 * time.Millisecond}), 2)
		defer e.Close()
		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()
		var err error
		for i := 0; i < 500 && err == nil; i++ {
			_, err = e.Submit(ctx, engine.Request{Prompt: Prompt(int64(i), 40), MaxTokens: 400})
		}
		if !errors.Is(err, engine.ErrQueueFull) {
			t.Fatalf("err = %v, want ErrQueueFull", err)
		}
	})

	t.Run("close", func(t *testing.T) {
		e := newEngine(t, engine.NewFake(engine.FakeConfig{PerCall: time.Millisecond}), 64)
		var streams []<-chan engine.Event
		for i := 0; i < 5; i++ {
			streams = append(streams, submit(t, e, context.Background(), engine.Request{Prompt: Prompt(int64(i), 8), MaxTokens: 500}))
		}
		e.Close()
		e.Close()
		for i, ch := range streams {
			if got := Collect(t, ch); got.Final.Finish != engine.FinishCancelled {
				t.Errorf("stream %d ended with %+v", i, got.Final)
			}
		}
		if _, err := e.Submit(context.Background(), engine.Request{Prompt: Prompt(1, 3), MaxTokens: 1}); !errors.Is(err, engine.ErrClosed) {
			t.Errorf("Submit after Close: %v", err)
		}
	})

	t.Run("concurrent clients", func(t *testing.T) {
		e := newEngine(t, fake, 1024)
		defer e.Close()
		var wg sync.WaitGroup
		for i := 0; i < 48; i++ {
			wg.Add(1)
			go func() {
				defer wg.Done()
				prompt := Prompt(int64(i), 1+i*3)
				ch, err := e.Submit(context.Background(), engine.Request{Prompt: prompt, MaxTokens: 1 + i%20})
				if err != nil {
					t.Error(err)
					return
				}
				got := Collect(t, ch)
				if want := fake.Reference(prompt, 1+i%20); !reflect.DeepEqual(got.Tokens, want) {
					t.Errorf("client %d: tokens %v, want %v", i, got.Tokens, want)
				}
			}()
		}
		wg.Wait()
		WaitIdle(t, e)
	})
}
