// Package baseline is the naive engine that the continuous-batching scheduler
// is measured against: one request at a time, first come first served, with no
// batching across requests and no prefix cache. It uses the same model code,
// paged KV cache and sampler, so the comparison isolates scheduling.
package baseline

import (
	"context"
	"fmt"
	"sync"

	"github.com/prakartii/Slipstream/internal/engine"
	"github.com/prakartii/Slipstream/internal/kv"
	"github.com/prakartii/Slipstream/internal/model"
	"github.com/prakartii/Slipstream/internal/sampler"
)

// Config sets the limits of the naive engine.
type Config struct {
	BlockSize int // token positions per KV block, default 16
	MaxQueue  int // waiting requests beyond the one running, default 256
}

// Engine implements engine.Engine one request at a time.
type Engine struct {
	backend  engine.Backend
	blocks   *kv.BlockPool // room for exactly one full-length sequence
	maxQueue int

	wake chan struct{}
	quit chan struct{}
	done chan struct{}
	once sync.Once

	mu     sync.Mutex
	queue  []*job
	closed bool
	stats  engine.Stats
}

type job struct {
	ctx    context.Context
	req    engine.Request
	events chan engine.Event
}

// New starts a naive engine over backend.
func New(backend engine.Backend, cfg Config) (*Engine, error) {
	if cfg.BlockSize <= 0 {
		cfg.BlockSize = 16
	}
	if cfg.MaxQueue <= 0 {
		cfg.MaxQueue = 256
	}
	mc := backend.Config()
	blocks, err := kv.NewBlockPool(kv.PoolConfig{
		Blocks:    (mc.SeqLen + cfg.BlockSize - 1) / cfg.BlockSize,
		BlockSize: cfg.BlockSize,
		Layers:    mc.Layers,
		KVDim:     mc.KVDim(),
	})
	if err != nil {
		return nil, fmt.Errorf("baseline: %w", err)
	}
	e := &Engine{
		backend:  backend,
		blocks:   blocks,
		maxQueue: cfg.MaxQueue,
		wake:     make(chan struct{}, 1),
		quit:     make(chan struct{}),
		done:     make(chan struct{}),
	}
	e.stats.Finished = map[engine.FinishReason]int64{}
	e.stats.BlocksFree = blocks.Free()
	go e.loop()
	return e, nil
}

// ModelConfig implements engine.Engine.
func (e *Engine) ModelConfig() model.Config { return e.backend.Config() }

// Submit implements engine.Engine.
func (e *Engine) Submit(ctx context.Context, r engine.Request) (<-chan engine.Event, error) {
	if err := r.Validate(e.backend.Config()); err != nil {
		return nil, err
	}
	// One slot per token plus the final event: sends never block.
	j := &job{ctx: ctx, req: r, events: make(chan engine.Event, r.MaxTokens+1)}

	e.mu.Lock()
	defer e.mu.Unlock()
	if e.closed {
		return nil, engine.ErrClosed
	}
	e.dropCancelledLocked()
	if len(e.queue) >= e.maxQueue {
		return nil, engine.ErrQueueFull
	}
	e.queue = append(e.queue, j)
	e.stats.Waiting = len(e.queue)
	select {
	case e.wake <- struct{}{}:
	default:
	}
	return j.events, nil
}

// dropCancelledLocked finishes queued requests whose context has ended.
func (e *Engine) dropCancelledLocked() {
	kept := e.queue[:0]
	for _, j := range e.queue {
		if j.ctx.Err() != nil {
			e.finishLocked(j, engine.Event{Finish: engine.FinishCancelled})
			continue
		}
		kept = append(kept, j)
	}
	for i := len(kept); i < len(e.queue); i++ {
		e.queue[i] = nil
	}
	e.queue = kept
	e.stats.Waiting = len(e.queue)
}

func (e *Engine) finishLocked(j *job, ev engine.Event) {
	e.stats.Finished[ev.Finish]++
	j.events <- ev
	close(j.events)
}

func (e *Engine) next() *job {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.dropCancelledLocked()
	if len(e.queue) == 0 || e.closed {
		return nil
	}
	j := e.queue[0]
	e.queue = append(e.queue[:0], e.queue[1:]...)
	e.stats.Waiting = len(e.queue)
	e.stats.Running, e.stats.BatchSize = 1, 1
	return j
}

func (e *Engine) loop() {
	defer close(e.done)
	for {
		if j := e.next(); j != nil {
			e.serve(j)
			continue
		}
		select {
		case <-e.wake:
		case <-e.quit:
			return
		}
	}
}

// serve runs one request to completion.
func (e *Engine) serve(j *job) {
	table := kv.NewTable(e.blocks)
	final := e.decode(j, table)
	table.Reset()

	e.mu.Lock()
	defer e.mu.Unlock()
	e.stats.Running, e.stats.BatchSize = 0, 0
	e.stats.BlocksUsed, e.stats.BlocksFree = e.blocks.Used(), e.blocks.Free()
	e.finishLocked(j, final)
}

// decode emits the request's tokens and returns its final event.
func (e *Engine) decode(j *job, table *kv.Table) engine.Event {
	s := sampler.New(j.req.Sampling)
	input, generated := j.req.Prompt, 0
	fail := func(err error) engine.Event {
		return engine.Event{Finish: engine.FinishError, Err: fmt.Errorf("baseline: %w", err), CompletionTokens: generated}
	}
	for {
		select {
		case <-e.quit:
			return engine.Event{Finish: engine.FinishCancelled, CompletionTokens: generated}
		default:
		}
		if j.ctx.Err() != nil {
			return engine.Event{Finish: engine.FinishCancelled, CompletionTokens: generated}
		}
		pos := table.Len()
		if err := table.Extend(len(input)); err != nil {
			return fail(err)
		}
		logits, err := e.backend.Forward([]model.Segment{{Cache: table, Pos: pos, Tokens: input}})
		if err != nil {
			return fail(err)
		}
		token := s.Sample(logits[0])
		ev := j.req.Judge(token, generated)

		e.mu.Lock()
		e.stats.Iterations++
		if pos == 0 {
			e.stats.PromptTokens += int64(len(input))
		}
		if ev.HasToken {
			e.stats.GeneratedTokens++
		}
		e.stats.BlocksUsed, e.stats.BlocksFree = e.blocks.Used(), e.blocks.Free()
		e.mu.Unlock()

		if ev.Finish != "" {
			return ev
		}
		j.events <- ev
		generated++
		input = []int{token}
	}
}

// Stats implements engine.Engine.
func (e *Engine) Stats() engine.Stats {
	e.mu.Lock()
	defer e.mu.Unlock()
	s := e.stats
	s.Finished = make(map[engine.FinishReason]int64, len(e.stats.Finished))
	for k, v := range e.stats.Finished {
		s.Finished[k] = v
	}
	return s
}

// Close implements engine.Engine.
func (e *Engine) Close() {
	e.once.Do(func() {
		e.mu.Lock()
		e.closed = true
		queued := e.queue
		e.queue = nil
		e.stats.Waiting = 0
		for _, j := range queued {
			e.finishLocked(j, engine.Event{Finish: engine.FinishCancelled})
		}
		e.mu.Unlock()
		close(e.quit)
		<-e.done
	})
}
