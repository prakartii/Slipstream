// Package sched is the continuous-batching scheduler: an engine.Engine that
// runs many sequences through one batched forward pass per iteration, admitting
// and retiring them between iterations.
//
// One goroutine owns the KV block pool and all sequence state. The rest of the
// program talks to it through Submit, which queues work, and through the
// response channels.
package sched

import (
	"context"
	"fmt"
	"sort"
	"sync"

	"github.com/prakartii/Slipstream/internal/engine"
	"github.com/prakartii/Slipstream/internal/kv"
	"github.com/prakartii/Slipstream/internal/model"
	"github.com/prakartii/Slipstream/internal/sampler"
)

// Config sets the limits of a Scheduler. Zero values select the defaults.
type Config struct {
	MaxBatch  int // sequences running at once, default 32
	BlockSize int // token positions per KV block, default 16
	// Blocks is the size of the KV pool. The default holds four sequences of
	// the model's full context length.
	Blocks   int
	MaxQueue int // waiting requests, default 256
}

func (c *Config) setDefaults(m model.Config) {
	if c.MaxBatch <= 0 {
		c.MaxBatch = 32
	}
	if c.BlockSize <= 0 {
		c.BlockSize = 16
	}
	if c.Blocks <= 0 {
		c.Blocks = 4 * ((m.SeqLen + c.BlockSize - 1) / c.BlockSize)
	}
	if c.MaxQueue <= 0 {
		c.MaxQueue = 256
	}
}

// Scheduler implements engine.Engine with continuous batching.
type Scheduler struct {
	cfg     Config
	backend engine.Backend
	blocks  *kv.BlockPool

	wake chan struct{}
	quit chan struct{}
	done chan struct{}
	once sync.Once

	// mu guards what Submit and Stats share with the loop.
	mu       sync.Mutex
	incoming []*sequence
	queued   int // waiting requests, including preempted ones
	closed   bool
	stats    engine.Stats

	// Owned by the loop.
	waiting []*sequence // ordered by arrival
	running []*sequence // ordered by arrival: the last is preempted first
	arrived uint64
	counts  engine.Stats // counters published to stats once per iteration

	// check, when set by tests, runs after every iteration.
	check func()
}

type sequence struct {
	id     uint64 // arrival order
	ctx    context.Context
	req    engine.Request
	events chan engine.Event

	sampler *sampler.Sampler
	// history is the prompt followed by the tokens generated so far. The first
	// table.Len() of them have their keys and values stored.
	history   []int
	generated int
	table     *kv.Table // nil while waiting
}

// New starts a scheduler over backend.
func New(backend engine.Backend, cfg Config) (*Scheduler, error) {
	s, err := newScheduler(backend, cfg)
	if err != nil {
		return nil, err
	}
	go s.loop()
	return s, nil
}

// newScheduler builds a scheduler without starting its loop.
func newScheduler(backend engine.Backend, cfg Config) (*Scheduler, error) {
	mc := backend.Config()
	cfg.setDefaults(mc)
	blocks, err := kv.NewBlockPool(kv.PoolConfig{Blocks: cfg.Blocks, BlockSize: cfg.BlockSize, Layers: mc.Layers, KVDim: mc.KVDim()})
	if err != nil {
		return nil, fmt.Errorf("sched: %w", err)
	}
	s := &Scheduler{
		cfg:     cfg,
		backend: backend,
		blocks:  blocks,
		wake:    make(chan struct{}, 1),
		quit:    make(chan struct{}),
		done:    make(chan struct{}),
	}
	s.counts.Finished = map[engine.FinishReason]int64{}
	s.publish()
	return s, nil
}

// ModelConfig implements engine.Engine.
func (s *Scheduler) ModelConfig() model.Config { return s.backend.Config() }

// Submit implements engine.Engine.
func (s *Scheduler) Submit(ctx context.Context, r engine.Request) (<-chan engine.Event, error) {
	if err := r.Validate(s.backend.Config()); err != nil {
		return nil, err
	}
	// A request that cannot fit in the pool alone would wait for ever. The
	// last generated token is never stored.
	if need := s.blocks.BlocksFor(len(r.Prompt) + r.MaxTokens - 1); need > s.cfg.Blocks {
		return nil, fmt.Errorf("%w: needs %d KV blocks but the pool has %d; use a shorter prompt or fewer tokens",
			engine.ErrInvalidRequest, need, s.cfg.Blocks)
	}
	seq := &sequence{
		ctx: ctx,
		req: r,
		// One slot per token plus the final event: the loop never blocks.
		events:  make(chan engine.Event, r.MaxTokens+1),
		sampler: sampler.New(r.Sampling),
		history: append(make([]int, 0, len(r.Prompt)+r.MaxTokens), r.Prompt...),
	}

	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return nil, engine.ErrClosed
	}
	if s.queued >= s.cfg.MaxQueue {
		return nil, engine.ErrQueueFull
	}
	s.incoming = append(s.incoming, seq)
	s.queued++
	s.stats.Waiting = s.queued
	select {
	case s.wake <- struct{}{}:
	default:
	}
	return seq.events, nil
}

// Stats implements engine.Engine.
func (s *Scheduler) Stats() engine.Stats {
	s.mu.Lock()
	defer s.mu.Unlock()
	out := s.stats
	out.Finished = make(map[engine.FinishReason]int64, len(s.stats.Finished))
	for k, v := range s.stats.Finished {
		out.Finished[k] = v
	}
	return out
}

// Close implements engine.Engine.
func (s *Scheduler) Close() {
	s.once.Do(func() {
		s.mu.Lock()
		s.closed = true
		s.mu.Unlock()
		close(s.quit)
		<-s.done
	})
}

func (s *Scheduler) loop() {
	defer close(s.done)
	for {
		select {
		case <-s.quit:
			s.shutdown()
			return
		default:
		}
		if !s.step() {
			select {
			case <-s.wake:
			case <-s.quit:
			}
		}
	}
}

// step runs one iteration and reports whether there is more work to do.
func (s *Scheduler) step() bool {
	s.receive()
	s.dropCancelled()
	s.admit()
	if len(s.running) == 0 {
		s.publish()
		return len(s.waiting) > 0
	}
	batch, segments := s.plan()
	s.run(batch, segments)
	s.publish()
	if s.check != nil {
		s.check()
	}
	return len(s.running)+len(s.waiting) > 0
}

// receive moves newly submitted requests to the waiting list.
func (s *Scheduler) receive() {
	s.mu.Lock()
	incoming := s.incoming
	s.incoming = nil
	s.mu.Unlock()
	for _, seq := range incoming {
		s.arrived++
		seq.id = s.arrived
		s.waiting = append(s.waiting, seq)
	}
}

// dropCancelled retires sequences whose context has ended, freeing their
// blocks before anything is admitted.
func (s *Scheduler) dropCancelled() {
	filter := func(list []*sequence) []*sequence {
		kept := list[:0]
		for _, seq := range list {
			if seq.ctx.Err() != nil {
				s.retire(seq, engine.Event{Finish: engine.FinishCancelled, CompletionTokens: seq.generated})
				continue
			}
			kept = append(kept, seq)
		}
		clear(list[len(kept):])
		return kept
	}
	s.running = filter(s.running)
	s.waiting = filter(s.waiting)
}

// retire frees a sequence's blocks and sends its final event.
func (s *Scheduler) retire(seq *sequence, final engine.Event) {
	if seq.table != nil {
		seq.table.Reset()
		seq.table = nil
	}
	s.counts.Finished[final.Finish]++
	seq.events <- final
	close(seq.events)
}

// admit starts waiting sequences while batch slots and KV blocks allow.
func (s *Scheduler) admit() {
	for len(s.running) < s.cfg.MaxBatch && len(s.waiting) > 0 {
		seq := s.waiting[0]
		// Keep a block of headroom per running sequence, so that admitting does
		// not immediately force a preemption. A lone sequence is known to fit.
		if len(s.running) > 0 && s.blocks.BlocksFor(len(seq.history))+len(s.running) > s.blocks.Free() {
			return
		}
		s.waiting = append(s.waiting[:0], s.waiting[1:]...)
		seq.table = kv.NewTable(s.blocks)
		// Insert by arrival, which is where preemption order comes from.
		at := sort.Search(len(s.running), func(i int) bool { return s.running[i].id > seq.id })
		s.running = append(s.running, nil)
		copy(s.running[at+1:], s.running[at:])
		s.running[at] = seq
	}
}

// preempt takes a sequence off the batch and frees its blocks. Its tokens and
// sampler state are kept, and the keys and values are recomputed later.
func (s *Scheduler) preempt(seq *sequence) {
	seq.table.Reset()
	seq.table = nil
	at := sort.Search(len(s.waiting), func(i int) bool { return s.waiting[i].id > seq.id })
	s.waiting = append(s.waiting, nil)
	copy(s.waiting[at+1:], s.waiting[at:])
	s.waiting[at] = seq
	s.counts.Preemptions++
}

// plan chooses what each running sequence computes this iteration and reserves
// the KV positions for it, preempting the youngest sequences if the pool runs
// short.
func (s *Scheduler) plan() ([]*sequence, []model.Segment) {
	batch := make([]*sequence, 0, len(s.running))
	segments := make([]model.Segment, 0, len(s.running))
	for i := 0; i < len(s.running); i++ {
		seq := s.running[i]
		pos := seq.table.Len()
		tokens := seq.history[pos:]
		// Make room by preempting from the young end. Only sequences after i,
		// which have no segment yet, or i itself can be chosen.
		for seq.table.Needed(len(tokens)) > s.blocks.Free() && len(s.running) > i+1 {
			victim := s.running[len(s.running)-1]
			s.running = s.running[:len(s.running)-1]
			s.preempt(victim)
		}
		if err := seq.table.Extend(len(tokens)); err != nil {
			s.running = s.running[:i]
			s.preempt(seq)
			break
		}
		batch = append(batch, seq)
		segments = append(segments, model.Segment{Cache: seq.table, Pos: pos, Tokens: tokens})
	}
	return batch, segments
}

// run executes the batch, then samples and retires.
func (s *Scheduler) run(batch []*sequence, segments []model.Segment) {
	if len(batch) == 0 {
		return
	}
	s.counts.Iterations++
	s.counts.BatchSize = len(batch)
	logits, err := s.backend.Forward(segments)
	if err != nil {
		err = fmt.Errorf("sched: forward pass of %d sequences: %w", len(batch), err)
		for _, seq := range batch {
			s.remove(seq)
			s.retire(seq, engine.Event{Finish: engine.FinishError, Err: err, CompletionTokens: seq.generated})
		}
		return
	}
	for i, seq := range batch {
		if len(segments[i].Tokens) > 1 {
			s.counts.PromptTokens += int64(len(segments[i].Tokens))
		} else if seq.generated == 0 {
			s.counts.PromptTokens++
		}
		if logits[i] == nil {
			continue
		}
		token := seq.sampler.Sample(logits[i])
		ev := seq.req.Judge(token, seq.generated)
		if ev.HasToken {
			seq.history = append(seq.history, token)
			seq.generated++
			s.counts.GeneratedTokens++
		}
		if ev.Finish != "" {
			s.remove(seq)
			s.retire(seq, ev)
			continue
		}
		seq.events <- ev
	}
}

// remove takes a sequence out of the running list.
func (s *Scheduler) remove(seq *sequence) {
	for i, other := range s.running {
		if other == seq {
			s.running = append(s.running[:i], s.running[i+1:]...)
			return
		}
	}
}

// publish copies the loop's counters to where Stats can read them.
func (s *Scheduler) publish() {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.queued = len(s.waiting) + len(s.incoming)
	finished := s.stats.Finished
	if finished == nil {
		finished = map[engine.FinishReason]int64{}
	}
	for k, v := range s.counts.Finished {
		finished[k] = v
	}
	s.stats = s.counts
	s.stats.Finished = finished
	s.stats.Waiting = s.queued
	s.stats.Running = len(s.running)
	if len(s.running) == 0 {
		s.stats.BatchSize = 0
	}
	s.stats.BlocksUsed, s.stats.BlocksFree = s.blocks.Used(), s.blocks.Free()
}

// shutdown cancels everything when the scheduler is closed.
func (s *Scheduler) shutdown() {
	s.receive()
	for _, list := range [][]*sequence{s.running, s.waiting} {
		for _, seq := range list {
			s.retire(seq, engine.Event{Finish: engine.FinishCancelled, CompletionTokens: seq.generated})
		}
	}
	s.running, s.waiting = nil, nil
	s.publish()
}
