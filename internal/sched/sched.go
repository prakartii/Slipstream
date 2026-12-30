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
	"github.com/prakartii/Slipstream/internal/prefix"
	"github.com/prakartii/Slipstream/internal/sampler"
)

// Config sets the limits of a Scheduler. Zero values select the defaults.
type Config struct {
	MaxBatch  int // sequences running at once, default 32
	BlockSize int // token positions per KV block, default 16
	// Blocks is the size of the KV pool. By default it is whatever fits in
	// DefaultKVBytes, but no more than twice what MaxBatch sequences of the
	// model's full context length need, and never less than one such sequence.
	Blocks   int
	MaxQueue int // waiting requests, default 256
	// PrefixCache shares the KV blocks of common prompt prefixes between
	// requests.
	PrefixCache bool
	// Policy chooses which waiting request is admitted next, default FCFS.
	Policy Policy
	// MaxSkips bounds how often ShortestPromptFirst may pass over the oldest
	// waiting request before it must be admitted next, default 64.
	MaxSkips int
	// PrefillChunk caps the prompt tokens computed in one iteration, so that
	// long prompts do not delay sequences that are decoding. Zero means no cap.
	PrefillChunk int
}

// Policy is an admission order.
type Policy int

const (
	// FCFS serves requests in arrival order: admission, and the prefill budget
	// when PrefillChunk is set.
	FCFS Policy = iota
	// ShortestPromptFirst prefers the request with the fewest prompt tokens to
	// compute, for both.
	ShortestPromptFirst
)

var policyNames = map[Policy]string{FCFS: "fcfs", ShortestPromptFirst: "spf"}

func (p Policy) String() string { return policyNames[p] }

// ParsePolicy converts "fcfs" or "spf".
func ParsePolicy(s string) (Policy, error) {
	for p, name := range policyNames {
		if s == name {
			return p, nil
		}
	}
	return 0, fmt.Errorf("sched: unknown policy %q (want fcfs or spf)", s)
}

func (c *Config) setDefaults(m model.Config) {
	if c.MaxBatch <= 0 {
		c.MaxBatch = 32
	}
	if c.BlockSize <= 0 {
		c.BlockSize = 16
	}
	if c.Blocks <= 0 {
		context := (m.SeqLen + c.BlockSize - 1) / c.BlockSize
		block := kv.PoolConfig{BlockSize: c.BlockSize, Layers: m.Layers, KVDim: m.KVDim()}.BytesPerBlock()
		c.Blocks = max(context, min(DefaultKVBytes/block, 2*c.MaxBatch*context))
	}
	if c.MaxQueue <= 0 {
		c.MaxQueue = 256
	}
	if c.MaxSkips <= 0 {
		c.MaxSkips = 64
	}
}

// DefaultKVBytes is the memory budget of the default KV pool.
const DefaultKVBytes = 256 << 20

// Scheduler implements engine.Engine with continuous batching.
type Scheduler struct {
	cfg     Config
	backend engine.Backend
	blocks  *kv.BlockPool
	cache   *prefix.Cache // nil when prefix caching is off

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

	// check, when set by tests, runs after every iteration; observe sees the
	// logits each token is sampled from.
	check   func()
	observe func(history []int, logits []float32)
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

	admitted     bool // has been admitted before
	cachedTokens int  // prompt tokens found in the cache at first admission
	indexed      int  // full blocks of table already in the prefix cache
	skipped      int  // times passed over while the oldest waiting
	starved      int  // iterations in a row without a share of the prefill budget
	share        int  // prompt tokens to compute this iteration, if prefilling
}

// prefilling reports whether the sequence's next computation is prompt work
// (including recomputation after preemption) rather than one decoded token.
func (q *sequence) prefilling() bool {
	return q.generated == 0 || len(q.history)-q.table.Len() > 1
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
	if cfg.PrefixCache {
		s.cache = prefix.New(blocks)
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
	final.CachedTokens = seq.cachedTokens
	seq.events <- final
	close(seq.events)
}

// admit starts waiting sequences while batch slots and KV blocks allow.
func (s *Scheduler) admit() {
	for len(s.running) < s.cfg.MaxBatch && len(s.waiting) > 0 {
		at := s.next()
		seq := s.waiting[at]
		table := s.openTable(seq.history)
		// Keep a block of headroom per running sequence, so that admitting does
		// not immediately force a preemption. A lone sequence is known to fit.
		if len(s.running) > 0 && table.Needed(len(seq.history)-table.Len())+len(s.running) > s.available() {
			table.Reset()
			return
		}
		if at > 0 {
			s.waiting[0].skipped++
		}
		s.waiting = append(s.waiting[:at], s.waiting[at+1:]...)
		seq.table = table
		seq.indexed = table.Len() / s.cfg.BlockSize
		if !seq.admitted {
			seq.admitted = true
			seq.cachedTokens = table.Len()
			if s.cache != nil {
				s.counts.PrefixLookupTokens += int64(len(seq.history))
				s.counts.PrefixHitTokens += int64(table.Len())
			}
		}
		// Insert by arrival, which is where preemption order comes from.
		at = sort.Search(len(s.running), func(i int) bool { return s.running[i].id > seq.id })
		s.running = append(s.running, nil)
		copy(s.running[at+1:], s.running[at:])
		s.running[at] = seq
	}
}

// next returns the index in waiting of the request to admit. A request that
// does not fit blocks those behind it under either policy, so nothing that has
// been chosen can be starved of blocks.
func (s *Scheduler) next() int {
	if s.cfg.Policy != ShortestPromptFirst || s.waiting[0].skipped >= s.cfg.MaxSkips {
		return 0
	}
	best := 0
	for i, seq := range s.waiting {
		if len(seq.history) < len(s.waiting[best].history) {
			best = i
		}
	}
	return best
}

// openTable returns a block table for tokens that already covers whatever the
// prefix cache holds of them. At least one token is always left to compute,
// since its logits are needed; if the cache holds that one too, its block is
// copied on write.
func (s *Scheduler) openTable(tokens []int) *kv.Table {
	if s.cache == nil {
		return kv.NewTable(s.blocks)
	}
	blocks := s.cache.Lookup(tokens)
	n := len(blocks) * s.cfg.BlockSize
	if n >= len(tokens) {
		n = len(tokens) - 1
		blocks = blocks[:s.blocks.BlocksFor(n)]
	}
	return kv.NewSharedTable(s.blocks, blocks, n)
}

// available is how many blocks could be allocated, counting cached blocks that
// could be evicted.
func (s *Scheduler) available() int {
	if s.cache == nil {
		return s.blocks.Free()
	}
	return s.blocks.Free() + s.cache.Evictable()
}

// preempt takes a sequence off the batch and frees its blocks. Its tokens and
// sampler state are kept, and the keys and values are recomputed later.
func (s *Scheduler) preempt(seq *sequence) {
	seq.table.Reset()
	seq.table = nil
	seq.share, seq.starved = 0, 0
	at := sort.Search(len(s.waiting), func(i int) bool { return s.waiting[i].id > seq.id })
	s.waiting = append(s.waiting, nil)
	copy(s.waiting[at+1:], s.waiting[at:])
	s.waiting[at] = seq
	s.counts.Preemptions++
}

// allocate divides the PrefillChunk budget between the prefilling sequences,
// in the order the policy prefers them. Under shortest-prompt-first, one that
// has gone MaxSkips iterations without a share is served first.
func (s *Scheduler) allocate() {
	if s.cfg.PrefillChunk <= 0 {
		return
	}
	var prefilling []*sequence
	for _, seq := range s.running { // arrival order
		if seq.prefilling() {
			prefilling = append(prefilling, seq)
		}
	}
	if s.cfg.Policy == ShortestPromptFirst {
		rank := func(q *sequence) int {
			if q.starved >= s.cfg.MaxSkips {
				return 0
			}
			return len(q.history) - q.table.Len()
		}
		sort.SliceStable(prefilling, func(i, j int) bool { return rank(prefilling[i]) < rank(prefilling[j]) })
	}
	budget := s.cfg.PrefillChunk
	for _, seq := range prefilling {
		seq.share = min(budget, len(seq.history)-seq.table.Len())
		budget -= seq.share
		if seq.share == 0 {
			seq.starved++
		} else {
			seq.starved = 0
		}
	}
}

// plan chooses what each running sequence computes this iteration and reserves
// the KV positions for it. A decoding sequence always computes its one new
// token; a prefilling one computes its share of the budget, and sits the
// iteration out if that is nothing. If the pool runs short, plan first evicts
// cached blocks and then preempts the youngest sequences.
func (s *Scheduler) plan() ([]*sequence, []model.Segment) {
	s.allocate()
	batch := make([]*sequence, 0, len(s.running))
	segments := make([]model.Segment, 0, len(s.running))
	for i := 0; i < len(s.running); i++ {
		seq := s.running[i]
		pos := seq.table.Len()
		tokens := seq.history[pos:]
		partial := false
		if s.cfg.PrefillChunk > 0 && seq.prefilling() {
			if seq.share == 0 {
				continue
			}
			if seq.share < len(tokens) {
				tokens, partial = tokens[:seq.share], true
			}
		}
		// Make room, preempting from the young end if eviction is not enough.
		// Only sequences after i, which have no segment yet, or i itself can be
		// chosen.
		for short := seq.table.Needed(len(tokens)) - s.blocks.Free(); short > 0; short = seq.table.Needed(len(tokens)) - s.blocks.Free() {
			if s.cache != nil && s.cache.Evict(short) > 0 {
				continue
			}
			if len(s.running) <= i+1 {
				break
			}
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
		segments = append(segments, model.Segment{Cache: seq.table, Pos: pos, Tokens: tokens, NoLogits: partial})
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
	// The new blocks now hold real keys and values, so others may share them.
	// This comes before sampling, which may free a finished sequence's table.
	if s.cache != nil {
		for _, seq := range batch {
			if full := seq.table.Len() / s.cfg.BlockSize; full > seq.indexed {
				s.cache.Insert(seq.history, seq.table)
				seq.indexed = full
			}
		}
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
		if s.observe != nil {
			s.observe(seq.history, logits[i])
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
	cached := 0
	if s.cache != nil {
		cached = s.cache.Evictable()
		s.stats.PrefixEvictions = s.cache.Evictions()
	}
	s.stats.BlocksUsed, s.stats.BlocksCached, s.stats.BlocksFree = s.blocks.Used()-cached, cached, s.blocks.Free()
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
