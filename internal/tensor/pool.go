package tensor

import (
	"sync"
	"sync/atomic"
)

// Pool is a fixed set of goroutines that split loops between them. The calling
// goroutine always takes part, so a Pool of size n starts n-1 goroutines.
//
// A nil *Pool is valid and runs everything on the caller.
type Pool struct {
	size      int
	jobs      chan *job
	closeOnce sync.Once
	exited    sync.WaitGroup
}

type job struct {
	fn     func(lo, hi int)
	n      int
	grain  int
	next   atomic.Int64
	chunks sync.WaitGroup
}

// run claims chunks until none are left. Chunks are claimed dynamically so that
// a slow core (an efficiency core, or a preempted thread) takes fewer of them.
func (j *job) run() {
	for {
		lo := int(j.next.Add(int64(j.grain))) - j.grain
		if lo >= j.n {
			return
		}
		hi := lo + j.grain
		if hi > j.n {
			hi = j.n
		}
		j.fn(lo, hi)
		j.chunks.Done()
	}
}

// NewPool returns a pool that runs loops on up to size goroutines. Sizes below
// one are treated as one. Call Close to stop the workers.
func NewPool(size int) *Pool {
	if size < 1 {
		size = 1
	}
	p := &Pool{size: size, jobs: make(chan *job, size)}
	for i := 1; i < size; i++ {
		p.exited.Add(1)
		go func() {
			defer p.exited.Done()
			for j := range p.jobs {
				j.run()
			}
		}()
	}
	return p
}

// Size reports how many goroutines a loop can use.
func (p *Pool) Size() int {
	if p == nil {
		return 1
	}
	return p.size
}

// Close stops the workers. It must not race with For.
func (p *Pool) Close() {
	if p == nil {
		return
	}
	p.closeOnce.Do(func() {
		close(p.jobs)
		p.exited.Wait()
	})
}

// For calls fn over disjoint ranges covering [0, n), each at most grain long,
// and returns when all calls have finished. fn must be safe to call
// concurrently and must not panic.
func (p *Pool) For(n, grain int, fn func(lo, hi int)) {
	if n <= 0 {
		return
	}
	if grain < 1 {
		grain = 1
	}
	if p == nil || p.size == 1 || n <= grain {
		fn(0, n)
		return
	}
	chunks := (n + grain - 1) / grain
	j := &job{fn: fn, n: n, grain: grain}
	j.chunks.Add(chunks)

	helpers := p.size - 1
	if helpers > chunks-1 {
		helpers = chunks - 1
	}
wake:
	for i := 0; i < helpers; i++ {
		select {
		case p.jobs <- j:
		default: // every worker already has work queued
			break wake
		}
	}
	j.run()
	j.chunks.Wait()
}
