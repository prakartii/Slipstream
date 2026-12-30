// Package engine defines the two contracts of the system: Engine, which the
// server calls, and Backend, the forward pass underneath. It also holds the
// request semantics that every Engine implementation shares.
package engine

import (
	"context"
	"errors"
	"fmt"

	"github.com/prakartii/Slipstream/internal/model"
	"github.com/prakartii/Slipstream/internal/sampler"
	"github.com/prakartii/Slipstream/internal/tokenizer"
)

// Backend runs the model. *model.Runner is the real one and Fake the weightless
// one. A Backend is driven by a single goroutine.
type Backend interface {
	Config() model.Config
	// Forward runs one batch and returns the next-token logits of each segment,
	// valid until the next call.
	Forward(segments []model.Segment) ([][]float32, error)
}

var (
	// ErrQueueFull means too many requests are already waiting.
	ErrQueueFull = errors.New("engine: queue is full")
	// ErrClosed means the engine is shutting down.
	ErrClosed = errors.New("engine: closed")
	// ErrInvalidRequest means a request can never be served as given.
	ErrInvalidRequest = errors.New("engine: invalid request")
)

// Request asks for a continuation of a token sequence.
type Request struct {
	Prompt    []int // includes BOS; must not be modified after Submit
	MaxTokens int
	Sampling  sampler.Params
	// IgnoreEOS keeps generating past end-of-sequence, which benchmarks use to
	// get outputs of a fixed length.
	IgnoreEOS bool
	// Stop, if set, is called with each generated token, in order. Returning
	// true ends the sequence after that token. It runs on the engine's
	// goroutine and must be quick.
	Stop func(token int) bool
}

// Validate reports whether a model of the given shape can ever serve r.
func (r *Request) Validate(c model.Config) error {
	switch {
	case len(r.Prompt) == 0:
		return fmt.Errorf("%w: empty prompt", ErrInvalidRequest)
	case r.MaxTokens < 1:
		return fmt.Errorf("%w: max_tokens must be at least 1", ErrInvalidRequest)
	case len(r.Prompt) > c.SeqLen || r.MaxTokens > c.SeqLen-len(r.Prompt):
		return fmt.Errorf("%w: prompt of %d tokens plus max_tokens %d exceeds the context length %d",
			ErrInvalidRequest, len(r.Prompt), r.MaxTokens, c.SeqLen)
	}
	for _, t := range r.Prompt {
		if t < 0 || t >= c.VocabSize {
			return fmt.Errorf("%w: token id %d is outside the vocabulary", ErrInvalidRequest, t)
		}
	}
	return nil
}

// FinishReason says why a sequence ended.
type FinishReason string

// The reasons a sequence can end.
const (
	FinishStop      FinishReason = "stop"      // end of sequence or a stop condition
	FinishLength    FinishReason = "length"    // reached MaxTokens
	FinishCancelled FinishReason = "cancelled" // the request's context ended
	FinishError     FinishReason = "error"     // the engine failed; see Event.Err
)

// Event is one step of a response. The last event of a stream has a non-empty
// Finish, and the channel is closed after it.
type Event struct {
	Token    int
	HasToken bool
	Finish   FinishReason
	Err      error
	// Set on the final event.
	CompletionTokens int
	// CachedTokens is how much of the prompt was served from the prefix cache.
	CachedTokens int
}

// Judge decides the fate of a sampled token: the event to send for it, given
// that generated tokens were emitted before it. A non-empty Finish on the result
// ends the sequence.
func (r *Request) Judge(token, generated int) Event {
	if token == tokenizer.EOS && !r.IgnoreEOS {
		return Event{Finish: FinishStop, CompletionTokens: generated}
	}
	ev := Event{Token: token, HasToken: true, CompletionTokens: generated + 1}
	switch {
	case r.Stop != nil && r.Stop(token):
		ev.Finish = FinishStop
	case generated+1 >= r.MaxTokens:
		ev.Finish = FinishLength
	}
	return ev
}

// Stats is a snapshot of an engine's state and lifetime counters.
type Stats struct {
	Waiting, Running int // requests queued and in progress
	BatchSize        int // sequences in the last forward pass
	// KV pool occupancy, in blocks: held by sequences, held only by the prefix
	// cache (and so reclaimable), and free.
	BlocksUsed, BlocksCached, BlocksFree int
	PrefixEvictions                      int64 // blocks evicted from the prefix cache
	PrefixHitTokens                      int64 // prompt tokens served from the prefix cache
	PrefixLookupTokens                   int64 // prompt tokens looked up in it
	PromptTokens                         int64 // prompt tokens processed by the model
	GeneratedTokens                      int64
	Iterations, Preemptions              int64
	Finished                             map[FinishReason]int64
}

// Engine serves generation requests.
type Engine interface {
	// Submit queues a request. The returned channel delivers its events and is
	// then closed. It never blocks the engine, so a consumer may stop reading,
	// but it should cancel ctx to free the engine's resources.
	Submit(ctx context.Context, r Request) (<-chan Event, error)
	// ModelConfig describes the model being served.
	ModelConfig() model.Config
	Stats() Stats
	// Close cancels unfinished requests and stops the engine.
	Close()
}
