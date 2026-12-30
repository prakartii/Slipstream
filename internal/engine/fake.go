package engine

import (
	"fmt"
	"math"
	"time"

	"github.com/prakartii/Slipstream/internal/model"
	"github.com/prakartii/Slipstream/internal/tokenizer"
)

// FakeConfig shapes a Fake backend. Zero values select the defaults.
type FakeConfig struct {
	SeqLen int // default 512
	// PerCall and PerToken are slept on each Forward, to imitate model latency.
	PerCall  time.Duration
	PerToken time.Duration
	// EOSAt makes the fake predict end-of-sequence once a sequence reaches this
	// length. Zero means never.
	EOSAt int
	// OnForward, if set, observes each batch before it runs, and may fail it.
	OnForward func(segments []model.Segment) error
}

// Fake is a Backend without weights. The token it predicts is a hash of the
// whole sequence, which it keeps in the KV cache one position at a time: it
// reads the previous position's hash to compute the next. A scheduler that lets
// a sequence read the wrong blocks therefore produces wrong tokens.
//
// Its vocabulary is that of tokenizer.NewBytes, and it only predicts printable
// ASCII tokens (and EOS when configured).
type Fake struct {
	cfg   model.Config
	opts  FakeConfig
	first int // id of the first printable token
}

// NewFake returns a fake backend.
func NewFake(opts FakeConfig) *Fake {
	if opts.SeqLen == 0 {
		opts.SeqLen = 512
	}
	vocab := tokenizer.NewBytes().VocabSize()
	return &Fake{
		opts:  opts,
		first: 3 + 256,
		cfg:   model.Config{Dim: 8, HiddenDim: 8, Layers: 2, Heads: 2, KVHeads: 1, VocabSize: vocab, SeqLen: opts.SeqLen},
	}
}

// Config implements Backend.
func (f *Fake) Config() model.Config { return f.cfg }

func mix(h uint32, token int) uint32 {
	h ^= uint32(token) + 0x9e3779b9
	h *= 0x01000193
	return h ^ h>>15
}

// Forward implements Backend.
func (f *Fake) Forward(segments []model.Segment) ([][]float32, error) {
	if f.opts.OnForward != nil {
		if err := f.opts.OnForward(segments); err != nil {
			return nil, err
		}
	}
	tokens := 0
	for _, s := range segments {
		tokens += len(s.Tokens)
	}
	if d := f.opts.PerCall + time.Duration(tokens)*f.opts.PerToken; d > 0 {
		time.Sleep(d)
	}
	out := make([][]float32, len(segments))
	for i, s := range segments {
		if len(s.Tokens) == 0 || s.Pos+len(s.Tokens) > f.cfg.SeqLen {
			return nil, fmt.Errorf("fake: bad segment at position %d with %d tokens", s.Pos, len(s.Tokens))
		}
		var h uint32 = 2166136261
		if s.Pos > 0 {
			k, _ := s.Cache.Span(f.cfg.Layers-1, s.Pos-1)
			h = math.Float32bits(k[0])
		}
		for j, t := range s.Tokens {
			h = mix(h, t)
			for l := 0; l < f.cfg.Layers; l++ {
				k, v := s.Cache.Span(l, s.Pos+j)
				k[0], v[0] = math.Float32frombits(h), float32(t)
			}
		}
		logits := make([]float32, f.cfg.VocabSize)
		next := f.first + int(h%uint32(f.cfg.VocabSize-f.first))
		if f.opts.EOSAt > 0 && s.Pos+len(s.Tokens) >= f.opts.EOSAt {
			next = tokenizer.EOS
		}
		logits[next] = 100
		if !s.NoLogits {
			out[i] = logits
		}
	}
	return out, nil
}

// Reference returns what greedy decoding of prompt on a Fake should produce,
// computed without any cache, for use as a test oracle.
func (f *Fake) Reference(prompt []int, n int) []int {
	var h uint32 = 2166136261
	for _, t := range prompt {
		h = mix(h, t)
	}
	out := make([]int, 0, n)
	for len(out) < n {
		next := f.first + int(h%uint32(f.cfg.VocabSize-f.first))
		if f.opts.EOSAt > 0 && len(prompt)+len(out) >= f.opts.EOSAt {
			break
		}
		out = append(out, next)
		h = mix(h, next)
	}
	return out
}
