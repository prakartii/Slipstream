// Package sampler picks the next token from a model's logits.
package sampler

import (
	"math"
	"math/rand"
	"sort"

	"github.com/prakartii/Slipstream/internal/tensor"
)

// Params selects a sampling strategy.
type Params struct {
	// Temperature divides the logits. Zero or less selects greedy decoding, in
	// which the other fields are ignored.
	Temperature float32
	// TopK keeps only the K most likely tokens. Zero or less disables it.
	TopK int
	// TopP keeps the smallest set of most likely tokens whose probability
	// reaches P. Values outside (0, 1) disable it.
	TopP float32
	// Seed initialises the request's private random source.
	Seed int64
}

// Sampler draws tokens for one request. It is not safe for concurrent use.
type Sampler struct {
	p     Params
	rng   *rand.Rand
	probs []float32
	order []int
}

// New returns a sampler. Two samplers with equal Params given equal logits
// return equal tokens.
func New(p Params) *Sampler {
	s := &Sampler{p: p}
	if p.Temperature > 0 {
		s.rng = rand.New(rand.NewSource(p.Seed))
	}
	return s
}

// Argmax returns the index of the largest value, the lowest one on ties.
func Argmax(x []float32) int {
	best := 0
	for i, v := range x {
		if v > x[best] {
			best = i
		}
	}
	return best
}

// Sample returns a token id. It does not modify logits.
func (s *Sampler) Sample(logits []float32) int {
	if s.p.Temperature <= 0 || len(logits) < 2 {
		return Argmax(logits)
	}
	s.probs = append(s.probs[:0], logits...)
	inv := 1 / s.p.Temperature
	for i := range s.probs {
		s.probs[i] *= inv
	}
	tensor.Softmax(s.probs)

	topK := s.p.TopK
	useP := s.p.TopP > 0 && s.p.TopP < 1
	if topK <= 0 && !useP {
		draw := s.rng.Float32()
		var cum float32
		for i, p := range s.probs {
			cum += p
			if draw < cum {
				return i
			}
		}
		return Argmax(s.probs) // rounding left the total just below the draw
	}

	// Tokens below this probability cannot affect which token a top-p cut
	// lands on in a meaningful way, and skipping them keeps the sort small.
	var floor float32
	if useP && topK <= 0 {
		floor = (1 - s.p.TopP) / float32(len(s.probs)-1)
	}
	s.order = s.order[:0]
	for i, p := range s.probs {
		if p >= floor {
			s.order = append(s.order, i)
		}
	}
	sort.Slice(s.order, func(a, b int) bool {
		pa, pb := s.probs[s.order[a]], s.probs[s.order[b]]
		if pa != pb {
			return pa > pb
		}
		return s.order[a] < s.order[b]
	})
	keep := s.order
	if topK > 0 && topK < len(keep) {
		keep = keep[:topK]
	}
	var total float32
	for i, id := range keep {
		total += s.probs[id]
		if useP && total >= s.p.TopP {
			keep = keep[:i+1]
			break
		}
	}
	draw := s.rng.Float32() * total
	var cum float32
	for _, id := range keep {
		cum += s.probs[id]
		if draw < cum {
			return id
		}
	}
	if len(keep) == 0 || math.IsNaN(float64(total)) {
		return Argmax(logits)
	}
	return keep[len(keep)-1]
}
