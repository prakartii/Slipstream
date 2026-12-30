package loadgen

import (
	"fmt"
	"math/rand"
)

// Workload kinds.
const (
	Unique = "unique" // every prompt is different from the start
	Shared = "shared" // prompts begin with one of a few common prefixes
)

// Workload describes the requests to send. Prompts are token ids, so that their
// lengths are exact. The ids are random: the cost of a forward pass does not
// depend on which tokens it sees.
type Workload struct {
	Kind         string `json:"kind"`
	PromptTokens int    `json:"prompt_tokens"`
	PrefixTokens int    `json:"prefix_tokens,omitempty"` // of PromptTokens, for Shared
	Prefixes     int    `json:"prefixes,omitempty"`      // how many distinct ones
	MaxTokens    int    `json:"max_tokens"`
	Seed         int64  `json:"seed"`
}

// Token ids are drawn from this range, which in the Llama vocabulary holds
// ordinary words and word pieces.
const firstID, lastID = 259, 10000

// Validate reports an impossible workload.
func (w Workload) Validate() error {
	switch {
	case w.Kind != Unique && w.Kind != Shared:
		return fmt.Errorf("loadgen: unknown workload %q (want %s or %s)", w.Kind, Unique, Shared)
	case w.PromptTokens < 2 || w.MaxTokens < 1:
		return fmt.Errorf("loadgen: need at least 2 prompt tokens and 1 output token")
	case w.Kind == Shared && (w.Prefixes < 1 || w.PrefixTokens < 1 || w.PrefixTokens >= w.PromptTokens):
		return fmt.Errorf("loadgen: a shared workload needs prefixes, and a prefix shorter than the prompt")
	}
	return nil
}

func draw(seed int64, out []int, n int) []int {
	rng := rand.New(rand.NewSource(seed))
	for len(out) < n {
		out = append(out, firstID+rng.Intn(lastID-firstID))
	}
	return out
}

// Prompt returns the prompt of request i. It depends only on the workload and i.
func (w Workload) Prompt(i int) []int {
	p := []int{1} // BOS
	if w.Kind == Shared {
		p = draw(w.Seed*1_000_003+int64(i%w.Prefixes), p, w.PrefixTokens)
	}
	return draw(w.Seed*999_983+int64(i)+1<<32, p, w.PromptTokens)
}
