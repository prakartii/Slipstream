package model

import "fmt"

// Config holds the hyperparameters of a Llama model.
type Config struct {
	Dim       int // embedding width
	HiddenDim int // feed-forward width
	Layers    int
	Heads     int // query heads
	KVHeads   int // key/value heads; fewer than Heads means grouped-query attention
	VocabSize int
	SeqLen    int // longest sequence the model supports
	// SharedOutput ties the output projection to the token embedding table.
	SharedOutput bool
}

// HeadSize is the width of one attention head.
func (c Config) HeadSize() int { return c.Dim / c.Heads }

// KVDim is the width of the key (and of the value) stored per position.
func (c Config) KVDim() int { return c.HeadSize() * c.KVHeads }

// Validate rejects configurations the forward pass cannot run, and sizes large
// enough to indicate a corrupt file.
func (c Config) Validate() error {
	within := func(name string, v, max int) error {
		if v < 1 || v > max {
			return fmt.Errorf("model: %s = %d is outside 1..%d", name, v, max)
		}
		return nil
	}
	for _, f := range []struct {
		name   string
		v, max int
	}{
		{"dim", c.Dim, 1 << 14},
		{"hidden_dim", c.HiddenDim, 1 << 16},
		{"n_layers", c.Layers, 1 << 8},
		{"n_heads", c.Heads, 1 << 8},
		{"n_kv_heads", c.KVHeads, 1 << 8},
		{"vocab_size", c.VocabSize, 1 << 20},
		{"seq_len", c.SeqLen, 1 << 17},
	} {
		if err := within(f.name, f.v, f.max); err != nil {
			return err
		}
	}
	if c.Dim%c.Heads != 0 {
		return fmt.Errorf("model: dim %d is not divisible by n_heads %d", c.Dim, c.Heads)
	}
	if c.HeadSize()%2 != 0 {
		return fmt.Errorf("model: head size %d must be even for rotary embeddings", c.HeadSize())
	}
	if c.Heads%c.KVHeads != 0 {
		return fmt.Errorf("model: n_heads %d is not divisible by n_kv_heads %d", c.Heads, c.KVHeads)
	}
	return nil
}
