// Package model loads llama2.c checkpoints and runs the Llama forward pass:
// RMSNorm, rotary position embeddings, grouped-query attention, SwiGLU
// feed-forward and the output projection.
package model

import "math"

// Model holds the weights of a loaded model. It is immutable and safe for
// concurrent use; per-call buffers live in a Runner.
type Model struct {
	cfg Config
	w   weights
	// Rotary tables, SeqLen rows of HeadSize/2 angles.
	cos, sin []float32
	// quant, when set, replaces the matrices in w, whose data is then dropped.
	quant *quantWeights
}

func newModel(cfg Config, w weights) *Model {
	half := cfg.HeadSize() / 2
	m := &Model{cfg: cfg, w: w, cos: make([]float32, cfg.SeqLen*half), sin: make([]float32, cfg.SeqLen*half)}
	for i := 0; i < half; i++ {
		freq := 1 / math.Pow(10000, float64(2*i)/float64(cfg.HeadSize()))
		for pos := 0; pos < cfg.SeqLen; pos++ {
			s, c := math.Sincos(float64(pos) * freq)
			m.cos[pos*half+i], m.sin[pos*half+i] = float32(c), float32(s)
		}
	}
	return m
}

// Config returns the model's hyperparameters.
func (m *Model) Config() Config { return m.cfg }

// rotate applies the rotary embedding for position pos to every head of x.
func (m *Model) rotate(x []float32, pos int) {
	head := m.cfg.HeadSize()
	half := head / 2
	cos := m.cos[pos*half : (pos+1)*half]
	sin := m.sin[pos*half : (pos+1)*half]
	for h := 0; h+head <= len(x); h += head {
		v := x[h : h+head]
		for i := 0; i < half; i++ {
			a, b := v[2*i], v[2*i+1]
			v[2*i] = a*cos[i] - b*sin[i]
			v[2*i+1] = a*sin[i] + b*cos[i]
		}
	}
}
