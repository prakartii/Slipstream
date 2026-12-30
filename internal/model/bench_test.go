package model

import (
	"fmt"
	"math/rand"
	"runtime"
	"testing"

	"github.com/prakartii/Slipstream/internal/kv"
	"github.com/prakartii/Slipstream/internal/tensor"
)

// BenchmarkAttention measures one layer of attention for a token at the end of
// a 256-token sequence, with the flat cache and with the paged one. It uses the
// dimensions of the 15M model.
func BenchmarkAttention(b *testing.B) {
	cfg := Config{Dim: 288, HiddenDim: 768, Layers: 6, Heads: 6, KVHeads: 3, VocabSize: 64, SeqLen: 256}
	m := testModel(b, cfg)
	pool := tensor.NewPool(runtime.GOMAXPROCS(0))
	defer pool.Close()
	r := m.NewRunner(pool)
	blocks := fragmentedPool(b, cfg, cfg.SeqLen/16, 16, rand.New(rand.NewSource(1)))
	table := kv.NewTable(blocks)
	if err := table.Extend(cfg.SeqLen); err != nil {
		b.Fatal(err)
	}
	for name, cache := range map[string]kv.Cache{"contiguous": newCache(m), "paged": table} {
		b.Run(name, func(b *testing.B) {
			x := r.x.matrix(1, cfg.Dim)
			for i := range x.Data {
				x.Data[i] = 0.1
			}
			r.rows = append(r.rows[:0], row{cache: cache, pos: cfg.SeqLen - 1})
			for i := 0; i < b.N; i++ {
				r.attention(0, x)
			}
		})
	}
}

// BenchmarkForward measures one decode step of the whole model, at the shape of
// stories15M, for batches of sequences that are 64 tokens long.
func BenchmarkForward(b *testing.B) {
	cfg := Config{Dim: 288, HiddenDim: 768, Layers: 6, Heads: 6, KVHeads: 3, VocabSize: 32000, SeqLen: 256, SharedOutput: true}
	m := testModel(b, cfg)
	pool := tensor.NewPool(runtime.GOMAXPROCS(0))
	defer pool.Close()
	quantized := m.Quantize()
	for _, c := range []struct {
		weights string
		batch   int
	}{{"float32", 1}, {"float32", 8}, {"float32", 32}, {"int8", 1}, {"int8", 8}, {"int8", 32}} {
		m, batch := m, c.batch
		if c.weights == "int8" {
			m = quantized
		}
		b.Run(fmt.Sprintf("%s/batch=%d", c.weights, batch), func(b *testing.B) {
			r := m.NewRunner(pool)
			segs := make([]Segment, batch)
			for i := range segs {
				segs[i] = Segment{Cache: newCache(m), Pos: 64, Tokens: []int{i + 1}}
			}
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if _, err := r.Forward(segs); err != nil {
					b.Fatal(err)
				}
			}
			b.ReportMetric(float64(b.N*batch)/b.Elapsed().Seconds(), "tok/s")
		})
	}
}

// BenchmarkPrefill measures computing a whole 192-token prompt in one pass.
func BenchmarkPrefill(b *testing.B) {
	cfg := Config{Dim: 288, HiddenDim: 768, Layers: 6, Heads: 6, KVHeads: 3, VocabSize: 32000, SeqLen: 256, SharedOutput: true}
	m := testModel(b, cfg)
	pool := tensor.NewPool(runtime.GOMAXPROCS(0))
	defer pool.Close()
	r := m.NewRunner(pool)
	tokens := make([]int, 192)
	for i := range tokens {
		tokens[i] = i + 1
	}
	segs := []Segment{{Cache: newCache(m), Tokens: tokens}}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := r.Forward(segs); err != nil {
			b.Fatal(err)
		}
	}
	b.ReportMetric(float64(b.N*len(tokens))/b.Elapsed().Seconds(), "tok/s")
}
