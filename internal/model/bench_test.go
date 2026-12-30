package model

import (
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
