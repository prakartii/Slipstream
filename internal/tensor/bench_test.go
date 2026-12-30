package tensor

import (
	"fmt"
	"math/rand"
	"runtime"
	"testing"
)

// BenchmarkMulBatch covers the two matrix shapes that dominate a forward pass
// of the 15M model: a hidden projection and the output (vocabulary) layer.
func BenchmarkMulBatch(b *testing.B) {
	rng := rand.New(rand.NewSource(1))
	pool := NewPool(runtime.GOMAXPROCS(0))
	defer pool.Close()
	for _, shape := range []struct{ rows, cols int }{{768, 288}, {32000, 288}} {
		w := randomMatrix(rng, shape.rows, shape.cols)
		for _, batch := range []int{1, 8, 32} {
			x := randomMatrix(rng, batch, shape.cols)
			dst := NewMatrix(batch, shape.rows)
			b.Run(fmt.Sprintf("%dx%d/batch=%d", shape.rows, shape.cols, batch), func(b *testing.B) {
				for i := 0; i < b.N; i++ {
					MulBatch(pool, dst, w, x)
				}
				macs := float64(b.N) * float64(shape.rows*shape.cols*batch)
				b.ReportMetric(macs/b.Elapsed().Seconds()/1e9, "GMAC/s")
			})
		}
	}
}
