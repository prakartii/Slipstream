package tensor

import (
	"fmt"
	"math"
	"math/rand"
	"testing"
)

func TestQuantizeRoundTrip(t *testing.T) {
	m := randomMatrix(rand.New(rand.NewSource(1)), 7, 33)
	for j := range m.Row(3) {
		m.Row(3)[j] = 0 // an all-zero row has no scale
	}
	var q Quantized
	q.From(m)
	got := make([]float32, m.Cols)
	for i := 0; i < m.Rows; i++ {
		q.Dequantize(got, i)
		for j, v := range m.Row(i) {
			// Rounding moves a value by at most half a step.
			if d := math.Abs(float64(got[j] - v)); d > float64(q.Scale[i])/2*1.001 {
				t.Fatalf("row %d col %d: %v became %v, step %v", i, j, v, got[j], q.Scale[i])
			}
		}
	}
}

func TestDotInt8(t *testing.T) {
	rng := rand.New(rand.NewSource(2))
	for n := 0; n <= 41; n++ {
		a, b := make([]int8, n), make([]int8, n)
		var want int32
		for i := range a {
			a[i], b[i] = int8(rng.Intn(255)-127), int8(rng.Intn(255)-127)
			want += int32(a[i]) * int32(b[i])
		}
		if got := DotInt8(a, b); got != want {
			t.Fatalf("length %d: %d, want %d", n, got, want)
		}
	}
}

// The quantized product must be close to the float one, and the same whatever
// the batch or the number of goroutines.
func TestMulBatchesQuantized(t *testing.T) {
	rng := rand.New(rand.NewSource(3))
	p := NewPool(4)
	defer p.Close()
	const batch, cols = 9, 96
	x := randomMatrix(rng, batch, cols)
	var qx Quantized
	qx.From(x)

	var products []QuantizedProduct
	var exact []Matrix
	for _, rows := range []int{96, 1, 301} {
		w := randomMatrix(rng, rows, cols)
		qw := &Quantized{}
		qw.From(w)
		products = append(products, QuantizedProduct{zeros(batch, rows), qw})
		ref := zeros(batch, rows)
		MulBatch(p, ref, w, x)
		exact = append(exact, ref)
	}
	MulBatchesQuantized(p, &qx, products...)

	for k, m := range products {
		var errorSum, size float64
		for i, v := range m.Dst.Data {
			errorSum += math.Abs(float64(v - exact[k].Data[i]))
			size += math.Abs(float64(exact[k].Data[i]))
		}
		if errorSum > 0.03*size {
			t.Errorf("product %d: mean error is %.1f%% of the mean value", k, 100*errorSum/size)
		}
		for b := 0; b < batch; b++ {
			var one Quantized
			one.From(Matrix{Rows: 1, Cols: cols, Data: x.Row(b)})
			alone := zeros(1, m.W.Rows)
			MulBatchesQuantized(nil, &one, QuantizedProduct{alone, m.W})
			for i, v := range alone.Data {
				if v != m.Dst.Row(b)[i] {
					t.Fatalf("product %d row %d col %d: alone %v, batched %v", k, b, i, v, m.Dst.Row(b)[i])
				}
			}
		}
	}
}

func zeros(rows, cols int) Matrix {
	return Matrix{Rows: rows, Cols: cols, Data: make([]float32, rows*cols)}
}

var sinkFloat float32
var sinkInt int32

// BenchmarkKernels compares the two dot products on one thread, with weights
// that fit in cache and weights that do not.
func BenchmarkKernels(b *testing.B) {
	const cols = 288
	for _, rows := range []int{768, 32000} {
		f := randomMatrix(rand.New(rand.NewSource(1)), rows, cols)
		var q Quantized
		q.From(f)
		rate := func(b *testing.B) {
			b.ReportMetric(float64(rows*cols*b.N)/b.Elapsed().Seconds()/1e9, "GMAC/s")
		}
		b.Run(fmt.Sprintf("float32/rows=%d", rows), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				for r := 0; r < rows; r++ {
					sinkFloat += Dot(f.Row(r), f.Row(0))
				}
			}
			rate(b)
		})
		b.Run(fmt.Sprintf("int8/rows=%d", rows), func(b *testing.B) {
			for i := 0; i < b.N; i++ {
				for r := 0; r < rows; r++ {
					sinkInt += DotInt8(q.row(r), q.row(0))
				}
			}
			rate(b)
		})
	}
}
