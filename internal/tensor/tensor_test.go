package tensor

import (
	"fmt"
	"math"
	"math/rand"
	"sync"
	"sync/atomic"
	"testing"
)

func randomMatrix(rng *rand.Rand, rows, cols int) Matrix {
	m := NewMatrix(rows, cols)
	for i := range m.Data {
		m.Data[i] = rng.Float32()*2 - 1
	}
	return m
}

// naiveMulBatch is the reference: textbook loops with float64 accumulation.
func naiveMulBatch(w, x Matrix) Matrix {
	out := NewMatrix(x.Rows, w.Rows)
	for b := 0; b < x.Rows; b++ {
		for i := 0; i < w.Rows; i++ {
			var sum float64
			for j := 0; j < w.Cols; j++ {
				sum += float64(w.Data[i*w.Cols+j]) * float64(x.Data[b*x.Cols+j])
			}
			out.Data[b*w.Rows+i] = float32(sum)
		}
	}
	return out
}

func near(a, b, tol float32) bool {
	return math.Abs(float64(a-b)) <= float64(tol)
}

func TestDot(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	for n := 0; n <= 37; n++ {
		a, b := randomMatrix(rng, 1, n).Data, randomMatrix(rng, 1, n).Data
		var want float64
		for i := range a {
			want += float64(a[i]) * float64(b[i])
		}
		if got := Dot(a, b); !near(got, float32(want), 1e-5) {
			t.Errorf("Dot length %d = %v, want %v", n, got, want)
		}
	}
}

func TestMulBatchMatchesNaive(t *testing.T) {
	rng := rand.New(rand.NewSource(2))
	shapes := []struct{ rows, cols, batch int }{
		{1, 1, 1}, {3, 5, 2}, {17, 9, 1}, {64, 33, 7}, {301, 128, 1}, {301, 128, 32}, {5000, 64, 3},
	}
	for _, workers := range []int{0, 1, 3, 8} {
		var pool *Pool
		if workers > 0 {
			pool = NewPool(workers)
		}
		for _, s := range shapes {
			name := fmt.Sprintf("workers=%d/%dx%d/batch=%d", workers, s.rows, s.cols, s.batch)
			t.Run(name, func(t *testing.T) {
				w, x := randomMatrix(rng, s.rows, s.cols), randomMatrix(rng, s.batch, s.cols)
				got := NewMatrix(s.batch, s.rows)
				MulBatch(pool, got, w, x)
				want := naiveMulBatch(w, x)
				for i := range want.Data {
					if !near(got.Data[i], want.Data[i], 1e-4) {
						t.Fatalf("value %d = %v, want %v", i, got.Data[i], want.Data[i])
					}
				}
			})
		}
		pool.Close()
	}
}

// Batched results must be bit-identical to one-at-a-time results: later tests
// rely on this to compare batched and solo generation exactly.
func TestMulBatchBitIdenticalToMulVec(t *testing.T) {
	rng := rand.New(rand.NewSource(3))
	pool := NewPool(4)
	defer pool.Close()
	w, x := randomMatrix(rng, 500, 96), randomMatrix(rng, 11, 96)
	batched := NewMatrix(11, 500)
	MulBatch(pool, batched, w, x)
	for b := 0; b < x.Rows; b++ {
		solo := make([]float32, w.Rows)
		MulVec(nil, solo, w, x.Row(b))
		for i, v := range solo {
			if math.Float32bits(v) != math.Float32bits(batched.Row(b)[i]) {
				t.Fatalf("batch %d row %d: batched %v, solo %v", b, i, batched.Row(b)[i], v)
			}
		}
	}
}

func TestMulBatchShapeMismatchPanics(t *testing.T) {
	defer func() {
		if recover() == nil {
			t.Fatal("expected a panic")
		}
	}()
	MulBatch(nil, NewMatrix(1, 2), NewMatrix(2, 3), NewMatrix(1, 4))
}

func TestPoolForCoversRangeOnce(t *testing.T) {
	pool := NewPool(6)
	defer pool.Close()
	for _, n := range []int{0, 1, 2, 7, 100, 1001} {
		for _, grain := range []int{0, 1, 3, 2000} {
			hits := make([]atomic.Int32, n)
			pool.For(n, grain, func(lo, hi int) {
				for i := lo; i < hi; i++ {
					hits[i].Add(1)
				}
			})
			for i := range hits {
				if got := hits[i].Load(); got != 1 {
					t.Fatalf("n=%d grain=%d: index %d visited %d times", n, grain, i, got)
				}
			}
		}
	}
}

func TestPoolConcurrentUse(t *testing.T) {
	pool := NewPool(4)
	defer pool.Close()
	var wg sync.WaitGroup
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for r := 0; r < 200; r++ {
				var sum atomic.Int64
				pool.For(100, 3, func(lo, hi int) {
					for i := lo; i < hi; i++ {
						sum.Add(int64(i))
					}
				})
				if sum.Load() != 4950 {
					t.Errorf("sum = %d, want 4950", sum.Load())
					return
				}
			}
		}()
	}
	wg.Wait()
}

func TestSoftmax(t *testing.T) {
	x := []float32{1, 2, 3, 1000}
	Softmax(x)
	var sum float32
	for _, v := range x {
		sum += v
	}
	if !near(sum, 1, 1e-6) || !near(x[3], 1, 1e-6) {
		t.Fatalf("softmax = %v (sum %v)", x, sum)
	}
	Softmax(nil)
}

func TestRMSNormInPlace(t *testing.T) {
	x := []float32{3, -4}
	RMSNorm(x, x, []float32{1, 2}, 0)
	// rms = sqrt((9+16)/2)
	rms := float32(math.Sqrt(12.5))
	if !near(x[0], 3/rms, 1e-6) || !near(x[1], -8/rms, 1e-6) {
		t.Fatalf("RMSNorm = %v", x)
	}
}

func TestSiLUMul(t *testing.T) {
	dst := make([]float32, 2)
	SiLUMul(dst, []float32{0, 2}, []float32{5, 3})
	want := float32(2 / (1 + math.Exp(-2)) * 3)
	if dst[0] != 0 || !near(dst[1], want, 1e-5) {
		t.Fatalf("SiLUMul = %v, want [0 %v]", dst, want)
	}
}

func TestAddScaled(t *testing.T) {
	rng := rand.New(rand.NewSource(4))
	for n := 0; n <= 19; n++ {
		dst, src := randomMatrix(rng, 1, n).Data, randomMatrix(rng, 1, n).Data
		want := make([]float32, n)
		for i := range want {
			want[i] = dst[i] + 0.3*src[i]
		}
		AddScaled(dst, 0.3, src)
		for i := range want {
			if !near(dst[i], want[i], 1e-6) {
				t.Fatalf("length %d index %d: %v, want %v", n, i, dst[i], want[i])
			}
		}
	}
}

func TestMulBatchesMatchesSeparateProducts(t *testing.T) {
	rng := rand.New(rand.NewSource(5))
	p := NewPool(4)
	defer p.Close()
	// Row counts chosen so that chunk boundaries fall inside and across
	// products, and the total is large enough to run in parallel.
	const batch, cols = 9, 96
	x := randomMatrix(rng, batch, cols)
	var products []Product
	var want []Matrix
	for _, rows := range []int{96, 1, 48, 301} {
		w := randomMatrix(rng, rows, cols)
		dst := Matrix{Rows: batch, Cols: rows, Data: make([]float32, batch*rows)}
		products = append(products, Product{dst, w, x})
		ref := Matrix{Rows: batch, Cols: rows, Data: make([]float32, batch*rows)}
		mulRows(ref, w, x, 0, rows)
		want = append(want, ref)
	}
	MulBatches(p, products...)
	for k, m := range products {
		for i, v := range m.Dst.Data {
			if v != want[k].Data[i] {
				t.Fatalf("product %d index %d: %v, want %v", k, i, v, want[k].Data[i])
			}
		}
	}
}
