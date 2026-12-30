package tensor

import "fmt"

// minChunkMACs is the least work, in multiply-accumulates, worth handing to
// another goroutine. Smaller loops run on the caller.
const minChunkMACs = 16 * 1024

// MulVec sets dst = w * x. len(x) must be w.Cols and len(dst) must be w.Rows.
func MulVec(p *Pool, dst []float32, w Matrix, x []float32) {
	MulBatch(p,
		Matrix{Rows: 1, Cols: len(dst), Data: dst},
		w,
		Matrix{Rows: 1, Cols: len(x), Data: x})
}

// Product is one batched matrix multiplication: each row of Dst is W applied to
// the matching row of X. X is batch x W.Cols, Dst is batch x W.Rows, and
// Dst[b][i] = dot(W[i], X[b]). Dst must not overlap W or X.
type Product struct {
	Dst, W, X Matrix
}

// MulBatch multiplies the weight matrix w by a batch of input vectors. See
// Product for the shapes.
//
// The outer loop is over the rows of w, so the weights are streamed from memory
// once for the whole batch rather than once per input. Output rows of w are
// split across the pool.
func MulBatch(p *Pool, dst, w, x Matrix) {
	MulBatches(p, Product{dst, w, x})
}

// MulBatches computes several independent products over the same batch in one
// parallel loop. The pool then synchronises once instead of once per product,
// which matters when each is small. All W must have the same number of columns.
func MulBatches(p *Pool, products ...Product) {
	rows, batch, cols := 0, 0, 0
	for i, m := range products {
		m.Dst.check("dst")
		m.W.check("w")
		m.X.check("x")
		if m.X.Cols != m.W.Cols || m.Dst.Cols != m.W.Rows || m.Dst.Rows != m.X.Rows ||
			(i > 0 && (m.X.Rows != batch || m.W.Cols != cols)) {
			panic(fmt.Sprintf("tensor: MulBatch shapes dst %dx%d, w %dx%d, x %dx%d",
				m.Dst.Rows, m.Dst.Cols, m.W.Rows, m.W.Cols, m.X.Rows, m.X.Cols))
		}
		rows, batch, cols = rows+m.W.Rows, m.X.Rows, m.W.Cols
	}
	if batch == 0 || rows == 0 {
		return
	}
	grain, serial := p.grain(rows, batch*cols)
	if serial {
		for _, m := range products {
			mulRows(m.Dst, m.W, m.X, 0, m.W.Rows)
		}
		return
	}
	// Each product's rows follow the previous one's in a single range.
	p.For(rows, grain, func(lo, hi int) {
		for _, m := range products {
			if lo < m.W.Rows && hi > 0 {
				mulRows(m.Dst, m.W, m.X, max(lo, 0), min(hi, m.W.Rows))
			}
			lo, hi = lo-m.W.Rows, hi-m.W.Rows
		}
	})
}

// grain chooses how many output rows one goroutine takes at a time, when each
// costs perRow multiply-adds. serial means the loop is not worth splitting,
// which also lets the caller avoid allocating a closure on a hot path.
func (p *Pool) grain(rows, perRow int) (grain int, serial bool) {
	grain = rows
	if perRow > 0 {
		grain = (minChunkMACs + perRow - 1) / perRow
	}
	if p.Size() == 1 || rows <= grain {
		return grain, true
	}
	// Aim for several chunks per goroutine so dynamic claiming can balance
	// cores of different speeds.
	if even := rows / (4 * p.Size()); even > grain {
		grain = even
	}
	return grain, false
}

func mulRows(dst, w, x Matrix, lo, hi int) {
	for i := lo; i < hi; i++ {
		row := w.Row(i)
		for b := 0; b < x.Rows; b++ {
			dst.Data[b*dst.Cols+i] = Dot(row, x.Row(b))
		}
	}
}
