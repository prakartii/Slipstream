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

// MulBatch multiplies the weight matrix w by a batch of input vectors: each row
// of dst is w applied to the matching row of x. That is, x is batch x w.Cols,
// dst is batch x w.Rows, and dst[b][i] = dot(w[i], x[b]).
//
// The outer loop is over the rows of w, so the weights are streamed from memory
// once for the whole batch rather than once per input. Output rows of w are
// split across the pool. dst must not overlap w or x.
func MulBatch(p *Pool, dst, w, x Matrix) {
	dst.check("dst")
	w.check("w")
	x.check("x")
	if x.Cols != w.Cols || dst.Cols != w.Rows || dst.Rows != x.Rows {
		panic(fmt.Sprintf("tensor: MulBatch shapes dst %dx%d, w %dx%d, x %dx%d",
			dst.Rows, dst.Cols, w.Rows, w.Cols, x.Rows, x.Cols))
	}
	batch := x.Rows
	if batch == 0 || w.Rows == 0 {
		return
	}
	perRow := batch * w.Cols
	grain := w.Rows
	if perRow > 0 {
		grain = (minChunkMACs + perRow - 1) / perRow
	}
	// The serial case avoids allocating a closure on the hot path.
	if p.Size() == 1 || w.Rows <= grain {
		mulRows(dst, w, x, 0, w.Rows)
		return
	}
	// Aim for several chunks per goroutine so dynamic claiming can balance
	// cores of different speeds.
	if even := w.Rows / (4 * p.Size()); even > grain {
		grain = even
	}
	p.For(w.Rows, grain, func(lo, hi int) { mulRows(dst, w, x, lo, hi) })
}

func mulRows(dst, w, x Matrix, lo, hi int) {
	for i := lo; i < hi; i++ {
		row := w.Row(i)
		for b := 0; b < x.Rows; b++ {
			dst.Data[b*dst.Cols+i] = Dot(row, x.Row(b))
		}
	}
}
