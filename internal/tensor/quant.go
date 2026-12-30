package tensor

import (
	"fmt"
	"math"
)

// Quantized is a row-major matrix of 8-bit integers with one scale per row:
// element (i, j) stands for Data[i*Cols+j] * Scale[i]. Quantization is
// symmetric, with values from -127 to 127.
type Quantized struct {
	Rows, Cols int
	Data       []int8
	Scale      []float32
}

// From replaces the contents of q with the quantization of m, reusing its
// buffers. Each row is scaled so that its largest magnitude becomes 127.
func (q *Quantized) From(m Matrix) {
	m.check("m")
	q.Rows, q.Cols = m.Rows, m.Cols
	if n := m.Rows * m.Cols; cap(q.Data) < n {
		q.Data = make([]int8, n)
	} else {
		q.Data = q.Data[:n]
	}
	if cap(q.Scale) < m.Rows {
		q.Scale = make([]float32, m.Rows)
	}
	q.Scale = q.Scale[:m.Rows]
	for i := 0; i < m.Rows; i++ {
		row, out := m.Row(i), q.row(i)
		var largest float32
		for _, v := range row {
			if v < 0 {
				v = -v
			}
			if v > largest {
				largest = v
			}
		}
		q.Scale[i] = largest / 127
		if largest == 0 {
			for j := range out {
				out[j] = 0
			}
			continue
		}
		inverse := 127 / largest
		for j, v := range row {
			out[j] = int8(math.RoundToEven(float64(v * inverse)))
		}
	}
}

func (q *Quantized) row(i int) []int8 { return q.Data[i*q.Cols : (i+1)*q.Cols] }

// Bytes is the memory the values and scales occupy.
func (q *Quantized) Bytes() int { return len(q.Data) + 4*len(q.Scale) }

// Dequantize writes row i into dst as floats.
func (q *Quantized) Dequantize(dst []float32, i int) {
	row, scale := q.row(i), q.Scale[i]
	dst = dst[:len(row)]
	for j, v := range row {
		dst[j] = float32(v) * scale
	}
}

// DotInt8 returns the dot product of a and b, which must have equal length. It
// cannot overflow for vectors shorter than 133,000.
//
// Integer additions are quicker to chain than float ones, so it pays to unroll
// further than Dot does.
func DotInt8(a, b []int8) int32 {
	b = b[:len(a)]
	var s0, s1 int32
	for len(a) >= 8 && len(b) >= 8 {
		x, y := a[:8:8], b[:8:8]
		s0 += int32(x[0])*int32(y[0]) + int32(x[1])*int32(y[1]) + int32(x[2])*int32(y[2]) + int32(x[3])*int32(y[3])
		s1 += int32(x[4])*int32(y[4]) + int32(x[5])*int32(y[5]) + int32(x[6])*int32(y[6]) + int32(x[7])*int32(y[7])
		a, b = a[8:], b[8:]
	}
	b = b[:len(a)]
	for i, v := range a {
		s0 += int32(v) * int32(b[i])
	}
	return s0 + s1
}

// QuantizedProduct is Product with quantized weights: each row of Dst is W
// applied to the matching row of the quantized input.
type QuantizedProduct struct {
	Dst Matrix
	W   *Quantized
}

// MulBatchesQuantized computes several products over the same quantized inputs
// in one parallel loop, as MulBatches does.
func MulBatchesQuantized(p *Pool, x *Quantized, products ...QuantizedProduct) {
	rows := 0
	for _, m := range products {
		m.Dst.check("dst")
		if x.Cols != m.W.Cols || m.Dst.Cols != m.W.Rows || m.Dst.Rows != x.Rows {
			panic(fmt.Sprintf("tensor: MulBatchesQuantized shapes dst %dx%d, w %dx%d, x %dx%d",
				m.Dst.Rows, m.Dst.Cols, m.W.Rows, m.W.Cols, x.Rows, x.Cols))
		}
		rows += m.W.Rows
	}
	if x.Rows == 0 || rows == 0 {
		return
	}
	grain, serial := p.grain(rows, x.Rows*x.Cols)
	if serial {
		for _, m := range products {
			mulRowsQuantized(m.Dst, m.W, x, 0, m.W.Rows)
		}
		return
	}
	p.For(rows, grain, func(lo, hi int) {
		for _, m := range products {
			if lo < m.W.Rows && hi > 0 {
				mulRowsQuantized(m.Dst, m.W, x, max(lo, 0), min(hi, m.W.Rows))
			}
			lo, hi = lo-m.W.Rows, hi-m.W.Rows
		}
	})
}

func mulRowsQuantized(dst Matrix, w, x *Quantized, lo, hi int) {
	for i := lo; i < hi; i++ {
		row, scale := w.row(i), w.Scale[i]
		for b := 0; b < x.Rows; b++ {
			dst.Data[b*dst.Cols+i] = float32(DotInt8(row, x.row(b))) * scale * x.Scale[b]
		}
	}
}
