// Package tensor provides the float32 kernels used by the model: dot products,
// matrix multiplication over a worker pool, and a few elementwise operations.
//
// Everything is pure Go and scalar. It is written to be correct and easy to
// check, not to compete with SIMD libraries.
package tensor

import (
	"fmt"
	"math"
)

// Matrix is a dense row-major float32 matrix.
type Matrix struct {
	Rows, Cols int
	Data       []float32
}

// NewMatrix allocates a zeroed rows x cols matrix.
func NewMatrix(rows, cols int) Matrix {
	return Matrix{Rows: rows, Cols: cols, Data: make([]float32, rows*cols)}
}

// Row returns row i as a slice sharing the matrix storage.
func (m Matrix) Row(i int) []float32 {
	return m.Data[i*m.Cols : (i+1)*m.Cols : (i+1)*m.Cols]
}

func (m Matrix) check(name string) {
	if m.Rows < 0 || m.Cols < 0 || len(m.Data) != m.Rows*m.Cols {
		panic(fmt.Sprintf("tensor: %s is %dx%d with %d values", name, m.Rows, m.Cols, len(m.Data)))
	}
}

// Dot returns the dot product of a and b, which must have the same length.
//
// Four independent accumulators break the dependency chain between additions.
// The summation order depends only on the length, so a given pair of vectors
// always produces the same bits, whether it is computed alone or in a batch.
func Dot(a, b []float32) float32 {
	b = b[:len(a)]
	var s0, s1, s2, s3 float32
	i := 0
	for ; i+4 <= len(a); i += 4 {
		x, y := a[i:i+4:i+4], b[i:i+4:i+4]
		s0 += x[0] * y[0]
		s1 += x[1] * y[1]
		s2 += x[2] * y[2]
		s3 += x[3] * y[3]
	}
	for ; i < len(a); i++ {
		s0 += a[i] * b[i]
	}
	return (s0 + s1) + (s2 + s3)
}

// Add sets dst[i] += src[i].
func Add(dst, src []float32) {
	src = src[:len(dst)]
	for i := range dst {
		dst[i] += src[i]
	}
}

// AddScaled sets dst[i] += scale * src[i]. It is the inner loop of attention,
// hence unrolled; the operations are elementwise, so unrolling does not change
// any result.
func AddScaled(dst []float32, scale float32, src []float32) {
	src = src[:len(dst)]
	i := 0
	for ; i+4 <= len(dst); i += 4 {
		d, x := dst[i:i+4:i+4], src[i:i+4:i+4]
		d[0] += scale * x[0]
		d[1] += scale * x[1]
		d[2] += scale * x[2]
		d[3] += scale * x[3]
	}
	for ; i < len(dst); i++ {
		dst[i] += scale * src[i]
	}
}

// RMSNorm sets dst to weight * x / sqrt(mean(x^2) + eps). dst and x may alias.
func RMSNorm(dst, x, weight []float32, eps float32) {
	sum := Dot(x, x)
	scale := float32(1 / math.Sqrt(float64(sum/float32(len(x))+eps)))
	dst, weight = dst[:len(x)], weight[:len(x)]
	for i := range x {
		dst[i] = weight[i] * (x[i] * scale)
	}
}

// Softmax replaces x with exp(x)/sum(exp(x)).
func Softmax(x []float32) {
	if len(x) == 0 {
		return
	}
	max := x[0]
	for _, v := range x[1:] {
		if v > max {
			max = v
		}
	}
	var sum float32
	for i, v := range x {
		e := float32(math.Exp(float64(v - max)))
		x[i] = e
		sum += e
	}
	inv := 1 / sum
	for i := range x {
		x[i] *= inv
	}
}

// SiLUMul sets dst[i] = silu(gate[i]) * x[i], the gating step of SwiGLU.
func SiLUMul(dst, gate, x []float32) {
	gate, x = gate[:len(dst)], x[:len(dst)]
	for i := range dst {
		g := gate[i]
		dst[i] = g * float32(1/(1+math.Exp(float64(-g)))) * x[i]
	}
}
