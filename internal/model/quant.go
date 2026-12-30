package model

import "github.com/prakartii/Slipstream/internal/tensor"

// Quantized weights. Only the matrices are quantized; the normalisation weights
// and the KV cache stay in float32.
type quantWeights struct {
	embed, output tensor.Quantized // the same data when the output is shared
	layers        []quantLayer
}

type quantLayer struct {
	wq, wk, wv, wo, w1, w2, w3 tensor.Quantized
}

// Quantize returns a copy of the model that holds its matrices as 8-bit
// integers and computes with them, quantizing each input as it goes. The
// receiver is unchanged.
func (m *Model) Quantize() *Model {
	if m.quant != nil {
		return m
	}
	out := *m
	q := &quantWeights{layers: make([]quantLayer, len(m.w.layers))}
	// convert quantizes src into dst and drops the float data from the copy.
	convert := func(dst *tensor.Quantized, src *tensor.Matrix) {
		dst.From(*src)
		src.Data = nil
	}
	out.w.layers = append(out.w.layers[:0:0], m.w.layers...)
	for i := range out.w.layers {
		l, ql := &out.w.layers[i], &q.layers[i]
		convert(&ql.wq, &l.wq)
		convert(&ql.wk, &l.wk)
		convert(&ql.wv, &l.wv)
		convert(&ql.wo, &l.wo)
		convert(&ql.w1, &l.w1)
		convert(&ql.w2, &l.w2)
		convert(&ql.w3, &l.w3)
	}
	convert(&q.embed, &out.w.embed)
	if m.cfg.SharedOutput {
		q.output = q.embed
		out.w.output.Data = nil
	} else {
		convert(&q.output, &out.w.output)
	}
	out.quant = q
	return &out
}

// WeightBytes is the memory the model's weights occupy.
func (m *Model) WeightBytes() int {
	matrices := []tensor.Matrix{m.w.embed}
	if !m.cfg.SharedOutput {
		matrices = append(matrices, m.w.output)
	}
	n := 4 * len(m.w.norm)
	for i := range m.w.layers {
		l := &m.w.layers[i]
		n += 4 * (len(l.attnNorm) + len(l.ffnNorm))
		matrices = append(matrices, l.wq, l.wk, l.wv, l.wo, l.w1, l.w2, l.w3)
	}
	for _, x := range matrices {
		n += 4 * len(x.Data)
	}
	if q := m.quant; q != nil {
		n += q.embed.Bytes()
		if !m.cfg.SharedOutput {
			n += q.output.Bytes()
		}
		for i := range q.layers {
			l := &q.layers[i]
			for _, x := range []*tensor.Quantized{&l.wq, &l.wk, &l.wv, &l.wo, &l.w1, &l.w2, &l.w3} {
				n += x.Bytes()
			}
		}
	}
	return n
}

// noQuant stands in for the quantized layer of a float model.
var noQuant quantLayer

func (m *Model) quantLayer(i int) *quantLayer {
	if m.quant == nil {
		return &noQuant
	}
	return &m.quant.layers[i]
}

func (m *Model) quantOutput() *tensor.Quantized {
	if m.quant == nil {
		return nil
	}
	return &m.quant.output
}

// projection is one weight matrix applied to a batch, in whichever form the
// model holds it.
type projection struct {
	dst, w tensor.Matrix
	q      *tensor.Quantized
}

// multiply applies each projection to the rows of x.
func (r *Runner) multiply(x tensor.Matrix, ps ...projection) {
	// Three is the most any caller passes; arrays keep this off the heap.
	if r.m.quant != nil {
		var products [3]tensor.QuantizedProduct
		for i, p := range ps {
			products[i] = tensor.QuantizedProduct{Dst: p.dst, W: p.q}
		}
		r.qx.From(x)
		tensor.MulBatchesQuantized(r.pool, &r.qx, products[:len(ps)]...)
		return
	}
	var products [3]tensor.Product
	for i, p := range ps {
		products[i] = tensor.Product{Dst: p.dst, W: p.w, X: x}
	}
	tensor.MulBatches(r.pool, products[:len(ps)]...)
}
