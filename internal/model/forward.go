package model

import (
	"fmt"
	"math"

	"github.com/prakartii/Slipstream/internal/kv"
	"github.com/prakartii/Slipstream/internal/tensor"
)

// Segment is one sequence's share of a forward pass: new tokens that follow the
// Pos tokens already in its cache. A decoding sequence has one token; a prompt
// being prefilled has many.
type Segment struct {
	// Cache must have room for positions up to Pos+len(Tokens)-1.
	Cache  kv.Cache
	Pos    int
	Tokens []int
	// NoLogits skips the output projection for this segment, for a piece of a
	// prompt that does not reach its end.
	NoLogits bool
}

// Runner runs forward passes over a model, reusing its buffers. It is not safe
// for concurrent use.
type Runner struct {
	m    *Model
	pool *tensor.Pool

	// Activations, one row per token in the batch.
	x, norm, q, k, v, att, out, h1, h3 buffer
	last, logits                       buffer
	// rows locates each batch row in its segment.
	rows []row
}

type row struct {
	cache kv.Cache
	pos   int
	token int
}

type buffer []float32

func (b *buffer) matrix(rows, cols int) tensor.Matrix {
	n := rows * cols
	if cap(*b) < n {
		*b = make([]float32, n)
	}
	*b = (*b)[:n]
	return tensor.Matrix{Rows: rows, Cols: cols, Data: *b}
}

// NewRunner returns a Runner that splits work over pool, which may be nil.
func (m *Model) NewRunner(pool *tensor.Pool) *Runner {
	return &Runner{m: m, pool: pool}
}

// Forward runs all segments as one batch and returns, for each segment, the
// logits predicting the token after its last one, or nil if it set NoLogits. It
// writes the new keys and values into each segment's cache. The returned rows
// are valid until the next call.
func (r *Runner) Forward(segments []Segment) ([][]float32, error) {
	m, cfg := r.m, r.m.cfg
	r.rows = r.rows[:0]
	for i, s := range segments {
		if len(s.Tokens) == 0 {
			return nil, fmt.Errorf("model: segment %d is empty", i)
		}
		if s.Pos < 0 || s.Pos+len(s.Tokens) > cfg.SeqLen {
			return nil, fmt.Errorf("model: segment %d covers positions %d..%d, limit %d",
				i, s.Pos, s.Pos+len(s.Tokens)-1, cfg.SeqLen)
		}
		for j, t := range s.Tokens {
			if t < 0 || t >= cfg.VocabSize {
				return nil, fmt.Errorf("model: segment %d: token %d is outside the vocabulary", i, t)
			}
			r.rows = append(r.rows, row{cache: s.Cache, pos: s.Pos + j, token: t})
		}
	}
	n := len(r.rows)
	if n == 0 {
		return nil, nil
	}

	x := r.x.matrix(n, cfg.Dim)
	for i, rw := range r.rows {
		copy(x.Row(i), m.w.embed.Row(rw.token))
	}
	for l := range m.w.layers {
		r.attention(l, x)
		r.feedForward(l, x)
	}

	// Only the last token of each segment needs logits.
	wanted := 0
	for _, s := range segments {
		if !s.NoLogits {
			wanted++
		}
	}
	out := make([][]float32, len(segments))
	if wanted == 0 {
		return out, nil
	}
	last := r.last.matrix(wanted, cfg.Dim)
	at, j := 0, 0
	for _, s := range segments {
		at += len(s.Tokens)
		if !s.NoLogits {
			tensor.RMSNorm(last.Row(j), x.Row(at-1), m.w.norm, normEps)
			j++
		}
	}
	logits := r.logits.matrix(wanted, cfg.VocabSize)
	tensor.MulBatch(r.pool, logits, m.w.output, last)
	j = 0
	for i, s := range segments {
		if !s.NoLogits {
			out[i] = logits.Row(j)
			j++
		}
	}
	return out, nil
}

const normEps = 1e-5

// rowGrain is how many batch rows one goroutine takes in elementwise loops.
const rowGrain = 16

func (r *Runner) normalize(dst, x tensor.Matrix, weight []float32) {
	r.pool.For(x.Rows, rowGrain, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			tensor.RMSNorm(dst.Row(i), x.Row(i), weight, normEps)
		}
	})
}

func (r *Runner) attention(layer int, x tensor.Matrix) {
	m, cfg := r.m, r.m.cfg
	lw := &m.w.layers[layer]
	n, kvDim := x.Rows, cfg.KVDim()

	norm := r.norm.matrix(n, cfg.Dim)
	r.normalize(norm, x, lw.attnNorm)
	q, k, v := r.q.matrix(n, cfg.Dim), r.k.matrix(n, kvDim), r.v.matrix(n, kvDim)
	tensor.MulBatches(r.pool,
		tensor.Product{Dst: q, W: lw.wq, X: norm},
		tensor.Product{Dst: k, W: lw.wk, X: norm},
		tensor.Product{Dst: v, W: lw.wv, X: norm})

	// All keys and values are stored before any attention runs, so that tokens
	// of one prompt can attend to the ones before them in the same batch.
	for i, rw := range r.rows {
		m.rotate(q.Row(i), rw.pos)
		m.rotate(k.Row(i), rw.pos)
		kDst, vDst := rw.cache.Span(layer, rw.pos)
		copy(kDst[:kvDim], k.Row(i))
		copy(vDst[:kvDim], v.Row(i))
	}

	att := r.att.matrix(n, cfg.Dim)
	heads := cfg.Heads
	// One unit of work is one head of one token.
	r.pool.For(n*heads, 1, func(lo, hi int) {
		var scores []float32
		for u := lo; u < hi; u++ {
			i, h := u/heads, u%heads
			rw := r.rows[i]
			if cap(scores) < rw.pos+1 {
				scores = make([]float32, rw.pos+1, 2*(rw.pos+1))
			}
			r.attendHead(layer, h, rw, q.Row(i), att.Row(i), scores[:rw.pos+1])
		}
	})

	out := r.out.matrix(n, cfg.Dim)
	tensor.MulBatch(r.pool, out, lw.wo, att)
	tensor.Add(x.Data, out.Data)
}

// attendHead computes one head's output for one token, reading keys and values
// from the token's cache span by span.
func (r *Runner) attendHead(layer, h int, rw row, q, dst, scores []float32) {
	cfg := r.m.cfg
	head, kvDim := cfg.HeadSize(), cfg.KVDim()
	// With grouped-query attention several query heads share one kv head.
	offset := h / (cfg.Heads / cfg.KVHeads) * head
	query := q[h*head : (h+1)*head]
	scale := float32(1 / math.Sqrt(float64(head)))

	for pos := 0; pos < len(scores); {
		keys, _ := rw.cache.Span(layer, pos)
		for o := offset; o+head <= len(keys) && pos < len(scores); o += kvDim {
			scores[pos] = tensor.Dot(query, keys[o:o+head]) * scale
			pos++
		}
	}
	tensor.Softmax(scores)

	out := dst[h*head : (h+1)*head]
	for i := range out {
		out[i] = 0
	}
	for pos := 0; pos < len(scores); {
		_, values := rw.cache.Span(layer, pos)
		for o := offset; o+head <= len(values) && pos < len(scores); o += kvDim {
			tensor.AddScaled(out, scores[pos], values[o:o+head])
			pos++
		}
	}
}

func (r *Runner) feedForward(layer int, x tensor.Matrix) {
	cfg := r.m.cfg
	lw := &r.m.w.layers[layer]
	n := x.Rows

	norm := r.norm.matrix(n, cfg.Dim)
	r.normalize(norm, x, lw.ffnNorm)
	h1, h3 := r.h1.matrix(n, cfg.HiddenDim), r.h3.matrix(n, cfg.HiddenDim)
	tensor.MulBatches(r.pool,
		tensor.Product{Dst: h1, W: lw.w1, X: norm},
		tensor.Product{Dst: h3, W: lw.w3, X: norm})
	r.pool.For(n, rowGrain, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			tensor.SiLUMul(h1.Row(i), h1.Row(i), h3.Row(i))
		}
	})
	out := r.out.matrix(n, cfg.Dim)
	tensor.MulBatch(r.pool, out, lw.w2, h1)
	tensor.Add(x.Data, out.Data)
}

// Config returns the hyperparameters of the model being run.
func (r *Runner) Config() Config { return r.m.cfg }
