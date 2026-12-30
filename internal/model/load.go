package model

import (
	"bufio"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"math/rand"
	"os"

	"github.com/prakartii/Slipstream/internal/tensor"
)

// The llama2.c "version 0" checkpoint is a header of seven little-endian int32
// (dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len)
// followed by float32 weights. A negative vocab_size means the output layer has
// its own weights instead of sharing the embedding table.
const headerBytes = 7 * 4

type weights struct {
	embed  tensor.Matrix // vocab x dim
	layers []layerWeights
	norm   []float32     // final RMSNorm
	output tensor.Matrix // vocab x dim
}

type layerWeights struct {
	attnNorm []float32
	wq       tensor.Matrix // dim x dim
	wk, wv   tensor.Matrix // kvDim x dim
	wo       tensor.Matrix // dim x dim
	ffnNorm  []float32
	w1, w3   tensor.Matrix // hidden x dim
	w2       tensor.Matrix // dim x hidden
}

// checkpointFloats is the number of float32 values after the header. The file
// also holds two precomputed rotary tables that are not used here.
func checkpointFloats(c Config) (total, unused int64) {
	dim, hidden, layers := int64(c.Dim), int64(c.HiddenDim), int64(c.Layers)
	kvDim, vocab := int64(c.KVDim()), int64(c.VocabSize)
	unused = int64(c.SeqLen) * int64(c.HeadSize())
	total = vocab*dim + // embedding
		layers*(2*dim+ // two norms
			2*dim*dim+ // wq, wo
			2*kvDim*dim+ // wk, wv
			3*hidden*dim) + // w1, w2, w3
		dim + // final norm
		unused
	if !c.SharedOutput {
		total += vocab * dim
	}
	return total, unused
}

// build carves the model's matrices out of next, in checkpoint order. next(n)
// returns the next n values.
func build(c Config, next func(n int) []float32, unused int) weights {
	matrix := func(rows, cols int) tensor.Matrix {
		return tensor.Matrix{Rows: rows, Cols: cols, Data: next(rows * cols)}
	}
	var w weights
	w.layers = make([]layerWeights, c.Layers)
	// The file groups weights by kind across all layers, not by layer.
	each := func(set func(*layerWeights)) {
		for i := range w.layers {
			set(&w.layers[i])
		}
	}
	w.embed = matrix(c.VocabSize, c.Dim)
	each(func(l *layerWeights) { l.attnNorm = next(c.Dim) })
	each(func(l *layerWeights) { l.wq = matrix(c.Dim, c.Dim) })
	each(func(l *layerWeights) { l.wk = matrix(c.KVDim(), c.Dim) })
	each(func(l *layerWeights) { l.wv = matrix(c.KVDim(), c.Dim) })
	each(func(l *layerWeights) { l.wo = matrix(c.Dim, c.Dim) })
	each(func(l *layerWeights) { l.ffnNorm = next(c.Dim) })
	each(func(l *layerWeights) { l.w1 = matrix(c.HiddenDim, c.Dim) })
	each(func(l *layerWeights) { l.w2 = matrix(c.Dim, c.HiddenDim) })
	each(func(l *layerWeights) { l.w3 = matrix(c.HiddenDim, c.Dim) })
	w.norm = next(c.Dim)
	next(unused)
	if c.SharedOutput {
		w.output = w.embed
	} else {
		w.output = matrix(c.VocabSize, c.Dim)
	}
	return w
}

// Load reads a llama2.c checkpoint file.
func Load(path string) (*Model, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("model: %w", err)
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil {
		return nil, fmt.Errorf("model: %w", err)
	}
	m, err := Read(f, info.Size())
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return m, nil
}

// Read parses a checkpoint of exactly size bytes. The size is checked against
// the header before anything large is allocated.
func Read(r io.Reader, size int64) (*Model, error) {
	br := bufio.NewReaderSize(r, 1<<20)
	var header [7]int32
	if err := binary.Read(br, binary.LittleEndian, &header); err != nil {
		return nil, fmt.Errorf("model: read header: %w", err)
	}
	cfg := Config{
		Dim:       int(header[0]),
		HiddenDim: int(header[1]),
		Layers:    int(header[2]),
		Heads:     int(header[3]),
		KVHeads:   int(header[4]),
		VocabSize: int(header[5]),
		SeqLen:    int(header[6]),
	}
	cfg.SharedOutput = cfg.VocabSize > 0
	if cfg.VocabSize < 0 {
		cfg.VocabSize = -cfg.VocabSize
	}
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	total, unused := checkpointFloats(cfg)
	if want := headerBytes + 4*total; size != want {
		return nil, fmt.Errorf("model: file is %d bytes, header implies %d", size, want)
	}

	data := make([]float32, total)
	chunk := make([]byte, 1<<20)
	for off := 0; off < len(data); {
		n := len(data) - off
		if n > len(chunk)/4 {
			n = len(chunk) / 4
		}
		if _, err := io.ReadFull(br, chunk[:4*n]); err != nil {
			return nil, fmt.Errorf("model: read weights: %w", err)
		}
		for i := 0; i < n; i++ {
			data[off+i] = math.Float32frombits(binary.LittleEndian.Uint32(chunk[4*i:]))
		}
		off += n
	}
	next := func(n int) []float32 {
		s := data[:n:n]
		data = data[n:]
		return s
	}
	return newModel(cfg, build(cfg, next, int(unused))), nil
}

// NewRandom returns a model with random weights drawn from the given seed, for
// tests and benchmarks that must not depend on downloaded files.
func NewRandom(cfg Config, seed int64) (*Model, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	rng := rand.New(rand.NewSource(seed))
	next := func(n int) []float32 {
		s := make([]float32, n)
		for i := range s {
			s[i] = float32(rng.NormFloat64() * 0.3)
		}
		return s
	}
	return newModel(cfg, build(cfg, next, 0)), nil
}

// Write stores the model as a checkpoint that Read accepts.
func (m *Model) Write(w io.Writer) error {
	if m.quant != nil {
		return errors.New("model: cannot write a quantized model")
	}
	c := m.cfg
	vocab := int32(c.VocabSize)
	if !c.SharedOutput {
		vocab = -vocab
	}
	bw := bufio.NewWriter(w)
	header := [7]int32{int32(c.Dim), int32(c.HiddenDim), int32(c.Layers), int32(c.Heads), int32(c.KVHeads), vocab, int32(c.SeqLen)}
	if err := binary.Write(bw, binary.LittleEndian, header); err != nil {
		return fmt.Errorf("model: write header: %w", err)
	}
	var err error
	put := func(s []float32) {
		if err == nil {
			err = binary.Write(bw, binary.LittleEndian, s)
		}
	}
	each := func(get func(*layerWeights) []float32) {
		for i := range m.w.layers {
			put(get(&m.w.layers[i]))
		}
	}
	put(m.w.embed.Data)
	each(func(l *layerWeights) []float32 { return l.attnNorm })
	each(func(l *layerWeights) []float32 { return l.wq.Data })
	each(func(l *layerWeights) []float32 { return l.wk.Data })
	each(func(l *layerWeights) []float32 { return l.wv.Data })
	each(func(l *layerWeights) []float32 { return l.wo.Data })
	each(func(l *layerWeights) []float32 { return l.ffnNorm })
	each(func(l *layerWeights) []float32 { return l.w1.Data })
	each(func(l *layerWeights) []float32 { return l.w2.Data })
	each(func(l *layerWeights) []float32 { return l.w3.Data })
	put(m.w.norm)
	_, unused := checkpointFloats(c)
	put(make([]float32, unused))
	if !c.SharedOutput {
		put(m.w.output.Data)
	}
	if err != nil {
		return fmt.Errorf("model: write weights: %w", err)
	}
	if err := bw.Flush(); err != nil {
		return fmt.Errorf("model: %w", err)
	}
	return nil
}
