// Package kv stores the attention keys and values of each sequence.
package kv

// Cache is the key/value storage of one sequence, as the model sees it. A
// position holds KVDim floats of key and KVDim floats of value per layer.
//
// Storage need not be contiguous across positions, so it is exposed as spans.
type Cache interface {
	// Span returns the keys and values of layer from position pos up to the
	// end of the contiguous run containing it. Both slices have the same
	// length, a positive multiple of KVDim. Slot pos is the first KVDim values.
	Span(layer, pos int) (k, v []float32)
}

// Contiguous is a Cache backed by one flat buffer per layer. It is the simple
// reference layout that the paged cache is checked against.
type Contiguous struct {
	kvDim, capacity int
	k, v            [][]float32
}

// NewContiguous allocates a cache for capacity positions.
func NewContiguous(layers, kvDim, capacity int) *Contiguous {
	c := &Contiguous{kvDim: kvDim, capacity: capacity, k: make([][]float32, layers), v: make([][]float32, layers)}
	for l := range c.k {
		c.k[l] = make([]float32, capacity*kvDim)
		c.v[l] = make([]float32, capacity*kvDim)
	}
	return c
}

// Span implements Cache.
func (c *Contiguous) Span(layer, pos int) (k, v []float32) {
	lo := pos * c.kvDim
	return c.k[layer][lo:], c.v[layer][lo:]
}
