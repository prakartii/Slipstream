package kv

import (
	"errors"
	"fmt"
)

// ErrNoBlocks is returned when the pool cannot supply the blocks requested.
var ErrNoBlocks = errors.New("kv: out of blocks")

// BlockID identifies a block in a BlockPool.
type BlockID int32

// PoolConfig sizes a BlockPool.
type PoolConfig struct {
	Blocks    int // blocks in the pool
	BlockSize int // token positions per block
	Layers    int // model layers
	KVDim     int // floats of key (and of value) per position per layer
}

// BytesPerBlock is the memory one block occupies.
func (c PoolConfig) BytesPerBlock() int {
	return 2 * 4 * c.BlockSize * c.Layers * c.KVDim
}

// BlockPool is a preallocated set of fixed-size blocks, each holding the keys
// and values of BlockSize consecutive token positions for every layer. Blocks
// are reference counted so that sequences can share them.
//
// A BlockPool and the Tables drawing on it belong to one goroutine. Concurrent
// readers of Span are safe while nothing allocates or frees.
type BlockPool struct {
	cfg          PoolConfig
	keys, values []float32 // block, then layer, then position
	refs         []int32
	free         []BlockID // stack: the most recently freed block is reused first
}

// NewBlockPool allocates the whole pool up front.
func NewBlockPool(cfg PoolConfig) (*BlockPool, error) {
	if cfg.Blocks < 1 || cfg.BlockSize < 1 || cfg.Layers < 1 || cfg.KVDim < 1 {
		return nil, fmt.Errorf("kv: invalid pool config %+v", cfg)
	}
	const maxFloats = 1 << 32 // 16 GiB for keys, and again for values
	floats := int64(cfg.Blocks) * int64(cfg.BlockSize) * int64(cfg.Layers) * int64(cfg.KVDim)
	if floats > maxFloats || floats != int64(int(floats)) {
		return nil, fmt.Errorf("kv: pool of %d blocks is too large", cfg.Blocks)
	}
	p := &BlockPool{
		cfg:    cfg,
		keys:   make([]float32, floats),
		values: make([]float32, floats),
		refs:   make([]int32, cfg.Blocks),
		free:   make([]BlockID, cfg.Blocks),
	}
	for i := range p.free {
		p.free[i] = BlockID(cfg.Blocks - 1 - i) // hand out block 0 first
	}
	return p, nil
}

// Config returns the pool's dimensions.
func (p *BlockPool) Config() PoolConfig { return p.cfg }

// Free reports how many blocks are unallocated.
func (p *BlockPool) Free() int { return len(p.free) }

// Used reports how many blocks have at least one reference.
func (p *BlockPool) Used() int { return p.cfg.Blocks - len(p.free) }

// BlocksFor reports how many blocks hold n positions.
func (p *BlockPool) BlocksFor(n int) int {
	return (n + p.cfg.BlockSize - 1) / p.cfg.BlockSize
}

// Alloc takes a block from the free list with one reference. Its contents are
// whatever the previous owner left.
func (p *BlockPool) Alloc() (BlockID, error) {
	if len(p.free) == 0 {
		return 0, ErrNoBlocks
	}
	id := p.free[len(p.free)-1]
	p.free = p.free[:len(p.free)-1]
	p.refs[id] = 1
	return id, nil
}

// Retain adds a reference to an allocated block.
func (p *BlockPool) Retain(id BlockID) {
	if p.refs[id] <= 0 {
		panic(fmt.Sprintf("kv: retain of free block %d", id))
	}
	p.refs[id]++
}

// Release drops a reference, returning the block to the free list when none
// remain. Releasing a free block is a programming error and panics.
func (p *BlockPool) Release(id BlockID) {
	if p.refs[id] <= 0 {
		panic(fmt.Sprintf("kv: double free of block %d", id))
	}
	p.refs[id]--
	if p.refs[id] == 0 {
		p.free = append(p.free, id)
	}
}

// Refs reports the number of references to a block.
func (p *BlockPool) Refs(id BlockID) int { return int(p.refs[id]) }

// span returns the storage of one layer from position off of a block to the
// block's end.
func (p *BlockPool) span(id BlockID, layer, off int) (k, v []float32) {
	perLayer := p.cfg.BlockSize * p.cfg.KVDim
	base := (int(id)*p.cfg.Layers + layer) * perLayer
	lo, hi := base+off*p.cfg.KVDim, base+perLayer
	return p.keys[lo:hi:hi], p.values[lo:hi:hi]
}

// copyBlock copies the first n positions of every layer of src into dst.
func (p *BlockPool) copyBlock(dst, src BlockID, n int) {
	for l := 0; l < p.cfg.Layers; l++ {
		dk, dv := p.span(dst, l, 0)
		sk, sv := p.span(src, l, 0)
		copy(dk[:n*p.cfg.KVDim], sk)
		copy(dv[:n*p.cfg.KVDim], sv)
	}
}

// CheckInvariants verifies the pool's bookkeeping. holders lists every
// reference the caller knows about, one entry per reference; after the check
// each block's count must equal its number of entries, and exactly the
// unreferenced blocks must be on the free list. It is meant for tests.
func (p *BlockPool) CheckInvariants(holders []BlockID) error {
	want := make([]int32, p.cfg.Blocks)
	for _, id := range holders {
		if id < 0 || int(id) >= p.cfg.Blocks {
			return fmt.Errorf("kv: held block %d is outside the pool", id)
		}
		want[id]++
	}
	onFree := make([]bool, p.cfg.Blocks)
	for _, id := range p.free {
		if onFree[id] {
			return fmt.Errorf("kv: block %d is on the free list twice", id)
		}
		onFree[id] = true
	}
	for id, n := range p.refs {
		if n != want[id] {
			return fmt.Errorf("kv: block %d has %d references, %d are accounted for", id, n, want[id])
		}
		if (n == 0) != onFree[id] {
			return fmt.Errorf("kv: block %d has %d references but free-list membership is %v", id, n, onFree[id])
		}
	}
	return nil
}
