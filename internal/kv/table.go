package kv

// Table is the block table of one sequence: the ordered blocks holding its
// keys and values. Positions 0..Len()-1 are reserved. Table implements Cache.
type Table struct {
	pool   *BlockPool
	blocks []BlockID
	n      int
}

// NewTable returns an empty table drawing on p.
func NewTable(p *BlockPool) *Table {
	return &Table{pool: p}
}

// NewSharedTable returns a table of length n over existing blocks, taking a
// reference on each. There must be exactly enough blocks to hold n positions.
func NewSharedTable(p *BlockPool, blocks []BlockID, n int) *Table {
	if p.BlocksFor(n) != len(blocks) {
		panic("kv: shared table length does not match its blocks")
	}
	for _, id := range blocks {
		p.Retain(id)
	}
	return &Table{pool: p, blocks: append([]BlockID(nil), blocks...), n: n}
}

// Len is the number of positions reserved.
func (t *Table) Len() int { return t.n }

// Blocks returns the table's block ids. The caller must not modify them.
func (t *Table) Blocks() []BlockID { return t.blocks }

// Span implements Cache.
func (t *Table) Span(layer, pos int) (k, v []float32) {
	size := t.pool.cfg.BlockSize
	return t.pool.span(t.blocks[pos/size], layer, pos%size)
}

// mustCopy reports whether appending would write into a block another holder
// can see.
func (t *Table) mustCopy() bool {
	return t.n%t.pool.cfg.BlockSize != 0 && t.pool.Refs(t.blocks[len(t.blocks)-1]) > 1
}

// Needed reports how many free blocks Extend(more) would take.
func (t *Table) Needed(more int) int {
	if more <= 0 {
		return 0
	}
	need := t.pool.BlocksFor(t.n+more) - len(t.blocks)
	if t.mustCopy() {
		need++
	}
	return need
}

// Extend reserves more positions at the end of the sequence. If the last block
// is partly filled and shared, it is first copied (copy-on-write). Either the
// whole request succeeds or the table is unchanged and ErrNoBlocks returned.
func (t *Table) Extend(more int) error {
	if more <= 0 {
		return nil
	}
	if t.Needed(more) > t.pool.Free() {
		return ErrNoBlocks
	}
	if t.mustCopy() {
		last := len(t.blocks) - 1
		fresh, err := t.pool.Alloc()
		if err != nil {
			return err // unreachable: the free count was checked
		}
		t.pool.copyBlock(fresh, t.blocks[last], t.n%t.pool.cfg.BlockSize)
		t.pool.Release(t.blocks[last])
		t.blocks[last] = fresh
	}
	for len(t.blocks) < t.pool.BlocksFor(t.n+more) {
		id, err := t.pool.Alloc()
		if err != nil {
			return err // unreachable
		}
		t.blocks = append(t.blocks, id)
	}
	t.n += more
	return nil
}

// Truncate drops positions from n on, releasing blocks that become unused.
func (t *Table) Truncate(n int) {
	if n < 0 || n >= t.n {
		return
	}
	keep := t.pool.BlocksFor(n)
	for _, id := range t.blocks[keep:] {
		t.pool.Release(id)
	}
	t.blocks, t.n = t.blocks[:keep], n
}

// Adopt replaces full block i with id, a block holding the same keys and
// values, so that duplicates can be freed. Only full blocks can be replaced:
// they are never written again.
func (t *Table) Adopt(i int, id BlockID) {
	if i < 0 || i >= t.n/t.pool.cfg.BlockSize {
		panic("kv: only full blocks can be replaced")
	}
	if t.blocks[i] == id {
		return
	}
	t.pool.Retain(id)
	t.pool.Release(t.blocks[i])
	t.blocks[i] = id
}

// Fork returns a second table over the same blocks. The two diverge as they are
// extended.
func (t *Table) Fork() *Table {
	return NewSharedTable(t.pool, t.blocks, t.n)
}

// Reset releases every block, leaving an empty, reusable table.
func (t *Table) Reset() { t.Truncate(0) }
