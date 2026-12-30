package prefix

import (
	"math"
	"math/rand"
	"reflect"
	"testing"

	"github.com/prakartii/Slipstream/internal/kv"
)

const blockSize = 4

func newPool(t testing.TB, blocks int) *kv.BlockPool {
	t.Helper()
	p, err := kv.NewBlockPool(kv.PoolConfig{Blocks: blocks, BlockSize: blockSize, Layers: 1, KVDim: 1})
	if err != nil {
		t.Fatal(err)
	}
	return p
}

// signature is what position pos of a sequence holds: it depends on the whole
// prefix, so that wrongly shared blocks are detectable.
func signature(tokens []int, pos int) float32 {
	h := uint32(2166136261)
	for _, t := range tokens[:pos+1] {
		h = (h ^ uint32(t)) * 16777619
	}
	return float32(h % (1 << 20))
}

// fill reserves and writes positions from the table's length up to len(tokens).
func fill(t testing.TB, tb *kv.Table, tokens []int) error {
	t.Helper()
	from := tb.Len()
	if err := tb.Extend(len(tokens) - from); err != nil {
		return err
	}
	for pos := from; pos < len(tokens); pos++ {
		k, _ := tb.Span(0, pos)
		k[0] = signature(tokens, pos)
	}
	return nil
}

func verify(t testing.TB, tb *kv.Table, tokens []int) {
	t.Helper()
	for pos := 0; pos < tb.Len(); pos++ {
		k, _ := tb.Span(0, pos)
		if math.Float32bits(k[0]) != math.Float32bits(signature(tokens, pos)) {
			t.Fatalf("position %d of %v holds the wrong value", pos, tokens)
		}
	}
}

// open builds a table for tokens from whatever is cached.
func open(p *kv.BlockPool, c *Cache, tokens []int) (*kv.Table, int) {
	blocks := c.Lookup(tokens)
	n := len(blocks) * blockSize
	return kv.NewSharedTable(p, blocks, n), n
}

func check(t *testing.T, p *kv.BlockPool, c *Cache, tables ...*kv.Table) {
	t.Helper()
	held := c.Blocks()
	for _, tb := range tables {
		held = append(held, tb.Blocks()...)
	}
	if err := p.CheckInvariants(held); err != nil {
		t.Fatal(err)
	}
}

func seq(vals ...int) []int { return vals }

func TestLookupFindsLongestPrefix(t *testing.T) {
	p := newPool(t, 16)
	c := New(p)
	a := seq(1, 2, 3, 4, 5, 6, 7, 8, 9, 10)
	ta := kv.NewTable(p)
	if err := fill(t, ta, a); err != nil {
		t.Fatal(err)
	}
	c.Insert(a, ta)
	if c.Len() != 2 {
		t.Fatalf("cached %d blocks, want the 2 full ones", c.Len())
	}

	cases := []struct {
		tokens []int
		blocks int
	}{
		{seq(1, 2, 3, 4, 5, 6, 7, 8, 9), 2},
		{seq(1, 2, 3, 4, 5, 6, 7, 8), 2},
		{seq(1, 2, 3, 4, 5, 6, 7), 1},
		{seq(1, 2, 3, 4, 0, 6, 7, 8), 1},
		{seq(0, 2, 3, 4, 5, 6, 7, 8), 0},
		// The second block matches, but not after this first one.
		{seq(9, 9, 9, 9, 5, 6, 7, 8), 0},
		{seq(1, 2, 3), 0},
		{nil, 0},
	}
	for _, tc := range cases {
		if got := c.Lookup(tc.tokens); len(got) != tc.blocks {
			t.Errorf("Lookup(%v) = %d blocks, want %d", tc.tokens, len(got), tc.blocks)
		}
	}
	check(t, p, c, ta)
}

func TestInsertAdoptsExistingBlocks(t *testing.T) {
	p := newPool(t, 16)
	c := New(p)
	tokens := seq(1, 2, 3, 4, 5, 6, 7, 8, 9)
	a, b := kv.NewTable(p), kv.NewTable(p)
	for _, tb := range []*kv.Table{a, b} {
		if err := fill(t, tb, tokens); err != nil {
			t.Fatal(err)
		}
	}
	c.Insert(tokens, a)
	if p.Used() != 6 {
		t.Fatalf("%d blocks used", p.Used())
	}
	c.Insert(tokens, b)
	if p.Used() != 4 || !reflect.DeepEqual(a.Blocks()[:2], b.Blocks()[:2]) {
		t.Fatalf("duplicates not released: %d used, %v and %v", p.Used(), a.Blocks(), b.Blocks())
	}
	verify(t, b, tokens)
	check(t, p, c, a, b)
}

func TestEvictionIsLeastRecentlyUsedAndLeafFirst(t *testing.T) {
	p := newPool(t, 16)
	c := New(p)
	insert := func(tokens []int) {
		tb := kv.NewTable(p)
		if err := fill(t, tb, tokens); err != nil {
			t.Fatal(err)
		}
		c.Insert(tokens, tb)
		tb.Reset()
	}
	old := seq(1, 1, 1, 1, 2, 2, 2, 2)
	recent := seq(3, 3, 3, 3, 4, 4, 4, 4)
	insert(old)
	insert(recent)

	if n := c.Evict(1); n != 1 {
		t.Fatalf("evicted %d", n)
	}
	// The deepest block of the older path goes first; its parent survives.
	if len(c.Lookup(old)) != 1 {
		t.Fatalf("old path has %d blocks, want 1", len(c.Lookup(old)))
	}
	// That lookup made old the more recent one.
	c.Evict(1)
	if len(c.Lookup(recent)) != 1 || len(c.Lookup(old)) != 1 {
		t.Fatalf("recent %d, old %d", len(c.Lookup(recent)), len(c.Lookup(old)))
	}
	if n := c.Evict(10); n != 2 || c.Len() != 0 || p.Used() != 0 || c.Evictions() != 4 {
		t.Fatalf("evicted %d, %d left, %d used", n, c.Len(), p.Used())
	}
}

func TestBlocksInUseAreNotEvicted(t *testing.T) {
	p := newPool(t, 16)
	c := New(p)
	tokens := seq(1, 2, 3, 4, 5, 6, 7, 8)
	tb := kv.NewTable(p)
	if err := fill(t, tb, tokens); err != nil {
		t.Fatal(err)
	}
	c.Insert(tokens, tb)
	if c.Evictable() != 0 || c.Evict(5) != 0 {
		t.Fatal("evicted a block in use")
	}
	tb.Truncate(4)
	if c.Evictable() != 1 || c.Evict(5) != 1 {
		t.Fatal("the released block should be evictable")
	}
	check(t, p, c, tb)
	c.Clear()
	check(t, p, c, tb)
}

// TestRandomWorkload runs sequences with overlapping prefixes through the
// cache, with copy-on-write and eviction under a small pool. Every table must
// always hold the values of its own tokens.
func TestRandomWorkload(t *testing.T) {
	type live struct {
		table  *kv.Table
		tokens []int
	}
	for seed := int64(0); seed < 25; seed++ {
		rng := rand.New(rand.NewSource(seed))
		p := newPool(t, 12+rng.Intn(30))
		c := New(p)
		var running []live
		bases := [][]int{}
		for i := 0; i < 3; i++ {
			base := make([]int, 24)
			for j := range base {
				base[j] = rng.Intn(3)
			}
			bases = append(bases, base)
		}
		// room frees cached blocks until n are free, if it can.
		room := func(n int) bool {
			if n > p.Free() {
				c.Evict(n - p.Free())
			}
			return n <= p.Free()
		}
		var hits int
		for step := 0; step < 500; step++ {
			switch op := rng.Intn(10); {
			case op < 3: // start a sequence that begins like an earlier one
				tokens := append([]int(nil), bases[rng.Intn(3)][:rng.Intn(24)]...)
				for n := rng.Intn(6) + 1; n > 0; n-- {
					tokens = append(tokens, rng.Intn(3))
				}
				tb, n := open(p, c, tokens)
				if n == len(tokens) { // recompute the last token: copy-on-write
					tb.Truncate(n - 1)
				}
				hits += tb.Len()
				verify(t, tb, tokens)
				if !room(tb.Needed(len(tokens) - tb.Len())) {
					tb.Reset()
					break
				}
				if err := fill(t, tb, tokens); err != nil {
					t.Fatal(err)
				}
				c.Insert(tokens, tb)
				running = append(running, live{tb, tokens})
			case op < 7 && len(running) > 0: // extend one
				l := &running[rng.Intn(len(running))]
				l.tokens = append(l.tokens, rng.Intn(3))
				if !room(l.table.Needed(1)) {
					l.tokens = l.tokens[:len(l.tokens)-1]
					break
				}
				if err := fill(t, l.table, l.tokens); err != nil {
					t.Fatal(err)
				}
				c.Insert(l.tokens, l.table)
			case op < 9 && len(running) > 0: // finish one
				i := rng.Intn(len(running))
				running[i].table.Reset()
				running = append(running[:i], running[i+1:]...)
			default:
				c.Evict(rng.Intn(4))
			}
			var tables []*kv.Table
			for _, l := range running {
				verify(t, l.table, l.tokens)
				tables = append(tables, l.table)
			}
			check(t, p, c, tables...)
		}
		if hits == 0 {
			t.Errorf("seed %d: the workload never hit the cache", seed)
		}
		for _, l := range running {
			l.table.Reset()
		}
		if got := c.Evictable(); got != c.Len() {
			t.Fatalf("seed %d: with nothing running, %d of %d blocks are evictable", seed, got, c.Len())
		}
		c.Evict(c.Len())
		if c.Len() != 0 || p.Used() != 0 {
			t.Fatalf("seed %d: %d entries and %d blocks left", seed, c.Len(), p.Used())
		}
	}
}
