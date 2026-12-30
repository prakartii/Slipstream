package kv

import (
	"errors"
	"math/rand"
	"testing"
)

func newPool(t testing.TB, blocks, blockSize, layers, kvDim int) *BlockPool {
	t.Helper()
	p, err := NewBlockPool(PoolConfig{Blocks: blocks, BlockSize: blockSize, Layers: layers, KVDim: kvDim})
	if err != nil {
		t.Fatal(err)
	}
	return p
}

// write stores tag in every float of position pos.
func write(c Cache, layers, kvDim, pos int, tag float32) {
	for l := 0; l < layers; l++ {
		k, v := c.Span(l, pos)
		for i := 0; i < kvDim; i++ {
			k[i], v[i] = tag+float32(l), -tag-float32(l)
		}
	}
}

func check(t *testing.T, c Cache, layers, kvDim, pos int, tag float32) {
	t.Helper()
	for l := 0; l < layers; l++ {
		k, v := c.Span(l, pos)
		for i := 0; i < kvDim; i++ {
			if k[i] != tag+float32(l) || v[i] != -tag-float32(l) {
				t.Fatalf("layer %d position %d holds key %v value %v, want tag %v", l, pos, k[i], v[i], tag)
			}
		}
	}
}

func holdersOf(tables []*Table) []BlockID {
	var out []BlockID
	for _, tb := range tables {
		out = append(out, tb.Blocks()...)
	}
	return out
}

func TestAllocUntilExhausted(t *testing.T) {
	p := newPool(t, 3, 4, 1, 2)
	var ids []BlockID
	for i := 0; i < 3; i++ {
		id, err := p.Alloc()
		if err != nil {
			t.Fatal(err)
		}
		ids = append(ids, id)
	}
	if _, err := p.Alloc(); !errors.Is(err, ErrNoBlocks) {
		t.Fatalf("err = %v, want ErrNoBlocks", err)
	}
	if err := p.CheckInvariants(ids); err != nil {
		t.Fatal(err)
	}
	for _, id := range ids {
		p.Release(id)
	}
	if p.Free() != 3 || p.Used() != 0 {
		t.Fatalf("free %d used %d", p.Free(), p.Used())
	}
}

func mustPanic(t *testing.T, name string, f func()) {
	t.Helper()
	defer func() {
		if recover() == nil {
			t.Errorf("%s did not panic", name)
		}
	}()
	f()
}

func TestMisuseIsCaught(t *testing.T) {
	p := newPool(t, 2, 4, 1, 2)
	id, _ := p.Alloc()
	p.Release(id)
	mustPanic(t, "double free", func() { p.Release(id) })
	mustPanic(t, "retain of free block", func() { p.Retain(id) })
	mustPanic(t, "shared table of wrong length", func() { NewSharedTable(p, nil, 1) })
}

func TestCheckInvariantsDetectsLeak(t *testing.T) {
	p := newPool(t, 2, 4, 1, 2)
	p.Alloc()
	if p.CheckInvariants(nil) == nil {
		t.Fatal("a leaked block was not reported")
	}
}

func TestInvalidConfig(t *testing.T) {
	for _, c := range []PoolConfig{
		{}, {Blocks: 1, BlockSize: 0, Layers: 1, KVDim: 1},
		{Blocks: 1 << 30, BlockSize: 1 << 10, Layers: 100, KVDim: 1000},
	} {
		if _, err := NewBlockPool(c); err == nil {
			t.Errorf("%+v: expected an error", c)
		}
	}
}

func TestExtendIsAllOrNothing(t *testing.T) {
	p := newPool(t, 3, 4, 1, 2)
	a := NewTable(p)
	if err := a.Extend(5); err != nil {
		t.Fatal(err)
	}
	if err := a.Extend(8); !errors.Is(err, ErrNoBlocks) {
		t.Fatalf("err = %v, want ErrNoBlocks", err)
	}
	if a.Len() != 5 || len(a.Blocks()) != 2 || p.Free() != 1 {
		t.Fatalf("failed Extend changed state: len %d, %d blocks, %d free", a.Len(), len(a.Blocks()), p.Free())
	}
}

func TestCopyOnWrite(t *testing.T) {
	const layers, kvDim = 2, 3
	p := newPool(t, 8, 4, layers, kvDim)
	a := NewTable(p)
	if err := a.Extend(6); err != nil {
		t.Fatal(err)
	}
	for pos := 0; pos < 6; pos++ {
		write(a, layers, kvDim, pos, float32(pos+1))
	}

	b := a.Fork()
	if p.Used() != 2 {
		t.Fatalf("forking allocated blocks: %d used", p.Used())
	}
	if b.Needed(1) != 1 {
		t.Fatalf("Needed = %d, want 1 for the copy", b.Needed(1))
	}
	if err := b.Extend(1); err != nil {
		t.Fatal(err)
	}
	if a.Blocks()[0] != b.Blocks()[0] {
		t.Error("the full block should still be shared")
	}
	if a.Blocks()[1] == b.Blocks()[1] {
		t.Fatal("the partial block was not copied")
	}
	write(b, layers, kvDim, 6, 100)
	// a is now the only owner of its partial block, so it writes in place.
	old := a.Blocks()[1]
	if err := a.Extend(1); err != nil {
		t.Fatal(err)
	}
	if a.Blocks()[1] != old {
		t.Error("an unshared block was copied")
	}
	write(a, layers, kvDim, 6, 200)

	for pos := 0; pos < 6; pos++ {
		check(t, a, layers, kvDim, pos, float32(pos+1))
		check(t, b, layers, kvDim, pos, float32(pos+1))
	}
	check(t, a, layers, kvDim, 6, 200)
	check(t, b, layers, kvDim, 6, 100)
	if err := p.CheckInvariants(holdersOf([]*Table{a, b})); err != nil {
		t.Fatal(err)
	}
	a.Reset()
	b.Reset()
	if err := p.CheckInvariants(nil); err != nil {
		t.Fatal(err)
	}
}

// TestRandomOperations drives tables through random extend, truncate, fork and
// free operations. Each table is shadowed by the tags it should contain, so a
// sharing or copy-on-write mistake shows up as wrong data, and the reference
// counts are verified after every step.
func TestRandomOperations(t *testing.T) {
	const layers, kvDim = 2, 2
	type shadowed struct {
		table *Table
		tags  []float32
	}
	for seed := int64(0); seed < 30; seed++ {
		rng := rand.New(rand.NewSource(seed))
		blockSize := 1 + rng.Intn(6)
		p := newPool(t, 4+rng.Intn(20), blockSize, layers, kvDim)
		var live []*shadowed
		nextTag := float32(1)

		for step := 0; step < 600; step++ {
			op := rng.Intn(10)
			switch {
			case len(live) == 0 || op == 0:
				live = append(live, &shadowed{table: NewTable(p)})
			case op <= 4: // extend and fill
				s := live[rng.Intn(len(live))]
				more := 1 + rng.Intn(2*blockSize+1)
				free, need := p.Free(), s.table.Needed(more)
				err := s.table.Extend(more)
				if (err != nil) != (need > free) {
					t.Fatalf("seed %d: Extend error %v with need %d, free %d", seed, err, need, free)
				}
				if err != nil {
					break
				}
				if got := free - p.Free(); got != need {
					t.Fatalf("seed %d: Extend took %d blocks, Needed said %d", seed, got, need)
				}
				for i := 0; i < more; i++ {
					write(s.table, layers, kvDim, len(s.tags), nextTag)
					s.tags = append(s.tags, nextTag)
					nextTag += layers
				}
			case op <= 6: // truncate
				s := live[rng.Intn(len(live))]
				n := rng.Intn(len(s.tags) + 1)
				s.table.Truncate(n)
				s.tags = s.tags[:n]
			case op <= 7: // fork
				s := live[rng.Intn(len(live))]
				live = append(live, &shadowed{table: s.table.Fork(), tags: append([]float32(nil), s.tags...)})
			default: // free
				i := rng.Intn(len(live))
				live[i].table.Reset()
				live = append(live[:i], live[i+1:]...)
			}

			var tables []*Table
			for _, s := range live {
				tables = append(tables, s.table)
				if s.table.Len() != len(s.tags) {
					t.Fatalf("seed %d step %d: length %d, want %d", seed, step, s.table.Len(), len(s.tags))
				}
				for pos, tag := range s.tags {
					check(t, s.table, layers, kvDim, pos, tag)
				}
			}
			if err := p.CheckInvariants(holdersOf(tables)); err != nil {
				t.Fatalf("seed %d step %d: %v", seed, step, err)
			}
		}
		for _, s := range live {
			s.table.Reset()
		}
		if p.Used() != 0 {
			t.Fatalf("seed %d: %d blocks leaked", seed, p.Used())
		}
	}
}

func BenchmarkExtendReset(b *testing.B) {
	p := newPool(b, 1024, 16, 6, 144)
	tb := NewTable(p)
	for i := 0; i < b.N; i++ {
		for j := 0; j < 32; j++ {
			if err := tb.Extend(16); err != nil {
				b.Fatal(err)
			}
		}
		tb.Reset()
	}
}
