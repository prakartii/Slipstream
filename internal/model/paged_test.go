package model

import (
	"math/rand"
	"testing"

	"github.com/prakartii/Slipstream/internal/kv"
	"github.com/prakartii/Slipstream/internal/tensor"
)

// fragmentedPool returns a pool whose free list is shuffled, so that the blocks
// of a sequence are neither adjacent nor in order.
func fragmentedPool(t testing.TB, cfg Config, blocks, blockSize int, rng *rand.Rand) *kv.BlockPool {
	t.Helper()
	p, err := kv.NewBlockPool(kv.PoolConfig{Blocks: blocks, BlockSize: blockSize, Layers: cfg.Layers, KVDim: cfg.KVDim()})
	if err != nil {
		t.Fatal(err)
	}
	ids := make([]kv.BlockID, blocks)
	for i := range ids {
		ids[i], _ = p.Alloc()
	}
	rng.Shuffle(len(ids), func(i, j int) { ids[i], ids[j] = ids[j], ids[i] })
	for _, id := range ids {
		p.Release(id)
	}
	return p
}

func randomTokens(rng *rand.Rand, vocab, n int) []int {
	out := make([]int, n)
	for i := range out {
		out[i] = rng.Intn(vocab)
	}
	return out
}

// Paged attention must agree with contiguous attention. Both read through the
// same code in the same order, so the agreement is bit for bit.
func TestPagedMatchesContiguous(t *testing.T) {
	m := testModel(t, testConfig)
	cfg := m.Config()
	pool := tensor.NewPool(4)
	defer pool.Close()

	for seed := int64(0); seed < 25; seed++ {
		rng := rand.New(rand.NewSource(seed))
		blockSize := 1 + rng.Intn(9)
		blocks := fragmentedPool(t, cfg, 4*cfg.SeqLen/blockSize+8, blockSize, rng)
		paged, flat := m.NewRunner(pool), m.NewRunner(pool)

		// Several sequences decode together with random chunk sizes.
		type seq struct {
			table *kv.Table
			cache kv.Cache
			pos   int
		}
		seqs := make([]*seq, 1+rng.Intn(4))
		for i := range seqs {
			seqs[i] = &seq{table: kv.NewTable(blocks), cache: newCache(m)}
		}
		for step := 0; step < 12; step++ {
			var ps, fs []Segment
			for _, s := range seqs {
				n := 1 + rng.Intn(5)
				if s.pos+n > cfg.SeqLen {
					continue
				}
				tokens := randomTokens(rng, cfg.VocabSize, n)
				if err := s.table.Extend(n); err != nil {
					t.Fatal(err)
				}
				ps = append(ps, Segment{Cache: s.table, Pos: s.pos, Tokens: tokens})
				fs = append(fs, Segment{Cache: s.cache, Pos: s.pos, Tokens: tokens})
				s.pos += n
			}
			got, err := paged.Forward(ps)
			if err != nil {
				t.Fatal(err)
			}
			want, err := flat.Forward(fs)
			if err != nil {
				t.Fatal(err)
			}
			for i := range want {
				if !equalBits(got[i], want[i]) {
					t.Fatalf("seed %d step %d segment %d (block size %d): paged logits differ", seed, step, i, blockSize)
				}
			}
		}
	}
}

// A sequence continued from shared blocks, including through copy-on-write,
// must give the same logits as one computed from scratch.
func TestForkedSequencesMatchFromScratch(t *testing.T) {
	m := testModel(t, testConfig)
	cfg := m.Config()
	rng := rand.New(rand.NewSource(3))
	blocks := fragmentedPool(t, cfg, 64, 4, rng)
	r := m.NewRunner(nil)

	prefix := randomTokens(rng, cfg.VocabSize, 10) // ends mid-block
	parent := kv.NewTable(blocks)
	if err := parent.Extend(len(prefix)); err != nil {
		t.Fatal(err)
	}
	forwardOne(t, r, parent, 0, prefix...)

	tails := [][]int{randomTokens(rng, cfg.VocabSize, 7), randomTokens(rng, cfg.VocabSize, 7), randomTokens(rng, cfg.VocabSize, 7)}
	children := []*kv.Table{parent.Fork(), parent.Fork(), parent}
	got := make([][]float32, len(children))
	// Interleave one token at a time so that writes by one child would be seen
	// by the others if blocks were not copied.
	for j := range tails[0] {
		for i, child := range children {
			if err := child.Extend(1); err != nil {
				t.Fatal(err)
			}
			got[i] = forwardOne(t, r, child, len(prefix)+j, tails[i][j])
		}
	}
	for i, tail := range tails {
		want := forwardOne(t, r, newCache(m), 0, append(append([]int(nil), prefix...), tail...)...)
		if !equalBits(got[i], want) {
			t.Errorf("child %d differs from a fresh computation", i)
		}
	}
}
