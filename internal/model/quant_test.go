package model

import (
	"math"
	"math/rand"
	"os"
	"runtime"
	"testing"

	"github.com/prakartii/Slipstream/internal/kv"
	"github.com/prakartii/Slipstream/internal/tensor"
)

// next returns the logits of a single forward pass over tokens.
func next(t *testing.T, m *Model, tokens []int) []float32 {
	t.Helper()
	pool := tensor.NewPool(2)
	defer pool.Close()
	out, err := m.NewRunner(pool).Forward([]Segment{{Cache: newCache(m), Tokens: tokens}})
	if err != nil {
		t.Fatal(err)
	}
	return append([]float32(nil), out[0]...)
}

func TestQuantizedModel(t *testing.T) {
	for _, shared := range []bool{true, false} {
		cfg := Config{Dim: 64, HiddenDim: 128, Layers: 2, Heads: 4, KVHeads: 2, VocabSize: 300, SeqLen: 32, SharedOutput: shared}
		m := testModel(t, cfg)
		q := m.Quantize()
		tokens := []int{1, 5, 9, 200}

		before := next(t, m, tokens)
		after := next(t, q, tokens)
		if again := next(t, m, tokens); !equal(again, before) {
			t.Fatal("quantizing changed the original model")
		}
		if equal(before, after) {
			t.Error("the quantized model computes exactly what the float one does")
		}
		var diff, size float64
		for i := range before {
			diff += math.Abs(float64(before[i] - after[i]))
			size += math.Abs(float64(before[i]))
		}
		if diff > 0.1*size {
			t.Errorf("shared=%v: logits differ by %.1f%% on average", shared, 100*diff/size)
		}
		if q.WeightBytes() > m.WeightBytes()/2 {
			t.Errorf("shared=%v: %d bytes quantized, %d float", shared, q.WeightBytes(), m.WeightBytes())
		}
	}
}

// Quantized results must not depend on what else is in the batch, or batched
// and solo generation would diverge.
func TestQuantizedBatchEqualsSolo(t *testing.T) {
	cfg := Config{Dim: 64, HiddenDim: 128, Layers: 2, Heads: 4, KVHeads: 2, VocabSize: 300, SeqLen: 32, SharedOutput: true}
	m := testModel(t, cfg).Quantize()
	rng := rand.New(rand.NewSource(1))
	pool := tensor.NewPool(4)
	defer pool.Close()
	var segments []Segment
	for i := 0; i < 5; i++ {
		tokens := make([]int, 1+rng.Intn(20))
		for j := range tokens {
			tokens[j] = rng.Intn(cfg.VocabSize)
		}
		segments = append(segments, Segment{Cache: kv.Cache(newCache(m)), Tokens: tokens})
	}
	out, err := m.NewRunner(pool).Forward(segments)
	if err != nil {
		t.Fatal(err)
	}
	for i, s := range segments {
		if !equal(out[i], next(t, m, s.Tokens)) {
			t.Errorf("segment %d differs from a run on its own", i)
		}
	}
}

func equal(a, b []float32) bool {
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return len(a) == len(b)
}

// heldOut is text written for this test, used to score both forms of a model.
const heldOut = `Mia had a small wooden boat. She kept it under her bed and took it to the pond every Sunday.
One windy day the boat sailed too far, and Mia could not reach it. She felt very sad. Her grandfather
came with a long stick, but the stick was too short. Then a friendly duck swam over and pushed the boat
back to the shore with its beak. Mia laughed and clapped her hands. From that day on, she always brought
some bread for the duck, and the duck always waited for her by the water.`

// TestInt8Accuracy compares the int8 form of real checkpoints with the float
// form. Run it with -v to see the figures recorded in docs/BENCHMARKS.md.
func TestInt8Accuracy(t *testing.T) {
	for _, name := range []string{"stories15M.bin", "stories42M.bin", "stories110M.bin"} {
		t.Run(name, func(t *testing.T) {
			if (name != "stories15M.bin" && os.Getenv("SLIPSTREAM_ALL_MODELS") == "") || raceEnabled {
				t.Skip("set SLIPSTREAM_ALL_MODELS=1 and run without -race")
			}
			m, tok := loadReal(t, name, "tokenizer.bin")
			q := m.Quantize()
			pool := tensor.NewPool(runtime.GOMAXPROCS(0))
			defer pool.Close()
			ids := tok.Encode(heldOut)

			// Each model sees the true text up to a position and is scored on
			// the token that really follows.
			score := func(m *Model) (nll float64, probs [][]float32) {
				r, cache := m.NewRunner(pool), newCache(m)
				for pos := 0; pos+1 < len(ids); pos++ {
					out, err := r.Forward([]Segment{{Cache: cache, Pos: pos, Tokens: ids[pos : pos+1]}})
					if err != nil {
						t.Fatal(err)
					}
					p := append([]float32(nil), out[0]...)
					tensor.Softmax(p)
					probs = append(probs, p)
					nll -= math.Log(float64(p[ids[pos+1]]))
				}
				return nll / float64(len(probs)), probs
			}
			floatLoss, floatProbs := score(m)
			int8Loss, int8Probs := score(q)

			same, kl := 0, 0.0
			for i, p := range floatProbs {
				if argmax(p) == argmax(int8Probs[i]) {
					same++
				}
				for j, v := range p {
					if v > 0 {
						kl += float64(v) * math.Log(float64(v)/math.Max(float64(int8Probs[i][j]), 1e-30))
					}
				}
			}
			n := len(floatProbs)
			t.Logf("%d positions: same top token %d (%.1f%%), mean KL %.4f nats, perplexity float32 %.3f, int8 %.3f, weights %.1f MB -> %.1f MB",
				n, same, 100*float64(same)/float64(n), kl/float64(n), math.Exp(floatLoss), math.Exp(int8Loss),
				float64(m.WeightBytes())/1e6, float64(q.WeightBytes())/1e6)
			// A loose bound that only a broken implementation would miss.
			if int8Loss > floatLoss+0.2 {
				t.Errorf("int8 loss %.3f against %.3f", int8Loss, floatLoss)
			}
		})
	}
}

func argmax(v []float32) int {
	best := 0
	for i, x := range v {
		if x > v[best] {
			best = i
		}
	}
	return best
}
