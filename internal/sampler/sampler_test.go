package sampler

import (
	"math"
	"testing"
)

func counts(p Params, logits []float32, n int) []int {
	s := New(p)
	out := make([]int, len(logits))
	for i := 0; i < n; i++ {
		out[s.Sample(logits)]++
	}
	return out
}

// logitsFor returns logits whose softmax is the given distribution.
func logitsFor(probs ...float64) []float32 {
	out := make([]float32, len(probs))
	for i, p := range probs {
		out[i] = float32(math.Log(p))
	}
	return out
}

func TestGreedy(t *testing.T) {
	logits := []float32{1, 5, 5, 2}
	if got := New(Params{}).Sample(logits); got != 1 {
		t.Fatalf("got %d, want the first maximum", got)
	}
	if logits[1] != 5 {
		t.Fatal("logits were modified")
	}
}

func TestTemperatureFollowsDistribution(t *testing.T) {
	want := []float64{0.5, 0.3, 0.15, 0.05}
	const n = 40000
	got := counts(Params{Temperature: 1, Seed: 1}, logitsFor(want...), n)
	for i, c := range got {
		if f := float64(c) / n; math.Abs(f-want[i]) > 0.01 {
			t.Errorf("token %d drawn %.3f of the time, want %.3f", i, f, want[i])
		}
	}
}

func TestTopK(t *testing.T) {
	got := counts(Params{Temperature: 1, TopK: 2, Seed: 2}, logitsFor(0.4, 0.05, 0.35, 0.2), 2000)
	if got[1] != 0 || got[3] != 0 || got[0] == 0 || got[2] == 0 {
		t.Fatalf("top-2 drew %v", got)
	}
}

func TestTopP(t *testing.T) {
	// 0.5 + 0.3 reaches 0.7, so only the first two survive.
	got := counts(Params{Temperature: 1, TopP: 0.7, Seed: 3}, logitsFor(0.5, 0.3, 0.15, 0.05), 2000)
	if got[2] != 0 || got[3] != 0 || got[0] == 0 || got[1] == 0 {
		t.Fatalf("top-p drew %v", got)
	}
}

func TestSeedDeterminism(t *testing.T) {
	logits := logitsFor(0.25, 0.25, 0.25, 0.25)
	draw := func(seed int64) []int {
		s := New(Params{Temperature: 1, TopP: 0.9, TopK: 3, Seed: seed})
		out := make([]int, 50)
		for i := range out {
			out[i] = s.Sample(logits)
		}
		return out
	}
	a, b, c := draw(7), draw(7), draw(8)
	differs := false
	for i := range a {
		if a[i] != b[i] {
			t.Fatal("same seed gave different draws")
		}
		differs = differs || a[i] != c[i]
	}
	if !differs {
		t.Fatal("different seeds gave identical draws")
	}
}
