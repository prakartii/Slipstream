package loadgen

import (
	"context"
	"reflect"
	"sync/atomic"
	"testing"
	"time"

	"github.com/prakartii/Slipstream/internal/baseline"
	"github.com/prakartii/Slipstream/internal/engine"
	"github.com/prakartii/Slipstream/internal/enginetest"
)

func TestPercentile(t *testing.T) {
	d := []time.Duration{5, 1, 4, 2, 3}
	for p, want := range map[float64]time.Duration{1: 1, 20: 1, 50: 3, 80: 4, 99: 5, 100: 5} {
		if got := Percentile(d, p); got != want {
			t.Errorf("p%v = %d, want %d", p, got, want)
		}
	}
	if Percentile(nil, 50) != 0 || d[0] != 5 {
		t.Error("empty input or input modified")
	}
}

func TestOffsetsArePoissonAndSeeded(t *testing.T) {
	s := Schedule{Requests: 5000, Rate: 100, Seed: 1}
	a := s.Offsets()
	if !reflect.DeepEqual(a, s.Offsets()) {
		t.Fatal("same seed, different arrivals")
	}
	for i := 1; i < len(a); i++ {
		if a[i] < a[i-1] {
			t.Fatal("arrivals go backwards")
		}
	}
	// 5000 arrivals at 100/s take about 50 s.
	if last := a[len(a)-1].Seconds(); last < 45 || last > 55 {
		t.Errorf("last arrival at %.1f s", last)
	}
}

func TestClosedLoopBoundsConcurrency(t *testing.T) {
	var running, peak atomic.Int32
	records, _ := Run(context.Background(), Schedule{Requests: 20, Concurrency: 3}, func(context.Context, int, time.Time) Record {
		n := running.Add(1)
		for {
			p := peak.Load()
			if n <= p || peak.CompareAndSwap(p, n) {
				break
			}
		}
		time.Sleep(2 * time.Millisecond)
		running.Add(-1)
		return Record{OutputTokens: 1}
	})
	if peak.Load() != 3 {
		t.Errorf("peak concurrency %d", peak.Load())
	}
	for i, r := range records {
		if r.Index != i {
			t.Fatalf("record %d has index %d", i, r.Index)
		}
	}
}

func TestInProcessAndSummary(t *testing.T) {
	e, err := baseline.New(engine.NewFake(engine.FakeConfig{PerCall: time.Millisecond}), baseline.Config{})
	if err != nil {
		t.Fatal(err)
	}
	defer e.Close()
	send := InProcess(e, func(i int) (engine.Request, string) {
		if i == 3 {
			return engine.Request{}, "bad"
		}
		return engine.Request{Prompt: enginetest.Prompt(int64(i), 4), MaxTokens: 5}, "good"
	})
	records, wall := Run(context.Background(), Schedule{Requests: 6, Rate: 500, Seed: 2}, send)
	s := Summarize(records, wall, nil)
	if s.Requests != 6 || s.Errors != 1 || s.OutputTokens != 25 || s.PromptTokens != 20 {
		t.Errorf("summary %+v", s)
	}
	if s.TTFTp50 <= 0 || s.E2Ep50 < s.TTFTp50 || s.ITLp50 <= 0 || s.OutputTokensPerSecond <= 0 {
		t.Errorf("latencies %+v", s)
	}
	if got := Summarize(records, wall, func(r Record) bool { return r.Class == "bad" }); got.Requests != 1 || got.Errors != 1 {
		t.Errorf("filtered summary %+v", got)
	}
}
