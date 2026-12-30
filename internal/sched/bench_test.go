package sched

import (
	"context"
	"math/rand"
	"os"
	"runtime"
	"sort"
	"sync"
	"testing"
	"time"

	"github.com/prakartii/Slipstream/internal/engine"
	"github.com/prakartii/Slipstream/internal/model"
	"github.com/prakartii/Slipstream/internal/tensor"
)

// benchModel loads stories15M, which the latency benchmarks need.
func benchModel(b *testing.B) *model.Model {
	b.Helper()
	const path = "../../models/stories15M.bin"
	if _, err := os.Stat(path); err != nil {
		b.Skip("stories15M.bin not downloaded; see scripts/fetch_model")
	}
	m, err := model.Load(path)
	if err != nil {
		b.Fatal(err)
	}
	return m
}

func median(d []time.Duration) float64 {
	sort.Slice(d, func(i, j int) bool { return d[i] < d[j] })
	return float64(d[len(d)/2].Microseconds()) / 1000
}

// BenchmarkSharedPrefixTTFT measures time to first token for requests that
// share a 192-token prefix and differ in their last 8 tokens, with the prefix
// cache off and on. "clients" requests are outstanding at a time. One warm-up
// request fills the cache and is not counted.
func BenchmarkSharedPrefixTTFT(b *testing.B) {
	m := benchModel(b)
	pool := tensor.NewPool(runtime.GOMAXPROCS(0))
	defer pool.Close()
	rng := rand.New(rand.NewSource(1))
	token := func() int { return 259 + rng.Intn(10000) }
	prefix := []int{1}
	for len(prefix) < 192 {
		prefix = append(prefix, token())
	}
	prompt := func() []int {
		p := append([]int(nil), prefix...)
		for i := 0; i < 8; i++ {
			p = append(p, token())
		}
		return p
	}

	for _, cached := range []bool{false, true} {
		for _, clients := range []int{1, 8} {
			name := map[bool]string{false: "cache=off", true: "cache=on"}[cached] + map[int]string{1: "/clients=1", 8: "/clients=8"}[clients]
			b.Run(name, func(b *testing.B) {
				s := newSched(b, m.NewRunner(pool), Config{PrefixCache: cached})
				ttft := func(p []int) time.Duration {
					start := time.Now()
					ch, err := s.Submit(context.Background(), engine.Request{Prompt: p, MaxTokens: 16, IgnoreEOS: true})
					if err != nil {
						b.Error(err)
						return 0
					}
					var first time.Duration
					for range ch {
						if first == 0 {
							first = time.Since(start)
						}
					}
					return first
				}
				ttft(prompt()) // warm up
				var all []time.Duration
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					prompts := make([][]int, clients)
					for c := range prompts {
						prompts[c] = prompt()
					}
					got := make([]time.Duration, clients)
					var wg sync.WaitGroup
					for c := range prompts {
						wg.Add(1)
						go func() {
							defer wg.Done()
							got[c] = ttft(prompts[c])
						}()
					}
					wg.Wait()
					all = append(all, got...)
				}
				b.ReportMetric(median(all), "ms-ttft-median")
				b.ReportMetric(0, "ns/op")
			})
		}
	}
}
