package sched

import (
	"context"
	"fmt"
	"math/rand"
	"os"
	"runtime"
	"sort"
	"sync"
	"testing"
	"time"

	"github.com/prakartii/Slipstream/internal/engine"
	"github.com/prakartii/Slipstream/internal/loadgen"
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

// BenchmarkMixedPrompts measures latency when long prompts arrive among short
// ones, for each admission policy and prefill chunk size. Arrivals are an
// open-loop Poisson process of mixedRate requests per second, the same for every
// configuration; 1 request in 5 has a 200-token prompt and the rest have 16
// tokens, and each generates 32. With 32 batch slots nothing queues for
// admission; with 4 a queue forms. Run with -benchtime 1x.
func BenchmarkMixedPrompts(b *testing.B) {
	const (
		requests  = 100
		mixedRate = 4.0
		longLen   = 200
		shortLen  = 16
		outTokens = 32
	)
	m := benchModel(b)
	pool := tensor.NewPool(runtime.GOMAXPROCS(0))
	defer pool.Close()

	rng := rand.New(rand.NewSource(7))
	prompts := make([][]int, requests)
	classes := make([]string, requests)
	for i := range prompts {
		n, class := shortLen, "short"
		if i%5 == 2 {
			n, class = longLen, "long"
		}
		p := []int{1}
		for len(p) < n {
			p = append(p, 259+rng.Intn(10000))
		}
		prompts[i], classes[i] = p, class
	}

	for _, slots := range []int{32, 4} {
		for _, policy := range []Policy{FCFS, ShortestPromptFirst} {
			for _, chunk := range []int{0, 64, 16} {
				b.Run(fmt.Sprintf("slots=%d/%v/chunk=%d", slots, policy, chunk), func(b *testing.B) {
					s := newSched(b, m.NewRunner(pool), Config{Policy: policy, PrefillChunk: chunk, MaxBatch: slots})
					send := loadgen.InProcess(s, func(i int) (engine.Request, string) {
						return engine.Request{Prompt: prompts[i], MaxTokens: outTokens, IgnoreEOS: true}, classes[i]
					})
					var records []loadgen.Record
					var wall time.Duration
					for i := 0; i < b.N; i++ {
						r, w := loadgen.Run(context.Background(), loadgen.Schedule{Requests: requests, Rate: mixedRate, Seed: 3}, send)
						records, wall = append(records, r...), wall+w
					}
					all := loadgen.Summarize(records, wall, nil)
					if all.Errors > 0 {
						b.Errorf("%d requests failed", all.Errors)
					}
					short := loadgen.Summarize(records, wall, func(r loadgen.Record) bool { return r.Class == "short" })
					long := loadgen.Summarize(records, wall, func(r loadgen.Record) bool { return r.Class == "long" })
					b.ReportMetric(0, "ns/op")
					b.ReportMetric(short.TTFTp50, "short-ttft-p50-ms")
					b.ReportMetric(short.TTFTp99, "short-ttft-p99-ms")
					b.ReportMetric(long.TTFTp99, "long-ttft-p99-ms")
					b.ReportMetric(all.ITLp50, "itl-p50-ms")
					b.ReportMetric(all.ITLp99, "itl-p99-ms")
					b.ReportMetric(all.OutputTokensPerSecond, "out-tok/s")
				})
			}
		}
	}
}
