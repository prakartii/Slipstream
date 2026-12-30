// Package loadgen drives a generation service with a reproducible workload and
// summarises the latencies it saw. It does not care how requests are sent.
package loadgen

import (
	"context"
	"math"
	"math/rand"
	"sort"
	"sync"
	"time"
)

// Record is what happened to one request. Durations are measured from the
// moment the request was due to be sent.
type Record struct {
	Index        int             `json:"index"`
	Class        string          `json:"class,omitempty"`
	TTFT         time.Duration   `json:"ttft_ns"`
	Total        time.Duration   `json:"total_ns"`
	InterToken   []time.Duration `json:"inter_token_ns,omitempty"`
	PromptTokens int             `json:"prompt_tokens"`
	OutputTokens int             `json:"output_tokens"`
	CachedTokens int             `json:"cached_tokens"`
	Error        string          `json:"error,omitempty"`
}

// Schedule says when requests are sent.
type Schedule struct {
	Requests int
	// Concurrency, if positive, runs a closed loop: that many senders, each
	// starting its next request when the last one finishes.
	Concurrency int
	// Rate, used when Concurrency is zero, runs an open loop: requests arrive
	// as a Poisson process of this many per second, however busy the service is.
	Rate float64
	Seed int64
}

// Offsets returns the open-loop arrival times, relative to the start.
func (s Schedule) Offsets() []time.Duration {
	rng := rand.New(rand.NewSource(s.Seed))
	out := make([]time.Duration, s.Requests)
	var at float64
	for i := range out {
		at += rng.ExpFloat64() / s.Rate
		out[i] = time.Duration(at * float64(time.Second))
	}
	return out
}

// Send performs request i and reports it. It should fill TTFT, Total and
// InterToken relative to due.
type Send func(ctx context.Context, i int, due time.Time) Record

// Run sends the workload and returns the records in request order, along with
// the wall-clock time from the first send to the last completion.
func Run(ctx context.Context, s Schedule, send Send) ([]Record, time.Duration) {
	records := make([]Record, s.Requests)
	var wg sync.WaitGroup
	do := func(i int, due time.Time) {
		r := send(ctx, i, due)
		r.Index = i
		records[i] = r
	}
	start := time.Now()
	if s.Concurrency > 0 {
		next := make(chan int)
		for w := 0; w < s.Concurrency; w++ {
			wg.Add(1)
			go func() {
				defer wg.Done()
				for i := range next {
					do(i, time.Now())
				}
			}()
		}
		for i := 0; i < s.Requests; i++ {
			next <- i
		}
		close(next)
	} else {
		for i, offset := range s.Offsets() {
			// Latency counts from the scheduled time, so a late send is not
			// hidden from the results.
			due := start.Add(offset)
			select {
			case <-time.After(time.Until(due)):
			case <-ctx.Done():
			}
			wg.Add(1)
			go func() {
				defer wg.Done()
				do(i, due)
			}()
		}
	}
	wg.Wait()
	return records, time.Since(start)
}

// Percentile returns the nearest-rank p-th percentile of d, with p in (0, 100].
// It returns zero for no data.
func Percentile(d []time.Duration, p float64) time.Duration {
	if len(d) == 0 {
		return 0
	}
	sorted := append([]time.Duration(nil), d...)
	sort.Slice(sorted, func(i, j int) bool { return sorted[i] < sorted[j] })
	rank := int(math.Ceil(p / 100 * float64(len(sorted))))
	if rank < 1 {
		rank = 1
	}
	if rank > len(sorted) {
		rank = len(sorted)
	}
	return sorted[rank-1]
}

// Summary condenses one run. Latencies are in milliseconds.
type Summary struct {
	Requests     int     `json:"requests"`
	Errors       int     `json:"errors"`
	WallSeconds  float64 `json:"wall_seconds"`
	PromptTokens int     `json:"prompt_tokens"`
	CachedTokens int     `json:"cached_tokens"`
	OutputTokens int     `json:"output_tokens"`
	// OutputTokensPerSecond is generated tokens over wall time.
	OutputTokensPerSecond float64 `json:"output_tokens_per_second"`
	TTFTp50               float64 `json:"ttft_p50_ms"`
	TTFTp99               float64 `json:"ttft_p99_ms"`
	ITLp50                float64 `json:"itl_p50_ms"`
	ITLp99                float64 `json:"itl_p99_ms"`
	// ITLMax is the longest gap between two tokens of one request. A rare long
	// stall does not move a percentile, so it is reported separately.
	ITLMax float64 `json:"itl_max_ms"`
	E2Ep50 float64 `json:"e2e_p50_ms"`
	E2Ep99 float64 `json:"e2e_p99_ms"`
}

// Milliseconds converts a duration to fractional milliseconds.
func Milliseconds(d time.Duration) float64 { return float64(d) / float64(time.Millisecond) }

// Summarize condenses the records accepted by keep, or all if keep is nil.
// Failed requests are counted and otherwise left out.
func Summarize(records []Record, wall time.Duration, keep func(Record) bool) Summary {
	s := Summary{WallSeconds: wall.Seconds()}
	var ttft, itl, total []time.Duration
	for _, r := range records {
		if keep != nil && !keep(r) {
			continue
		}
		s.Requests++
		if r.Error != "" {
			s.Errors++
			continue
		}
		s.PromptTokens += r.PromptTokens
		s.CachedTokens += r.CachedTokens
		s.OutputTokens += r.OutputTokens
		ttft = append(ttft, r.TTFT)
		total = append(total, r.Total)
		itl = append(itl, r.InterToken...)
	}
	if wall > 0 {
		s.OutputTokensPerSecond = float64(s.OutputTokens) / wall.Seconds()
	}
	s.TTFTp50, s.TTFTp99 = Milliseconds(Percentile(ttft, 50)), Milliseconds(Percentile(ttft, 99))
	s.ITLp50, s.ITLp99 = Milliseconds(Percentile(itl, 50)), Milliseconds(Percentile(itl, 99))
	for _, gap := range itl {
		s.ITLMax = math.Max(s.ITLMax, Milliseconds(gap))
	}
	s.E2Ep50, s.E2Ep99 = Milliseconds(Percentile(total, 50)), Milliseconds(Percentile(total, 99))
	return s
}
