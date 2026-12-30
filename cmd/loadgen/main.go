// Command loadgen drives a running Slipstream server and reports latency and
// throughput.
//
//	loadgen -url http://127.0.0.1:8080 -concurrency 8 -requests 64
//	loadgen -rate 4 -workload unique -out run.json
package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"net/http"
	"os"
	"os/signal"

	"github.com/prakartii/Slipstream/internal/loadgen"
)

func main() {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	if err := run(ctx); err != nil {
		fmt.Fprintln(os.Stderr, "loadgen:", err)
		os.Exit(1)
	}
}

func run(ctx context.Context) error {
	var w loadgen.Workload
	var s loadgen.Schedule
	url := flag.String("url", "http://127.0.0.1:8080", "server to drive")
	out := flag.String("out", "", "write the summary and every request's record to this JSON file")
	flag.StringVar(&w.Kind, "workload", loadgen.Shared, "shared (common prefixes) or unique")
	flag.IntVar(&w.PromptTokens, "prompt-tokens", 144, "tokens per prompt")
	flag.IntVar(&w.PrefixTokens, "prefix-tokens", 128, "shared workload: tokens of each prompt that are common")
	flag.IntVar(&w.Prefixes, "prefixes", 4, "shared workload: distinct prefixes")
	flag.IntVar(&w.MaxTokens, "max-tokens", 48, "tokens to generate per request")
	flag.IntVar(&s.Requests, "requests", 64, "requests to send")
	flag.IntVar(&s.Concurrency, "concurrency", 8, "closed loop: requests outstanding at once (ignored with -rate)")
	flag.Float64Var(&s.Rate, "rate", 0, "open loop: Poisson arrivals per second")
	seed := flag.Int64("seed", 1, "seed for prompts and arrivals")
	flag.Parse()
	w.Seed, s.Seed = *seed, *seed
	if s.Rate > 0 {
		s.Concurrency = 0
	}
	if w.Kind == loadgen.Unique {
		w.PrefixTokens, w.Prefixes = 0, 0
	}
	if err := w.Validate(); err != nil {
		return err
	}
	if s.Requests < 1 || (s.Rate <= 0 && s.Concurrency < 1) {
		return fmt.Errorf("need -requests of at least 1, and either -rate or -concurrency")
	}

	client := &http.Client{Transport: &http.Transport{MaxIdleConnsPerHost: 256}}
	records, wall := loadgen.Run(ctx, s, loadgen.HTTP(client, *url, w))
	sum := loadgen.Summarize(records, wall, nil)

	fmt.Printf("requests          %d (%d failed)\n", sum.Requests, sum.Errors)
	fmt.Printf("wall time         %.1f s\n", sum.WallSeconds)
	fmt.Printf("output tokens/s   %.1f\n", sum.OutputTokensPerSecond)
	fmt.Printf("cached prompt     %d of %d tokens\n", sum.CachedTokens, sum.PromptTokens)
	fmt.Printf("TTFT        ms    p50 %.1f   p99 %.1f\n", sum.TTFTp50, sum.TTFTp99)
	fmt.Printf("inter-token ms    p50 %.1f   p99 %.1f\n", sum.ITLp50, sum.ITLp99)
	fmt.Printf("end-to-end  ms    p50 %.1f   p99 %.1f\n", sum.E2Ep50, sum.E2Ep99)
	for _, r := range records {
		if r.Error != "" {
			fmt.Printf("first error       %s\n", r.Error)
			break
		}
	}

	if *out != "" {
		data, err := json.MarshalIndent(struct {
			Workload loadgen.Workload `json:"workload"`
			Schedule loadgen.Schedule `json:"schedule"`
			Summary  loadgen.Summary  `json:"summary"`
			Records  []loadgen.Record `json:"records"`
		}{w, s, sum, records}, "", " ")
		if err != nil {
			return err
		}
		if err := os.WriteFile(*out, data, 0o644); err != nil {
			return err
		}
	}
	if sum.Errors > 0 {
		return fmt.Errorf("%d requests failed", sum.Errors)
	}
	return nil
}
