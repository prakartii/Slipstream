package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"sort"
	"strings"

	"github.com/prakartii/Slipstream/internal/loadgen"
)

func reportCommand(args []string, w io.Writer) error {
	fs := flag.NewFlagSet("report", flag.ContinueOnError)
	in := fs.String("in", "benchmarks/results/latest.json", "results file written by bench run")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return err
	}
	data, err := os.ReadFile(*in)
	if err != nil {
		return err
	}
	var res results
	if err := json.Unmarshal(data, &res); err != nil {
		return fmt.Errorf("%s: %w", *in, err)
	}
	return report(w, res)
}

// spread renders the median of v with its range.
func spread(v []float64) string {
	if len(v) == 0 {
		return "-"
	}
	s := append([]float64(nil), v...)
	sort.Float64s(s)
	median := s[len(s)/2]
	if len(s)%2 == 0 {
		median = (s[len(s)/2-1] + s[len(s)/2]) / 2
	}
	format := "%.0f"
	if s[len(s)-1] < 10 {
		format = "%.1f"
	}
	return fmt.Sprintf(format+" ("+format+"-"+format+")", median, s[0], s[len(s)-1])
}

var columns = []struct {
	title string
	value func(loadgen.Summary) float64
}{
	{"Output tok/s", func(s loadgen.Summary) float64 { return s.OutputTokensPerSecond }},
	{"TTFT p50", func(s loadgen.Summary) float64 { return s.TTFTp50 }},
	{"TTFT p99", func(s loadgen.Summary) float64 { return s.TTFTp99 }},
	{"Inter-token p99", func(s loadgen.Summary) float64 { return s.ITLp99 }},
	{"E2E p50", func(s loadgen.Summary) float64 { return s.E2Ep50 }},
	{"E2E p99", func(s loadgen.Summary) float64 { return s.E2Ep99 }},
}

func report(w io.Writer, res results) error {
	fmt.Fprintf(w, "Model %s (SHA-256 `%.12s...`), %s, %s, %d logical CPUs, %.1f GB, %s, commit %s, %s.\n",
		res.Model, res.ModelSHA256, res.Host.CPU, res.Host.OS, res.Host.Threads, res.Host.MemoryGB,
		res.Host.GoVersion, res.Commit, res.Date)
	fmt.Fprintf(w, "%d requests per cell, %d repetitions. Values are the median over repetitions with the range in\n"+
		"parentheses; latencies in milliseconds.\n", res.Requests, res.Reps)

	var kinds []string
	for k := range res.Workloads {
		kinds = append(kinds, k)
	}
	sort.Strings(kinds)
	levels := map[int]bool{}
	for _, c := range res.Cells {
		levels[c.Concurrency] = true
	}
	var concurrency []int
	for n := range levels {
		concurrency = append(concurrency, n)
	}
	sort.Ints(concurrency)

	for _, kind := range kinds {
		wl := res.Workloads[kind]
		fmt.Fprintf(w, "\n### %s prompts\n\n%d prompt tokens", strings.ToUpper(kind[:1])+kind[1:], wl.PromptTokens)
		if kind == loadgen.Shared {
			fmt.Fprintf(w, ", the first %d common to all requests with one of %d prefixes", wl.PrefixTokens, wl.Prefixes)
		}
		fmt.Fprintf(w, "; %d generated tokens.\n\n", wl.MaxTokens)
		fmt.Fprint(w, "| Clients | Configuration |")
		for _, col := range columns {
			fmt.Fprintf(w, " %s |", col.title)
		}
		fmt.Fprint(w, "\n|--------:|---------------|"+strings.Repeat("---|", len(columns))+"\n")
		for _, n := range concurrency {
			for _, cfg := range res.Configs {
				values := make([][]float64, len(columns))
				for _, c := range res.Cells {
					if c.Workload != kind || c.Concurrency != n || c.Config != cfg.Name {
						continue
					}
					for i, col := range columns {
						values[i] = append(values[i], col.value(c.Summary))
					}
				}
				if len(values[0]) == 0 {
					continue
				}
				fmt.Fprintf(w, "| %d | %s |", n, cfg.Name)
				for _, v := range values {
					fmt.Fprintf(w, " %s |", spread(v))
				}
				fmt.Fprintln(w)
			}
		}
	}
	return nil
}
