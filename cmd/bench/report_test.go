package main

import (
	"strings"
	"testing"

	"github.com/prakartii/Slipstream/internal/loadgen"
)

func TestSpread(t *testing.T) {
	for want, v := range map[string][]float64{
		"-":               nil,
		"20 (10-30)":      {30, 10, 20},
		"15 (10-20)":      {20, 10},
		"2.5 (2.0-3.0)":   {3, 2},
		"100 (100-100)":   {100},
		"1000 (999-1001)": {999, 1001, 1000},
	} {
		if got := spread(v); got != want {
			t.Errorf("spread(%v) = %q, want %q", v, got, want)
		}
	}
}

func TestReport(t *testing.T) {
	res := results{
		Model: "m.bin", ModelSHA256: strings.Repeat("a", 64), Requests: 4, Reps: 2,
		Configs: configs,
		Workloads: map[string]loadgen.Workload{
			loadgen.Unique: {Kind: loadgen.Unique, PromptTokens: 9, MaxTokens: 3},
		},
		Cells: []cell{
			{Config: "naive", Workload: loadgen.Unique, Concurrency: 1, Summary: loadgen.Summary{OutputTokensPerSecond: 50}},
			{Config: "naive", Workload: loadgen.Unique, Concurrency: 1, Summary: loadgen.Summary{OutputTokensPerSecond: 70}},
		},
	}
	var sb strings.Builder
	if err := report(&sb, res); err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{"### Unique prompts", "| 1 | naive | 60 (50-70) |"} {
		if !strings.Contains(sb.String(), want) {
			t.Errorf("missing %q in:\n%s", want, sb.String())
		}
	}
}
