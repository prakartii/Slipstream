package main

import (
	"compress/gzip"
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math/rand"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"time"

	"github.com/prakartii/Slipstream/internal/loadgen"
)

// A config is one server setup under comparison.
type config struct {
	Name  string   `json:"name"`
	Flags []string `json:"flags"`
}

// configs adds one feature at a time.
var configs = []config{
	{"naive", []string{"-mode", "naive"}},
	{"batch", []string{"-mode", "batch", "-prefix-cache=false"}},
	{"batch+prefix", []string{"-mode", "batch"}},
	{"batch+prefix+chunk", []string{"-mode", "batch", "-prefill-chunk", "64"}},
}

type cell struct {
	Config      string          `json:"config"`
	Workload    string          `json:"workload"`
	Concurrency int             `json:"concurrency"`
	Rep         int             `json:"rep"`
	Summary     loadgen.Summary `json:"summary"`
	// Server counters after the run.
	Preemptions float64 `json:"preemptions"`
	Iterations  float64 `json:"iterations"`
}

type results struct {
	Date        string                      `json:"date"`
	Commit      string                      `json:"commit"`
	Host        host                        `json:"host"`
	Model       string                      `json:"model"`
	ModelSHA256 string                      `json:"model_sha256"`
	Requests    int                         `json:"requests_per_cell"`
	Reps        int                         `json:"repetitions"`
	Configs     []config                    `json:"configs"`
	Workloads   map[string]loadgen.Workload `json:"workloads"`
	Cells       []cell                      `json:"cells"`
}

func runCommand(ctx context.Context, args []string) error {
	fs := flag.NewFlagSet("run", flag.ContinueOnError)
	model := fs.String("model", "models/stories15M.bin", "llama2.c checkpoint")
	tok := fs.String("tokenizer", "models/tokenizer.bin", "tokenizer.bin")
	out := fs.String("out", "benchmarks/results/latest.json", "results file")
	reps := fs.Int("reps", 5, "repetitions of the whole matrix")
	requests := fs.Int("requests", 64, "requests per cell")
	concurrency := fs.String("concurrency", "1,8,32", "closed-loop concurrency levels")
	promptTokens := fs.Int("prompt-tokens", 144, "tokens per prompt")
	prefixTokens := fs.Int("prefix-tokens", 128, "shared prefix length in the shared workload")
	maxTokens := fs.Int("max-tokens", 48, "tokens generated per request")
	seed := fs.Int64("seed", 1, "seed for prompts and run order")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return err
	}
	var levels []int
	for _, s := range strings.Split(*concurrency, ",") {
		n, err := strconv.Atoi(strings.TrimSpace(s))
		if err != nil || n < 1 {
			return fmt.Errorf("bad concurrency %q", s)
		}
		levels = append(levels, n)
	}
	base := loadgen.Workload{PromptTokens: *promptTokens, MaxTokens: *maxTokens, Seed: *seed}
	workloads := map[string]loadgen.Workload{}
	for _, kind := range []string{loadgen.Shared, loadgen.Unique} {
		w := base
		w.Kind = kind
		if kind == loadgen.Shared {
			w.PrefixTokens, w.Prefixes = *prefixTokens, 4
		}
		if err := w.Validate(); err != nil {
			return err
		}
		workloads[kind] = w
	}
	sum, err := fileSHA256(*model)
	if err != nil {
		return err
	}

	dir, err := os.MkdirTemp("", "slipstream-bench")
	if err != nil {
		return err
	}
	defer os.RemoveAll(dir)
	server := filepath.Join(dir, "slipstream")
	if runtime.GOOS == "windows" {
		server += ".exe"
	}
	if msg, err := exec.CommandContext(ctx, "go", "build", "-o", server, "./cmd/slipstream").CombinedOutput(); err != nil {
		return fmt.Errorf("build the server (run from the repository root): %w: %s", err, msg)
	}

	res := results{
		Date: time.Now().Format("2006-01-02 15:04"), Commit: commit(ctx), Host: describeHost(ctx),
		Model: filepath.Base(*model), ModelSHA256: sum, Requests: *requests, Reps: *reps,
		Configs: configs, Workloads: workloads,
	}
	var plan []cell
	for _, c := range configs {
		for _, kind := range []string{loadgen.Shared, loadgen.Unique} {
			for _, n := range levels {
				plan = append(plan, cell{Config: c.Name, Workload: kind, Concurrency: n})
			}
		}
	}

	// Every request of every cell goes to a compressed companion file.
	if err := os.MkdirAll(filepath.Dir(*out), 0o755); err != nil {
		return err
	}
	rawFile, err := os.Create(strings.TrimSuffix(*out, ".json") + ".records.jsonl.gz")
	if err != nil {
		return err
	}
	defer rawFile.Close()
	zip := gzip.NewWriter(rawFile)
	defer zip.Close()
	raw := json.NewEncoder(zip)

	for rep := 1; rep <= *reps; rep++ {
		rng := rand.New(rand.NewSource(*seed + int64(rep)))
		rng.Shuffle(len(plan), func(i, j int) { plan[i], plan[j] = plan[j], plan[i] })
		for i, c := range plan {
			c.Rep = rep
			var flags []string
			for _, cfg := range configs {
				if cfg.Name == c.Config {
					flags = cfg.Flags
				}
			}
			flags = append([]string{"-model", *model, "-tokenizer", *tok}, flags...)
			records, err := measure(ctx, server, flags, workloads[c.Workload], *requests, &c)
			if err != nil {
				return fmt.Errorf("%s/%s/%d: %w", c.Config, c.Workload, c.Concurrency, err)
			}
			if err := raw.Encode(struct {
				Cell    cell             `json:"cell"`
				Records []loadgen.Record `json:"records"`
			}{c, records}); err != nil {
				return err
			}
			if err := zip.Flush(); err != nil {
				return err
			}
			res.Cells = append(res.Cells, c)
			fmt.Fprintf(os.Stderr, "rep %d/%d cell %d/%d: %-18s %-6s c=%-2d %6.1f tok/s, ttft p50 %.0f ms\n",
				rep, *reps, i+1, len(plan), c.Config, c.Workload, c.Concurrency,
				c.Summary.OutputTokensPerSecond, c.Summary.TTFTp50)
			// Written after every cell, so an interrupted run keeps its data.
			if err := save(*out, res); err != nil {
				return err
			}
		}
	}
	return nil
}

func save(path string, res results) error {
	data, err := json.MarshalIndent(res, "", " ")
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	return os.WriteFile(path, data, 0o644)
}

func freeAddr() (string, error) {
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return "", err
	}
	defer l.Close()
	return l.Addr().String(), nil
}

// measure runs one cell against a fresh server.
func measure(ctx context.Context, server string, flags []string, w loadgen.Workload, requests int, c *cell) ([]loadgen.Record, error) {
	addr, err := freeAddr()
	if err != nil {
		return nil, err
	}
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	cmd := exec.CommandContext(ctx, server, append([]string{"serve", "-addr", addr, "-log-level", "warn"}, flags...)...)
	cmd.Stderr = os.Stderr
	if err := cmd.Start(); err != nil {
		return nil, err
	}
	defer func() {
		cancel()
		_ = cmd.Wait() // killed on purpose
	}()

	url := "http://" + addr
	client := &http.Client{Transport: &http.Transport{MaxIdleConnsPerHost: 256}}
	defer client.CloseIdleConnections()
	for deadline := time.Now().Add(60 * time.Second); ; time.Sleep(50 * time.Millisecond) {
		resp, err := client.Get(url + "/health")
		if err == nil {
			resp.Body.Close()
			break
		}
		if time.Now().After(deadline) || ctx.Err() != nil {
			return nil, fmt.Errorf("server did not come up: %w", err)
		}
	}

	// One request with its own prompt, so that page faults and lazy
	// initialisation are not measured and no measured prefix is cached.
	warm := w
	warm.Seed += 1 << 20
	if rec := loadgen.HTTP(client, url, warm)(ctx, 0, time.Now()); rec.Error != "" {
		return nil, fmt.Errorf("warm-up: %s", rec.Error)
	}

	records, wall := loadgen.Run(ctx, loadgen.Schedule{Requests: requests, Concurrency: c.Concurrency}, loadgen.HTTP(client, url, w))
	c.Summary = loadgen.Summarize(records, wall, nil)
	if c.Summary.Errors > 0 {
		for _, r := range records {
			if r.Error != "" {
				return nil, fmt.Errorf("%d requests failed, first: %s", c.Summary.Errors, r.Error)
			}
		}
	}
	resp, err := client.Get(url + "/metrics")
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	text, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, err
	}
	c.Preemptions = metric(string(text), "slipstream_preemptions_total")
	c.Iterations = metric(string(text), "slipstream_iterations_total")
	return records, nil
}

func metric(text, name string) float64 {
	for _, line := range strings.Split(text, "\n") {
		if rest, ok := strings.CutPrefix(line, name+" "); ok {
			v, _ := strconv.ParseFloat(rest, 64)
			return v
		}
	}
	return 0
}

func fileSHA256(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	return fmt.Sprintf("%x", h.Sum(nil)), nil
}
