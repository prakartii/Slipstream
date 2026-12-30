package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"log/slog"
	"net"
	"time"

	"github.com/prakartii/Slipstream/internal/baseline"
	"github.com/prakartii/Slipstream/internal/engine"
	"github.com/prakartii/Slipstream/internal/sched"
	"github.com/prakartii/Slipstream/internal/server"
	"github.com/prakartii/Slipstream/internal/tensor"
	"github.com/prakartii/Slipstream/internal/tokenizer"
)

type serveConfig struct {
	modelFlags
	addr, mode        string
	fake              bool
	fakeDelay         time.Duration
	blockSize         int
	maxBatch, blocks  int
	prefixCache       bool
	policy            string
	prefillChunk      int
	maxQueue          int
	maxTokens         int
	timeout           time.Duration
	seed              int64
	logLevel, logJSON string
}

func serve(ctx context.Context, args []string, stderr io.Writer) error {
	var c serveConfig
	fs := flag.NewFlagSet("serve", flag.ContinueOnError)
	fs.SetOutput(stderr)
	c.register(fs)
	fs.StringVar(&c.addr, "addr", "127.0.0.1:8080", "listen address")
	fs.StringVar(&c.mode, "mode", "batch", "engine: batch (continuous batching) or naive (one request at a time)")
	fs.IntVar(&c.maxBatch, "max-batch", 32, "batch mode: sequences running at once")
	fs.IntVar(&c.blocks, "blocks", 0, "batch mode: KV pool size in blocks (0: up to 256 MiB)")
	fs.BoolVar(&c.prefixCache, "prefix-cache", true, "batch mode: share the KV blocks of common prompt prefixes")
	fs.StringVar(&c.policy, "policy", "fcfs", "batch mode: admission order, fcfs or spf (shortest prompt first)")
	fs.IntVar(&c.prefillChunk, "prefill-chunk", 0, "batch mode: most prompt tokens computed per iteration (0: no limit)")
	fs.BoolVar(&c.fake, "fake", false, "serve a weightless fake model, for trying the server without downloads")
	fs.DurationVar(&c.fakeDelay, "fake-delay", 20*time.Millisecond, "latency of each fake forward pass")
	fs.IntVar(&c.blockSize, "block-size", 16, "token positions per KV cache block")
	fs.IntVar(&c.maxQueue, "max-queue", 256, "waiting requests before answering 429")
	fs.IntVar(&c.maxTokens, "max-tokens", 0, "cap on max_tokens per request (0: the context length)")
	fs.DurationVar(&c.timeout, "timeout", 5*time.Minute, "per-request timeout")
	fs.Int64Var(&c.seed, "seed", 1, "base seed for requests that sample without one")
	fs.StringVar(&c.logLevel, "log-level", "info", "debug, info, warn or error")
	fs.StringVar(&c.logJSON, "log-format", "text", "text or json")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return err
	}
	if fs.NArg() > 0 {
		return fmt.Errorf("unexpected argument %q", fs.Arg(0))
	}
	logger, err := newLogger(stderr, c.logLevel, c.logJSON)
	if err != nil {
		return err
	}

	backend, tok, name, cleanup, err := c.backend()
	if err != nil {
		return err
	}
	defer cleanup()
	eng, err := c.engine(backend)
	if err != nil {
		return err
	}
	defer eng.Close()

	l, err := net.Listen("tcp", c.addr)
	if err != nil {
		return err
	}
	logger.Info("listening", "addr", l.Addr().String(), "mode", c.mode, "model", name, "threads", c.threads)
	return server.New(eng, tok, server.Options{
		ModelName:      name,
		MaxTokens:      c.maxTokens,
		RequestTimeout: c.timeout,
		Seed:           c.seed,
		Logger:         logger,
	}).Serve(ctx, l)
}

func (c *serveConfig) backend() (engine.Backend, *tokenizer.Tokenizer, string, func(), error) {
	if c.fake {
		b := engine.NewFake(engine.FakeConfig{PerCall: c.fakeDelay})
		return b, tokenizer.NewBytes(), "fake", func() {}, nil
	}
	m, tok, err := c.load()
	if err != nil {
		return nil, nil, "", nil, err
	}
	pool := tensor.NewPool(c.threads)
	return m.NewRunner(pool), tok, modelName(c.model), pool.Close, nil
}

func (c *serveConfig) engine(b engine.Backend) (engine.Engine, error) {
	switch c.mode {
	case "naive":
		return baseline.New(b, baseline.Config{BlockSize: c.blockSize, MaxQueue: c.maxQueue})
	case "batch":
		policy, err := sched.ParsePolicy(c.policy)
		if err != nil {
			return nil, err
		}
		return sched.New(b, sched.Config{
			BlockSize: c.blockSize, MaxQueue: c.maxQueue, MaxBatch: c.maxBatch, Blocks: c.blocks,
			PrefixCache: c.prefixCache, Policy: policy, PrefillChunk: c.prefillChunk,
		})
	default:
		return nil, fmt.Errorf("unknown -mode %q", c.mode)
	}
}

func newLogger(w io.Writer, level, format string) (*slog.Logger, error) {
	var l slog.Level
	if err := l.UnmarshalText([]byte(level)); err != nil {
		return nil, fmt.Errorf("-log-level: %w", err)
	}
	opts := &slog.HandlerOptions{Level: l}
	switch format {
	case "text":
		return slog.New(slog.NewTextHandler(w, opts)), nil
	case "json":
		return slog.New(slog.NewJSONHandler(w, opts)), nil
	default:
		return nil, fmt.Errorf("-log-format must be text or json, not %q", format)
	}
}
