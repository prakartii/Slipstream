package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"time"

	"github.com/prakartii/Slipstream/internal/kv"
	"github.com/prakartii/Slipstream/internal/model"
	"github.com/prakartii/Slipstream/internal/sampler"
	"github.com/prakartii/Slipstream/internal/tensor"
	"github.com/prakartii/Slipstream/internal/tokenizer"
)

func generate(ctx context.Context, args []string, stdout, stderr io.Writer) error {
	var mf modelFlags
	var sp sampler.Params
	var temperature, topP float64
	fs := flag.NewFlagSet("generate", flag.ContinueOnError)
	fs.SetOutput(stderr)
	mf.register(fs)
	prompt := fs.String("prompt", "Once upon a time", "text to continue")
	maxTokens := fs.Int("n", 128, "tokens to generate")
	blockSize := fs.Int("block-size", 16, "token positions per KV cache block")
	ignoreEOS := fs.Bool("ignore-eos", false, "keep generating past end of sequence")
	fs.Float64Var(&temperature, "temperature", 0, "0 selects greedy decoding")
	fs.Float64Var(&topP, "top-p", 0, "nucleus sampling threshold")
	fs.IntVar(&sp.TopK, "top-k", 0, "top-k sampling")
	fs.Int64Var(&sp.Seed, "seed", 1, "random seed")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return err
	}
	if *blockSize < 1 {
		return fmt.Errorf("-block-size must be positive")
	}
	sp.Temperature, sp.TopP = float32(temperature), float32(topP)

	m, tok, err := mf.load()
	if err != nil {
		return err
	}
	pool := tensor.NewPool(mf.threads)
	defer pool.Close()

	cfg := m.Config()
	ids := tok.Encode(*prompt)
	if len(ids)+*maxTokens > cfg.SeqLen {
		return fmt.Errorf("prompt (%d tokens) plus -n %d exceeds the model's sequence length %d", len(ids), *maxTokens, cfg.SeqLen)
	}
	runner := m.NewRunner(pool)
	blocks, err := kv.NewBlockPool(kv.PoolConfig{
		Blocks:    (cfg.SeqLen + *blockSize - 1) / *blockSize,
		BlockSize: *blockSize,
		Layers:    cfg.Layers,
		KVDim:     cfg.KVDim(),
	})
	if err != nil {
		return err
	}
	cache := kv.NewTable(blocks)
	s := sampler.New(sp)

	fmt.Fprint(stdout, *prompt)
	start := time.Now()
	var prefill time.Duration
	input, pos, generated := ids, 0, 0
	prev := ids[len(ids)-1]
	for generated < *maxTokens {
		if err := ctx.Err(); err != nil {
			return err
		}
		if err := cache.Extend(len(input)); err != nil {
			return err
		}
		logits, err := runner.Forward([]model.Segment{{Cache: cache, Pos: pos, Tokens: input}})
		if err != nil {
			return err
		}
		pos += len(input)
		next := s.Sample(logits[0])
		generated++
		if generated == 1 {
			prefill = time.Since(start)
		}
		if next == tokenizer.EOS && !*ignoreEOS {
			break
		}
		fmt.Fprint(stdout, tok.Piece(prev, next))
		prev, input = next, []int{next}
	}
	total := time.Since(start)
	fmt.Fprintln(stdout)
	fmt.Fprintf(stderr, "prompt %d tokens, first token after %v; %d tokens generated, %.1f tokens/s after the first; %d threads\n",
		len(ids), prefill.Round(time.Millisecond), generated,
		float64(generated-1)/(total-prefill).Seconds(), mf.threads)
	return nil
}
