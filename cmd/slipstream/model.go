package main

import (
	"flag"
	"fmt"
	"path/filepath"
	"runtime"
	"strings"

	"github.com/prakartii/Slipstream/internal/model"
	"github.com/prakartii/Slipstream/internal/tokenizer"
)

type modelFlags struct {
	model, tokenizer string
	threads          int
}

func (f *modelFlags) register(fs *flag.FlagSet) {
	fs.StringVar(&f.model, "model", "models/stories15M.bin", "llama2.c checkpoint")
	fs.StringVar(&f.tokenizer, "tokenizer", "models/tokenizer.bin", "llama2.c tokenizer.bin")
	fs.IntVar(&f.threads, "threads", runtime.GOMAXPROCS(0), "goroutines used by matrix kernels")
}

func (f *modelFlags) load() (*model.Model, *tokenizer.Tokenizer, error) {
	m, err := model.Load(f.model)
	if err != nil {
		return nil, nil, fmt.Errorf("%w (run scripts/fetch_model first?)", err)
	}
	tok, err := tokenizer.Load(f.tokenizer, m.Config().VocabSize)
	if err != nil {
		return nil, nil, err
	}
	return m, tok, nil
}

// modelName is the checkpoint's file name without its extension.
func modelName(path string) string {
	return strings.TrimSuffix(filepath.Base(path), filepath.Ext(path))
}
