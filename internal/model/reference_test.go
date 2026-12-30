package model

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"reflect"
	"strconv"
	"strings"
	"testing"

	"github.com/prakartii/Slipstream/internal/kv"
	"github.com/prakartii/Slipstream/internal/sampler"
	"github.com/prakartii/Slipstream/internal/tokenizer"
)

const modelsDir = "../../models"

// loadReal loads a downloaded model and its tokenizer, skipping the test when
// they are absent (CI does not download weights).
func loadReal(t testing.TB, modelFile, tokFile string) (*Model, *tokenizer.Tokenizer) {
	t.Helper()
	path := filepath.Join(modelsDir, modelFile)
	if _, err := os.Stat(path); err != nil {
		t.Skipf("%s not downloaded; see scripts/fetch_model", modelFile)
	}
	m, err := Load(path)
	if err != nil {
		t.Fatal(err)
	}
	tok, err := tokenizer.Load(filepath.Join(modelsDir, tokFile), m.Config().VocabSize)
	if err != nil {
		t.Fatal(err)
	}
	return m, tok
}

func readPrompts(t *testing.T) []string {
	t.Helper()
	data, err := os.ReadFile("../../scripts/reference/prompts.txt")
	if err != nil {
		t.Fatal(err)
	}
	var out []string
	for _, line := range strings.Split(strings.TrimRight(string(data), "\n"), "\n") {
		out = append(out, strings.ReplaceAll(strings.TrimSuffix(line, "\r"), `\n`, "\n"))
	}
	return out
}

func parseIDs(t *testing.T, line string) []int {
	t.Helper()
	var ids []int
	for _, f := range strings.Fields(line) {
		id, err := strconv.Atoi(f)
		if err != nil {
			t.Fatal(err)
		}
		ids = append(ids, id)
	}
	return ids
}

// TestAgainstReference compares with dumps produced by llama2.c. It runs only
// through scripts/reference/run.sh, which sets the environment.
func TestAgainstReference(t *testing.T) {
	dir := os.Getenv("SLIPSTREAM_REF_DIR")
	if dir == "" {
		t.Skip("run scripts/reference/run.sh to compare with llama2.c")
	}
	m, tok := loadReal(t, os.Getenv("SLIPSTREAM_REF_MODEL"), os.Getenv("SLIPSTREAM_REF_TOKENIZER"))
	vocab := m.Config().VocabSize

	var worst float64
	var positions, generated int
	for i, prompt := range readPrompts(t) {
		data, err := os.ReadFile(filepath.Join(dir, fmt.Sprintf("prompt%d.ids", i)))
		if err != nil {
			t.Fatal(err)
		}
		lines := strings.Split(string(data), "\n")
		wantPrompt, wantNext := parseIDs(t, lines[0]), parseIDs(t, lines[1])

		ids := tok.Encode(prompt)
		if !reflect.DeepEqual(ids, wantPrompt) {
			t.Errorf("prompt %d: Encode(%q) = %v, llama2.c gives %v", i, prompt, ids, wantPrompt)
			continue
		}

		raw, err := os.ReadFile(filepath.Join(dir, fmt.Sprintf("prompt%d.logits", i)))
		if err != nil {
			t.Fatal(err)
		}
		ref := make([]float32, len(raw)/4)
		if err := binary.Read(bytes.NewReader(raw), binary.LittleEndian, ref); err != nil {
			t.Fatal(err)
		}

		r, cache := m.NewRunner(nil), newCache(m)
		token := ids[0]
		var next []int
		for pos := 0; pos < len(ref)/vocab; pos++ {
			logits := forwardOne(t, r, cache, pos, token)
			for j, want := range ref[pos*vocab : (pos+1)*vocab] {
				if d := math.Abs(float64(logits[j] - want)); d > worst {
					worst = d
				}
			}
			positions++
			if pos < len(ids)-1 {
				token = ids[pos+1]
			} else {
				token = sampler.Argmax(logits)
				next = append(next, token)
			}
		}
		if !reflect.DeepEqual(next, wantNext) {
			t.Errorf("prompt %d: greedy tokens differ\n  ours: %v\n  ref:  %v", i, next, wantNext)
		}
		generated += len(next)
	}
	t.Logf("compared %d positions and %d greedy tokens; largest logit difference %.3g", positions, generated, worst)
	if worst > 2e-3 {
		t.Errorf("largest logit difference %.3g exceeds 2e-3", worst)
	}
}

type golden struct {
	Model     string `json:"model"`
	Tokenizer string `json:"tokenizer"`
	Prompt    string `json:"prompt"`
	PromptIDs []int  `json:"prompt_ids"`
	Greedy    []int  `json:"greedy_ids"`
}

// TestGolden pins the greedy output of the real models to token ids recorded
// from llama2.c (see testdata/golden.json).
func TestGolden(t *testing.T) {
	data, err := os.ReadFile("testdata/golden.json")
	if err != nil {
		t.Fatal(err)
	}
	var cases []golden
	if err := json.Unmarshal(data, &cases); err != nil {
		t.Fatal(err)
	}
	if len(cases) == 0 {
		t.Fatal("no golden cases")
	}
	for _, c := range cases {
		t.Run(c.Model, func(t *testing.T) {
			// The larger checkpoints take minutes under the race detector.
			slow := c.Model == "stories42M.bin" || c.Model == "stories110M.bin"
			if slow && os.Getenv("SLIPSTREAM_ALL_MODELS") == "" {
				t.Skip("set SLIPSTREAM_ALL_MODELS=1 to test the large checkpoints")
			}
			if raceEnabled && c.Model != "stories260K.bin" {
				t.Skip("real models other than 260K are too slow under -race")
			}
			m, tok := loadReal(t, c.Model, c.Tokenizer)
			ids := tok.Encode(c.Prompt)
			if !reflect.DeepEqual(ids, c.PromptIDs) {
				t.Fatalf("prompt ids = %v, want %v", ids, c.PromptIDs)
			}
			got := generate(t, m, nil, ids, len(c.Greedy))
			if !reflect.DeepEqual(got, c.Greedy) {
				t.Fatalf("greedy ids = %v, want %v", got, c.Greedy)
			}
			cfg := m.Config()
			blocks := fragmentedPool(t, cfg, 32, 16, rand.New(rand.NewSource(1)))
			if paged := generateWith(t, m, nil, kv.NewTable(blocks), ids, len(c.Greedy)); !reflect.DeepEqual(paged, c.Greedy) {
				t.Fatalf("paged greedy ids = %v, want %v", paged, c.Greedy)
			}
			t.Logf("%q", tok.Decode(append(ids, got...)))
		})
	}
}
