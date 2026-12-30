// Package tokenizer implements the byte-fallback BPE tokenizer stored in
// llama2.c tokenizer.bin files. Its behaviour follows llama2.c's run.c so that
// token ids match the reference implementation.
package tokenizer

import (
	"bufio"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"strconv"
	"strings"
)

// Ids fixed by the Llama tokenizer layout.
const (
	UNK = 0
	BOS = 1
	EOS = 2
	// byteOffset is the id of the token for byte 0x00; bytes 0..255 follow.
	byteOffset = 3
)

// maxTokenBytes bounds a single vocabulary entry, to reject corrupt files.
const maxTokenBytes = 1 << 10

// Tokenizer converts between text and token ids. It is immutable after
// construction and safe for concurrent use.
type Tokenizer struct {
	vocab  []string
	scores []float32
	pieces []string       // bytes each token decodes to
	ids    map[string]int // vocabulary string to id
	maxLen int            // longest vocabulary string in bytes
}

// New builds a tokenizer from a vocabulary and its merge scores (higher merges
// first). The vocabulary must use the Llama layout: unk, bos, eos, then the 256
// byte tokens spelled "<0xHH>".
func New(vocab []string, scores []float32) (*Tokenizer, error) {
	if len(vocab) != len(scores) {
		return nil, fmt.Errorf("tokenizer: %d tokens but %d scores", len(vocab), len(scores))
	}
	if len(vocab) < byteOffset+256 {
		return nil, fmt.Errorf("tokenizer: vocabulary of %d is too small to hold the byte tokens", len(vocab))
	}
	t := &Tokenizer{
		vocab:  vocab,
		scores: scores,
		pieces: make([]string, len(vocab)),
		ids:    make(map[string]int, len(vocab)),
	}
	for i, s := range vocab {
		if _, dup := t.ids[s]; !dup {
			t.ids[s] = i
		}
		if len(s) > t.maxLen {
			t.maxLen = len(s)
		}
		t.pieces[i] = s
		if b, ok := parseByteToken(s); ok {
			t.pieces[i] = string([]byte{b})
		}
	}
	return t, nil
}

func parseByteToken(s string) (byte, bool) {
	if len(s) != 6 || !strings.HasPrefix(s, "<0x") || s[5] != '>' {
		return 0, false
	}
	v, err := strconv.ParseUint(s[3:5], 16, 8)
	return byte(v), err == nil
}

// Read parses a tokenizer.bin stream for a model with vocabSize tokens: a
// little-endian int32 maximum token length, then per token a float32 score, an
// int32 length and that many bytes.
func Read(r io.Reader, vocabSize int) (*Tokenizer, error) {
	if vocabSize <= 0 || vocabSize > 1<<20 {
		return nil, fmt.Errorf("tokenizer: implausible vocabulary size %d", vocabSize)
	}
	br := bufio.NewReader(r)
	var word [4]byte
	read32 := func() (uint32, error) {
		if _, err := io.ReadFull(br, word[:]); err != nil {
			return 0, err
		}
		return binary.LittleEndian.Uint32(word[:]), nil
	}
	if _, err := read32(); err != nil {
		return nil, fmt.Errorf("tokenizer: read header: %w", err)
	}
	var vocab []string
	var scores []float32
	for i := 0; i < vocabSize; i++ {
		score, err := read32()
		if err != nil {
			return nil, fmt.Errorf("tokenizer: token %d score: %w", i, noEOF(err))
		}
		n, err := read32()
		if err != nil {
			return nil, fmt.Errorf("tokenizer: token %d length: %w", i, noEOF(err))
		}
		if n > maxTokenBytes {
			return nil, fmt.Errorf("tokenizer: token %d has implausible length %d", i, n)
		}
		buf := make([]byte, n)
		if _, err := io.ReadFull(br, buf); err != nil {
			return nil, fmt.Errorf("tokenizer: token %d text: %w", i, noEOF(err))
		}
		vocab = append(vocab, string(buf))
		scores = append(scores, math.Float32frombits(score))
	}
	return New(vocab, scores)
}

func noEOF(err error) error {
	if errors.Is(err, io.EOF) {
		return io.ErrUnexpectedEOF
	}
	return err
}

// Load reads a tokenizer.bin file.
func Load(path string, vocabSize int) (*Tokenizer, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("tokenizer: %w", err)
	}
	defer f.Close()
	t, err := Read(f, vocabSize)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return t, nil
}

// VocabSize reports the number of tokens.
func (t *Tokenizer) VocabSize() int { return len(t.vocab) }

// Piece returns the raw bytes a token contributes to decoded text, given the
// token before it. A piece may be a fragment of a UTF-8 sequence. BOS and EOS
// contribute nothing, and the leading space added by Encode is removed from the
// token following BOS. Out-of-range ids contribute nothing.
func (t *Tokenizer) Piece(prev, token int) string {
	if token < 0 || token >= len(t.pieces) || token == BOS || token == EOS {
		return ""
	}
	p := t.pieces[token]
	if prev == BOS && len(p) > 0 && p[0] == ' ' {
		p = p[1:]
	}
	return p
}

// Decode converts token ids back to text.
func (t *Tokenizer) Decode(tokens []int) string {
	var sb strings.Builder
	prev := BOS
	for _, tok := range tokens {
		sb.WriteString(t.Piece(prev, tok))
		prev = tok
	}
	return sb.String()
}

// Encode converts text to token ids, starting with BOS. As in llama2.c, a
// single space token is inserted before non-empty text.
func (t *Tokenizer) Encode(text string) []int {
	tokens := []int{BOS}
	if text == "" {
		return tokens
	}
	if id, ok := t.ids[" "]; ok {
		tokens = append(tokens, id)
	}

	// Split into UTF-8 sequences. Each becomes one token if the vocabulary has
	// it, and otherwise one byte token per byte.
	for start := 0; start < len(text); {
		end := start + 1
		for end < len(text) && end-start < 4 && isContinuation(text[end]) {
			end++
		}
		if id, ok := t.ids[text[start:end]]; ok {
			tokens = append(tokens, id)
		} else {
			for i := start; i < end; i++ {
				tokens = append(tokens, int(text[i])+byteOffset)
			}
		}
		start = end
	}
	return t.merge(tokens)
}

func isContinuation(b byte) bool { return b&0xC0 == 0x80 }

// merge repeatedly joins the adjacent pair whose combination is in the
// vocabulary with the highest score, leftmost first on ties.
func (t *Tokenizer) merge(tokens []int) []int {
	// pair[i] is the id that tokens[i] and tokens[i+1] merge into, or -1.
	lookup := func(a, b int) int {
		if len(t.vocab[a])+len(t.vocab[b]) > t.maxLen {
			return -1
		}
		if id, ok := t.ids[t.vocab[a]+t.vocab[b]]; ok {
			return id
		}
		return -1
	}
	pair := make([]int, len(tokens))
	for i := range pair {
		pair[i] = -1
		if i+1 < len(tokens) {
			pair[i] = lookup(tokens[i], tokens[i+1])
		}
	}
	for {
		best := -1
		bestScore := float32(-1e10)
		for i := 0; i+1 < len(tokens); i++ {
			if id := pair[i]; id >= 0 && t.scores[id] > bestScore {
				best, bestScore = i, t.scores[id]
			}
		}
		if best < 0 {
			return tokens
		}
		tokens[best] = pair[best]
		tokens = append(tokens[:best+1], tokens[best+2:]...)
		pair = append(pair[:best+1], pair[best+2:]...)
		// Only the pairs touching the merged token can have changed.
		pair[best] = -1
		if best+1 < len(tokens) {
			pair[best] = lookup(tokens[best], tokens[best+1])
		}
		if best > 0 {
			pair[best-1] = lookup(tokens[best-1], tokens[best])
		}
	}
}

// NewBytes returns a small tokenizer with one token per byte and no merges
// beyond single characters. It is used with the fake backend, where no real
// tokenizer file is available.
func NewBytes() *Tokenizer {
	vocab, scores := byteVocab()
	t, err := New(vocab, scores)
	if err != nil {
		panic(err) // the vocabulary is constructed to be valid
	}
	return t
}

func byteVocab() ([]string, []float32) {
	vocab := []string{"<unk>", "<s>", "</s>"}
	for i := 0; i < 256; i++ {
		vocab = append(vocab, fmt.Sprintf("<0x%02X>", i))
	}
	for c := byte(' '); c <= '~'; c++ {
		vocab = append(vocab, string(rune(c)))
	}
	return vocab, make([]float32, len(vocab))
}
