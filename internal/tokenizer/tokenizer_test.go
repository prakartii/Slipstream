package tokenizer

import (
	"bytes"
	"encoding/binary"
	"math"
	"math/rand"
	"reflect"
	"strings"
	"testing"
	"unicode/utf8"
)

// testVocab extends the byte vocabulary with a few merged tokens, so that BPE
// has something to do.
func testVocab() ([]string, []float32) {
	vocab, scores := byteVocab()
	for _, m := range []struct {
		s     string
		score float32
	}{
		{"th", -1}, {"the", -2}, {" the", -3}, {" t", -10}, {"he", -4}, {"  ", -5}, {"é", -6}, {"ab", -7}, {"bc", -7},
	} {
		vocab = append(vocab, m.s)
		scores = append(scores, m.score)
	}
	return vocab, scores
}

func testTokenizer(t testing.TB) *Tokenizer {
	t.Helper()
	tok, err := New(testVocab())
	if err != nil {
		t.Fatal(err)
	}
	return tok
}

func (t *Tokenizer) strings(ids []int) []string {
	out := make([]string, len(ids))
	for i, id := range ids {
		out[i] = t.vocab[id]
	}
	return out
}

func TestEncodeMerges(t *testing.T) {
	tok := testTokenizer(t)
	cases := []struct {
		in   string
		want []string
	}{
		{"", []string{"<s>"}},
		{"the", []string{"<s>", " the"}},
		{"then the", []string{"<s>", " the", "n", " the"}},
		// Equal scores merge leftmost first.
		{"abc", []string{"<s>", " ", "ab", "c"}},
		{"\n", []string{"<s>", " ", "<0x0A>"}},
		{"é", []string{"<s>", " ", "é"}},
		// Unknown multi-byte characters fall back to their bytes.
		{"ü", []string{"<s>", " ", "<0xC3>", "<0xBC>"}},
	}
	for _, c := range cases {
		if got := tok.strings(tok.Encode(c.in)); !reflect.DeepEqual(got, c.want) {
			t.Errorf("Encode(%q) = %q, want %q", c.in, got, c.want)
		}
	}
}

func TestRoundTrip(t *testing.T) {
	tok := testTokenizer(t)
	fixed := []string{
		"", " ", "  leading spaces", "trailing   ", "the cat sat on the mat.",
		"line one\nline two\ttab", "héllo wörld", "日本語 text 🙂", "<s> literal markers </s>",
	}
	for _, s := range fixed {
		if got := tok.Decode(tok.Encode(s)); got != s {
			t.Errorf("round trip of %q gave %q", s, got)
		}
	}
	alphabet := []rune(" abcdethé\nü🙂<>0x.")
	rng := rand.New(rand.NewSource(1))
	for i := 0; i < 2000; i++ {
		var sb strings.Builder
		for n := rng.Intn(40); n > 0; n-- {
			sb.WriteRune(alphabet[rng.Intn(len(alphabet))])
		}
		s := sb.String()
		if got := tok.Decode(tok.Encode(s)); got != s {
			t.Fatalf("round trip of %q gave %q", s, got)
		}
	}
}

func TestPiece(t *testing.T) {
	tok := testTokenizer(t)
	space := tok.ids[" the"]
	if got := tok.Piece(BOS, space); got != "the" {
		t.Errorf("after BOS: %q", got)
	}
	if got := tok.Piece(space, space); got != " the" {
		t.Errorf("mid-stream: %q", got)
	}
	for _, id := range []int{-1, BOS, EOS, tok.VocabSize()} {
		if got := tok.Piece(BOS, id); got != "" {
			t.Errorf("Piece(%d) = %q, want empty", id, got)
		}
	}
}

func encodeFile(vocab []string, scores []float32) []byte {
	var buf bytes.Buffer
	put := func(v uint32) { _ = binary.Write(&buf, binary.LittleEndian, v) }
	longest := 0
	for _, s := range vocab {
		if len(s) > longest {
			longest = len(s)
		}
	}
	put(uint32(longest))
	for i, s := range vocab {
		put(math.Float32bits(scores[i]))
		put(uint32(len(s)))
		buf.WriteString(s)
	}
	return buf.Bytes()
}

func TestRead(t *testing.T) {
	vocab, scores := testVocab()
	data := encodeFile(vocab, scores)
	tok, err := Read(bytes.NewReader(data), len(vocab))
	if err != nil {
		t.Fatal(err)
	}
	const s = "the thé\n"
	if got, want := tok.Encode(s), testTokenizer(t).Encode(s); !reflect.DeepEqual(got, want) {
		t.Errorf("loaded tokenizer encodes %v, want %v", got, want)
	}

	for name, bad := range map[string][]byte{
		"empty":     nil,
		"truncated": data[:len(data)-3],
		"huge len":  append(append([]byte{}, data[:8]...), 0xff, 0xff, 0xff, 0x7f),
	} {
		if _, err := Read(bytes.NewReader(bad), len(vocab)); err == nil {
			t.Errorf("%s file: expected an error", name)
		}
	}
	if _, err := Read(bytes.NewReader(data), 0); err == nil {
		t.Error("zero vocabulary: expected an error")
	}
}

func TestBytesTokenizerRoundTrip(t *testing.T) {
	tok := NewBytes()
	const s = "any text, ünïcode included\n"
	if got := tok.Decode(tok.Encode(s)); got != s {
		t.Fatalf("got %q", got)
	}
}

func FuzzRoundTrip(f *testing.F) {
	for _, s := range []string{"", "the", "  ", "<0x41>", "ü🙂\x00\xff"} {
		f.Add(s)
	}
	tok := testTokenizer(f)
	f.Fuzz(func(t *testing.T, s string) {
		ids := tok.Encode(s)
		for _, id := range ids {
			if id < 0 || id >= tok.VocabSize() {
				t.Fatalf("Encode(%q) produced id %d", s, id)
			}
		}
		if got := tok.Decode(ids); utf8.ValidString(s) && got != s {
			t.Fatalf("round trip of %q gave %q", s, got)
		}
	})
}
