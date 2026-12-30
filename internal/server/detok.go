package server

import (
	"strings"
	"unicode/utf8"

	"github.com/prakartii/Slipstream/internal/tokenizer"
)

// detokenizer turns a token stream into text that is safe to send: it never
// splits a UTF-8 character, and it holds back anything that may turn out to be
// the start of a stop string.
type detokenizer struct {
	tok     *tokenizer.Tokenizer
	stops   []string
	prev    int
	pending []byte // decoded but not yet released
	stopped bool
}

func newDetokenizer(tok *tokenizer.Tokenizer, lastPromptToken int, stops []string) *detokenizer {
	return &detokenizer{tok: tok, prev: lastPromptToken, stops: stops}
}

// Push adds a token and returns the text that can now be released. Once a stop
// string appears, the text before it is returned and everything after is
// dropped.
func (d *detokenizer) Push(token int) string {
	if d.stopped {
		return ""
	}
	d.pending = append(d.pending, d.tok.Piece(d.prev, token)...)
	d.prev = token

	text := string(d.pending)
	cut := -1
	for _, s := range d.stops {
		if i := strings.Index(text, s); i >= 0 && (cut < 0 || i < cut) {
			cut = i
		}
	}
	if cut >= 0 {
		d.stopped, d.pending = true, nil
		return text[:cut]
	}

	hold := incompleteSuffix(d.pending)
	for _, s := range d.stops {
		for n := len(s) - 1; n > hold; n-- {
			if strings.HasSuffix(text, s[:n]) {
				hold = n
				break
			}
		}
	}
	out := text[:len(text)-hold]
	d.pending = d.pending[len(out):]
	return out
}

// Stopped reports whether a stop string has been seen.
func (d *detokenizer) Stopped() bool { return d.stopped }

// Flush returns whatever was held back, for use when the stream ends.
func (d *detokenizer) Flush() string {
	out := string(d.pending)
	d.pending = nil
	return out
}

// incompleteSuffix is the number of trailing bytes of b that start a UTF-8
// character which is not yet complete.
func incompleteSuffix(b []byte) int {
	for i := 1; i < utf8.UTFMax && i <= len(b); i++ {
		if utf8.RuneStart(b[len(b)-i]) {
			if !utf8.FullRune(b[len(b)-i:]) {
				return i
			}
			break
		}
	}
	return 0
}
