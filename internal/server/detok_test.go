package server

import (
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/prakartii/Slipstream/internal/tokenizer"
)

func TestDetokenizer(t *testing.T) {
	tok := tokenizer.NewBytes()
	cases := []struct {
		name, text string
		stops      []string
		want       string
		stopped    bool
	}{
		{"plain", "hello", nil, "hello", false},
		{"multi-byte", "héllo 日本 🙂", nil, "héllo 日本 🙂", false},
		{"stop", "one. two. three", []string{". "}, "one", true},
		{"earliest stop wins", "abcdef", []string{"ef", "cd"}, "ab", true},
		{"partial stop at the end", "abcab", []string{"abd"}, "abcab", false},
		{"multi-byte stop", "xx🙂yy", []string{"🙂"}, "xx", true},
		{"overlapping prefix", "aaab!", []string{"aab"}, "a", true},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			ids := tok.Encode(c.text)
			d := newDetokenizer(tok, tokenizer.BOS, c.stops)
			var sb strings.Builder
			for _, id := range ids[1:] {
				chunk := d.Push(id)
				if !utf8.ValidString(chunk) {
					t.Fatalf("chunk %q splits a character", chunk)
				}
				for _, s := range c.stops {
					if strings.Contains(sb.String()+chunk, s) {
						t.Fatalf("released the stop string %q", s)
					}
				}
				sb.WriteString(chunk)
			}
			sb.WriteString(d.Flush())
			if sb.String() != c.want || d.Stopped() != c.stopped {
				t.Errorf("got %q (stopped %v), want %q (stopped %v)", sb.String(), d.Stopped(), c.want, c.stopped)
			}
		})
	}
}
