package loadgen

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"
)

type httpRequest struct {
	Prompt        []int   `json:"prompt"`
	MaxTokens     int     `json:"max_tokens"`
	Temperature   float64 `json:"temperature"`
	Stream        bool    `json:"stream"`
	IgnoreEOS     bool    `json:"ignore_eos"`
	StreamOptions struct {
		IncludeUsage bool `json:"include_usage"`
	} `json:"stream_options"`
}

type streamChunk struct {
	Choices []json.RawMessage `json:"choices"`
	Usage   *struct {
		PromptTokens        int `json:"prompt_tokens"`
		CompletionTokens    int `json:"completion_tokens"`
		PromptTokensDetails struct {
			CachedTokens int `json:"cached_tokens"`
		} `json:"prompt_tokens_details"`
	} `json:"usage"`
	Error *struct {
		Message string `json:"message"`
	} `json:"error"`
}

// HTTP returns a Send that streams greedy completions of the workload's prompts
// from a server at baseURL. The server sends one event per token, which is what
// time to first token and inter-token latency are measured from.
func HTTP(client *http.Client, baseURL string, w Workload) Send {
	url := strings.TrimSuffix(baseURL, "/") + "/v1/completions"
	return func(ctx context.Context, i int, due time.Time) (rec Record) {
		rec.Class = w.Kind
		defer func() { rec.Total = time.Since(due) }()
		fail := func(format string, args ...any) Record {
			rec.Error = fmt.Sprintf(format, args...)
			return rec
		}

		body := httpRequest{Prompt: w.Prompt(i), MaxTokens: w.MaxTokens, Stream: true, IgnoreEOS: true}
		body.StreamOptions.IncludeUsage = true
		data, err := json.Marshal(body)
		if err != nil {
			return fail("encode: %v", err)
		}
		req, err := http.NewRequestWithContext(ctx, http.MethodPost, url, bytes.NewReader(data))
		if err != nil {
			return fail("request: %v", err)
		}
		req.Header.Set("Content-Type", "application/json")
		resp, err := client.Do(req)
		if err != nil {
			return fail("send: %v", err)
		}
		defer resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			msg, _ := io.ReadAll(io.LimitReader(resp.Body, 512))
			return fail("status %d: %s", resp.StatusCode, bytes.TrimSpace(msg))
		}

		var last time.Time
		done := false
		sc := bufio.NewScanner(resp.Body)
		sc.Buffer(make([]byte, 64<<10), 1<<20)
		for sc.Scan() {
			payload, ok := strings.CutPrefix(sc.Text(), "data: ")
			if !ok {
				continue
			}
			if payload == "[DONE]" {
				done = true
				break
			}
			now := time.Now()
			var chunk streamChunk
			if err := json.Unmarshal([]byte(payload), &chunk); err != nil {
				return fail("decode event: %v", err)
			}
			switch {
			case chunk.Error != nil:
				return fail("server: %s", chunk.Error.Message)
			case chunk.Usage != nil:
				rec.PromptTokens = chunk.Usage.PromptTokens
				rec.CachedTokens = chunk.Usage.PromptTokensDetails.CachedTokens
				if chunk.Usage.CompletionTokens != rec.OutputTokens {
					return fail("received %d token events, server reports %d tokens", rec.OutputTokens, chunk.Usage.CompletionTokens)
				}
			case len(chunk.Choices) > 0:
				if rec.OutputTokens == 0 {
					rec.TTFT = now.Sub(due)
				} else {
					rec.InterToken = append(rec.InterToken, now.Sub(last))
				}
				last = now
				rec.OutputTokens++
			}
		}
		if err := sc.Err(); err != nil {
			return fail("read stream: %v", err)
		}
		if !done {
			return fail("stream ended early")
		}
		return rec
	}
}
