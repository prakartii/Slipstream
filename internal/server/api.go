package server

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"strings"
)

// The request and response shapes follow the OpenAI completions and chat
// completions APIs. Unknown fields are ignored, as clients send many; fields
// that would silently change the result if ignored are rejected.

type commonRequest struct {
	Model         string   `json:"model"`
	MaxTokens     *int     `json:"max_tokens"`
	Temperature   *float64 `json:"temperature"`
	TopP          *float64 `json:"top_p"`
	TopK          int      `json:"top_k"` // extension
	Seed          *int64   `json:"seed"`
	Stop          stopList `json:"stop"`
	Stream        bool     `json:"stream"`
	StreamOptions *struct {
		IncludeUsage bool `json:"include_usage"`
	} `json:"stream_options"`
	N         *int `json:"n"`
	Logprobs  any  `json:"logprobs"`
	IgnoreEOS bool `json:"ignore_eos"` // extension, for benchmarking
}

type completionRequest struct {
	commonRequest
	Prompt promptInput `json:"prompt"`
}

type chatRequest struct {
	commonRequest
	Messages            []chatMessage `json:"messages"`
	MaxCompletionTokens *int          `json:"max_completion_tokens"`
}

type chatMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

// promptInput is a string or an array of token ids.
type promptInput struct {
	Text   string
	Tokens []int
	set    bool
}

func (p *promptInput) UnmarshalJSON(b []byte) error {
	if string(b) == "null" {
		return nil
	}
	p.set = true
	if len(b) > 0 && b[0] == '"' {
		return json.Unmarshal(b, &p.Text)
	}
	if err := json.Unmarshal(b, &p.Tokens); err != nil {
		return errors.New("prompt must be a string or an array of token ids")
	}
	return nil
}

// stopList is a string or an array of up to four strings.
type stopList []string

func (s *stopList) UnmarshalJSON(b []byte) error {
	if string(b) == "null" {
		return nil
	}
	var one string
	if err := json.Unmarshal(b, &one); err == nil {
		*s = stopList{one}
	} else {
		var many []string
		if err := json.Unmarshal(b, &many); err != nil {
			return errors.New("stop must be a string or an array of strings")
		}
		*s = many
	}
	if len(*s) > 4 {
		return errors.New("stop accepts at most 4 strings")
	}
	for _, v := range *s {
		if v == "" || len(v) > 256 {
			return errors.New("each stop string must be 1 to 256 bytes")
		}
	}
	return nil
}

// decodeJSON reads exactly one JSON object.
func decodeJSON(r io.Reader, v any) error {
	d := json.NewDecoder(r)
	if err := d.Decode(v); err != nil {
		return fmt.Errorf("invalid JSON body: %w", err)
	}
	if _, err := d.Token(); !errors.Is(err, io.EOF) {
		if err == nil {
			return errors.New("invalid JSON body: data after the request object")
		}
		return fmt.Errorf("invalid JSON body: %w", err)
	}
	return nil
}

func (c *commonRequest) validate() error {
	switch {
	case c.N != nil && *c.N != 1:
		return errors.New("only n=1 is supported")
	case c.Logprobs != nil && c.Logprobs != false:
		return errors.New("logprobs is not supported")
	case c.Temperature != nil && (*c.Temperature < 0 || *c.Temperature > 100):
		return errors.New("temperature must be between 0 and 100")
	case c.TopP != nil && (*c.TopP <= 0 || *c.TopP > 1):
		return errors.New("top_p must be in (0, 1]")
	case c.TopK < 0:
		return errors.New("top_k must not be negative")
	case c.MaxTokens != nil && *c.MaxTokens < 1:
		return errors.New("max_tokens must be at least 1")
	}
	return nil
}

// chatPrompt renders messages for a base model. The TinyStories checkpoints
// have no chat format, so the contents are simply joined as text to continue.
func chatPrompt(messages []chatMessage) (string, error) {
	if len(messages) == 0 {
		return "", errors.New("messages must not be empty")
	}
	parts := make([]string, len(messages))
	for i, m := range messages {
		switch m.Role {
		case "system", "developer", "user", "assistant":
		default:
			return "", fmt.Errorf("message %d has unsupported role %q", i, m.Role)
		}
		parts[i] = m.Content
	}
	return strings.Join(parts, "\n"), nil
}

type usage struct {
	PromptTokens        int `json:"prompt_tokens"`
	CompletionTokens    int `json:"completion_tokens"`
	TotalTokens         int `json:"total_tokens"`
	PromptTokensDetails struct {
		CachedTokens int `json:"cached_tokens"`
	} `json:"prompt_tokens_details"`
}

type response struct {
	ID      string   `json:"id"`
	Object  string   `json:"object"`
	Created int64    `json:"created"`
	Model   string   `json:"model"`
	Choices []choice `json:"choices"`
	Usage   *usage   `json:"usage,omitempty"`
}

type choice struct {
	Index        int          `json:"index"`
	Text         *string      `json:"text,omitempty"`    // completions
	Message      *chatMessage `json:"message,omitempty"` // chat
	Delta        *chatDelta   `json:"delta,omitempty"`   // chat stream
	FinishReason *string      `json:"finish_reason"`
}

type chatDelta struct {
	Role    string `json:"role,omitempty"`
	Content string `json:"content,omitempty"`
}

type errorBody struct {
	Error errorDetail `json:"error"`
}

type errorDetail struct {
	Message string `json:"message"`
	Type    string `json:"type"`
}
