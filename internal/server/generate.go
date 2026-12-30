package server

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"strings"
	"time"

	"github.com/prakartii/Slipstream/internal/engine"
	"github.com/prakartii/Slipstream/internal/sampler"
)

func (s *Server) handleCompletions(w http.ResponseWriter, r *http.Request) {
	var req completionRequest
	if !s.readRequest(w, r, &req) {
		return
	}
	if !req.Prompt.set {
		writeError(w, http.StatusBadRequest, errors.New("prompt is required"))
		return
	}
	ids := req.Prompt.Tokens
	if ids == nil {
		ids = s.tok.Encode(req.Prompt.Text)
	}
	s.generate(w, r, &req.commonRequest, ids, completionFormat{})
}

func (s *Server) handleChat(w http.ResponseWriter, r *http.Request) {
	var req chatRequest
	if !s.readRequest(w, r, &req) {
		return
	}
	text, err := chatPrompt(req.Messages)
	if err != nil {
		writeError(w, http.StatusBadRequest, err)
		return
	}
	if req.MaxTokens == nil {
		req.MaxTokens = req.MaxCompletionTokens
	}
	if req.MaxTokens != nil && *req.MaxTokens < 1 {
		writeError(w, http.StatusBadRequest, errors.New("max_completion_tokens must be at least 1"))
		return
	}
	s.generate(w, r, &req.commonRequest, s.tok.Encode(text), chatFormat{})
}

// readRequest decodes and checks a body, writing the error response if it is
// unacceptable.
func (s *Server) readRequest(w http.ResponseWriter, r *http.Request, v interface{ validate() error }) bool {
	body := http.MaxBytesReader(w, r.Body, s.opts.MaxBodyBytes)
	if err := decodeJSON(body, v); err != nil {
		status := http.StatusBadRequest
		var tooBig *http.MaxBytesError
		if errors.As(err, &tooBig) {
			status = http.StatusRequestEntityTooLarge
		}
		writeError(w, status, err)
		return false
	}
	if err := v.validate(); err != nil {
		writeError(w, http.StatusBadRequest, err)
		return false
	}
	return true
}

// engineRequest applies the server's defaults and limits.
func (s *Server) engineRequest(c *commonRequest, ids []int, seq int64) (engine.Request, error) {
	ctxLen := s.eng.ModelConfig().SeqLen
	limit := ctxLen
	if s.opts.MaxTokens > 0 && s.opts.MaxTokens < limit {
		limit = s.opts.MaxTokens
	}
	var maxTokens int
	if c.MaxTokens != nil {
		maxTokens = *c.MaxTokens
		if maxTokens > limit {
			return engine.Request{}, fmt.Errorf("max_tokens %d exceeds the limit of %d", maxTokens, limit)
		}
	} else {
		// An omitted max_tokens takes what fits.
		maxTokens = s.opts.DefaultMaxTokens
		if maxTokens > limit {
			maxTokens = limit
		}
		if room := ctxLen - len(ids); maxTokens > room && room > 0 {
			maxTokens = room
		}
	}

	// OpenAI's defaults: temperature 1, top_p 1.
	p := sampler.Params{Temperature: 1, TopK: c.TopK, Seed: s.opts.Seed + seq}
	if c.Temperature != nil {
		p.Temperature = float32(*c.Temperature)
	}
	if c.TopP != nil {
		p.TopP = float32(*c.TopP)
	}
	if c.Seed != nil {
		p.Seed = *c.Seed
	}
	return engine.Request{Prompt: ids, MaxTokens: maxTokens, Sampling: p, IgnoreEOS: c.IgnoreEOS}, nil
}

func (s *Server) generate(w http.ResponseWriter, r *http.Request, c *commonRequest, ids []int, format format) {
	if s.draining.Load() {
		writeError(w, http.StatusServiceUnavailable, errors.New("server is shutting down"))
		return
	}
	seq := s.requests.Add(1)
	req, err := s.engineRequest(c, ids, seq)
	if err != nil {
		writeError(w, http.StatusBadRequest, err)
		return
	}
	// The engine watches for stop strings through its own detokenizer, so that
	// it retires the sequence in the step that completes one.
	if len(c.Stop) > 0 && len(ids) > 0 {
		watch := newDetokenizer(s.tok, ids[len(ids)-1], c.Stop)
		req.Stop = func(token int) bool {
			watch.Push(token)
			return watch.Stopped()
		}
	}

	ctx, cancel := context.WithTimeout(r.Context(), s.opts.RequestTimeout)
	defer cancel()
	start := time.Now()
	events, err := s.eng.Submit(ctx, req)
	if err != nil {
		status := http.StatusInternalServerError
		switch {
		case errors.Is(err, engine.ErrInvalidRequest):
			status = http.StatusBadRequest
		case errors.Is(err, engine.ErrQueueFull):
			status = http.StatusTooManyRequests
		case errors.Is(err, engine.ErrClosed):
			status = http.StatusServiceUnavailable
		}
		writeError(w, status, err)
		return
	}

	id := fmt.Sprintf("%s-%d", format.idPrefix(), seq)
	base := response{ID: id, Created: start.Unix(), Model: s.opts.ModelName}
	out := &exchange{
		server:       s,
		ctx:          ctx,
		events:       events,
		text:         newDetokenizer(s.tok, ids[len(ids)-1], c.Stop),
		promptTokens: len(ids),
		start:        start,
	}
	if c.Stream {
		out.stream(w, format, base, c.StreamOptions != nil && c.StreamOptions.IncludeUsage)
	} else {
		out.whole(w, format, base)
	}
	elapsed := time.Since(start)
	s.metrics.duration.Observe(elapsed.Seconds())
	if out.final.Err != nil {
		s.opts.Logger.Error("generation failed", "id", id, "error", out.final.Err)
	}
	s.opts.Logger.Info("request done", "id", id, "prompt_tokens", len(ids),
		"ttft", out.ttft,
		"completion_tokens", out.final.CompletionTokens, "cached_tokens", out.final.CachedTokens,
		"finish", out.final.Finish, "stream", c.Stream, "duration", elapsed)
}

// format builds the response shapes of one endpoint.
type format interface {
	idPrefix() string
	whole(base response, text, finish string) response
	// opening returns a first chunk to send before any text, or nil.
	opening(base response) *response
	chunk(base response, text string, finish *string) response
}

type completionFormat struct{}

func (completionFormat) idPrefix() string { return "cmpl" }
func (completionFormat) whole(b response, text, finish string) response {
	b.Object = "text_completion"
	b.Choices = []choice{{Text: &text, FinishReason: &finish}}
	return b
}
func (completionFormat) opening(response) *response { return nil }
func (completionFormat) chunk(b response, text string, finish *string) response {
	b.Object = "text_completion"
	b.Choices = []choice{{Text: &text, FinishReason: finish}}
	return b
}

type chatFormat struct{}

func (chatFormat) idPrefix() string { return "chatcmpl" }
func (chatFormat) whole(b response, text, finish string) response {
	b.Object = "chat.completion"
	b.Choices = []choice{{Message: &chatMessage{Role: "assistant", Content: text}, FinishReason: &finish}}
	return b
}
func (chatFormat) opening(b response) *response {
	b.Object = "chat.completion.chunk"
	b.Choices = []choice{{Delta: &chatDelta{Role: "assistant"}}}
	return &b
}
func (chatFormat) chunk(b response, text string, finish *string) response {
	b.Object = "chat.completion.chunk"
	b.Choices = []choice{{Delta: &chatDelta{Content: text}, FinishReason: finish}}
	return b
}

// exchange is the state of one response in progress.
type exchange struct {
	server       *Server
	ctx          context.Context
	events       <-chan engine.Event
	text         *detokenizer
	promptTokens int
	final        engine.Event

	start, lastToken time.Time
	ttft             time.Duration
}

// observe records the latency of a token that has just arrived.
func (x *exchange) observe() {
	now := time.Now()
	if x.lastToken.IsZero() {
		x.ttft = now.Sub(x.start)
		x.server.metrics.ttft.Observe(x.ttft.Seconds())
	} else {
		x.server.metrics.interToken.Observe(now.Sub(x.lastToken).Seconds())
	}
	x.lastToken = now
}

// next returns the following piece of text, which may be empty even when a
// token arrived. done is true once the final event has arrived, and x.final
// then holds it.
func (x *exchange) next() (text string, token, done bool) {
	var ev engine.Event
	var ok bool
	select {
	case ev, ok = <-x.events:
	case <-x.ctx.Done():
		// The engine sees the same context and will finish the stream, but
		// there is no reason to wait for it.
		ok, ev = true, engine.Event{Finish: engine.FinishCancelled, CompletionTokens: x.final.CompletionTokens}
	}
	if !ok {
		ev = engine.Event{Finish: engine.FinishError, Err: errors.New("engine closed the stream early")}
	}
	if ev.HasToken {
		token = true
		x.observe()
		text = x.text.Push(ev.Token)
		x.final.CompletionTokens++
	}
	if ev.Finish == "" {
		return text, token, false
	}
	x.final = ev
	if !x.text.Stopped() {
		text += x.text.Flush()
	}
	return text, token, true
}

// failure maps an abnormal ending to an HTTP status and error.
func (x *exchange) failure() (int, error) {
	switch {
	case x.final.Finish == engine.FinishError:
		return http.StatusInternalServerError, x.final.Err
	case x.final.Finish != engine.FinishCancelled:
		return http.StatusOK, nil
	case errors.Is(x.ctx.Err(), context.DeadlineExceeded):
		return http.StatusGatewayTimeout, errors.New("request timed out")
	default:
		// Either the client has gone, or the server is shutting down.
		return http.StatusServiceUnavailable, errors.New("request cancelled")
	}
}

func (x *exchange) usage() *usage {
	u := &usage{
		PromptTokens:     x.promptTokens,
		CompletionTokens: x.final.CompletionTokens,
		TotalTokens:      x.promptTokens + x.final.CompletionTokens,
	}
	u.PromptTokensDetails.CachedTokens = x.final.CachedTokens
	return u
}

func (x *exchange) whole(w http.ResponseWriter, f format, base response) {
	var sb strings.Builder
	for {
		text, _, done := x.next()
		sb.WriteString(text)
		if done {
			break
		}
	}
	if status, err := x.failure(); err != nil {
		writeError(w, status, err)
		return
	}
	resp := f.whole(base, sb.String(), string(x.final.Finish))
	resp.Usage = x.usage()
	writeJSON(w, http.StatusOK, resp)
}

func (x *exchange) stream(w http.ResponseWriter, f format, base response, withUsage bool) {
	rc := http.NewResponseController(w)
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("X-Accel-Buffering", "no")
	w.WriteHeader(http.StatusOK)

	// A client that stops reading is given up on after WriteTimeout.
	broken := false
	sendRaw := func(data []byte) {
		if broken {
			return
		}
		_ = rc.SetWriteDeadline(time.Now().Add(x.server.opts.WriteTimeout))
		_, err := fmt.Fprintf(w, "data: %s\n\n", data)
		if err == nil {
			err = rc.Flush()
		}
		broken = err != nil
	}
	send := func(v any) {
		data, err := json.Marshal(v)
		if err != nil {
			x.server.opts.Logger.Error("encode stream chunk", "error", err)
			return
		}
		sendRaw(data)
	}

	if first := f.opening(base); first != nil {
		send(first)
	}
	for !broken {
		text, token, done := x.next()
		if !done {
			// One chunk per token, even while a character or a possible stop
			// string is being held back, so clients can time every token.
			if token || text != "" {
				send(f.chunk(base, text, nil))
			}
			continue
		}
		if _, err := x.failure(); err != nil {
			if text != "" {
				send(f.chunk(base, text, nil))
			}
			send(errorBody{errorDetail{Message: err.Error(), Type: "server_error"}})
		} else {
			finish := string(x.final.Finish)
			send(f.chunk(base, text, &finish))
			if withUsage {
				u := base
				u.Object = f.chunk(base, "", nil).Object
				u.Choices, u.Usage = []choice{}, x.usage()
				send(u)
			}
		}
		sendRaw([]byte("[DONE]"))
		return
	}
}
