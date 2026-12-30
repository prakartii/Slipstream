// Package server exposes an engine.Engine over an OpenAI-compatible HTTP API
// with server-sent-event streaming.
package server

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net"
	"net/http"
	"sync"
	"sync/atomic"
	"time"

	"github.com/prakartii/Slipstream/internal/engine"
	"github.com/prakartii/Slipstream/internal/tokenizer"
)

// Options configures a Server. Zero values select the defaults.
type Options struct {
	ModelName        string        // reported in responses, default "slipstream"
	DefaultMaxTokens int           // when a request gives none, default 64
	MaxTokens        int           // per-request cap, default the context length
	MaxBodyBytes     int64         // default 1 MiB
	RequestTimeout   time.Duration // default 5 minutes
	WriteTimeout     time.Duration // per streamed chunk, default 30 seconds
	ShutdownGrace    time.Duration // time for requests to finish, default 15 seconds
	// Seed starts the sequence of seeds given to requests that sample without
	// naming one, so that a run can be reproduced.
	Seed   int64
	Logger *slog.Logger
	// DashboardInterval is the time between dashboard updates, default 500 ms.
	DashboardInterval time.Duration
}

func (o *Options) setDefaults() {
	if o.ModelName == "" {
		o.ModelName = "slipstream"
	}
	if o.DefaultMaxTokens <= 0 {
		o.DefaultMaxTokens = 64
	}
	if o.MaxBodyBytes <= 0 {
		o.MaxBodyBytes = 1 << 20
	}
	if o.RequestTimeout <= 0 {
		o.RequestTimeout = 5 * time.Minute
	}
	if o.WriteTimeout <= 0 {
		o.WriteTimeout = 30 * time.Second
	}
	if o.ShutdownGrace <= 0 {
		o.ShutdownGrace = 15 * time.Second
	}
	if o.DashboardInterval <= 0 {
		o.DashboardInterval = 500 * time.Millisecond
	}
	if o.Logger == nil {
		o.Logger = slog.New(slog.NewTextHandler(io.Discard, nil))
	}
}

// Server handles HTTP requests for one engine.
type Server struct {
	eng      engine.Engine
	tok      *tokenizer.Tokenizer
	opts     Options
	requests atomic.Int64
	draining atomic.Bool
	metrics  serverMetrics
	// stopping is closed when shutdown begins, to end streams that would
	// otherwise never finish by themselves.
	stopping chan struct{}
	stop     sync.Once
}

// New returns a server for eng, which must use the vocabulary of tok.
func New(eng engine.Engine, tok *tokenizer.Tokenizer, opts Options) *Server {
	opts.setDefaults()
	s := &Server{eng: eng, tok: tok, opts: opts, stopping: make(chan struct{})}
	s.initMetrics()
	return s
}

// Handler returns the HTTP routes.
func (s *Server) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("POST /v1/completions", s.counted(s.handleCompletions))
	mux.HandleFunc("POST /v1/chat/completions", s.counted(s.handleChat))
	mux.HandleFunc("GET /metrics", s.handleMetrics)
	mux.HandleFunc("GET /v1/models", s.handleModels)
	mux.HandleFunc("GET /health", s.handleHealth)
	mux.HandleFunc("GET /dashboard", s.handleDashboard)
	mux.HandleFunc("GET /dashboard/events", s.handleDashboardEvents)
	return mux
}

// Serve accepts connections on l until ctx is cancelled, then shuts down
// gracefully: it stops accepting, gives running requests ShutdownGrace to
// finish, cancels the rest and closes the engine.
func (s *Server) Serve(ctx context.Context, l net.Listener) error {
	base, cancel := context.WithCancel(context.Background())
	defer cancel()
	hs := &http.Server{
		Handler:           s.Handler(),
		ReadHeaderTimeout: 10 * time.Second,
		ReadTimeout:       30 * time.Second,
		IdleTimeout:       2 * time.Minute,
		BaseContext:       func(net.Listener) context.Context { return base },
		ErrorLog:          slog.NewLogLogger(s.opts.Logger.Handler(), slog.LevelWarn),
	}
	served := make(chan error, 1)
	go func() { served <- hs.Serve(l) }()

	select {
	case err := <-served:
		s.eng.Close()
		return fmt.Errorf("server: %w", err)
	case <-ctx.Done():
	}
	s.draining.Store(true)
	s.stop.Do(func() { close(s.stopping) })
	s.opts.Logger.Info("shutting down", "grace", s.opts.ShutdownGrace)
	graceCtx, stop := context.WithTimeout(context.Background(), s.opts.ShutdownGrace)
	defer stop()
	err := hs.Shutdown(graceCtx)
	if errors.Is(err, context.DeadlineExceeded) {
		// Cancel what is still running and let the handlers report it.
		cancel()
		s.eng.Close()
		finalCtx, stopFinal := context.WithTimeout(context.Background(), 5*time.Second)
		defer stopFinal()
		if err = hs.Shutdown(finalCtx); err != nil {
			err = errors.Join(err, hs.Close())
		}
	}
	s.eng.Close()
	<-served
	if err != nil {
		return fmt.Errorf("server: shutdown: %w", err)
	}
	return nil
}

// counted records the status of each response.
func (s *Server) counted(h http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		rec := &statusRecorder{ResponseWriter: w, status: http.StatusOK}
		h(rec, r)
		s.metrics.countStatus(rec.status)
	}
}

type statusRecorder struct {
	http.ResponseWriter
	status int
}

func (r *statusRecorder) WriteHeader(status int) {
	r.status = status
	r.ResponseWriter.WriteHeader(status)
}

// Unwrap lets http.ResponseController reach the underlying writer, which it
// needs to flush and to set write deadlines.
func (r *statusRecorder) Unwrap() http.ResponseWriter { return r.ResponseWriter }

func (s *Server) handleHealth(w http.ResponseWriter, _ *http.Request) {
	if s.draining.Load() {
		writeJSON(w, http.StatusServiceUnavailable, map[string]string{"status": "shutting down"})
		return
	}
	writeJSON(w, http.StatusOK, map[string]string{"status": "ok"})
}

func (s *Server) handleModels(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, map[string]any{
		"object": "list",
		"data":   []map[string]any{{"id": s.opts.ModelName, "object": "model", "owned_by": "local"}},
	})
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v) // the client may be gone; nothing to do
}

func writeError(w http.ResponseWriter, status int, err error) {
	if status == http.StatusTooManyRequests {
		w.Header().Set("Retry-After", "1")
	}
	writeJSON(w, status, errorBody{errorDetail{Message: err.Error(), Type: errorType(status)}})
}

func errorType(status int) string {
	switch {
	case status == http.StatusTooManyRequests:
		return "rate_limit_error"
	case status < 500:
		return "invalid_request_error"
	default:
		return "server_error"
	}
}
