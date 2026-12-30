package server

import (
	"net/http"
	"strconv"
	"sync/atomic"

	"github.com/prakartii/Slipstream/internal/engine"
	"github.com/prakartii/Slipstream/internal/metrics"
)

type serverMetrics struct {
	registry metrics.Registry

	ttft, interToken, duration *metrics.Histogram
	// HTTP responses of the generation endpoints by status code.
	ok, badRequest, tooMany, unavailable, timeout, serverError atomic.Int64
}

func (s *Server) initMetrics() {
	m := &s.metrics
	// 1 ms to about 33 s.
	buckets := metrics.ExponentialBuckets(0.001, 2, 16)
	m.ttft = m.registry.Histogram("slipstream_time_to_first_token_seconds",
		"Time from accepting a request to its first token.", buckets)
	m.interToken = m.registry.Histogram("slipstream_inter_token_seconds",
		"Time between consecutive tokens of one response.", buckets)
	m.duration = m.registry.Histogram("slipstream_request_duration_seconds",
		"Time from accepting a request to finishing it.", buckets)
	m.registry.Collect(s.collect)
}

// countStatus records the HTTP status of a generation request.
func (m *serverMetrics) countStatus(status int) {
	switch {
	case status == http.StatusTooManyRequests:
		m.tooMany.Add(1)
	case status == http.StatusServiceUnavailable:
		m.unavailable.Add(1)
	case status == http.StatusGatewayTimeout:
		m.timeout.Add(1)
	case status >= 500:
		m.serverError.Add(1)
	case status >= 400:
		m.badRequest.Add(1)
	default:
		m.ok.Add(1)
	}
}

func (s *Server) collect() []metrics.Family {
	st := s.eng.Stats()
	byLabel := func(name string, kind metrics.Kind, help, label string, values ...any) metrics.Family {
		f := metrics.Family{Name: name, Kind: kind, Help: help}
		for i := 0; i < len(values); i += 2 {
			f.Samples = append(f.Samples, metrics.Sample{Label: label, LabelValue: values[i].(string), Value: values[i+1].(float64)})
		}
		return f
	}
	var finished []any
	for _, r := range []engine.FinishReason{engine.FinishStop, engine.FinishLength, engine.FinishCancelled, engine.FinishError} {
		finished = append(finished, string(r), float64(st.Finished[r]))
	}
	m := &s.metrics
	var codes []any
	for _, c := range []struct {
		status int
		n      *atomic.Int64
	}{{200, &m.ok}, {400, &m.badRequest}, {429, &m.tooMany}, {500, &m.serverError}, {503, &m.unavailable}, {504, &m.timeout}} {
		codes = append(codes, strconv.Itoa(c.status), float64(c.n.Load()))
	}
	return []metrics.Family{
		byLabel("slipstream_http_responses_total", metrics.Counter, "Generation requests by HTTP status class.", "code", codes...),
		byLabel("slipstream_sequences_finished_total", metrics.Counter, "Sequences finished, by reason.", "reason", finished...),
		metrics.Value("slipstream_requests_waiting", metrics.Gauge, "Requests queued in the engine.", float64(st.Waiting)),
		metrics.Value("slipstream_requests_running", metrics.Gauge, "Sequences being generated.", float64(st.Running)),
		metrics.Value("slipstream_batch_size", metrics.Gauge, "Sequences in the last forward pass.", float64(st.BatchSize)),
		byLabel("slipstream_kv_blocks", metrics.Gauge, "KV cache blocks by state.", "state",
			"used", float64(st.BlocksUsed), "cached", float64(st.BlocksCached), "free", float64(st.BlocksFree)),
		metrics.Value("slipstream_prefix_cache_lookup_tokens_total", metrics.Counter, "Prompt tokens looked up in the prefix cache.", float64(st.PrefixLookupTokens)),
		metrics.Value("slipstream_prefix_cache_hit_tokens_total", metrics.Counter, "Prompt tokens served from the prefix cache.", float64(st.PrefixHitTokens)),
		metrics.Value("slipstream_prefix_cache_evictions_total", metrics.Counter, "Blocks evicted from the prefix cache.", float64(st.PrefixEvictions)),
		metrics.Value("slipstream_prompt_tokens_total", metrics.Counter, "Prompt tokens computed by the model.", float64(st.PromptTokens)),
		metrics.Value("slipstream_generated_tokens_total", metrics.Counter, "Tokens generated.", float64(st.GeneratedTokens)),
		metrics.Value("slipstream_iterations_total", metrics.Counter, "Forward passes run.", float64(st.Iterations)),
		metrics.Value("slipstream_preemptions_total", metrics.Counter, "Sequences preempted for lack of KV blocks.", float64(st.Preemptions)),
	}
}

func (s *Server) handleMetrics(w http.ResponseWriter, _ *http.Request) {
	w.Header().Set("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
	_ = s.metrics.registry.Write(w) // the scraper may be gone
}
