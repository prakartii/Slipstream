package server

import (
	_ "embed"
	"encoding/json"
	"fmt"
	"net/http"
	"time"
)

//go:embed static/dashboard.html
var dashboardPage []byte

// snapshot is one reading of the engine, as sent to the dashboard. Counters are
// running totals; the page turns them into rates.
type snapshot struct {
	Model              string `json:"model"`
	TimeMillis         int64  `json:"time_ms"`
	Waiting            int    `json:"waiting"`
	Running            int    `json:"running"`
	BatchSize          int    `json:"batch_size"`
	BlocksUsed         int    `json:"blocks_used"`
	BlocksCached       int    `json:"blocks_cached"`
	BlocksFree         int    `json:"blocks_free"`
	PrefixHitTokens    int64  `json:"prefix_hit_tokens"`
	PrefixLookupTokens int64  `json:"prefix_lookup_tokens"`
	PrefixEvictions    int64  `json:"prefix_evictions"`
	PromptTokens       int64  `json:"prompt_tokens"`
	GeneratedTokens    int64  `json:"generated_tokens"`
	Preemptions        int64  `json:"preemptions"`
}

func (s *Server) snapshot() snapshot {
	st := s.eng.Stats()
	return snapshot{
		Model: s.opts.ModelName, TimeMillis: time.Now().UnixMilli(),
		Waiting: st.Waiting, Running: st.Running, BatchSize: st.BatchSize,
		BlocksUsed: st.BlocksUsed, BlocksCached: st.BlocksCached, BlocksFree: st.BlocksFree,
		PrefixHitTokens: st.PrefixHitTokens, PrefixLookupTokens: st.PrefixLookupTokens,
		PrefixEvictions: st.PrefixEvictions, PromptTokens: st.PromptTokens,
		GeneratedTokens: st.GeneratedTokens, Preemptions: st.Preemptions,
	}
}

func (s *Server) handleDashboard(w http.ResponseWriter, _ *http.Request) {
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	// The page is self-contained; it needs nothing from anywhere else.
	w.Header().Set("Content-Security-Policy",
		"default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'self'; img-src data:")
	_, _ = w.Write(dashboardPage) // the client may be gone
}

// handleDashboardEvents streams a snapshot at once and then at every interval,
// until the client leaves or the server starts to shut down.
func (s *Server) handleDashboardEvents(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("X-Accel-Buffering", "no")
	rc := http.NewResponseController(w)
	tick := time.NewTicker(s.opts.DashboardInterval)
	defer tick.Stop()
	for {
		data, err := json.Marshal(s.snapshot())
		if err != nil {
			s.opts.Logger.Error("encode dashboard snapshot", "error", err)
			return
		}
		_ = rc.SetWriteDeadline(time.Now().Add(s.opts.WriteTimeout))
		if _, err := fmt.Fprintf(w, "data: %s\n\n", data); err != nil {
			return
		}
		if err := rc.Flush(); err != nil {
			return
		}
		select {
		case <-tick.C:
		case <-r.Context().Done():
			return
		case <-s.stopping:
			return
		}
	}
}
