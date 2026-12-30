package loadgen

import (
	"context"
	"time"

	"github.com/prakartii/Slipstream/internal/engine"
)

// InProcess returns a Send that submits request(i) straight to an engine, for
// measuring scheduling without HTTP.
func InProcess(e engine.Engine, request func(i int) (engine.Request, string)) Send {
	return func(ctx context.Context, i int, due time.Time) Record {
		req, class := request(i)
		rec := Record{Class: class, PromptTokens: len(req.Prompt)}
		events, err := e.Submit(ctx, req)
		if err != nil {
			rec.Error = err.Error()
			return rec
		}
		var last time.Time
		for ev := range events {
			now := time.Now()
			if ev.HasToken {
				if rec.OutputTokens == 0 {
					rec.TTFT = now.Sub(due)
				} else {
					rec.InterToken = append(rec.InterToken, now.Sub(last))
				}
				last = now
				rec.OutputTokens++
			}
			if ev.Finish != "" {
				rec.CachedTokens = ev.CachedTokens
				if ev.Err != nil {
					rec.Error = ev.Err.Error()
				} else if ev.Finish == engine.FinishCancelled {
					rec.Error = "cancelled"
				}
			}
		}
		rec.Total = time.Since(due)
		return rec
	}
}
