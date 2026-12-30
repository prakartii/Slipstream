package loadgen

import (
	"github.com/prakartii/Slipstream/internal/engine"
	"github.com/prakartii/Slipstream/internal/model"
)

// wideVocab lets the fake accept the workload's token ids. It still only
// predicts printable ASCII.
type wideVocab struct{ *engine.Fake }

func (w wideVocab) Config() model.Config {
	c := w.Fake.Config()
	c.VocabSize = lastID
	return c
}
