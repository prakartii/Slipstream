package baseline

import (
	"testing"

	"github.com/prakartii/Slipstream/internal/engine"
	"github.com/prakartii/Slipstream/internal/enginetest"
)

func TestEngineContract(t *testing.T) {
	enginetest.Run(t, func(t testing.TB, b engine.Backend, maxQueue int) engine.Engine {
		t.Helper()
		e, err := New(b, Config{MaxQueue: maxQueue})
		if err != nil {
			t.Fatal(err)
		}
		return e
	})
}
