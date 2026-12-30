package metrics

import (
	"reflect"
	"strings"
	"sync"
	"testing"
)

func TestWrite(t *testing.T) {
	var r Registry
	r.Collect(func() []Family {
		return []Family{
			Value("up", Gauge, "Is it up.", 1),
			{Name: "req_total", Help: "Requests.", Kind: Counter, Samples: []Sample{{"code", "200", 3}, {"code", "429", 0}}},
		}
	})
	h := r.Histogram("latency_seconds", "Latency.", []float64{0.1, 1})
	for _, v := range []float64{0.05, 0.1, 0.5, 2} {
		h.Observe(v)
	}
	var sb strings.Builder
	if err := r.Write(&sb); err != nil {
		t.Fatal(err)
	}
	want := `# HELP up Is it up.
# TYPE up gauge
up 1
# HELP req_total Requests.
# TYPE req_total counter
req_total{code="200"} 3
req_total{code="429"} 0
# HELP latency_seconds Latency.
# TYPE latency_seconds histogram
latency_seconds_bucket{le="0.1"} 2
latency_seconds_bucket{le="1"} 3
latency_seconds_bucket{le="+Inf"} 4
latency_seconds_sum 2.65
latency_seconds_count 4
`
	if sb.String() != want {
		t.Errorf("got:\n%s", sb.String())
	}
}

func TestConcurrentObserve(t *testing.T) {
	var r Registry
	h := r.Histogram("h", "h", ExponentialBuckets(1, 2, 3))
	var wg sync.WaitGroup
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := 0; j < 100; j++ {
				h.Observe(1)
				_ = r.Write(&strings.Builder{})
			}
		}()
	}
	wg.Wait()
	if h.counts[0] != 800 {
		t.Errorf("count %d", h.counts[0])
	}
	if got := ExponentialBuckets(1, 2, 3); !reflect.DeepEqual(got, []float64{1, 2, 4}) {
		t.Errorf("buckets %v", got)
	}
}
