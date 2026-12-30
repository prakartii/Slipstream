// Package metrics implements the little of the Prometheus text exposition
// format that the server needs: counters, gauges and histograms.
package metrics

import (
	"bufio"
	"fmt"
	"io"
	"math"
	"sort"
	"strconv"
	"sync"
)

// Kind is a metric's Prometheus type.
type Kind string

// The kinds that can be collected.
const (
	Counter Kind = "counter"
	Gauge   Kind = "gauge"
)

// Sample is one value of a metric, with at most one label.
type Sample struct {
	Label, LabelValue string // empty Label for none
	Value             float64
}

// Family is a counter or gauge and its current samples.
type Family struct {
	Name, Help string
	Kind       Kind
	Samples    []Sample
}

// Value returns a family with a single unlabelled sample.
func Value(name string, kind Kind, help string, v float64) Family {
	return Family{Name: name, Help: help, Kind: kind, Samples: []Sample{{Value: v}}}
}

// Histogram counts observations into cumulative buckets. It is safe for
// concurrent use.
type Histogram struct {
	name, help string
	bounds     []float64 // upper bounds, ascending, without +Inf

	mu     sync.Mutex
	counts []uint64 // one per bound, plus one for +Inf
	sum    float64
}

// Observe records v.
func (h *Histogram) Observe(v float64) {
	i := sort.SearchFloat64s(h.bounds, v)
	h.mu.Lock()
	defer h.mu.Unlock()
	h.counts[i]++
	h.sum += v
}

// Registry holds the histograms and collectors of one server.
type Registry struct {
	mu         sync.Mutex
	histograms []*Histogram
	collectors []func() []Family
}

// Histogram registers a histogram with the given ascending bucket bounds.
func (r *Registry) Histogram(name, help string, bounds []float64) *Histogram {
	h := &Histogram{name: name, help: help, bounds: bounds, counts: make([]uint64, len(bounds)+1)}
	r.mu.Lock()
	defer r.mu.Unlock()
	r.histograms = append(r.histograms, h)
	return h
}

// Collect registers a function called on every scrape, so that counters and
// gauges are read from where they already live.
func (r *Registry) Collect(f func() []Family) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.collectors = append(r.collectors, f)
}

// ExponentialBuckets returns n bounds starting at start, each factor times the
// one before.
func ExponentialBuckets(start, factor float64, n int) []float64 {
	out := make([]float64, n)
	for i := range out {
		out[i] = start * math.Pow(factor, float64(i))
	}
	return out
}

func number(v float64) string { return strconv.FormatFloat(v, 'g', -1, 64) }

// Write renders everything in the text exposition format.
func (r *Registry) Write(w io.Writer) error {
	r.mu.Lock()
	histograms := append([]*Histogram(nil), r.histograms...)
	collectors := append([]func() []Family(nil), r.collectors...)
	r.mu.Unlock()

	b := bufio.NewWriter(w)
	header := func(name, help string, kind string) {
		fmt.Fprintf(b, "# HELP %s %s\n# TYPE %s %s\n", name, help, name, kind)
	}
	for _, collect := range collectors {
		for _, f := range collect() {
			header(f.Name, f.Help, string(f.Kind))
			for _, s := range f.Samples {
				if s.Label == "" {
					fmt.Fprintf(b, "%s %s\n", f.Name, number(s.Value))
				} else {
					fmt.Fprintf(b, "%s{%s=%q} %s\n", f.Name, s.Label, s.LabelValue, number(s.Value))
				}
			}
		}
	}
	for _, h := range histograms {
		h.mu.Lock()
		counts, sum := append([]uint64(nil), h.counts...), h.sum
		h.mu.Unlock()
		header(h.name, h.help, "histogram")
		var cumulative uint64
		for i, bound := range h.bounds {
			cumulative += counts[i]
			fmt.Fprintf(b, "%s_bucket{le=%q} %d\n", h.name, number(bound), cumulative)
		}
		cumulative += counts[len(h.bounds)]
		fmt.Fprintf(b, "%s_bucket{le=\"+Inf\"} %d\n%s_sum %s\n%s_count %d\n",
			h.name, cumulative, h.name, number(sum), h.name, cumulative)
	}
	return b.Flush()
}
