// Command bench runs the benchmark matrix and turns its results into tables.
//
//	bench run    -model models/stories15M.bin -out benchmarks/results/15M.json
//	bench report -in benchmarks/results/15M.json
//
// Every cell of the matrix gets a fresh server process, warmed up with one
// request, and is driven over HTTP by the load generator in a closed loop. The
// order of cells is shuffled differently in each repetition, so that drift in
// the machine's speed does not favour a configuration.
package main

import (
	"context"
	"fmt"
	"os"
	"os/signal"
)

func main() {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	var err error
	switch {
	case len(os.Args) > 1 && os.Args[1] == "run":
		err = runCommand(ctx, os.Args[2:])
	case len(os.Args) > 1 && os.Args[1] == "report":
		err = reportCommand(os.Args[2:], os.Stdout)
	default:
		err = fmt.Errorf("usage: bench run|report [flags]")
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, "bench:", err)
		os.Exit(1)
	}
}
