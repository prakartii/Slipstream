#!/usr/bin/env sh
# Runs BenchmarkMixedPrompts several times, one configuration per process and in
# a different order each repetition, so that machine drift does not favour any
# configuration. Writes to benchmarks/results/.
#
# Usage: scripts/bench_scheduling.sh [repetitions]
set -eu
cd "$(dirname "$0")/.."
reps="${1:-3}"
out=benchmarks/results/scheduling-go-bench.txt
mkdir -p benchmarks/results
go test -c -o benchmarks/results/sched.test.exe ./internal/sched
: >"$out"
configs=""
for slots in 32 4; do
	for policy in fcfs spf; do
		for chunk in 0 64 16; do
			configs="$configs $slots/$policy/$chunk"
		done
	done
done
rep=1
while [ "$rep" -le "$reps" ]; do
	# A seeded shuffle, different for every repetition.
	for c in $(printf '%s\n' $configs | awk -v seed="$rep" 'BEGIN { srand(seed) } { print rand(), $0 }' | sort -n | cut -d' ' -f2); do
		IFS=/ read -r slots policy chunk <<EOT
$c
EOT
		(cd internal/sched && ../../benchmarks/results/sched.test.exe -test.run '^$' \
			-test.bench "^BenchmarkMixedPrompts$/^slots=$slots$/^$policy$/^chunk=$chunk$" -test.benchtime 1x) |
			grep '^Benchmark' >>"$out"
	done
	echo "repetition $rep of $reps done"
	rep=$((rep + 1))
done
rm benchmarks/results/sched.test.exe
