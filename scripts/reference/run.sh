#!/usr/bin/env sh
# Builds llama2.c's reference implementation and compares Slipstream's tokens
# and logits against it. Needs git, a C compiler, and the models from
# scripts/fetch_model.sh.
#
# Usage: scripts/reference/run.sh [260K|15M ...]
set -eu
root="$(cd "$(dirname "$0")/../.." && pwd)"
work="${TMPDIR:-/tmp}/slipstream-reference"
commit=350e04fe35433e6d2941dce5a1f53308f87058eb
cc="${CC:-cc}"

if [ ! -d "$work/llama2.c" ]; then
	mkdir -p "$work"
	git clone -q https://github.com/karpathy/llama2.c.git "$work/llama2.c"
fi
git -C "$work/llama2.c" checkout -q "$commit"

# llama2.c ships an mmap shim for Windows.
extra=""
case "$(uname -s)" in MINGW* | MSYS* | Windows*) extra="$work/llama2.c/win.c" ;; esac
# No -ffast-math and no OpenMP: plain sequential float arithmetic.
"$cc" -O2 -I"$work/llama2.c" "$root/scripts/reference/dump.c" $extra -o "$work/dump" -lm

[ "$#" -gt 0 ] || set -- 260K 15M
for name in "$@"; do
	case "$name" in
	260K) tok=tok512.bin ;;
	*) tok=tokenizer.bin ;;
	esac
	out="$work/out-$name"
	rm -rf "$out"
	mkdir -p "$out"
	"$work/dump" "$root/models/stories$name.bin" "$root/models/$tok" \
		"$root/scripts/reference/prompts.txt" 48 "$out"
	if command -v cygpath >/dev/null 2>&1; then
		out="$(cygpath -m "$out")"
	fi
	echo "== stories$name"
	(cd "$root" && SLIPSTREAM_REF_DIR="$out" SLIPSTREAM_REF_MODEL="stories$name.bin" SLIPSTREAM_REF_TOKENIZER="$tok" \
		go test -count=1 -run '^TestAgainstReference$' -v ./internal/model)
done
