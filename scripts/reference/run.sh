#!/usr/bin/env sh
# Builds llama2.c's reference implementation and compares Slipstream's tokens
# and logits against it. Needs git, a POSIX C compiler, and the models from
# scripts/fetch_model.sh.
#
# Usage: scripts/reference/run.sh [260K|15M ...]
#
# llama2.c needs mmap. On Windows the script builds and runs the reference
# inside WSL (distro $WSL_DISTRO, default Ubuntu; its win.c shim does not
# compile with current GCC), then compares
# with the Go build on the host.
set -eu
root="$(cd "$(dirname "$0")/../.." && pwd)"
work="$root/models/reference" # git-ignored
commit=350e04fe35433e6d2941dce5a1f53308f87058eb

if [ ! -d "$work/llama2.c" ]; then
	mkdir -p "$work"
	git clone -q https://github.com/karpathy/llama2.c.git "$work/llama2.c"
fi
git -C "$work/llama2.c" checkout -q "$commit"

case "$(uname -s)" in
MINGW* | MSYS* | Windows*)
	in_posix() { (cd "$root" && MSYS_NO_PATHCONV=1 wsl.exe -d "${WSL_DISTRO:-Ubuntu}" -- "$@"); }
	host_path() { cygpath -m "$1"; }
	;;
*)
	in_posix() { (cd "$root" && "$@"); }
	host_path() { printf '%s\n' "$1"; }
	;;
esac

# Paths are relative to the repository root so they work on both sides.
# No -ffast-math and no OpenMP: plain sequential float arithmetic.
in_posix cc -O2 -Imodels/reference/llama2.c scripts/reference/dump.c -o models/reference/dump -lm

[ "$#" -gt 0 ] || set -- 260K 15M
for name in "$@"; do
	case "$name" in
	260K) tok=tok512.bin ;;
	*) tok=tokenizer.bin ;;
	esac
	out="models/reference/out-$name"
	rm -rf "${root:?}/$out"
	mkdir -p "$root/$out"
	in_posix models/reference/dump "models/stories$name.bin" "models/$tok" \
		scripts/reference/prompts.txt 48 "$out"
	echo "== stories$name"
	(cd "$root" && SLIPSTREAM_REF_DIR="$(host_path "$root/$out")" \
		SLIPSTREAM_REF_MODEL="stories$name.bin" SLIPSTREAM_REF_TOKENIZER="$tok" \
		go test -count=1 -run '^TestAgainstReference$' -v ./internal/model)
done
