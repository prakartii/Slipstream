#!/usr/bin/env sh
# Downloads TinyStories checkpoints in llama2.c format into models/ and checks
# their SHA-256. No account or token is needed. See docs/MODELS.md.
#
# Usage: scripts/fetch_model.sh [260K|15M|42M|110M ...]   (default: 260K 15M)
set -eu
cd "$(dirname "$0")/.."

HF=https://huggingface.co/karpathy/tinyllamas/resolve/0bd21da7698eaf29a0d7de3992de8a46ef624add
GH=https://raw.githubusercontent.com/karpathy/llama2.c/350e04fe35433e6d2941dce5a1f53308f87058eb

sha256_of() {
	if command -v sha256sum >/dev/null 2>&1; then
		sha256sum "$1" | cut -d' ' -f1
	else
		shasum -a 256 "$1" | cut -d' ' -f1
	fi
}

# fetch URL FILE SHA256
fetch() {
	dest="models/$2"
	if [ -f "$dest" ] && [ "$(sha256_of "$dest")" = "$3" ]; then
		echo "ok      $dest (already present)"
		return
	fi
	echo "fetch   $dest"
	curl -fL --retry 3 --progress-bar -o "$dest.part" "$1"
	got="$(sha256_of "$dest.part")"
	if [ "$got" != "$3" ]; then
		rm -f "$dest.part"
		echo "checksum mismatch for $2: got $got, want $3" >&2
		exit 1
	fi
	mv "$dest.part" "$dest"
	echo "ok      $dest"
}

mkdir -p models
[ "$#" -gt 0 ] || set -- 260K 15M
for name in "$@"; do
	case "$name" in
	260K)
		fetch "$HF/stories260K/stories260K.bin" stories260K.bin b0a507e7ad0f626624f17112325e66691f9076d622e1d3274d103d00299f2696
		fetch "$HF/stories260K/tok512.bin" tok512.bin 037cb335abb25d1fa9e8ecae30ed2a3a8ace9302862ebcdc05d51a6bbb10c312
		;;
	15M) fetch "$HF/stories15M.bin" stories15M.bin cd590644d963867a2b6e5a1107f51fad663c41d79c149fbecbbb1f95fa81f49a ;;
	42M) fetch "$HF/stories42M.bin" stories42M.bin 9f65a1000e17d0bc167dd6332e0ce5119a0222a3d920cead5bce413bfab2ee7b ;;
	110M) fetch "$HF/stories110M.bin" stories110M.bin 515267168726a1ed1317a64a408492e6af3b67c1f71c5bd98c01d9d721803a24 ;;
	*)
		echo "unknown model $name (want 260K, 15M, 42M or 110M)" >&2
		exit 2
		;;
	esac
done
# The 32000-token tokenizer shared by the 15M, 42M and 110M models.
fetch "$GH/tokenizer.bin" tokenizer.bin 50a52ef822ee9e83de5ce9d0be0a025a773d019437f58b5ff9dcafb063ece361
