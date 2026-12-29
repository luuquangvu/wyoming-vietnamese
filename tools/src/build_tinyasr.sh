#!/bin/sh
# Build the pinned TinyASR C ABI without fetching the multilingual model collection.
set -eu

output=${1:?Usage: sh tools/src/build_tinyasr.sh OUTPUT_DIR}
revision=$(cat "$(dirname "$0")/TINYASR_COMMIT")
if [ "${#revision}" -ne 40 ] || [ "${revision##*[!0-9a-f]*}" != "$revision" ]; then
    echo "Invalid TinyASR commit: expected a full Git SHA" >&2
    exit 1
fi
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

git init -q "$work"
git -C "$work" remote add origin https://github.com/dkaraush/tinyasr.git
git -C "$work" fetch --depth=1 --filter=blob:none origin "$revision"
git -C "$work" checkout "$revision" -- src LICENSE

rustc --edition=2024 --crate-type cdylib --crate-name tinyasr \
    --remap-path-prefix "$work"=. \
    --cfg 'feature="std"' --cfg 'feature="c-api"' \
    -C opt-level=3 -C lto=thin -C codegen-units=1 -C panic=abort -C strip=symbols \
    "$work/src/lib.rs" -o "$work/libtinyasr.so"
mkdir -p "$output"
cp "$work/LICENSE" "$output/TinyASR.LICENSE"
cp "$work/libtinyasr.so" "$output/"
