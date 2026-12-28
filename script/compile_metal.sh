#!/bin/bash
# Local, optional Metal 4 AOT build. Keep the module cache inside the project.
set -euo pipefail
cd "$(dirname "$0")/.."
input=blood-model/kernels/glimmer.metal
out=${1:-.work/glimmer.metallib}
mkdir -p "$(dirname "$out")" .work/metal-modules
tmp=$(mktemp -d .work/metal-build.XXXXXX)
trap 'rm -f "$tmp/graph.air" "$tmp/graph.metallib"; rmdir "$tmp"' EXIT
# Resolve the installed mobile-asset Metal toolchain, not the SDK's
# placeholder executable, which can require a separate Xcode download.
metal=$(xcrun --find metal)
link=$(xcrun --find metallib)
"$metal" -std=metal4.0 -O3 -isysroot "$(xcrun --sdk macosx --show-sdk-path)" \
    -fmodules-cache-path="$PWD/.work/metal-modules" -c "$input" -o "$tmp/graph.air"
"$link" "$tmp/graph.air" -o "$tmp/graph.metallib"
mv "$tmp/graph.metallib" "$out"
echo "Compiled $out"
