#!/bin/bash
# Standalone numerical test of all Metal fork paths on synthetic buffers.
# Pass the shipped library to check that exact artifact, or compile locally.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .work
tmp=$(mktemp -d .work/path-check.XXXXXX)
trap 'rm -f "$tmp/verify" "$tmp/glimmer.metallib"; rmdir "$tmp"' EXIT
if (( $# > 1 )); then
    echo 'usage: script/test_branch.sh [glimmer.metallib]' >&2
    exit 2
fi
lib=${1:-"$tmp/glimmer.metallib"}
if (( $# == 0 )); then script/compile_metal.sh "$lib"; fi
xcrun clang++ -O2 -std=c++17 -Wall -Wextra -fobjc-arc \
    -framework Foundation -framework Metal blood-inference/tools/verify_branch.mm -o "$tmp/verify"
"$tmp/verify" "$lib"
