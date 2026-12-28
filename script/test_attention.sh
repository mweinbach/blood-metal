#!/bin/bash
# On-device correctness tests using deterministic BF16 inputs and an FP64
# oracle. The two FP32 online schedules must agree at every BF16 element.
# Cooperative tensor schedules have a different reduction order.
set -euo pipefail
cd "$(dirname "$0")/.."
if (( $# > 1 )); then
    echo 'usage: script/test_attention.sh [glimmer.metallib]' >&2
    exit 2
fi
mkdir -p .work
temp=$(mktemp -d .work/attention-test.XXXXXXXX)
trap 'rm -f "$temp/check" "$temp/glimmer.metallib"; rmdir "$temp"' EXIT
lib=${1:-"$temp/glimmer.metallib"}
if (( $# == 0 )); then script/compile_metal.sh "$lib"; fi
xcrun clang++ -std=c++17 -O3 -Wall -Wextra -fobjc-arc -framework Foundation -framework Metal \
    blood-inference/tools/bench_attention.mm -o "$temp/check"
export BLOOD_BENCH_SHORT=1
export BLOOD_BENCH_PRIOR=0,31,2047,2048,2521,4096,8192
for rows in 32 251 256 1024; do
    BLOOD_BENCH_RING=$((2048+(rows>512?rows:512))) BLOOD_BENCH_EXACT=1 \
        "$temp/check" "$lib" glimmer_attention_pair:2:128:"$rows" glimmer_attention_prompt:4:128:"$rows"
done
for rows in 64 256; do
    BLOOD_BENCH_RING=2560 "$temp/check" "$lib" glimmer_attention_prompt:4:128:"$rows" \
        glimmer_attention_tile:16:128:"$rows" glimmer_attention_ingest:16:64:"$rows"
done
for width in 9 16; do
    for ring in 2064 2304 2560 3072; do
        BLOOD_BENCH_RING="$ring" "$temp/check" "$lib" dflash_attention_pair:2:128:"$width" \
            dflash_attention_tile:4:128:"$width"
    done
done
