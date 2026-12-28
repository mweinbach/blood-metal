#!/bin/bash
# Exercise the AppKit worker using a disposable local model directory.
# Pass an offline QAT assistant folder. Allow 2 GB of temporary disk space.
set -euo pipefail
cd "$(dirname "$0")/.."
input=${1:-"$PWD/.blood-inference/models/draft"}
python="$PWD/.work/oracle/bin/python"
if [[ ! -x "$python" ]]; then python="$PWD/.venv/bin/python"; fi
[[ -x "$python" && -d "$input" && -x blood-inference/blood-inference ]] || {
    echo "Build the CLI and install the conversion environment first. Supply the original QAT draft folder." >&2
    exit 2
}
mkdir -p .work
root=$(mktemp -d "$PWD/.work/converter test.XXXXXXXX")
trap 'rm -rf "$root"' EXIT
mkdir -p "$root/.work" "$root/.blood-inference/models/m5-dflash-qat"
ln -s "$PWD/blood-inference" "$root/blood-inference"
ln -s "$(dirname "$(dirname "$python")")" "$root/.work/oracle"
xcrun clang -fno-objc-arc -Wall -Wextra -fblocks -framework AppKit -framework Foundation \
    blood-inference-ui/tests/conversion_worker.m -o "$root/check"
"$root/check" "$root" "$input"
