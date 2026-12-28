#!/bin/bash
# Local development build. All runtime copies stay inside the checkout.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.blood/bin:$PATH"
if [[ -z "${DEVELOPER_DIR:-}" && -d /Applications/Xcode.app/Contents/Developer ]]; then
    export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
fi

app="$PWD/dist/Blood Inference.app"
exe="$app/Contents/MacOS/BloodInference"
res="$app/Contents/Resources"
mode=${1:-}
case "$mode" in
    ""|--build|--verify|--debug|--logs|--smoke|--headless|--run) ;;
    *) echo 'Usage: script/build_and_run.sh [--build|--verify|--debug|--logs|--smoke|--headless|--run] [app options]' >&2; exit 2 ;;
esac
if [[ $# -gt 0 ]]; then shift; fi
# Only stop a copy of this exact local app that this script launched.
if [[ "$mode" != --build && "$mode" != --headless && "$mode" != --smoke && -f dist/inference.pid ]]; then
    pid=$(cat dist/inference.pid)
    if [[ "$pid" =~ ^[0-9]+$ && "$(ps -p "$pid" -o comm= || true)" == "$exe" ]]; then
        kill -TERM "$pid"
        for ((i=0;i<40;i++)); do kill -0 "$pid" 2>/dev/null || break; sleep 0.1; done
        if kill -0 "$pid" 2>/dev/null; then echo 'Close the running Blood Inference development window first.' >&2; exit 1; fi
    fi
fi
mkdir -p "$res" "$app/Contents/MacOS"
if [[ "$mode" != --run ]]; then
    blood build blood_inference.main --release -o blood-inference/blood-inference
    blood build blood_inference_ui.main --release -o blood-inference-ui/blood-inference-ui
    cp blood-inference-ui/blood-inference-ui "$exe"
    cp blood-model/kernels/glimmer.metal "$res/"
    if [[ "${BLOOD_METAL_SOURCE_ONLY:-0}" == 1 ]]; then
        rm -f "$res/glimmer.metallib"
    elif ! script/compile_metal.sh "$res/glimmer.metallib"; then
        rm -f "$res/glimmer.metallib"
        echo "The offline compiler is unavailable. Blood will compile the included Metal source at launch." >&2
    fi
    printf '%s' "$PWD" > "$res/project-path.txt"
    cat >"$app/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
    <key>CFBundleName</key><string>Blood Inference</string>
    <key>CFBundleDisplayName</key><string>Blood Inference</string>
    <key>CFBundleIdentifier</key><string>dev.blood.inference</string>
    <key>CFBundleExecutable</key><string>BloodInference</string>
    <key>CFBundlePackageType</key><string>APPL</string>
    <key>CFBundleVersion</key><string>1</string>
    <key>CFBundleShortVersionString</key><string>0.1.0</string>
    <key>LSMinimumSystemVersion</key><string>15.0</string>
    <key>NSPrincipalClass</key><string>NSApplication</string>
    <key>NSHighResolutionCapable</key><true/>
    <key>NSSupportsAutomaticGraphicsSwitching</key><true/>
</dict></plist>
PLIST
    plutil -lint "$app/Contents/Info.plist"
    codesign --force --sign - "$app"
fi
case "$mode" in
    --build) exit 0 ;;
    --debug) exec lldb -- "$exe" "$@" ;;
    --smoke|--headless) exec "$exe" "$mode" "$@" ;;
esac
/usr/bin/open -n "$app" --args "$@"
for ((i=0;i<40;i++)); do
    pid=$(pgrep -nf "^$exe( |$)" || true)
    if [[ -n "$pid" ]]; then printf '%s\n' "$pid" >dist/inference.pid; break; fi
    sleep 0.1
done
case "$mode" in
    --verify)
        sleep 1
        [[ -n "$pid" ]] && kill -0 "$pid" && echo "Blood Inference running ($pid)" || { echo 'Could not verify app launch' >&2; exit 1; } ;;
    --logs) exec /usr/bin/log stream --level info --predicate 'process == "BloodInference"' ;;
esac
