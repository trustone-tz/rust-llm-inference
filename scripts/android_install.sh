#!/usr/bin/env bash
# Builds the Android app (android/) around the rli-server already on the device, installs it, and
# copies the device's novaki.gguf into the app's storage. The copy is made on the device: nothing
# large crosses USB. The app is a debug build, since `run-as` needs one.
#
#   scripts/android_install.sh [dir on the device holding rli-server and novaki.gguf]
set -euo pipefail

DIR=${1:-/data/local/tmp/rli}
PKG=dev.rli.android
ROOT=$(cd "$(dirname "$0")/.." && pwd)
SDK=${ANDROID_HOME:-$HOME/Library/Android/sdk}
ADB=${ADB:-$SDK/platform-tools/adb}
export ANDROID_HOME=$SDK
# AGP doesn't run on every JDK; Android Studio's own is one it does.
STUDIO_JDK="/Applications/Android Studio.app/Contents/jbr/Contents/Home"
if [ -z "${JAVA_HOME:-}" ] && [ -d "$STUDIO_JDK" ]; then export JAVA_HOME=$STUDIO_JDK; fi

LIBS=$ROOT/android/app/src/main/jniLibs/arm64-v8a
mkdir -p "$LIBS"
"$ADB" pull "$DIR/rli-server" "$LIBS/librli_server.so"

(cd "$ROOT/android" && gradle --quiet assembleDebug)
"$ADB" install -r "$ROOT/android/app/build/outputs/apk/debug/app-debug.apk"

# The app runs one model, novaki.gguf.
m=$DIR/novaki.gguf
# Skip it when already copied whole.
if [ "$("$ADB" shell "stat -c %s $m")" = "$("$ADB" shell "run-as $PKG stat -c %s files/novaki.gguf 2>/dev/null" || true)" ]; then
    echo "novaki.gguf: already there"
else
    echo "novaki.gguf: copying"
    "$ADB" shell "run-as $PKG sh -c 'mkdir -p files && cp $m files/novaki.gguf.part && mv files/novaki.gguf.part files/novaki.gguf'"
fi
"$ADB" shell am start -n $PKG/.MainActivity
