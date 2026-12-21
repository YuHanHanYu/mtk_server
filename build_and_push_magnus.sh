#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

DEFAULT_TARGET="/data/local/tmp/magnus_mandarin_multimodal_max_basic_android_aarch64_v0.3.29.1/libs"
TARGET_PATH="${PHONE_LIBS_PATH:-$DEFAULT_TARGET}"
ADB="${ADB:-adb}"
USE_USDK=0

LIBS_DIR="$SCRIPT_DIR/libs/arm64-v8a"
TOKENIZER_SRC_DIR="$SCRIPT_DIR/jni/prebuilt/src/tokenizer"
PREBUILT_DIR="$SCRIPT_DIR/jni/prebuilt"

REQUIRED_LIBS=(
    libc++_shared.so
    libcommon.so
    libhf-tokenizer.so
    libllmserver.so
    libmtk_llm.so
    libre2.so
    libsentencepiece.so
    libtokenizer.so
    libyaml-cpp.so
)

usage() {
    cat <<EOF
Usage: $(basename "$0") [--usdk] [--target DIR]

Build all nine shared libraries from the current tree, then push them to the
Magnus libs directory.

Options:
  --usdk          Build libmtk_llm.so with USE_USDK_BACKEND.
  --target DIR    Override the device library directory.
  -h, --help      Show this help.

Environment:
  PHONE_LIBS_PATH Override the default device library directory.
  ADB             Override the adb executable (default: adb).
EOF
}

die() {
    echo "ERROR: $*" >&2
    exit 1
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --usdk)
            USE_USDK=1
            shift
            ;;
        --target)
            [[ $# -ge 2 ]] || die "--target requires a directory"
            TARGET_PATH="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            die "unknown argument: $1"
            ;;
    esac
done

echo "Build directory: $SCRIPT_DIR"
echo "Device target:   $TARGET_PATH"
if [[ "$USE_USDK" -eq 1 ]]; then
    echo "LLM backend:     USDK"
else
    echo "LLM backend:     standard"
fi

rm -rf "$SCRIPT_DIR/obj/local" "$LIBS_DIR"

echo "Building libcommon.so"
./build_libcommon.sh

echo "Building libtokenizer.so and tokenizer dependencies"
ndk-build -j8 \
    NDK_PROJECT_PATH=. \
    APP_BUILD_SCRIPT="$TOKENIZER_SRC_DIR/Android_SharedLib.mk" \
    NDK_APPLICATION_MK="$SCRIPT_DIR/jni/prebuilt/src/Application.mk"

cp -f "$LIBS_DIR/libtokenizer.so" "$PREBUILT_DIR/"
mkdir -p "$PREBUILT_DIR/include/tokenizer"
cp -f \
    "$TOKENIZER_SRC_DIR/tokenizer.h" \
    "$TOKENIZER_SRC_DIR/tokenizer_factory.h" \
    "$TOKENIZER_SRC_DIR/sentencepiece_tokenizer.h" \
    "$TOKENIZER_SRC_DIR/huggingface_tokenizer.h" \
    "$TOKENIZER_SRC_DIR/tiktoken_tokenizer.h" \
    "$PREBUILT_DIR/include/tokenizer/"

echo "Building libmtk_llm.so"
if [[ "$USE_USDK" -eq 1 ]]; then
    ./build_libllm.sh -usdk
else
    ./build_libllm.sh
fi

echo "Building libllmserver.so and runners"
ndk-build -j8

echo "Checking local shared libraries"
for lib in "${REQUIRED_LIBS[@]}"; do
    [[ -f "$LIBS_DIR/$lib" ]] || die "missing build output: $LIBS_DIR/$lib"
done

actual_count=$(find "$LIBS_DIR" -maxdepth 1 -type f -name '*.so' | wc -l | tr -d ' ')
[[ "$actual_count" -eq "${#REQUIRED_LIBS[@]}" ]] || \
    die "expected ${#REQUIRED_LIBS[@]} .so files, found $actual_count"

"$ADB" get-state >/dev/null || die "no adb device available"
"$ADB" shell mkdir -p "$TARGET_PATH"

echo "Pushing shared libraries"
for lib in "${REQUIRED_LIBS[@]}"; do
    "$ADB" push "$LIBS_DIR/$lib" "$TARGET_PATH/$lib"
done

echo "Setting executable permissions"
for lib in "${REQUIRED_LIBS[@]}"; do
    "$ADB" shell chmod 755 "$TARGET_PATH/$lib"
done

echo "Verifying SHA-256 checksums"
for lib in "${REQUIRED_LIBS[@]}"; do
    local_hash=$(shasum -a 256 "$LIBS_DIR/$lib" | awk '{print $1}')
    remote_hash=$("$ADB" shell sha256sum "$TARGET_PATH/$lib" | awk '{print $1}' | tr -d '\r')
    [[ "$local_hash" == "$remote_hash" ]] || \
        die "checksum mismatch for $lib: local=$local_hash remote=$remote_hash"
    echo "OK $lib $local_hash"
done

echo "Build and deployment completed successfully."
