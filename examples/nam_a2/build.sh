#!/bin/sh
# Builds the NAM A2-Lite patch for one or more captures.
#
# Usage: examples/nam_a2/build.sh capture.nam [another.nam ...]
# Run from the repository root. The patch is written to build/nam_a2/. With several captures,
# the footswitch steps through them in the order given.
#
# Environment:
#   TOOLCHAIN     toolchain prefix (default /opt/arm-gnu-toolchain/bin/arm-none-eabi-)
#   PATCH_SOURCE  set to Diagnostic.cpp to build the CPU diagnostic instead of the patch
set -e

if [ $# -lt 1 ]; then
    echo "usage: $0 capture.nam [another.nam ...]" >&2
    exit 1
fi
toolchain=${TOOLCHAIN:-/opt/arm-gnu-toolchain/bin/arm-none-eabi-}
out=build/nam_a2
source=examples/nam_a2/${PATCH_SOURCE:-PatchImpl.cpp}

mkdir -p "$out"
python3 examples/nam_a2/tools/nam_to_header.py "$out/weights.h" "$@"
make TOOLCHAIN="$toolchain" BUILD_DIR="$out" PATCH_NAME=nam_a2 \
    SRC_CPP="$source internal/PatchCppWrapper.cpp" \
    INCLUDES="-Isource -Iexamples/nam_a2 -I$out"
