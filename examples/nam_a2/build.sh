#!/bin/sh
# Builds the NAM A2-Lite patch for one capture.
#
# Usage: examples/nam_a2/build.sh capture.nam [toolchain-prefix]
# Run from the repository root. The patch is written to build/nam_a2/.
# Set PATCH_SOURCE=Diagnostic.cpp to build the memory and CPU diagnostic instead of the patch.
set -e

if [ $# -lt 1 ]; then
    echo "usage: $0 capture.nam [toolchain-prefix]" >&2
    exit 1
fi
capture=$1
toolchain=${2:-/opt/arm-gnu-toolchain/bin/arm-none-eabi-}
out=build/nam_a2
source=examples/nam_a2/${PATCH_SOURCE:-PatchImpl.cpp}

mkdir -p "$out"
python3 examples/nam_a2/tools/nam_to_header.py "$capture" "$out/weights.h"
make TOOLCHAIN="$toolchain" BUILD_DIR="$out" PATCH_NAME=nam_a2 \
    SRC_CPP="$source internal/PatchCppWrapper.cpp" \
    INCLUDES="-Isource -Iexamples/nam_a2 -I$out"
