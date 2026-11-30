#!/bin/sh
# Builds the NAM A2-Lite patch for up to eight captures.
#
# Usage: examples/nam_a2/build.sh capture.nam [another.nam ...]
#        examples/nam_a2/build.sh --template
# Run from the repository root. The patch is written to build/nam_a2/. With several captures,
# the footswitch steps through them in the order given.
#
# --template builds the patch with no captures and copies it to docs/nam_a2_template.endl, the
# file that the web page in docs/ fills with captures. Rebuild it whenever the patch changes.
#
# Environment:
#   TOOLCHAIN     toolchain prefix (default /opt/arm-gnu-toolchain/bin/arm-none-eabi-)
#   PATCH_SOURCE  set to Diagnostic.cpp to build the CPU diagnostic instead of the patch
set -e

if [ $# -lt 1 ]; then
    echo "usage: $0 capture.nam [another.nam ...]" >&2
    echo "       $0 --template" >&2
    exit 1
fi
template=no
if [ "$1" = "--template" ]; then
    template=yes
    shift
    if [ $# -ne 0 ]; then
        echo "error: --template takes no captures" >&2
        exit 1
    fi
fi
toolchain=${TOOLCHAIN:-/opt/arm-gnu-toolchain/bin/arm-none-eabi-}
out=build/nam_a2
source=examples/nam_a2/${PATCH_SOURCE:-PatchImpl.cpp}

# Start clean: the Makefile does not track headers, and each build adds a new time-stamped file.
rm -rf "$out"
mkdir -p "$out"
python3 examples/nam_a2/tools/nam_to_captures.py "$out/captures.cpp" "$@"
make TOOLCHAIN="$toolchain" BUILD_DIR="$out" PATCH_NAME=nam_a2 \
    SRC_CPP="$source $out/captures.cpp internal/PatchCppWrapper.cpp" \
    INCLUDES="-Isource -Iexamples/nam_a2"

if [ "$template" = yes ]; then
    mkdir -p docs
    cp "$out"/nam_a2_*.endl docs/nam_a2_template.endl
    echo "template written to docs/nam_a2_template.endl"
fi
