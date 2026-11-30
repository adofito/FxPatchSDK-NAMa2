#!/bin/sh
# Checks the ARM build of the engine in an emulator.
#
# Usage: examples/nam_a2/test/qemu/run.sh capture.nam
# Run from the repository root. Needs qemu-system-arm and the ARM toolchain (TOOLCHAIN, as for
# build.sh). It builds engine_check.cpp for the Cortex-M7 twice, with half floats moved a word at
# a time and with the plain code, runs both in QEMU and compares what they print. QEMU does not
# model timing; this checks results only. EXTRA_FLAGS adds compiler options to both builds, for
# example EXTRA_FLAGS=-DA2LITE_MAX_BLOCK=132.
set -e

if [ $# -ne 1 ]; then
    echo "usage: $0 capture.nam" >&2
    exit 1
fi
toolchain=${TOOLCHAIN:-/opt/arm-gnu-toolchain/bin/arm-none-eabi-}
here=examples/nam_a2/test/qemu
out=build/qemu
flags="-mcpu=cortex-m7 -mthumb -mfloat-abi=hard -mfpu=fpv5-sp-d16 -mfp16-format=ieee -O3
       -fsingle-precision-constant -fno-exceptions -fno-rtti -ffunction-sections -Wall -Wextra
       $EXTRA_FLAGS"

rm -rf "$out"
mkdir -p "$out"
python3 examples/nam_a2/tools/nam_to_captures.py "$out/captures.cpp" "$1"
"${toolchain}gcc" -mcpu=cortex-m7 -mthumb -mfloat-abi=hard -mfpu=fpv5-sp-d16 -O1 -c "$here/start.c" -o "$out/start.o"
"${toolchain}g++" $flags -std=c++20 -Iexamples/nam_a2 -c "$out/captures.cpp" -o "$out/captures.o"

build_and_run() {
    name=$1
    shift
    "${toolchain}g++" $flags -std=c++20 -Iexamples/nam_a2 "$@" -c "$here/engine_check.cpp" -o "$out/$name.o"
    "${toolchain}g++" $flags -nostartfiles -T "$here/link.ld" "$out/start.o" "$out/captures.o" "$out/$name.o" \
        -lc -lgcc -o "$out/$name.elf" 2>/dev/null
    timeout 300 qemu-system-arm -M mps2-an500 -nographic -monitor none -serial none \
        -semihosting-config enable=on,target=native -kernel "$out/$name.elf" > "$out/$name.txt" 2>&1
}

build_and_run paired -DA2LITE_CHECK_ALIGNMENT
build_and_run plain -DA2LITE_PAIRED_HALVES=0

echo "word-at-a-time half floats:"
sed 's/^/  /' "$out/paired.txt"
echo "plain half floats:"
sed 's/^/  /' "$out/plain.txt"

if grep -q FAULT "$out/paired.txt" "$out/plain.txt"; then
    echo "FAIL: a build faulted"
    exit 1
fi
if ! grep -q "misaligned word reads: 00000000" "$out/paired.txt"; then
    echo "FAIL: misaligned word reads"
    exit 1
fi
if [ "$(grep hash "$out/paired.txt")" != "$(grep hash "$out/plain.txt")" ]; then
    echo "FAIL: the two builds differ"
    exit 1
fi
echo "PASS: both builds give the same output, with no misaligned reads"
