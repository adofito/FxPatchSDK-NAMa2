# Polyend Endless patch SDK: working notes

Notes for writing patches for the Endless pedal with this SDK. Everything under "Measured on the
pedal" was measured on one unit in November 2026 with the probes in `examples/`; the firmware
version was not recorded. Detailed notes on the Neural Amp Modeler patch are in
[examples/nam_a2/NOTES.md](examples/nam_a2/NOTES.md).

## Build and deploy

- The SDK builds whatever is in `source/`. To build something else without touching `source/`,
  override the Makefile variables on the command line:
  `make TOOLCHAIN=<prefix> BUILD_DIR=build/<name> PATCH_NAME=<name> SRC_CPP="<file>.cpp internal/PatchCppWrapper.cpp" INCLUDES=-Isource`.
  `examples/nam_a2/build.sh` is an example.
- `INCLUDES` is passed to the C files too, so do not put `-include some_cpp_header.h` in it.
- The flags include `-Werror -Wextra -Wdouble-promotion -fno-builtin -fsingle-precision-constant`,
  and there is no heap. `__builtin_*` functions still expand inline.
- Deploy by copying the `.endl` file to the pedal's `ENDLESS` USB drive and running `sync`. The
  pedal takes the file and clears the drive, so an empty drive is normal. Find the mount point
  with `findmnt -rn -S LABEL=ENDLESS -o TARGET`; mount with
  `udisksctl mount -b /dev/disk/by-label/ENDLESS` if needed.
- Nothing can be run or timed on the desktop. Check logic on the desktop where possible (see
  `examples/nam_a2/test/`), then have the user load the patch and report what they see and hear.

## Measured on the pedal

- **CPU:** Cortex-M7 at 720 MHz, 48 kHz audio, so 15,000 cycles per sample.
- **Block size:** `processAudio` gets 128 samples per call.
- **Privilege:** patches run privileged. The CPU cycle counter (DWT `CYCCNT` at `0xE0001004`) can
  be switched on and read; see `examples/CpuProbe.cpp` for the three register writes.
- **Overload locks the pedal.** Somewhere above 85 to 90 % CPU the audio stops, the controls go
  dead and the pedal has to be unplugged. Anything experimental should time each call and switch
  itself off above 85 % (the "safety trip" in the examples).
- **Memory is slow.** The patch image, its data and the working buffer are all in external RAM at
  `0x80000000`, reached through the data cache (assumed 32 KB; not measured). Reading a cache
  line that is not in the cache costs about 186 cycles, as much as roughly 100 multiplies.
- **Prefetch works.** A `__builtin_prefetch` (PLD) issued a few hundred cycles ahead hides about
  90 % of a miss.
- **The stack is fast.** It is in on-chip RAM (address `0x200xxxxx`). About 3 KB of stack use in
  the audio call works; the limit is unknown.
- **Floating point:** a multiply-accumulate that depends on the previous one takes about 9 cycles;
  independent ones overlap. A load placed after a multiply-accumulate stalls behind it, so group
  loads ahead of the arithmetic. Half floats (`__fp16`) convert in hardware. Set flush-to-zero in
  FPSCR during the audio call. A 64-bit `vldr d` load assembles and runs with the SDK's flags.

## Behaviour of the controls

- **Knobs:** the firmware reports a knob only when it moves; there is no way to read one. At
  power-up the patch runs on the defaults it reports until each knob is touched.
- **Knob updates arrive at most once per call.** Applying them directly to a gain is audible as
  crackling while the knob turns; smooth gains over about 10 ms.
- **Footswitch:** the press event works. The hold event has not been tested, including whether a
  hold also sends a press. The pedal has its own hardware bypass.
- **LED:** it cannot be switched off; use dim white as "off". Blue, magenta, yellow, dim white
  and red are known to look distinct. Colour names in `Patch.h` do not always match what the
  pedal shows.

## Getting numbers out of the pedal

There is no debug output. What worked: measure in the patch, and read the result out on the LED
as counted flashes (for example a marker flash, then one flash per ten, then one per unit), with
a knob divided into zones to choose which measurement is shown. `examples/CpuProbe.cpp` and
`examples/nam_a2/Diagnostic.cpp` do this. Coarse colour bands were too ambiguous to be useful.
