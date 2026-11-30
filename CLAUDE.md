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
- Nothing can be timed on the desktop. Check logic on the desktop where possible (see
  `examples/nam_a2/test/`), and check ARM-only code in QEMU, which emulates a Cortex-M7 but not
  its timing (see `examples/nam_a2/test/qemu/`). Then have the user load the patch and report
  what they see and hear.

## Measured on the pedal

- **CPU:** Cortex-M7 at 720 MHz, 48 kHz audio, so 15,000 cycles per sample. The chip is an NXP
  i.MX RT1050 (`examples/ChipProbe.cpp`, `examples/ModelProbe.cpp`), not an STM32 and not an
  RT1060; its clock registers confirm 720 MHz, above the 600 MHz it is rated for.
- **Block size:** `processAudio` gets 128 samples per call.
- **Privilege:** patches run privileged. The CPU cycle counter (DWT `CYCCNT` at `0xE0001004`) can
  be switched on and read; see `examples/CpuProbe.cpp` for the three register writes.
- **Overload locks the pedal.** Somewhere above 85 to 90 % CPU the audio stops, the controls go
  dead and the pedal has to be unplugged. Anything experimental should time each call and switch
  itself off above 85 % (the "safety trip" in the examples).
- **Memory is slow.** The patch image, its data and the working buffer are all in external RAM at
  `0x80000000`, reached through the data cache. Reading a cache line that is not in the cache
  costs about 186 cycles, as much as roughly 100 multiplies.
- **There is no spare on-chip RAM to be found from a patch.** The chip's on-chip RAM is 512 KB
  in sixteen 32 KB banks that the firmware assigns (`examples/BankProbe.cpp`): eleven are ITCM
  (352 KB at address 0, for code), four are DTCM (the 128 KB at `0x20000000`) and one is OCRAM
  (32 KB at `0x20200000`, holding 18 KB of the firmware's data). None is unassigned. How much
  of the ITCM the firmware's code fills is not known. The OCRAM is fast: a cache line arrives from that
  bank in 12 cycles (`examples/OcramTimeProbe.cpp`). The same probe read 89 for external RAM
  where the others read 176 to 186; the difference is not explained. The 480 KB of addresses after
  that one bank, which read as zero without faulting (`examples/RamMapProbe.cpp`), have no
  memory behind them on this chip. Nothing has been written there.
- **Caches**, as the processor reports them (`examples/CacheProbe.cpp`): the data cache is 32 KB
  with 32-byte lines and 4 ways, so 1,024 lines in 256 sets; the instruction cache is 32 KB with
  32-byte lines and 2 ways. Both are switched on. The core is a Cortex-M7 revision r1p1.
- **Prefetch works.** A `__builtin_prefetch` (PLD) issued a few hundred cycles ahead hides about
  90 % of a miss.
- **The stack is fast, and of unknown size.** `processAudio` runs inside an interrupt handler, on
  the main stack, which starts at the top of a 128 KB block of on-chip RAM at `0x20000000` (the
  chip's DTCM, tightly coupled data memory); about
  1.6 KB is already in use above the call (`examples/StackProbe.cpp`). The firmware does not fill
  its stack with a pattern and nothing below it is protected, so the stack has no detectable
  end: all 126 KB below the stack pointer hold data, with no run of zeros longer than 4.6 KB.
  Using too much would overwrite whatever lies below without necessarily crashing. The NAM
  patch uses about 3.3 KB and has run for hours; one experiment used 11 KB without visible harm,
  which shows only that nothing noticed. Do not rely on more than a few KB.
- **Overload locks the pedal because the audio runs in an interrupt:** nothing of lower priority,
  including the controls, gets to run.
- **Floating point:** set flush-to-zero in FPSCR during the audio call. Half floats (`__fp16`)
  convert in hardware. A 64-bit `vldr d` load assembles and runs with the SDK's flags.
- **Check the compiled code.** The compiler readily undoes a careful ordering: it hoists loads
  into the arithmetic, and spills or shuffles registers around any function call in a loop. Read
  the disassembly of an inner loop after changing it.

## Instruction timing, measured on the pedal

Measured with `examples/MicroBench.cpp`, which times a sequence in a loop at two lengths and
divides the difference, so loop overhead cancels; the shortest time over a second is used. All
data was zero and in the cache. Registers: 18 accumulators, 6 values, 3 weights.

| Sequence | Cycles |
|---|---|
| 18 `vfma`, each into a different register | 1.0 per `vfma` |
| 9 `vldr` (6 values, 3 weights), then 18 `vfma` | 1.6 per `vfma` |
| The same 9 `vldr`, each placed after a `vfma` that does not use it | 2.5 per `vfma` |
| 6 x (`ldrh`, `vmov s,r`, `vcvtb`), 3 `vldr`, then 18 `vfma` | 2.4 per `vfma` |
| The same loads, moves and conversions spread between the 18 `vfma` | 3.3 per `vfma` |
| `vfma` followed by an unrelated `vmov s,r` | 4.0 per pair |
| `ldrh`, `vmov s,r`, `vcvtb` (a half float through a core register) | 4.0 per value |
| `vldr` of a 32-bit word, then `vcvtb` and `vcvtt` of its two halves | 1.0 per value |

Measured earlier with other probes:

| What | Cycles |
|---|---|
| Reading a cache line that is not in the cache | 186 |
| The same, followed by about 48 dependent `vfma` | 626 |
| The same, with the line prefetched (PLD) four iterations ahead | 458 |
| One step of a chain of `vfma`, each using the previous result as a multiplicand | about 9 |

What follows from these:

- Independent multiply-accumulates run one per cycle; the FPU does one arithmetic operation per
  cycle, never two.
- A load placed among multiply-accumulates stalls. Keep each group of loads together, ahead of
  the arithmetic that uses it. Interleaving was slower in every arrangement tried.
- A move from a core register to an FPU register (`vmov s,r`) costs about three cycles. Keep it
  out of inner loops. In particular, load half floats as 32-bit words straight into an FPU
  register and convert there: one cycle per value against four. A `vldr` needs a word-aligned
  address, or the processor faults.
- A prefetch hides about 90 % of a cache miss when there is arithmetic to do meanwhile.
- https://www.quinapalus.com/cm7cycles.html has measured rules for the Cortex-M7 (taken on an
  STM32H730). Its rule that a load can issue alongside floating-point arithmetic did not hold
  for `vfma` here; its other figures were not re-measured.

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
a knob divided into zones, or the footswitch, to choose which measurement is shown.
`examples/CpuProbe.cpp`, `examples/MicroBench.cpp`, `examples/CacheProbe.cpp`,
`examples/StackProbe.cpp`, `examples/ChipProbe.cpp`, `examples/ModelProbe.cpp`, `examples/BankProbe.cpp`, `examples/RamProbe.cpp`,
`examples/RamMapProbe.cpp`, `examples/OcramTimeProbe.cpp` and `examples/nam_a2/Diagnostic.cpp` do this. Coarse colour bands were too ambiguous to be useful.
Keep a probe to ten values at most: counting which value is showing becomes confusing beyond
that. Say which colours to expect for a multi-digit value, because a digit is easily dropped
(60 was first reported as 6, and 480 as 48).
