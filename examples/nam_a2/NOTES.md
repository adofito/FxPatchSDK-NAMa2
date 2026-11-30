# NAM A2-Lite on the Endless: what was learned

Background for anyone changing `A2Lite.h` or the patch. The CPU figures were read off the pedal
(one unit, November 2026); see the top-level `CLAUDE.md` for the hardware facts behind them.

## Result

One A2-Lite model runs in mono at about 45 % CPU and sounds right. A2-Full is not feasible: it
needs about seven times the arithmetic (11,768 multiply-accumulates per sample against 1,728).

## The architecture, as implemented

- A2-Lite is a WaveNet with 3 channels and 23 layers, LeakyReLU(0.01) activations, and a 16-tap
  head over the sum of all layers' activations. 1,871 weights, 48 kHz.
- Kernel sizes: fourteen of 6, two of 15, seven of 6. Dilations: `1 3 7 17 41 101 239` twice,
  then `1 13` for the 15-tap layers, then `1 3 7 17 41 101 239` again.
- A `.nam` file for A2 is a `SlimmableContainer` holding two independent models, Lite (3
  channels) and Full (8 channels). `tools/nam_to_captures.py` extracts the Lite one and refuses
  anything that is not exactly this shape.
- Weight order in the file and the forward pass are documented in `A2Lite.h` (`loadWeights`,
  `layerBlock`) and mirrored in `test/make_reference.py`.

## Why the engine looks the way it does

The obstacle on this pedal is memory, not arithmetic. The model's history does not fit in the
data cache, a miss costs 186 cycles, and each fetch of old history evicts something else that is
needed soon.

| Step | CPU load |
|---|---|
| Plain per-sample loop, float history | over 85 % (trips) |
| History as half floats | 62 % |
| Kernel reworked into tiles of six samples | 54 % |
| Prefetching the next layers' weights, write area and history | 46 % |
| Newest tap read from the block's input instead of the ring | 45 % |
| Arithmetic alone (every dilation forced to 1, no prefetch) | 42 % |

- **Half-float history** halves the memory traffic. It costs accuracy of -78 dB or better against
  a double-precision reference on the captures tried, far below a capture's own modelling error.
  Weights stay 32-bit: they are only 7.5 KB.
- **Tiles of six samples:** 18 accumulators, 6 history values and 3 weights fit in the 32 FPU
  registers, each group of weights is loaded once for six samples, and no multiply-accumulate
  waits on the previous one. Loads are pinned ahead of the arithmetic with an empty `asm`, and
  the kernels are compiled with `no-schedule-insns2`. The structure follows the generated
  kernels of tone-3000/embedded (MIT); no code from it is used.
- **The newest tap** of each layer reads the block's input directly. Those values have just been
  stored in the ring as halves; reading the float copy saves 69 of the 468 load-and-convert steps
  per sample, and that tap is no longer rounded (about 1.5 to 2 dB less error). Measured in the
  diagnostic as 47 % against 45 %, twice each.
- **Prefetching** covers everything the next two layers will touch, one cache line per tap
  computed. An earlier version that only fetched old history for the long-dilation layers gained
  one or two points; the knock-on evictions are what matter.

## Tried and not worth repeating

- Float history everywhere: trips, with or without prefetching. Floats for dilations below 101
  with the early prefetcher: 65 %.
- Floats for dilations below 41 with the current prefetcher: 47 %, so about the same speed as
  half floats everywhere and slightly more accurate (-81 dB against -78 dB). Not adopted, since
  neither difference matters; it is available through `setState`'s threshold.
- Prefetching three, four or six layers ahead: no gain over two.
- Two cache lines per tap: slower (50 to 51 %). One line every second tap: slower (51 %).
- A more general per-tap prefetch step (a loop and a rate mask): cost two points. The step runs
  about 26 times per sample, so keep it to a few instructions.
- Carrying input over so the engine only sees multiples of six: no measurable gain. It is still
  in the patch because it guarantees the fast path for any block size; it adds 5 samples of delay.
- Loading two weights with one 64-bit load: no gain (47 %).

## Checking changes

`test/host_test.cpp` compares the engine with `test/make_reference.py`, an independent NumPy
implementation written from the published architecture. The usage is at the top of the C++ file.
The reference was checked against the NeuralAmpModelerCore source by reading it, not by running
the official engine, so a shared misreading of the architecture would not be caught; what does
confirm it is that the patch sounds like an amp on the pedal.

For anything that affects speed, build `Diagnostic.cpp` (`PATCH_SOURCE=Diagnostic.cpp
examples/nam_a2/build.sh capture.nam`), put the variants on its right-knob zones and read the
loads off the LED. Predictions of small gains were wrong more often than right; measure.

## The capture table and the web page

Captures live in a fixed table of eight slots (`Captures.h`), defined in a generated source file
of its own so that the compiler cannot fold its contents into the code. A patch built with no
captures is therefore a template: `docs/nam_patch.js` finds the table in the `.endl` file by its
magic string and writes the count, loudness figures and weights into it. There is no checksum in
the patch file to update. `test/web_test.js` checks that the page's output is byte-for-byte what
`build.sh` produces for the same captures; keep it passing, and rebuild the template with
`build.sh --template` whenever the patch's code changes. The table costs 60 KB in every patch.

## Not done

- **Cabinet impulse response.** Unmeasured estimate for direct convolution: about 10 % CPU for
  512 taps, 17 to 21 % for 1024, too much for 2048. Longer ones would need FFT convolution, whose
  cost on this memory is unknown. Captures that include the cabinet avoid the question.
- **Stereo.** Two models would be about 92 % and would not run.
- **Capture switching without a dip.** Switching mutes for about 140 ms while the history
  refills; a crossfade would need two models running at once.
