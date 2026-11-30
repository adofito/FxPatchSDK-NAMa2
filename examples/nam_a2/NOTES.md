# NAM A2-Lite on the Endless: what was learned

Background for anyone changing `A2Lite.h` or the patch. The CPU figures were read off the pedal
(one unit, November 2026); see the top-level `CLAUDE.md` for the hardware facts behind them.

## Result

One A2-Lite model runs in mono and sounds right: at 59 % CPU with float history, which is the
patch's default, or at 40 % with half-float history. A2-Full is not feasible: it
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
| Half floats moved a word at a time, and the inner loop kept free of interruptions | 40 % |
| Arithmetic alone (every dilation forced to 1, no prefetch) | 42 % |

That last row was measured at the 54 % stage. Measured again after the later steps: the patch as
it runs 40 %, without prefetching 46 %, arithmetic alone 35 %, arithmetic alone with the prefetch
requests still issued 35 %. So memory costs 11 points without prefetching and 5 with it, and the
requests themselves cost nothing measurable. `Diagnostic.cpp` is set up to repeat this.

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
  diagnostic as 47 % against 45 %, twice each, and as 41 % against 40 % after the word-at-a-time
  change. Reading it back from the ring is no longer an option in the code.
- **Half floats go to and from memory a word at a time.** The obvious code loads 16 bits into a
  core register, moves that to the FPU and converts it. On this processor the move alone costs
  about three cycles, so a value cost four, 468 times per sample. Loading a 32-bit word (two
  halves) straight into an FPU register and converting each half in place costs one cycle per
  value. A column is six bytes, so tiles alternate between starting on a word and in the middle
  of one; rings have an even number of columns and all dilations are odd, which makes that
  alternation fixed from tap to tap, and the kernel takes taps in pairs so that no tap has to
  test its alignment. Word loads must be aligned or the pedal faults; `test/qemu/run.sh` counts
  misaligned reads and checks the output is bit-identical to the plain code.
- **Nothing may interrupt a group's multiply-accumulates.** Three things did, found by reading
  the compiled kernel: loaded words kept for a later group (the compiler ran out of registers and
  spilled accumulators), the next group's loads hoisted in among the multiplies (stopped by a
  memory barrier at the start of each group), and the prefetcher's rarely taken slow path being a
  function call (which made the compiler shuffle accumulators round it on every tap; it is now
  inlined). After a change to the kernel, disassemble it and look at the runs of `vfma`.
- **Prefetching** covers everything the next two layers will touch, one cache line per tap
  computed in a half-float layer and two per tap in a float layer. An earlier version that only fetched old history for the long-dilation layers gained
  one or two points; the knock-on evictions are what matter.

## Half floats or floats: the price of exactness

Which layers store their history as half floats is a build option of the patch
(`NAM_HALF_FROM_DILATION`): layers with at least that dilation use half floats, the rest floats.
Measured on the pedal, with the error each adds against a double-precision reference on one
capture:

| Half floats for | CPU load | Error added |
|---|---|---|
| Every layer | 40 % | -85 dB |
| Dilation 41 and up (9 layers) | 45 % | -89 dB |
| Dilation 101 and up (6 layers) | 49 % | -90 dB |
| Dilation 239 only (3 layers) | 55 % | -95 dB |
| No layer: floats everywhere (the default) | 60 % | none |

Float history works; it costs 20 points, and the cost is set by the pedal's memory. Splitting the
60 % the same way as the 40 %: real dilations with and without prefetching measure 60 % and 68 %,
dilations of 1 (arithmetic and writing only) without and with prefetching 42 % and 36 %. So
writing float history costs nothing once prefetched, and reading old history costs 24 points, of
which prefetching hides 2. How the reads are requested matters little: with 1, 2, 3 and 4
cache lines prefetched per tap the load was 61 %, 59 %, 64 % and 67 %, and with the prefetcher
allowed 2, 4, 8 layers ahead or any distance it was 61 %, 60 %, 60 % and 60 %. Two lines per tap
is a real gain, though a small one: it measured better again in a second build, and with the
count fixed at compile time (two for float layers, one for half-float layers) floats everywhere
run at 59 % and half floats everywhere still at 40 %. The table above was measured before that
change, at one line per tap; its mixed rows have not been measured again. In those builds the
count was chosen at run time, and the one-line setting issued a second request for the same
line: that redundant request alone cost about 3 points (63 % against 60 %). The memory delivers
a line every 186 cycles and the long-dilation layers need more lines than fit in the time their
arithmetic takes; with half floats the same lines take half as long, which is why prefetching
hides half of that cost there (11 points down to 5).

Each value of a long-dilation layer's history is read five times, at five different moments, and
has left the cache by each. Rearranging the convolution to read each value once (a transposed
form, or a cascade of delay lines) turns five reads into five reads with write-back, which is
more traffic. So the bytes can only be cut by storing fewer of them.

Arithmetic slightly favours floats, which need no conversion: a group of 18 multiply-accumulates
costs about 29 cycles with float history against 32 or 33 with half floats loaded a word at a
time (43 when they went through a core register).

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
- Other block sizes. Weights and each layer's recent history are re-fetched once per block, so
  short blocks cost more: in one build sized for 132 (`-DA2LITE_MAX_BLOCK=132`, block chosen with
  `setBlockLimit`), blocks of 24, 48, 96 and 132 samples measured 47 %, 41 %, 41 % and 41 %. From
  48 up there is nothing to gain, and 48 needs the least stack and memory. In separate builds, 132
  against 48 measured 41 % against 40 % as the patch runs, 46 % against 46 % without prefetching
  and 37 % against 35 % for arithmetic alone. Where the remaining 5 points of memory cost go is
  not explained.
- Weights in fast memory. Copying the layers' weights (7.5 KB) onto the stack at the start of
  every call and reading them from there: 39 % against 39 %, twice each. Neither the copy nor the
  weights' usual place costs anything measurable, so the weights stay in the cache from call to
  call; what memory still costs is in the history. (The option was removed again.) That run used
  11 KB of stack without visible harm, but the stack has no detectable end (see `CLAUDE.md`), so
  it is not evidence that so much is safe.
  With float history the weights do get pushed out of the cache, because one pass through the
  layers then touches about 52 KB against about 30 KB with half floats. The same experiment with
  floats everywhere measured 59 % against 60 % with prefetching and 65 % against 68 % without,
  and in two later builds, with two lines prefetched per tap, 57 % against 59 % both times. So
  for float history the stack copy is worth about 2 points, at the price of 7.5 KB of a stack of
  unknown size. `Diagnostic.cpp` can still measure it (`stackWeights`); the patch does not do
  it.
- Rearranging the history for cache locality: not tried, because it cannot reduce the traffic.
  Each tap is already a sequential stream that uses every byte of every line it fetches. Storing
  columns one dilation apart next to each other moves the same bytes. A stored value is read
  five times, a dilation apart, with more than the cache's worth of other data in between; the
  form that reads it once needs five running sums written back, which is more. Counted from the
  layout, a block of 48 fetches about 30 lines a sample with floats and 10 to 15 with half
  floats. Blocks of 18 to 24 would make a float pass fit in the cache, but then the dilation-41
  taps become cold streams of their own, for about 26 lines a sample plus the overhead of short
  blocks.
- Changing the tile size to suit the cache line: not tried, because it cannot help. A stream
  advances 6 bytes a sample whatever the tile size, so it needs the same lines either way, and a
  tile of 8 needs 35 FPU registers.
- Staggering loads between the multiply-accumulates, so that each load would issue alongside
  arithmetic: slower. Measured in isolation with `examples/MicroBench.cpp`, 18
  multiply-accumulates with their loads grouped first cost 1.6 cycles each for float history and
  2.4 for half; staggered they cost 2.5 and 3.3.

## Checking changes

`test/host_test.cpp` compares the engine with `test/make_reference.py`, an independent NumPy
implementation written from the published architecture. The usage is at the top of the C++ file.
The reference was checked against the NeuralAmpModelerCore source by reading it, not by running
the official engine, so a shared misreading of the architecture would not be caught; what does
confirm it is that the patch sounds like an amp on the pedal.

`test/qemu/run.sh capture.nam` builds the engine for the Cortex-M7 and runs it in QEMU. It checks
that the ARM-only code paths give the same output as the plain ones and that nothing faults. QEMU
does not model timing.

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
