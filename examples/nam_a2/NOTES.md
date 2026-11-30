# NAM A2-Lite on the Endless: what was learned

Background for anyone changing `A2Lite.h` or the patch. The CPU figures were read off the pedal
(one unit, November 2026); see the top-level `CLAUDE.md` for the hardware facts behind them.

## Result

One A2-Lite model runs in mono at about 40 % CPU and sounds right. A2-Full is not feasible: it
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
  computed. An earlier version that only fetched old history for the long-dilation layers gained
  one or two points; the knock-on evictions are what matter.

## Why not float history

Float history needs no conversion on loading, which once made its arithmetic much cheaper: a
group of 18 multiply-accumulates costs about 29 cycles with float history, against 43 for half
floats loaded through a core register. With half floats loaded a word at a time the figure is
about 32 (inferred from the five points that change gained), so float now saves about three
cycles a group, roughly one point of CPU over the whole model.

Its cost is memory, which is twice the size and which this pedal reads slowly. With prefetching
on: float for every layer tripped the 85 % limit; float below dilation 101 measured 65 % when half
everywhere was 54 %; float below dilation 41 measured 47 % against 46 %, at a time when it was
still saving about four points of arithmetic there. Float history has not been measured since
the word-at-a-time change, but on these figures it would now be about four points worse on the
short-dilation layers alone.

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
