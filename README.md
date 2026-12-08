Neural Amp Modeler A2 for the Polyend Endless
============

This is a fork of Polyend's FxPatch SDK that adds a patch running
[Neural Amp Modeler](https://www.neuralampmodeler.com/) (NAM) captures on the
[Polyend Endless](https://polyend.com/endless/) pedal. It turns the Endless into an amp modeller:
you make a patch from one or more `.nam` capture files, copy it to the pedal, and step through
the captures with the footswitch.

**The quickest way to make a patch is the online tool:
[xavier-andrade.github.io/FxPatchSDK-NAMa2](https://xavier-andrade.github.io/FxPatchSDK-NAMa2/).**
Choose your captures, download the patch and copy it to the pedal. Nothing needs installing.

The patch runs the **A2-Lite** model of the NAM A2 architecture. One model uses about 60 % of the
pedal's CPU. The larger A2-Full model needs about seven times the arithmetic and does not fit.

This is an unofficial project and is not affiliated with Polyend, TONE3000 or the NAM authors.

## What the patch does

The patch is mono. It reads the left input, runs it through the selected capture and writes the
left output. The right channel is neither read nor written.

| Control | Function |
|---|---|
| Left knob | Input gain, -20 dB to +20 dB. Centre is 0 dB. Drives the model harder or softer, like the level going into an amp. |
| Middle knob | Tone: a tilt EQ around 700 Hz. Centre is flat. To the left is darker (up to 6 dB more bass and 6 dB less treble), to the right is brighter. |
| Right knob | Output level, -30 dB to +10 dB. |
| Footswitch | Selects the next capture, wrapping round after the last. |

- **LED.** It shows the selected capture by colour and by count. After a pause in dim white it
  blinks once for the first capture, twice for the second, and so on, each capture in its own
  colour: blue, magenta, yellow, green, cyan, beige, then the same colours again.
- **Switching captures.** The output dips to silence for about 140 ms while the model fills up
  with the new capture, then fades back in.
- **Level matching.** Captures are brought to the same loudness, using the loudness figure stored
  in each `.nam` file, so that switching does not change the volume. A file without that figure
  is left as it is.
- **Bypass.** The patch has none of its own; use the pedal's bypass.
- **Latency.** The patch adds five samples (0.1 ms).

Things to know:

- **Knobs at power-up.** The pedal only tells a patch about a knob when it moves. Until you touch
  a knob after power-up, the patch uses its centre position, whatever the knob's real position.
  This is how the firmware works and the patch cannot avoid it.
- **Red LED.** If the patch ever takes more than 85 % of the available processing time, it
  switches the model off, passes the dry signal and turns the LED solid red. This is a safeguard:
  an overloaded patch locks the pedal up until it is unplugged. Press the footswitch to switch
  the model back on. It has not triggered in normal use.

## Making a patch from your captures

The pedal cannot load `.nam` files itself, so the captures are put into the patch. To change
captures you make a new patch. A patch holds up to eight.

### In a browser

The online tool at
[xavier-andrade.github.io/FxPatchSDK-NAMa2](https://xavier-andrade.github.io/FxPatchSDK-NAMa2/)
does this without installing anything: choose your `.nam` files, put them in order, and download
the patch. It runs entirely in the browser, on a phone or a computer, and your files are not
uploaded anywhere.

The tool is the page in [docs/](docs/), published with GitHub Pages. It works by filling the
captures into a prebuilt patch, `docs/nam_a2_template.endl`. To use it offline, download the
`docs/` folder and open `index.html`; opened from a file, the page will ask you to point it at
`nam_a2_template.endl`.

### From the command line

You need:

- the [GNU Arm Embedded Toolchain](https://developer.arm.com/Tools%20and%20Software/GNU%20Toolchain),
- `make`,
- Python 3 (no extra packages).

From the root of the repository, list the captures in the order you want the footswitch to step
through them:

```
TOOLCHAIN=/usr/bin/arm-none-eabi- examples/nam_a2/build.sh clean.nam driven.nam
```

`TOOLCHAIN` is the path and prefix of your toolchain's programs; it defaults to
`/opt/arm-gnu-toolchain/bin/arm-none-eabi-`. The patch is written to `build/nam_a2/` as a file
ending in `.endl`.

If you change the patch's code, rebuild the template that the web page uses with
`examples/nam_a2/build.sh --template`, and check the page still agrees with the build script:
`node examples/nam_a2/test/web_test.js build/nam_a2/nam_a2_*.endl first.nam second.nam` after
building with the same captures.

### Stereo variants

Two more patches play on both outputs. Both still listen to the left input only, and both are
built the same way, with `PATCH_SOURCE` naming the patch:

- **Stereo** (`PatchImplStereo.cpp`): exactly `PatchImpl.cpp`, with the left output copied to
  the right at the end of each block, so the amp plays on both sides. Same controls and LED.
  ```
  PATCH_SOURCE=PatchImplStereo.cpp examples/nam_a2/build.sh clean.nam driven.nam
  ```
- **Stereo FX** (`PatchImplStereoFX.cpp`): the first capture only, with half-float history, then
  a light stereo stage. The footswitch steps through Wide (blue: a delayed, high-passed copy
  added to one side and subtracted from the other, so it cancels when summed to mono), Chorus
  (magenta), Room (light yellow: a small feedback delay network) and Wide + Room (light green).
  The middle knob sets how much stereo; fully left is plain mono. Red LED: safety trip at 85 %
  of the time budget, dry guitar on both sides; press the footswitch to try again.
  ```
  PATCH_SOURCE=PatchImplStereoFX.cpp examples/nam_a2/build.sh capture.nam
  ```

Both have been played on an Endless with the Artisan 30 capture and work. The shared helper
`NamRunner.h` holds the six-sample block handling of `PatchImpl.cpp` and the cycle counter.

### Loading the patch

Connect the Endless with a USB cable and copy the `.endl` file to the `ENDLESS` drive. The pedal
takes the file and clears the drive.

Save the file on your computer or phone first and then copy it across. Do not download or save a
patch straight onto the `ENDLESS` drive: a browser writes a download in pieces, and the pedal
tries to load the file before it is complete, so loading is likely to fail.

### Which captures work

- The file must contain an **A2-Lite** model. Captures downloaded from
  [TONE3000](https://www.tone3000.com/) in A2 format contain both A2-Lite and A2-Full, and the
  build picks the Lite one. Older A1 captures do not work; the build stops and names the file.
- The patch has no cabinet simulation. Use captures of an amp **with** its cabinet ("amp + cab",
  or "full rig"), or the result will sound harsh.

### Captures and licences

No captures are included in this repository. Each capture has its own licence, chosen by whoever
made it and shown on its download page. Many allow you to use the file but not to pass it on.
Because a built patch contains the captures, only share a patch if the licence of every capture
in it allows redistribution, and give credit where the licence asks for it.

## How it works

The engine is in [examples/nam_a2/A2Lite.h](examples/nam_a2/A2Lite.h). It was written for this
pedal, whose difficulty is slow memory rather than slow arithmetic: the model's history does not
fit in the processor's data cache. The engine therefore prefetches what the next layers will
need, and its inner loop works on six samples at a time.
The measurements behind these choices, and what was tried and did not help, are in
[examples/nam_a2/NOTES.md](examples/nam_a2/NOTES.md).

The history is kept in full precision. As a build option (`NAM_HALF_FROM_DILATION`, see
[examples/nam_a2/PatchImpl.cpp](examples/nam_a2/PatchImpl.cpp)) it can be stored as 16-bit half
floats instead, which lowers the CPU load to about 40 % and adds an error of -78 dB or lower
against a double-precision reference on the captures tried.

Other files in `examples/nam_a2/`:

| File | Purpose |
|---|---|
| `PatchImpl.cpp` | The patch: controls, capture switching, LED. |
| `build.sh` | Builds a patch from `.nam` files. |
| `Captures.h` | The table of capture slots inside the patch, which the web page fills in. |
| `tools/nam_to_captures.py` | Converts the A2-Lite models of `.nam` files into that table. |
| `test/` | Desktop checks: the engine against an independent NumPy implementation, and the web page's generator against the build script. |
| `Diagnostic.cpp` | A patch that reads CPU load out on the LED, for tuning the engine. |

[CLAUDE.md](CLAUDE.md) records what was measured about the pedal itself (speed, memory, how the
controls behave), which is useful for writing any patch.

## Credits

- [Neural Amp Modeler](https://github.com/sdatkinson/neural-amp-modeler) by Steven Atkinson, and
  the A2 architecture developed with [TONE3000](https://www.tone3000.com/).
- The structure of the inner loop follows the generated kernels of
  [tone-3000/embedded](https://github.com/tone-3000/embedded) (MIT). No code from it is used.
- The FxPatch SDK by Polyend, described below.

FxPatch SDK (BETA)
============

The rest of this file is the README of the SDK this fork is built on.

This is a Software Development Kit for implementing your own effects for the [Polyend Endless](https://polyend.com/endless/) pedal, using hand-crafted code instead of the product's AI-agent capabilities.

Setup
----------

Except for your choice of standard tools (editor, IDE, and so on), you only need the [GNU Arm Embedded Toolchain](https://developer.arm.com/Tools%20and%20Software/GNU%20Toolchain) for your host. Refer to the toolchain site for installation instructions.

Develop
------------

The SDK contains an example implementation of a simple bitcrush effect in the [PatchImpl.cpp](source/PatchImpl.cpp) file.
You need to modify the implementation to create your effect.

When implementing your effect, keep in mind:
* Do not use heap/malloc/dynamic memory allocation. Keep data as members in your Patch implementation, or in the working buffer provided.
* If you hear artifacts or glitches on output, it's usually caused by one of the following:
  * Digital clipping of the signal: keep output values in the (-1.0f, 1.0f) range.
  * processAudio (or any other method of Patch) takes too much time and frames are dropped.

Build
------------
```
make TOOLCHAIN=/usr/bin/arm-none-eabi-
```
Or use your preferred tool to build the target binary from the C++ and C files in the `source` and `internal` directories, based on the process in the [Makefile](Makefile).

Deploy to device
----------

The process is the same as with agent-generated binaries. Connect the Endless to your host with a USB cable, then copy the resulting .bin file to the Endless drive.

For more details, refer to the Endless manual.

## License

This project is licensed under the MIT License - see the LICENSE file for details.
