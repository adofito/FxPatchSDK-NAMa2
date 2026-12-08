// Neural Amp Modeler A2-Lite patch for the Endless, stereo-output variant (Dec 8 2026):
// identical to PatchImpl.cpp except that the left output is copied to the right output, so
// the same mono amp signal plays on both sides. The input is still the left input only.
//
// Original header follows.
//
//
// Runs an A2-Lite capture on the left input and sends it to the left output. The patch is
// strictly mono: the right channel is neither read nor written, so it passes through unchanged.
// Up to eight captures are built in (see build.sh and Captures.h), and the footswitch steps
// through them. A patch with no captures, such as the template for the web page in docs/,
// passes the signal through unchanged and shows a steady dim white LED.
//
// Controls
//   Left knob   : input gain, -20 dB to +20 dB (centre is 0 dB)
//   Middle knob : tone, a tilt EQ around 700 Hz. Centre is flat; left is darker (bass up 6 dB,
//                 treble down 6 dB) and right is brighter (the opposite)
//   Right knob  : output level, -30 dB to +10 dB
//   Footswitch  : next capture. The output dips to silence for about 150 ms while the model's
//                 history refills with the new capture.
//
// Captures are brought to the same loudness, using the loudness figure in each file's metadata,
// so that switching does not change the volume. A capture without that figure is left as it is.
//
// LED: shows which capture is selected, by colour and by count. After a pause in dim white, it
// blinks once for the first capture, twice for the second, and so on, with every blink in that
// capture's colour: blue, magenta, yellow, green, cyan, beige, then the same colours again.
//
// The engine is fastest on multiples of six samples, and the firmware's block (128 samples) is
// not one. Input that does not fill a group of six is carried over to the next call, which
// delays the model's output by a constant five samples (0.1 ms).
//
// Safety trip: if a block ever uses more than 85 % of its time budget the model is switched off
// and the LED turns red, because an overloaded patch locks the pedal up until it is unplugged.
// The dry signal passes while tripped; press the footswitch to switch the model back on.

#include "Patch.h"

#include "A2Lite.h"
#include "Captures.h"

#include <cmath>

namespace
{
// Which layers store their history as half floats: those with at least this dilation. The
// default is none (a2lite::kNoHalf): float history everywhere, which loses no precision and
// measured 59 % CPU on the pedal. Half floats save CPU at the price of a small rounding error:
// 239 gives about 55 %, 101 gives 49 %, 41 gives 45 %, and 1 (half floats everywhere) 40 %.
// Set NAM_HALF_FROM_DILATION when building to choose.
#if !defined(NAM_HALF_FROM_DILATION)
#define NAM_HALF_FROM_DILATION a2lite::kNoHalf
#endif
constexpr int kHalfFromDilation = NAM_HALF_FROM_DILATION;
// Prefetching two layers ahead is the best setting measured (see Diagnostic.cpp).
constexpr int kPrefetchLead = 2;

// LED colour of each capture; captures beyond the list reuse the colours from the start.
constexpr Patch::Color kCaptureColors[] = {
    Patch::Color::kBlue,       Patch::Color::kMagenta, Patch::Color::kLightYellow,
    Patch::Color::kLightGreen, Patch::Color::kDimCyan, Patch::Color::kBeige,
};
constexpr int kCaptureColorCount = sizeof(kCaptureColors) / sizeof(kCaptureColors[0]);

// CPU cycles available per sample: 720 MHz / 48 kHz.
constexpr float kCyclesPerSample = 15000.0f;
constexpr float kTripLoad = 0.85f;

// Samples of muted output after start-up or a change of capture, while the model's history
// fills with values that belong to the current capture.
constexpr int kSettleSamples = a2lite::kPrewarmSamples;

// Tilt EQ: the signal is split at the pivot by a one-pole low-pass, and the two halves are given
// opposite gains. The coefficient is 1 - exp(-2 pi 700 / 48000).
constexpr float kTiltCoefficient = 0.087557f;
constexpr float kTiltRangeDb = 6.0f;

// Knob values arrive at most once per call and would otherwise change the gains in audible
// steps. Each gain instead moves towards its target by this fraction of the remaining distance
// per sample, which is a time constant of 10 ms: 1 - exp(-1 / (0.010 * 48000)).
constexpr float kGainSmoothing = 0.002081f;

// The model's output lags its input by this many samples; see the note at the top.
constexpr int kLatency = a2lite::kTile - 1;

// Loudness that every capture is brought to, in dB, and the most a capture is corrected by in
// either direction, in case a file's figure is wrong.
constexpr float kTargetLoudnessDb = -22.0f;
constexpr float kMaxLoudnessCorrectionDb = 12.0f;

// Step per sample of the fade to and from silence around a mute (about 5 ms in total).
constexpr float kFadeStep = 1.0f / 256.0f;

inline uint32_t readFpscr()
{
    uint32_t value;
    __asm__ volatile("vmrs %0, fpscr" : "=r"(value));
    return value;
}

inline void writeFpscr(uint32_t value)
{
    __asm__ volatile("vmsr fpscr, %0" : : "r"(value));
}

inline volatile uint32_t& reg(uint32_t address)
{
    return *reinterpret_cast<volatile uint32_t*>(address);
}

// Debug registers of the CPU cycle counter, used for the safety trip.
constexpr uint32_t kDemcr = 0xE000EDFC;
constexpr uint32_t kDwtCtrl = 0xE0001000;
constexpr uint32_t kDwtCyccnt = 0xE0001004;
constexpr uint32_t kDwtLar = 0xE0001FB0;

float decibelsToGain(float decibels)
{
    return std::exp2(decibels * (1.0f / 6.0206f));
}

// Gain that brings a capture to the target loudness.
float captureGain(int capture)
{
    const float loudness = kCaptureTable.loudnessDb[capture];
    if (loudness == kNoLoudness)
    {
        return 1.0f;
    }
    float correction = kTargetLoudnessDb - loudness;
    correction = correction > kMaxLoudnessCorrectionDb ? kMaxLoudnessCorrectionDb : correction;
    correction = correction < -kMaxLoudnessCorrectionDb ? -kMaxLoudnessCorrectionDb : correction;
    return decibelsToGain(correction);
}
} // namespace

class PatchImpl : public Patch
{
  public:
    void setWorkingBuffer(std::span<float, kWorkingBufferSize> buffer) override
    {
        engine.setState(buffer.data(), kHalfFromDilation);
        engine.setPrefetch(kPrefetchLead);
        settle = kSettleSamples;
        engineReady = true;
    }

    void init() override
    {
        if (captureCount() > 0)
        {
            engine.loadWeights(kCaptureTable.weights[activeCapture]);
            levelMatch = captureGain(activeCapture);
        }
    }

    void processAudio(std::span<float> audioBufferLeft,
                      std::span<float> audioBufferRight) override
    {
        if (!counterEnabled)
        {
            reg(kDemcr) = reg(kDemcr) | (1u << 24);
            reg(kDwtLar) = 0xC5ACCE55u;
            reg(kDwtCtrl) = reg(kDwtCtrl) | 1u;
            counterEnabled = true;
        }
        const uint32_t start = reg(kDwtCyccnt);

        // Flush denormals to zero for the duration of the call: they are slow on the M7 FPU.
        const uint32_t savedFpscr = readFpscr();
        writeFpscr(savedFpscr | (1u << 24));

        const int samples = static_cast<int>(audioBufferLeft.size());

        // A change of capture waits until the output has faded to silence, then swaps the weights.
        // The history still holds values computed with the old weights, so the output stays
        // muted until it has been replaced.
        if (requestedCapture != activeCapture && fade <= 0.0f)
        {
            activeCapture = requestedCapture;
            engine.loadWeights(kCaptureTable.weights[activeCapture]);
            // The output is silent here, so the level correction can change in one step.
            levelMatch = captureGain(activeCapture);
            settle = kSettleSamples;
        }

        if (engineReady && !tripped && captureCount() > 0)
        {
            float block[a2lite::kMaxBlock];
            int consumed = 0;
            int emitted = 0;
            while (consumed < samples)
            {
                // Gather the input carried over from the last pass plus new input.
                int have = carriedCount;
                for (int i = 0; i < have; ++i)
                {
                    block[i] = carried[i];
                }
                const int room = a2lite::kMaxBlock - have;
                const int take = samples - consumed < room ? samples - consumed : room;
                for (int i = 0; i < take; ++i)
                {
                    inputGain += kGainSmoothing * (inputGainTarget - inputGain);
                    block[have + i] = inputGain * audioBufferLeft[consumed + i];
                }
                consumed += take;
                have += take;

                // Run the whole groups of six, and carry the rest over.
                const int whole = have - have % a2lite::kTile;
                carriedCount = have - whole;
                for (int i = 0; i < carriedCount; ++i)
                {
                    carried[i] = block[whole + i];
                }
                if (whole > 0)
                {
                    engine.process(block, block, whole);
                }
                for (int i = 0; i < whole; ++i)
                {
                    pending[pendingCount++] = block[i];
                }

                // Write out what is ready, but never past the input that has been read, since
                // the output replaces the input in the same buffers.
                const int ready = consumed - emitted < pendingCount ? consumed - emitted
                                                                    : pendingCount;
                for (int i = 0; i < ready; ++i)
                {
                    tiltLow += kTiltCoefficient * (pending[i] - tiltLow);
                    const float tiltHigh = pending[i] - tiltLow;
                    outputGain += kGainSmoothing * (outputGainTarget - outputGain);
                    tiltLowGain += kGainSmoothing * (tiltLowGainTarget - tiltLowGain);
                    tiltHighGain += kGainSmoothing * (tiltHighGainTarget - tiltHighGain);
                    float wet = outputGain * levelMatch *
                                (tiltLowGain * tiltLow + tiltHighGain * tiltHigh);
                    wet = wet > 1.0f ? 1.0f : (wet < -1.0f ? -1.0f : wet);

                    // Fade to silence while settling or while a change of capture is waiting.
                    const bool mute = settle > 0 || requestedCapture != activeCapture;
                    if (settle > 0)
                    {
                        --settle;
                    }
                    if (mute)
                    {
                        fade = fade - kFadeStep < 0.0f ? 0.0f : fade - kFadeStep;
                    }
                    else
                    {
                        fade = fade + kFadeStep > 1.0f ? 1.0f : fade + kFadeStep;
                    }
                    audioBufferLeft[emitted] = fade * wet;
                    ++emitted;
                }
                pendingCount -= ready;
                for (int i = 0; i < pendingCount; ++i)
                {
                    pending[i] = pending[ready + i];
                }
            }
        }

        // Stereo output: the right side gets exactly what the left side carries (the amp, or
        // the dry guitar while tripped), so both outputs play the same mono signal.
        const int stereoSamples = static_cast<int>(audioBufferRight.size()) < samples
                                    ? static_cast<int>(audioBufferRight.size())
                                    : samples;
        for (int i = 0; i < stereoSamples; ++i)
        {
            audioBufferRight[i] = audioBufferLeft[i];
        }

        writeFpscr(savedFpscr);

        const float work = static_cast<float>(reg(kDwtCyccnt) - start);
        if (work > kTripLoad * static_cast<float>(samples) * kCyclesPerSample)
        {
            tripped = true;
        }

        time += static_cast<uint32_t>(samples);
    }

    ParameterMetadata getParameterMetadata(int /* paramIdx */) override
    {
        // All three knobs start at their centre: 0 dB gain, flat tone, -10 dB level.
        return ParameterMetadata{ 0.0f, 1.0f, 0.5f };
    }

    void setParamValue(int idx, float value) override
    {
        if (idx == static_cast<int>(endless::ParamId::kParamLeft))
        {
            inputGainTarget = decibelsToGain((value - 0.5f) * 40.0f);
        }
        else if (idx == static_cast<int>(endless::ParamId::kParamMid))
        {
            // -6 dB to +6 dB of tilt. At the centre both gains are 1, and the two halves add
            // back up to the unfiltered signal.
            const float tilt = (value - 0.5f) * 2.0f * kTiltRangeDb;
            tiltHighGainTarget = decibelsToGain(tilt);
            tiltLowGainTarget = decibelsToGain(-tilt);
        }
        else if (idx == static_cast<int>(endless::ParamId::kParamRight))
        {
            outputGainTarget = decibelsToGain(value * 40.0f - 30.0f);
        }
    }

    void handleAction(int idx) override
    {
        if (idx != static_cast<int>(endless::ActionId::kLeftFootSwitchPress))
        {
            return;
        }
        if (tripped)
        {
            tripped = false;
        }
        else
        {
            const int count = captureCount();
            requestedCapture = count > 0 ? (requestedCapture + 1) % count : 0;
        }
    }

    Color getStateLedColor() override
    {
        if (tripped)
        {
            return Color::kRed;
        }

        if (captureCount() == 0)
        {
            return Color::kDimWhite;
        }

        // Timeline in slots of 0.3 s: for each blink one slot of colour and one of dim white,
        // then a pause of four more slots of dim white that marks the start of the next count.
        constexpr uint32_t kSlotSamples = kSampleRate * 3 / 10;
        constexpr uint32_t kPauseSlots = 4;
        const int capture = requestedCapture;
        uint32_t slot = (time - readoutStart) / kSlotSamples;
        const uint32_t blinkSlots = 2u * static_cast<uint32_t>(readoutCapture + 1);
        if (slot >= blinkSlots + kPauseSlots || capture != readoutCapture)
        {
            // Start a new count. A change of capture restarts it, so that the new capture shows
            // at once.
            readoutCapture = capture;
            readoutStart = time;
            slot = 0;
        }
        if (slot < 2u * static_cast<uint32_t>(readoutCapture + 1) && (slot & 1u) == 0)
        {
            return kCaptureColors[readoutCapture % kCaptureColorCount];
        }
        return Color::kDimWhite;
    }

  private:
    a2lite::Engine engine;
    bool engineReady = false;
    int settle = 0;

    // Gains set by the knobs, and the smoothed values that are applied to the signal.
    float inputGainTarget = 1.0f;
    float outputGainTarget = decibelsToGain(-10.0f);
    float tiltLowGainTarget = 1.0f;
    float tiltHighGainTarget = 1.0f;
    float inputGain = 1.0f;
    float outputGain = decibelsToGain(-10.0f);
    float tiltLowGain = 1.0f;
    float tiltHighGain = 1.0f;
    float tiltLow = 0.0f;
    float fade = 0.0f;
    // Gain that brings the active capture to the common loudness.
    float levelMatch = 1.0f;

    // Input not yet run through the model (fewer than six samples).
    float carried[a2lite::kTile] = {};
    int carriedCount = 0;
    // Model output not yet written out. It starts with kLatency samples of silence, and the
    // carried input plus the pending output always add up to kLatency once a call is finished.
    float pending[a2lite::kMaxBlock + 2 * a2lite::kTile] = {};
    int pendingCount = kLatency;

    // The capture whose weights are loaded, and the one the footswitch has asked for.
    int activeCapture = 0;
    int requestedCapture = 0;
    bool tripped = false;
    bool counterEnabled = false;

    // Sample counter, and the LED's blink count: when it started and for which capture.
    uint32_t time = 0;
    uint32_t readoutStart = 0;
    int readoutCapture = 0;
};

static PatchImpl patch;

Patch* Patch::getInstance()
{
    return &patch;
}
