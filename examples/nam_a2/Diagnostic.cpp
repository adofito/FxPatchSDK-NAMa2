// CPU diagnostic for the NAM A2-Lite engine on the Endless.
//
// The right knob selects one of four measurements, from fully left to fully right. The LED shows
// the measurement number as long magenta flashes, then the result: one green flash per hundred,
// one blue flash per ten, one yellow flash per unit. Dim white is the gap between flashes, and
// steady dim white means the measurement is still being taken.
//
//   1. Real dilations, prefetching two layers ahead: the engine as a patch runs it.
//   2. Real dilations, no prefetching. The difference from 1 is what prefetching saves.
//   3. Every dilation set to 1, no prefetching: the history that is read then stays in the cache,
//      but every layer still writes through the whole of its ring. So this is arithmetic plus
//      the cost of writing history. The sound is meaningless.
//   4. Every dilation set to 1, prefetching on. The sound is meaningless.
//
// All four read out the CPU load in %. kStorage below chooses which layers store history as half
// floats: 1 for all of them, a2lite::kNoHalf for none. The difference between 1 and 3 is what
// reading old history costs. To compare something else, change kSetups; the block limit compares
// block sizes (build with -DA2LITE_MAX_BLOCK=132 for limits above 48), and stackWeights
// reads the weights from a copy made on the stack every call (7.5 KB more stack).
//
// Measured: half floats everywhere 40, 46, 35, 35; floats everywhere 60, 68, 42, 36, with one
// cache line prefetched per tap. With two lines per tap for float history, as now: floats 59,
// and 57 with the weights on the stack; half floats 40 either way.
//
// Left knob: input gain, -20 dB to +20 dB. Middle knob: output level, -30 dB to +10 dB.
// Footswitch: bypass on/off; also clears a safety trip (solid red LED).

#include "Patch.h"

#include "A2Lite.h"
#include "Captures.h"

#include <cmath>

namespace
{
constexpr int kModes = 4;

// CPU cycles available per sample: 720 MHz / 48 kHz.
constexpr float kCyclesPerSample = 15000.0f;
constexpr float kTripLoad = 0.85f;

constexpr int kSettleSamples = a2lite::kPrewarmSamples + 1024;

struct EngineSetup
{
    int halfFromDilation; // layers with at least this dilation store history as half floats
    int prefetchLead;
    int dilationOverride; // 0 for the model's own dilations
    int blockLimit;       // samples per pass through the layers
    bool stackWeights;    // copy the weights onto the stack every call and read them from there
};
constexpr int kStorage = 1;
constexpr int kEngineModes = 4;
constexpr EngineSetup kSetups[kEngineModes] = {
    { kStorage, 2, 0, a2lite::kMaxBlock, false },
    { kStorage, 0, 0, a2lite::kMaxBlock, false },
    { kStorage, 0, 1, a2lite::kMaxBlock, false },
    { kStorage, 2, 1, a2lite::kMaxBlock, false },
};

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

constexpr uint32_t kDemcr = 0xE000EDFC;
constexpr uint32_t kDwtCtrl = 0xE0001000;
constexpr uint32_t kDwtCyccnt = 0xE0001004;
constexpr uint32_t kDwtLar = 0xE0001FB0;

float decibelsToGain(float decibels)
{
    return std::exp2(decibels * (1.0f / 6.0206f));
}
} // namespace

class PatchImpl : public Patch
{
  public:
    void setWorkingBuffer(std::span<float, kWorkingBufferSize> buffer) override
    {
        stateMemory = buffer.data();
        applySetup();
    }

    void init() override { engine.loadWeights(kCaptureTable.weights[0]); }

    void processAudio(std::span<float> audioBufferLeft, std::span<float> audioBufferRight) override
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
        const int mode = requestedMode;
        if (mode != activeMode)
        {
            activeMode = mode;
            applySetup();
            // Nothing to show until the new measurement has been taken.
            result = -1;
            windowSamples = 0;
            windowWork = 0.0f;
        }

        if (stateMemory != nullptr && !tripped && !bypassed && mode < kEngineModes)
        {
            if (kSetups[mode].stackWeights)
            {
                runEngineStackWeights(audioBufferLeft, audioBufferRight, samples);
            }
            else
            {
                runEngine(audioBufferLeft, audioBufferRight, samples);
            }
        }
        time += static_cast<uint32_t>(samples);

        writeFpscr(savedFpscr);
        updateStatistics(reg(kDwtCyccnt) - start, samples);
    }

    ParameterMetadata getParameterMetadata(int /* paramIdx */) override
    {
        return ParameterMetadata{ 0.0f, 1.0f, 0.5f };
    }

    void setParamValue(int idx, float value) override
    {
        if (idx == static_cast<int>(endless::ParamId::kParamLeft))
        {
            inputGain = decibelsToGain((value - 0.5f) * 40.0f);
        }
        else if (idx == static_cast<int>(endless::ParamId::kParamMid))
        {
            outputGain = decibelsToGain(value * 40.0f - 30.0f);
        }
        else if (idx == static_cast<int>(endless::ParamId::kParamRight))
        {
            const int zone = static_cast<int>(value * kModes);
            requestedMode = zone < 0 ? 0 : (zone >= kModes ? kModes - 1 : zone);
        }
    }

    void handleAction(int idx) override
    {
        if (tripped)
        {
            tripped = false;
        }
        else if (idx == static_cast<int>(endless::ActionId::kLeftFootSwitchPress))
        {
            bypassed = !bypassed;
        }
    }

    Color getStateLedColor() override
    {
        if (tripped)
        {
            return Color::kRed;
        }
        if (result < 0)
        {
            readoutMode = -1;
            return Color::kDimWhite;
        }

        // Timeline in slots: 4 per mode flash (3 on, 1 off), 1 gap, then for hundreds, tens and
        // units: 2 per flash followed by a gap of 3.
        constexpr uint32_t kSlotSamples = kSampleRate * 3 / 10;
        uint32_t slot = (time - readoutStart) / kSlotSamples;
        const uint32_t digits = static_cast<uint32_t>(readoutValue / 100 + (readoutValue / 10) % 10 +
                                                      readoutValue % 10);
        const uint32_t length = 4u * static_cast<uint32_t>(readoutMode + 1) + 10u + 2u * digits;
        if (readoutMode < 0 || slot >= length || activeMode != readoutMode)
        {
            // Start a new readout, latching the value so it cannot change half way through.
            readoutValue = result > 999 ? 999 : result;
            readoutMode = activeMode;
            readoutStart = time;
            slot = 0;
        }
        const uint32_t markerSlots = 4u * static_cast<uint32_t>(readoutMode + 1);
        const uint32_t counts[3] = { static_cast<uint32_t>(readoutValue / 100),
                                     static_cast<uint32_t>((readoutValue / 10) % 10),
                                     static_cast<uint32_t>(readoutValue % 10) };
        const Color colors[3] = { Color::kLightGreen, Color::kBlue, Color::kLightYellow };

        if (slot < markerSlots)
        {
            return (slot & 3u) != 3u ? Color::kMagenta : Color::kDimWhite;
        }
        slot -= markerSlots + 1u;
        for (int d = 0; d < 3; ++d)
        {
            if (slot < 2u * counts[d])
            {
                return (slot & 1u) == 0 ? colors[d] : Color::kDimWhite;
            }
            if (slot < 2u * counts[d] + 3u)
            {
                return Color::kDimWhite;
            }
            slot -= 2u * counts[d] + 3u;
        }
        return Color::kDimWhite;
    }

  private:
    void applySetup()
    {
        if (stateMemory == nullptr || activeMode >= kEngineModes)
        {
            return;
        }
        const EngineSetup& setup = kSetups[activeMode];
        engine.setState(stateMemory, setup.halfFromDilation);
        engine.setPrefetch(setup.prefetchLead);
        engine.setDilationOverride(setup.dilationOverride);
        engine.setBlockLimit(setup.blockLimit);
        settle = kSettleSamples;
    }

    // The same, with the layers' weights copied onto the stack (7.5 KB) and read from there.
    [[gnu::noinline]] void runEngineStackWeights(std::span<float> left, std::span<float> right,
                                                 int samples)
    {
        float copy[a2lite::Engine::kLayerWeightCount];
        const float* source = engine.layerWeightData();
        for (int i = 0; i < a2lite::Engine::kLayerWeightCount; ++i)
        {
            copy[i] = source[i];
        }
        engine.setWeightSource(copy);
        runEngine(left, right, samples);
        engine.setWeightSource(nullptr);
    }

    [[gnu::noinline]] void runEngine(std::span<float> left, std::span<float> right, int samples)
    {
        float mono[a2lite::kMaxBlock];
        int done = 0;
        while (done < samples)
        {
            const int n = samples - done < a2lite::kMaxBlock ? samples - done : a2lite::kMaxBlock;
            for (int i = 0; i < n; ++i)
            {
                mono[i] = 0.5f * inputGain * (left[done + i] + right[done + i]);
            }
            engine.process(mono, mono, n);
            for (int i = 0; i < n; ++i)
            {
                float y = settle > 0 ? 0.0f : outputGain * mono[i];
                if (settle > 0)
                {
                    --settle;
                }
                y = y > 1.0f ? 1.0f : (y < -1.0f ? -1.0f : y);
                left[done + i] = y;
                right[done + i] = y;
            }
            done += n;
        }
    }

    void updateStatistics(uint32_t workCycles, int samples)
    {
        const float work = static_cast<float>(workCycles);
        const float budget = static_cast<float>(samples) * kCyclesPerSample;
        if (work > kTripLoad * budget)
        {
            tripped = true;
        }
        windowWork += work;
        windowSamples += samples;

        // Publish roughly once per second.
        if (windowSamples >= kSampleRate)
        {
            if (activeMode < kEngineModes)
            {
                result = static_cast<int>(
                  100.0f * windowWork / (static_cast<float>(windowSamples) * kCyclesPerSample) +
                  0.5f);
            }
            else
            {
                result = samples;
            }
            windowSamples = 0;
            windowWork = 0.0f;
        }
    }

    a2lite::Engine engine;
    float* stateMemory = nullptr;
    int activeMode = 0;
    int requestedMode = 0;
    int settle = 0;

    float inputGain = 1.0f;
    float outputGain = 1.0f;
    bool bypassed = false;
    bool tripped = false;
    bool counterEnabled = false;
    uint32_t time = 0;

    int windowSamples = 0;
    float windowWork = 0.0f;
    int result = -1;

    uint32_t readoutStart = 0;
    int readoutValue = 0;
    int readoutMode = -1;
};

static PatchImpl patch;

Patch* Patch::getInstance()
{
    return &patch;
}
