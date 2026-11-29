// CPU budget probe for the Endless (version 3: memory comparison).
//
// Runs a synthetic load with the same shape as NAM A2-Lite inference (3 channels, the 23 A2 layer
// shapes, ~110 KB of history per model) on the mono sum of the input, while passing the dry
// signal through. The weights are random, so the network output is meaningless; it is mixed in
// at -80 dB only so the work cannot be optimised away. One A2-Lite model is 23 layers.
//
// The footswitch steps through three modes that do the same arithmetic on different memory:
//   Mode 1 : real A2 dilations, history stored as 32-bit floats (what version 2 measured)
//   Mode 2 : all dilations set to 1, so the history that is read always stays in the data cache
//   Mode 3 : real A2 dilations, history stored as 16-bit half floats (half the memory traffic)
//
// Controls
//   Left knob  : number of layers, 0 (fully left) to 46 (fully right)
//   Right knob : what the LED reads out, in three zones from left to right:
//                  1. number of layers   2. average CPU load in %   3. peak CPU load in %
//   Footswitch : next mode; also clears a safety trip
//
// The LED reads out the mode and a two-digit number in a loop:
//   one, two or three long magenta flashes for the mode, then one blue flash per ten, then one
//   yellow flash per unit. Example: mode 2 showing 37 is 2 magenta, 3 blue, 7 yellow. Dim white
//   is the gap between flashes.
//
// Safety trip: if a block uses more than 85 % of its time budget the load is switched off and
// the LED turns solid red. Press the footswitch or turn the left knob fully left to clear it.
// The load figures assume the 720 MHz core clock measured with version 1 of this probe.

#include "Patch.h"

namespace
{
constexpr int kChannels = 3;
constexpr int kLayersPerModel = 23;
constexpr int kMaxModels = 2;
constexpr int kMaxLayers = kLayersPerModel * kMaxModels;

// A2 layer shapes.
constexpr uint8_t kKernel[kLayersPerModel] = { 6, 6, 6, 6, 6, 6, 6, 6, 6,  6, 6, 6,
                                               6, 6, 15, 15, 6, 6, 6, 6, 6, 6, 6 };
constexpr uint8_t kDilation[kLayersPerModel] = { 1, 3,   7,   17, 41, 101, 239, 1,  3,  7,  17, 41,
                                                 101, 239, 1, 13, 1,  3,   7,   17, 41, 101, 239 };

// Per layer: K*C*C conv weights, C conv biases, C input-mixin weights, C*C 1x1 weights, C 1x1
// biases.
constexpr int layerWeightCount(int kernel)
{
    return kernel * kChannels * kChannels + 3 * kChannels + kChannels * kChannels;
}

constexpr int modelWeightCount()
{
    int total = 0;
    for (int i = 0; i < kLayersPerModel; ++i)
    {
        total += layerWeightCount(kKernel[i]);
    }
    return total;
}

constexpr int kModelWeights = modelWeightCount();

// The left knob sweeps from 0 to this many layers (two models).
constexpr int kKnobMaxLayers = 46;

constexpr int kModes = 3;

// CPU cycles available per sample: 720 MHz / 48 kHz.
constexpr float kCyclesPerSample = 15000.0f;

// A block that uses more than this fraction of its time budget switches the load off, so the
// pedal cannot lock up.
constexpr float kTripLoad = 0.85f;

// History of one layer: a power-of-two number of columns of kChannels values each.
template <typename T>
struct Ring
{
    T* data;
    uint32_t mask;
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

// One layer: dilated conv over the history ring, input mixin, LeakyReLU, residual 1x1.
template <int K, typename T>
inline void layerForward(const float* w, const Ring<T>& ring, uint32_t t, uint32_t dilation,
                         float x, float* h, float* headSum)
{
    T* current = ring.data + (t & ring.mask) * kChannels;
    current[0] = static_cast<T>(h[0]);
    current[1] = static_cast<T>(h[1]);
    current[2] = static_cast<T>(h[2]);

    const float* bias = w + K * 9;
    float z0 = bias[0];
    float z1 = bias[1];
    float z2 = bias[2];
    for (int k = 0; k < K; ++k)
    {
        const uint32_t lookback = static_cast<uint32_t>(K - 1 - k) * dilation;
        const T* p = ring.data + ((t - lookback) & ring.mask) * kChannels;
        const float* wk = w + k * 9;
        const float p0 = p[0];
        const float p1 = p[1];
        const float p2 = p[2];
        z0 += wk[0] * p0 + wk[1] * p1 + wk[2] * p2;
        z1 += wk[3] * p0 + wk[4] * p1 + wk[5] * p2;
        z2 += wk[6] * p0 + wk[7] * p1 + wk[8] * p2;
    }

    const float* mixin = bias + 3;
    z0 += mixin[0] * x;
    z1 += mixin[1] * x;
    z2 += mixin[2] * x;

    z0 = z0 >= 0.0f ? z0 : 0.01f * z0;
    z1 = z1 >= 0.0f ? z1 : 0.01f * z1;
    z2 = z2 >= 0.0f ? z2 : 0.01f * z2;

    headSum[0] += z0;
    headSum[1] += z1;
    headSum[2] += z2;

    const float* l = mixin + 3;
    const float* lb = l + 9;
    h[0] += lb[0] + l[0] * z0 + l[1] * z1 + l[2] * z2;
    h[1] += lb[1] + l[3] * z0 + l[4] * z1 + l[5] * z2;
    h[2] += lb[2] + l[6] * z0 + l[7] * z1 + l[8] * z2;
}
} // namespace

class PatchImpl : public Patch
{
  public:
    void setWorkingBuffer(std::span<float, kWorkingBufferSize> buffer) override
    {
        // Float rings first, then the half-float rings packed after them.
        float* next = buffer.data();
        for (int i = 0; i < kMaxLayers; ++i)
        {
            const uint32_t columns = ringColumns(i);
            rings[i].data = next;
            rings[i].mask = columns - 1;
            for (uint32_t j = 0; j < columns * kChannels; ++j)
            {
                next[j] = 0.0f;
            }
            next += columns * kChannels;
        }
        __fp16* nextHalf = reinterpret_cast<__fp16*>(next);
        for (int i = 0; i < kMaxLayers; ++i)
        {
            const uint32_t columns = ringColumns(i);
            halfRings[i].data = nextHalf;
            halfRings[i].mask = columns - 1;
            for (uint32_t j = 0; j < columns * kChannels; ++j)
            {
                nextHalf[j] = 0.0f;
            }
            nextHalf += columns * kChannels;
        }
        ringsReady = true;
    }

    void init() override
    {
        // Small pseudo-random weights. The network is feed-forward, so it cannot become unstable.
        uint32_t seed = 0x12345678u;
        for (int i = 0; i < kModelWeights; ++i)
        {
            seed = seed * 1664525u + 1013904223u;
            const float unit = static_cast<float>(seed >> 8) * (1.0f / 16777216.0f);
            weights[i] = (unit - 0.5f) * 0.1f;
        }
        int offset = 0;
        for (int i = 0; i < kLayersPerModel; ++i)
        {
            weightOffset[i] = offset;
            offset += layerWeightCount(kKernel[i]);
        }
    }

    void processAudio(std::span<float> audioBufferLeft, std::span<float> audioBufferRight) override
    {
        // Version 1 of the probe established that patches may use the cycle counter. Switch it on
        // here, as the firmware may not.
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
        const int layers = (ringsReady && !tripped) ? layerCount : 0;
        const int activeMode = mode;

        for (int n = 0; n < samples; ++n)
        {
            const float inL = audioBufferLeft[n];
            const float inR = audioBufferRight[n];
            const float x = 0.5f * (inL + inR);

            float h[kChannels] = { x, x, x };
            float headSum[kChannels] = { 0.0f, 0.0f, 0.0f };
            for (int i = 0; i < layers; ++i)
            {
                const int spec = i % kLayersPerModel;
                if (spec == 0)
                {
                    h[0] = x;
                    h[1] = x;
                    h[2] = x;
                }
                const float* w = weights + weightOffset[spec];
                const uint32_t dilation = activeMode == 1 ? 1u : kDilation[spec];
                if (activeMode == 2)
                {
                    if (kKernel[spec] == 6)
                    {
                        layerForward<6>(w, halfRings[i], time, dilation, x, h, headSum);
                    }
                    else
                    {
                        layerForward<15>(w, halfRings[i], time, dilation, x, h, headSum);
                    }
                }
                else if (kKernel[spec] == 6)
                {
                    layerForward<6>(w, rings[i], time, dilation, x, h, headSum);
                }
                else
                {
                    layerForward<15>(w, rings[i], time, dilation, x, h, headSum);
                }
            }
            ++time;

            const float y = 1.0e-4f * (headSum[0] + headSum[1] + headSum[2]);
            audioBufferLeft[n] = inL + y;
            audioBufferRight[n] = inR + y;
        }

        writeFpscr(savedFpscr);
        updateStatistics(reg(kDwtCyccnt) - start, samples);
    }

    ParameterMetadata getParameterMetadata(int /* paramIdx */) override
    {
        return ParameterMetadata{ 0.0f, 1.0f, 0.0f };
    }

    void setParamValue(int idx, float value) override
    {
        if (idx == static_cast<int>(endless::ParamId::kParamLeft))
        {
            const int count = static_cast<int>(value * kKnobMaxLayers + 0.5f);
            layerCount = count < 0 ? 0 : (count > kKnobMaxLayers ? kKnobMaxLayers : count);
            if (layerCount == 0)
            {
                tripped = false;
            }
        }
        else if (idx == static_cast<int>(endless::ParamId::kParamRight))
        {
            const int zone = static_cast<int>(value * 3.0f);
            displayZone = zone < 0 ? 0 : (zone > 2 ? 2 : zone);
        }
    }

    void handleAction(int idx) override
    {
        if (idx == static_cast<int>(endless::ActionId::kLeftFootSwitchPress))
        {
            mode = (mode + 1) % kModes;
        }
        tripped = false;
    }

    Color getStateLedColor() override
    {
        if (tripped)
        {
            return Color::kRed;
        }

        // Timeline in slots: 4 per mode flash (3 on, 1 off), 1 gap, 2 per ten, 3 gap, 2 per unit,
        // 3 gap.
        constexpr uint32_t kSlotSamples = kSampleRate * 3 / 10;
        uint32_t slot = (time - readoutStart) / kSlotSamples;
        const uint32_t length = 4u * static_cast<uint32_t>(readoutMode + 1) + 7u +
                                2u * static_cast<uint32_t>(readoutValue / 10 + readoutValue % 10);
        if (slot >= length || displayZone != readoutZone || mode != readoutMode)
        {
            // Start a new readout, latching the value so it cannot change half way through.
            const int value = displayZone == 0   ? layerCount
                              : displayZone == 1 ? averageLoadPercent
                                                 : peakLoadPercent;
            readoutValue = value < 0 ? 0 : (value > 99 ? 99 : value);
            readoutZone = displayZone;
            readoutMode = mode;
            readoutStart = time;
            slot = 0;
        }
        const uint32_t markerSlots = 4u * static_cast<uint32_t>(readoutMode + 1);
        const uint32_t tensSlots = 2u * static_cast<uint32_t>(readoutValue / 10);
        const uint32_t unitsSlots = 2u * static_cast<uint32_t>(readoutValue % 10);

        if (slot < markerSlots)
        {
            return (slot & 3u) != 3u ? Color::kMagenta : Color::kDimWhite;
        }
        slot -= markerSlots + 1u;
        if (slot < tensSlots)
        {
            return (slot & 1u) == 0 ? Color::kBlue : Color::kDimWhite;
        }
        slot -= tensSlots + 3u;
        if (slot < unitsSlots)
        {
            return (slot & 1u) == 0 ? Color::kLightYellow : Color::kDimWhite;
        }
        return Color::kDimWhite;
    }

  private:
    static uint32_t ringColumns(int layer)
    {
        const int spec = layer % kLayersPerModel;
        const uint32_t needed = (kKernel[spec] - 1u) * kDilation[spec] + 1u;
        uint32_t columns = 8;
        while (columns < needed)
        {
            columns *= 2;
        }
        return columns;
    }

    void updateStatistics(uint32_t workCycles, int samples)
    {
        const float work = static_cast<float>(workCycles);
        const float budget = static_cast<float>(samples) * kCyclesPerSample;
        if (work > kTripLoad * budget)
        {
            tripped = true;
        }

        const float load = work / budget;
        if (load > windowPeakLoad)
        {
            windowPeakLoad = load;
        }
        windowWork += work;
        windowSamples += samples;

        // Publish roughly once per second.
        if (windowSamples >= kSampleRate)
        {
            averageLoadPercent = static_cast<int>(
              100.0f * windowWork / (static_cast<float>(windowSamples) * kCyclesPerSample) + 0.5f);
            peakLoadPercent = static_cast<int>(100.0f * windowPeakLoad + 0.5f);
            windowSamples = 0;
            windowWork = 0.0f;
            windowPeakLoad = 0.0f;
        }
    }

    float weights[kModelWeights] = {};
    int weightOffset[kLayersPerModel] = {};
    Ring<float> rings[kMaxLayers] = {};
    Ring<__fp16> halfRings[kMaxLayers] = {};
    bool ringsReady = false;
    uint32_t time = 0;

    int layerCount = 0;
    int mode = 0;
    int displayZone = 0;
    bool tripped = false;
    bool counterEnabled = false;

    int windowSamples = 0;
    float windowWork = 0.0f;
    float windowPeakLoad = 0.0f;
    int averageLoadPercent = 0;
    int peakLoadPercent = 0;

    uint32_t readoutStart = 0;
    int readoutValue = 0;
    int readoutZone = 0;
    int readoutMode = 0;
};

static PatchImpl patch;

Patch* Patch::getInstance()
{
    return &patch;
}
