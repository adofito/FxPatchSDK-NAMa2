// NAM amp + stereo effects for the Endless: one A2-Lite amp, made stereo afterwards.
// Doce Songs, Dec 2026, on Xavier Andrade's FxPatchSDK-NAMa2 engine (MIT).
//
// The amp runs once, in mono, from the left input (half-float history: about 40 % CPU as
// measured by the engine's author). Its output then goes through a cheap stereo stage chosen
// with the footswitch:
//   Wide   (blue)         : a delayed, high-passed copy added to one side and subtracted from the
//                           other. Sounds wide in stereo and cancels exactly when summed to mono.
//   Chorus (magenta)      : two slowly moving short delays, one per side, in opposite phase.
//   Room   (light yellow) : a small stereo room (feedback delay network), different on each side.
//   Wide + Room (light green)
// Knobs: Left = Gain (-20 to +20 dB), Middle = Space (how much of the stereo effect; fully left
// is plain mono), Right = Level (-30 to +10 dB).
// Footswitch press: next stereo mode. LED red = safety trip (the patch went over 85 % of its time
// budget, so it passes the dry guitar on both sides); press to switch the amp back on.
// Only the first capture of the patch's capture table is used.

#include "Patch.h"

#include "Captures.h"
#include "NamRunner.h"

#include <cmath>

namespace
{
#if !defined(NAM_HALF_FROM_DILATION)
#define NAM_HALF_FROM_DILATION 1
#endif
constexpr int kHalfFromDilation = NAM_HALF_FROM_DILATION;
constexpr float kCyclesPerSample = 15000.0f; // 720 MHz / 48 kHz
constexpr float kTripLoad = 0.85f;
constexpr int kMaxIo = 256;
constexpr float kSr = 48000.0f;
constexpr float kTwoPi = 6.2831853f;
constexpr float kSmooth = 0.002081f; // 10 ms
constexpr float kFadeStep = 1.0f / 256.0f;
constexpr float kTargetLoudnessDb = -22.0f;

float dbToGain(float db)
{
    return std::exp2(db * (1.0f / 6.0206f));
}

float captureGain(int capture)
{
    const float loudness = kCaptureTable.loudnessDb[capture];
    if (loudness == kNoLoudness)
        return 1.0f;
    float c = kTargetLoudnessDb - loudness;
    c = c > 12.0f ? 12.0f : (c < -12.0f ? -12.0f : c);
    return dbToGain(c);
}

inline float clip1(float x)
{
    return x > 1.0f ? 1.0f : (x < -1.0f ? -1.0f : x);
}

// Power-of-two delay line.
template <int N>
struct Delay
{
    static_assert((N & (N - 1)) == 0);
    float buf[N] = {};
    int w = 0;
    void push(float x)
    {
        buf[w] = x;
        w = (w + 1) & (N - 1);
    }
    // d samples ago (1 = the sample just pushed).
    float at(int d) const { return buf[(w - d) & (N - 1)]; }
    float frac(float d) const
    {
        const int i = static_cast<int>(d);
        const float f = d - static_cast<float>(i);
        return at(i) + f * (at(i + 1) - at(i));
    }
};

// Wide: side signal = high-passed copy delayed 14 ms; L = m + s, R = m - s.
struct Widener
{
    Delay<1024> d;
    float hpState = 0.0f;
    float lpState = 0.0f;
    void process(float m, float amount, float& l, float& r)
    {
        d.push(m);
        const float x = d.at(672); // 14 ms
        hpState += 0.039f * (x - hpState); // one-pole low-pass at ~300 Hz
        const float hp = x - hpState;
        lpState += 0.45f * (hp - lpState); // soften the top (~4.6 kHz)
        const float s = 0.8f * amount * lpState;
        l += s;
        r -= s;
    }
};

// Chorus: two taps around 9 ms, swinging +-3 ms at 0.45 Hz, a quarter turn apart.
struct Chorus
{
    Delay<2048> d;
    float c = 1.0f, s = 0.0f; // rotating phasor
    int renorm = 0;
    void process(float m, float amount, float& l, float& r)
    {
        d.push(m);
        constexpr float w = kTwoPi * 0.45f / kSr;
        const float cw = std::cos(w), sw = std::sin(w);
        const float nc = c * cw - s * sw;
        s = s * cw + c * sw;
        c = nc;
        if (++renorm >= 4800)
        {
            renorm = 0;
            const float g = 1.0f / std::sqrt(c * c + s * s);
            c *= g;
            s *= g;
        }
        const float base = 0.009f * kSr, depth = 0.003f * kSr;
        const float tl = d.frac(base + depth * s);
        const float tr = d.frac(base + depth * c);
        const float k = 0.7f * amount;
        l += k * tl;
        r += k * tr;
    }
};

// Room: two input diffusers, then a 4-line feedback delay network with a Hadamard mix and
// damping. Left and right read different line combinations.
struct Room
{
    Delay<256> ap1;
    Delay<512> ap2;
    Delay<1024> l0;
    Delay<2048> l1, l2, l3;
    float damp[4] = {};
    static constexpr int kLen[4] = { 997, 1277, 1549, 1823 };
    void process(float m, float amount, float& l, float& r)
    {
        // Two Schroeder all-passes for early diffusion.
        float x = m * 0.5f;
        {
            const float dl = ap1.at(142);
            const float y = -0.6f * x + dl;
            ap1.push(x + 0.6f * y);
            x = y;
        }
        {
            const float dl = ap2.at(379);
            const float y = -0.6f * x + dl;
            ap2.push(x + 0.6f * y);
            x = y;
        }
        const float o[4] = { l0.at(kLen[0]), l1.at(kLen[1]), l2.at(kLen[2]), l3.at(kLen[3]) };
        // Hadamard 4x4 / 2, times the feedback gain, with a one-pole damping per line.
        constexpr float g = 0.78f * 0.5f;
        const float h[4] = { o[0] + o[1] + o[2] + o[3], o[0] - o[1] + o[2] - o[3],
                             o[0] + o[1] - o[2] - o[3], o[0] - o[1] - o[2] + o[3] };
        for (int i = 0; i < 4; ++i)
            damp[i] += 0.55f * (g * h[i] - damp[i]);
        l0.push(x + damp[0]);
        l1.push(x + damp[1]);
        l2.push(x + damp[2]);
        l3.push(x + damp[3]);
        const float k = 0.55f * amount;
        l += k * (o[0] - o[2]);
        r += k * (o[1] - o[3]);
    }
};
} // namespace

class PatchImpl : public Patch
{
  public:
    void setWorkingBuffer(std::span<float, kWorkingBufferSize> buffer) override
    {
        amp.engine.setState(buffer.data(), kHalfFromDilation);
        amp.engine.setPrefetch(2);
        settle = a2lite::kPrewarmSamples;
        engineReady = true;
    }

    void init() override
    {
        if (captureCount() > 0)
        {
            amp.engine.loadWeights(kCaptureTable.weights[0]);
            levelMatch = captureGain(0);
        }
    }

    void processAudio(std::span<float> left, std::span<float> right) override
    {
        const uint32_t start = timer.now();
        {
            FlushToZero ftz;
            const int total = static_cast<int>(left.size());
            const bool stereoOut = static_cast<int>(right.size()) >= total;
            int done = 0;
            while (done < total)
            {
                const int n = total - done < kMaxIo ? total - done : kMaxIo;
                float* L = left.data() + done;
                float* R = stereoOut ? right.data() + done : nullptr;
                if (engineReady && !tripped && captureCount() > 0)
                    runAmp(L, R, n);
                else if (R)
                    for (int i = 0; i < n; ++i)
                        R[i] = L[i]; // dry on both sides
                done += n;
            }
        }
        const float work = static_cast<float>(timer.now() - start);
        if (work > kTripLoad * static_cast<float>(left.size()) * kCyclesPerSample)
            tripped = true;
    }

    ParameterMetadata getParameterMetadata(int idx) override
    {
        if (idx == static_cast<int>(endless::ParamId::kParamMid))
            return { 0.0f, 1.0f, 0.5f };
        return { 0.0f, 1.0f, 0.5f };
    }

    void setParamValue(int idx, float value) override
    {
        if (idx == static_cast<int>(endless::ParamId::kParamLeft))
            inputGainTarget = dbToGain((value - 0.5f) * 40.0f);
        else if (idx == static_cast<int>(endless::ParamId::kParamMid))
            spaceTarget = value < 0.0f ? 0.0f : (value > 1.0f ? 1.0f : value);
        else if (idx == static_cast<int>(endless::ParamId::kParamRight))
            outputGainTarget = dbToGain(value * 40.0f - 30.0f);
    }

    void handleAction(int idx) override
    {
        if (idx != static_cast<int>(endless::ActionId::kLeftFootSwitchPress))
            return;
        if (tripped)
            tripped = false;
        else
            mode = (mode + 1) % 4;
    }

    Color getStateLedColor() override
    {
        if (tripped)
            return Color::kRed;
        if (captureCount() == 0)
            return Color::kDimWhite;
        constexpr Color kModeColors[4] = { Color::kBlue, Color::kMagenta, Color::kLightYellow,
                                           Color::kLightGreen };
        return kModeColors[mode];
    }

  private:
    void runAmp(float* L, float* R, int n)
    {
        // Scratch buffers are members, not on the stack (the stack size is unknown).
        float* in = scratchIn;
        float* y = scratchOut;
        for (int i = 0; i < n; ++i)
        {
            inputGain += kSmooth * (inputGainTarget - inputGain);
            in[i] = inputGain * L[i];
        }
        amp.run(in, y, n);
        const int m = mode;
        for (int i = 0; i < n; ++i)
        {
            outputGain += kSmooth * (outputGainTarget - outputGain);
            space += kSmooth * (spaceTarget - space);
            const float mono = outputGain * levelMatch * y[i];
            float l = mono, r = mono;
            // Every effect keeps running so switching modes has no gaps; only its amount changes.
            for (int e = 0; e < 3; ++e)
            {
                const bool on = (e == 0 && (m == 0 || m == 3)) || (e == 1 && m == 1) ||
                                (e == 2 && (m == 2 || m == 3));
                mix[e] += kSmooth * ((on ? 1.0f : 0.0f) - mix[e]);
            }
            widener.process(mono, space * mix[0], l, r);
            chorus.process(mono, space * mix[1], l, r);
            room.process(mono, space * mix[2], l, r);

            const bool mute = settle > 0;
            if (settle > 0)
                --settle;
            fade = mute ? (fade - kFadeStep < 0.0f ? 0.0f : fade - kFadeStep)
                        : (fade + kFadeStep > 1.0f ? 1.0f : fade + kFadeStep);
            L[i] = fade * clip1(l);
            if (R)
                R[i] = fade * clip1(r);
        }
    }

    NamRunner amp;
    float scratchIn[kMaxIo] = {};
    float scratchOut[kMaxIo] = {};
    Widener widener;
    Chorus chorus;
    Room room;
    CycleTimer timer;
    bool engineReady = false;
    bool tripped = false;
    int settle = 0;
    int mode = 0;
    float mix[3] = { 1.0f, 0.0f, 0.0f };
    float levelMatch = 1.0f;
    float inputGainTarget = 1.0f, inputGain = 1.0f;
    float outputGainTarget = dbToGain(-10.0f), outputGain = dbToGain(-10.0f);
    float spaceTarget = 0.5f, space = 0.5f;
    float fade = 0.0f;
};

static PatchImpl patch;

Patch* Patch::getInstance()
{
    return &patch;
}
