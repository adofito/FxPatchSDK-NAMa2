// Runs the engine on a fixed signal and prints a hash of its output, for comparing builds.
//
// Built for the Cortex-M7 and run in QEMU by run.sh, once with half floats moved a word at a time
// (the pedal's code) and once with the plain code. The two must print the same hashes: the
// word-at-a-time path only changes how values get to and from memory. The build with
// A2LITE_CHECK_ALIGNMENT also counts word reads that would not have been aligned, which on the
// pedal would be a fault. Built natively, the same file prints the plain result of the desktop
// compiler for a rough comparison (its last bits can differ, as the compilers round differently).

#include "A2Lite.h"
#include "Captures.h"

#if defined(__arm__)
extern "C" void put(const char* text);
#else
#include <cstdio>
static void put(const char* text)
{
    std::fputs(text, stdout);
}
#endif

namespace
{
void putHex(uint32_t value)
{
    char text[9];
    for (int i = 0; i < 8; ++i)
    {
        text[i] = "0123456789abcdef"[(value >> (28 - 4 * i)) & 0xFu];
    }
    text[8] = 0;
    put(text);
}

// A test signal made with integer arithmetic only, so that it is identical on every machine:
// three triangle waves and some noise, in bursts of different loudness.
struct Signal
{
    uint32_t phase[3] = { 0, 0, 0 };
    uint32_t seed = 12345;
    uint32_t count = 0;

    static int32_t triangle(uint32_t phase)
    {
        const int32_t ramp = static_cast<int32_t>(phase >> 9) - (1 << 22);
        return (ramp < 0 ? -ramp : ramp) - (1 << 21);
    }

    float next()
    {
        phase[0] += 7381975u;  // about 82 Hz at 48 kHz
        phase[1] += 22145925u; // about 247 Hz
        phase[2] += 78765432u; // about 880 Hz
        seed = seed * 1664525u + 1013904223u;
        const int32_t noise = static_cast<int32_t>(seed) >> 12;
        int32_t value = triangle(phase[0]) + triangle(phase[1]) / 2 + triangle(phase[2]) / 4 + noise;
        const uint32_t burst = (count++ / 2500u) % 6u;
        value >>= burst;
        return static_cast<float>(value) * (1.0f / 4194304.0f);
    }
};

alignas(8) uint32_t state[a2lite::stateBytes(a2lite::kNoHalf) / 4 + 2];
a2lite::Engine engine;

// Odd and even block sizes, multiples of six and not, up to the largest the engine takes.
constexpr int kBlocks[] = {
    a2lite::kMaxBlock, 42, 30, 7, 13, a2lite::kMaxBlock, 6, 1, 36, a2lite::kMaxBlock - 1,
};
constexpr int kSamples = 30000;

void run(const char* name, int halfFromDilation)
{
    engine.loadWeights(kCaptureTable.weights[0]);
    engine.setState(state, halfFromDilation);
    engine.setPrefetch(2);

    Signal signal;
    uint32_t hash = 2166136261u;
    float loudest = 0.0f;
    int done = 0;
    for (int block = 0; done < kSamples; ++block)
    {
        float buffer[a2lite::kMaxBlock];
        const int n = kBlocks[block % 10];
        for (int i = 0; i < n; ++i)
        {
            buffer[i] = signal.next();
        }
        engine.process(buffer, buffer, n);
        for (int i = 0; i < n; ++i)
        {
            uint32_t bits;
            __builtin_memcpy(&bits, &buffer[i], sizeof(bits));
            hash = (hash ^ bits) * 16777619u;
            const float size = buffer[i] < 0.0f ? -buffer[i] : buffer[i];
            loudest = size > loudest ? size : loudest;
        }
        done += n;
    }
    put(name);
    put(": hash ");
    putHex(hash);
    put(", peak x 1e6 = ");
    putHex(static_cast<uint32_t>(loudest * 1.0e6f));
    put("\n");
}
} // namespace

int main()
{
    run("half everywhere", 1);
    run("half from dilation 41", 41);
    run("half from dilation 239", 239);
    run("float everywhere", a2lite::kNoHalf);
#if defined(A2LITE_CHECK_ALIGNMENT)
    put("misaligned word reads: ");
    putHex(static_cast<uint32_t>(a2lite::detail::misalignedReads));
    put("\n");
#endif
    return 0;
}
