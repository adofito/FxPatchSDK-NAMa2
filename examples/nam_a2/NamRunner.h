// Helpers shared by our stereo NAM patches (Dec 2026, Doce Songs; built on Xavier Andrade's
// FxPatchSDK-NAMa2, MIT).
//
// NamRunnerT wraps one engine (a2lite::Engine) and turns any block size into the engine's
// multiples of six, exactly as PatchImpl.cpp does: input that does not fill a group of six is carried over, so the
// output lags the input by a constant five samples. CycleTimer reads the CPU cycle counter for
// the safety trip (a stub on a desktop build, so the patches can be tested on a computer).

#pragma once

#include "A2Lite.h"

#include <cstdint>

template <class EngineT>
class NamRunnerT
{
  public:
    EngineT engine;

    // Runs n samples (n <= kMaxIo) of already-gained input; writes n samples of model output.
    void run(const float* in, float* out, int n)
    {
        float block[a2lite::kMaxBlock];
        int consumed = 0;
        int emitted = 0;
        while (consumed < n)
        {
            int have = carriedCount;
            for (int i = 0; i < have; ++i)
                block[i] = carried[i];
            const int room = a2lite::kMaxBlock - have;
            const int take = n - consumed < room ? n - consumed : room;
            for (int i = 0; i < take; ++i)
                block[have + i] = in[consumed + i];
            consumed += take;
            have += take;

            const int whole = have - have % a2lite::kTile;
            carriedCount = have - whole;
            for (int i = 0; i < carriedCount; ++i)
                carried[i] = block[whole + i];
            if (whole > 0)
                engine.process(block, block, whole);
            for (int i = 0; i < whole; ++i)
                pending[pendingCount++] = block[i];

            const int ready = consumed - emitted < pendingCount ? consumed - emitted : pendingCount;
            for (int i = 0; i < ready; ++i)
                out[emitted++] = pending[i];
            pendingCount -= ready;
            for (int i = 0; i < pendingCount; ++i)
                pending[i] = pending[ready + i];
        }
    }

  private:
    float carried[a2lite::kTile] = {};
    int carriedCount = 0;
    float pending[a2lite::kMaxBlock + 2 * a2lite::kTile] = {};
    int pendingCount = a2lite::kTile - 1; // the constant latency, as silence
};

using NamRunner = NamRunnerT<a2lite::Engine>;

// CPU cycle counter (DWT CYCCNT). Patches run privileged on the Endless, so it can be switched on.
class CycleTimer
{
  public:
    uint32_t now()
    {
#if defined(__arm__)
        if (!enabled)
        {
            reg(0xE000EDFC) = reg(0xE000EDFC) | (1u << 24); // DEMCR.TRCENA
            reg(0xE0001FB0) = 0xC5ACCE55u;                  // DWT lock access
            reg(0xE0001000) = reg(0xE0001000) | 1u;         // DWT_CTRL.CYCCNTENA
            enabled = true;
        }
        return reg(0xE0001004);
#else
        return 0;
#endif
    }

  private:
#if defined(__arm__)
    static volatile uint32_t& reg(uint32_t address)
    {
        return *reinterpret_cast<volatile uint32_t*>(address);
    }
#endif
    bool enabled = false;
};

// Flush denormals to zero while the audio call runs (they are slow on the M7 FPU).
class FlushToZero
{
  public:
    FlushToZero()
    {
#if defined(__arm__)
        __asm__ volatile("vmrs %0, fpscr" : "=r"(saved));
        __asm__ volatile("vmsr fpscr, %0" : : "r"(saved | (1u << 24)));
#endif
    }
    ~FlushToZero()
    {
#if defined(__arm__)
        __asm__ volatile("vmsr fpscr, %0" : : "r"(saved));
#endif
    }

  private:
    uint32_t saved = 0;
};
