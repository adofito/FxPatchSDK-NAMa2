// Cache probe for the Endless.
//
// Reads the processor's own description of its caches (the Cortex-M7 identification registers)
// and shows the values on the LED. The signal passes through unchanged.
//
// The footswitch steps through the values. The LED shows the value's number as long magenta
// flashes, then the value: one blue flash per ten and one yellow flash per unit. Example: value 2
// reading 32 is 2 magenta, 3 blue, 2 yellow. Dim white is the gap between flashes.
//
//   1. Data cache: line size in bytes.
//   2. Data cache: total size in KB.
//   3. Data cache: number of ways.
//   4. Instruction cache: line size in bytes.
//   5. Instruction cache: total size in KB.
//   6. Instruction cache: number of ways.
//   7. Data cache switched on: 1 for yes, 2 for no.
//   8. Instruction cache switched on: 1 for yes, 2 for no.
//   9. Processor revision: r1p2 reads as 12.
//
// Results on one pedal, November 2026: 32, 32, 4, 32, 32, 2, 1, 1 and 11. That is a 32 KB data
// cache and a 32 KB instruction cache, both with 32-byte lines and both on, in a Cortex-M7 r1p1.
//
// A value of 99 means 99 or more. Values 1 to 6 all reading zero (no blue or yellow flashes)
// would mean the registers could not be read as expected.

#include "Patch.h"

namespace
{
inline volatile uint32_t& reg(uint32_t address)
{
    return *reinterpret_cast<volatile uint32_t*>(address);
}

// System control block registers of the Cortex-M7.
constexpr uint32_t kCpuid = 0xE000ED00;  // processor identification
constexpr uint32_t kCcr = 0xE000ED14;    // configuration and control: bit 16 DC, bit 17 IC
constexpr uint32_t kCcsidr = 0xE000ED80; // size of the cache chosen by CSSELR
constexpr uint32_t kCsselr = 0xE000ED84; // cache selection: 0 data, 1 instruction

constexpr int kValueCount = 9;

struct Cache
{
    int lineBytes;
    int kilobytes;
    int ways;
};

// Reads the size register for the data cache (0) or the instruction cache (1).
Cache readCache(uint32_t which)
{
    // The selection register is shared with whatever else reads cache sizes, so interrupts are
    // held off for the few instructions between selecting and reading, and the selection is put
    // back afterwards.
    uint32_t primask;
    __asm__ volatile("mrs %0, primask\n\tcpsid i" : "=r"(primask));
    const uint32_t saved = reg(kCsselr);
    reg(kCsselr) = which;
    __asm__ volatile("dsb\n\tisb");
    const uint32_t size = reg(kCcsidr);
    reg(kCsselr) = saved;
    __asm__ volatile("dsb\n\tisb");
    __asm__ volatile("msr primask, %0" : : "r"(primask));

    const int lineBytes = 1 << ((size & 7u) + 4u);
    const int ways = static_cast<int>((size >> 3) & 0x3FFu) + 1;
    const int sets = static_cast<int>((size >> 13) & 0x7FFFu) + 1;
    return Cache{ lineBytes, lineBytes * ways * sets / 1024, ways };
}
} // namespace

class PatchImpl : public Patch
{
  public:
    void setWorkingBuffer(std::span<float, kWorkingBufferSize> /* buffer */) override {}

    void init() override {}

    void processAudio(std::span<float> audioBufferLeft,
                      std::span<float> /* audioBufferRight */) override
    {
        if (!measured)
        {
            const Cache data = readCache(0);
            const Cache instruction = readCache(1);
            const uint32_t control = reg(kCcr);
            const uint32_t cpuid = reg(kCpuid);
            values[0] = data.lineBytes;
            values[1] = data.kilobytes;
            values[2] = data.ways;
            values[3] = instruction.lineBytes;
            values[4] = instruction.kilobytes;
            values[5] = instruction.ways;
            values[6] = (control & (1u << 16)) != 0 ? 1 : 2;
            values[7] = (control & (1u << 17)) != 0 ? 1 : 2;
            // Variant (the r number) in bits 23:20, revision (the p number) in bits 3:0.
            values[8] = static_cast<int>(((cpuid >> 20) & 0xFu) * 10u + (cpuid & 0xFu));
            measured = true;
        }
        time += static_cast<uint32_t>(audioBufferLeft.size());
    }

    ParameterMetadata getParameterMetadata(int /* paramIdx */) override
    {
        return ParameterMetadata{ 0.0f, 1.0f, 0.5f };
    }

    void setParamValue(int /* idx */, float /* value */) override {}

    void handleAction(int idx) override
    {
        if (idx == static_cast<int>(endless::ActionId::kLeftFootSwitchPress))
        {
            selected = (selected + 1) % kValueCount;
        }
    }

    Color getStateLedColor() override
    {
        if (!measured)
        {
            return Color::kDimWhite;
        }

        // Timeline in slots of 0.3 s: 4 per number flash (3 on, 1 off), 1 gap, 2 per ten, 3 gap,
        // 2 per unit, 3 gap.
        constexpr uint32_t kSlotSamples = kSampleRate * 3 / 10;
        uint32_t slot = (time - readoutStart) / kSlotSamples;
        const uint32_t length = 4u * static_cast<uint32_t>(readoutIndex + 1) + 7u +
                                2u * static_cast<uint32_t>(readoutValue / 10 + readoutValue % 10);
        const int index = selected;
        if (readoutIndex < 0 || slot >= length || index != readoutIndex)
        {
            readoutIndex = index;
            const int value = values[index];
            readoutValue = value < 0 ? 0 : (value > 99 ? 99 : value);
            readoutStart = time;
            slot = 0;
        }
        const uint32_t markerSlots = 4u * static_cast<uint32_t>(readoutIndex + 1);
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
        if (slot < tensSlots + 3u)
        {
            return Color::kDimWhite;
        }
        slot -= tensSlots + 3u;
        if (slot < unitsSlots)
        {
            return (slot & 1u) == 0 ? Color::kLightYellow : Color::kDimWhite;
        }
        return Color::kDimWhite;
    }

  private:
    bool measured = false;
    int values[kValueCount] = {};
    int selected = 0;

    uint32_t time = 0;
    uint32_t readoutStart = 0;
    int readoutIndex = -1;
    int readoutValue = 0;
};

static PatchImpl patch;

Patch* Patch::getInstance()
{
    return &patch;
}
