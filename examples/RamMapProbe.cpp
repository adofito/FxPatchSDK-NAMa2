// Map of the on-chip RAM for the Endless.
//
// RamProbe.cpp found that 512 KB at 0x20200000, the chip's on-chip RAM range, can be read
// quickly and mostly reads as zero. This probe maps it in blocks of 1 KB to show how the firmware's data is
// spread through it. It only reads. A block counts as used once any word in it has been seen
// to be non-zero, and stays used from then on; the memory is surveyed over and over (about six
// times a second), so the map only grows. Unused here means "has read as zero every time", not
// "free": the firmware may write there later. The signal passes through unchanged.
//
// The memory is read with faults masked and bus faults ignored, as in ChipProbe.cpp.
//
// The footswitch steps through the values. The LED shows the value's number in magenta (a long
// flash per ten, then a short flash per unit), then the value: one green flash per hundred, one
// blue flash per ten and one yellow flash per unit. Dim white is the gap between flashes, and
// steady dim white means the first survey is still running.
//
//    1. Blocks used, out of 512.
//    2. Stretches of unused blocks of 4 KB or more.
//    3. Stretches of 16 KB or more.
//    4. Stretches of 32 KB or more.
//    5. Total size of the stretches of 16 KB or more, in KB.
//    6. The longest stretch, in KB.
//    7. Surveys, after the first, in which a block became used (99 means 99 or more). If this
//       keeps growing the firmware is still spreading into the memory.
//    8 to 15. Blocks used in each successive 64 KB of the memory, out of 64.
//   16. Surveys completed (999 means 999 or more).
//
// Results on one pedal, November 2026: 18 blocks used, all of them in the first 64 KB; one
// unused stretch, of 480 KB; no block became used after the first survey. With RamProbe.cpp's
// reading that the zeros start at 0x20208000, the firmware's data is in the first 32 KB and
// the 480 KB from 0x20208000 to 0x20280000 read as zero throughout. Values 10 to 16 were not
// read. Reading cannot tell idle memory from addresses with no memory behind them, and
// that is what this turned out to be: the chip is an RT1050, where only the one 32 KB bank
// configured as OCRAM is real. See CLAUDE.md.

#include "Patch.h"

namespace
{
inline volatile uint32_t& reg(uint32_t address)
{
    return *reinterpret_cast<volatile uint32_t*>(address);
}

// System control block registers of the Cortex-M7.
constexpr uint32_t kCcr = 0xE000ED14;     // bit 8: ignore bus faults while faults are masked
constexpr uint32_t kCfsr = 0xE000ED28;    // fault status; bits 15:8 are the bus fault status
constexpr uint32_t kMpuCtrl = 0xE000ED94; // bit 0: MPU on; bit 1: MPU stays on with faults masked

constexpr uint32_t kBusFaultBits = 0x0000FF00u;
constexpr uint32_t kIgnoreBusFaults = 1u << 8;

constexpr int kValueCount = 16;

constexpr uint32_t kBase = 0x20200000u;
constexpr int kBlocks = 512;
constexpr uint32_t kBlockBytes = 1024;
constexpr int kBlocksPerCall = 8;

// Reads one block with faults masked. Returns 1 if any word is non-zero, 0 if all are zero and
// -1 if a read failed.
[[gnu::noinline]] int scanBlock(uint32_t address)
{
    uint32_t faultmask;
    __asm__ volatile("mrs %0, faultmask\n\tcpsid f" : "=r"(faultmask));
    const uint32_t control = reg(kCcr);
    reg(kCcr) = control | kIgnoreBusFaults;
    reg(kCfsr) = kBusFaultBits; // these bits are cleared by writing ones
    __asm__ volatile("dsb\n\tisb");
    uint32_t any = 0;
    for (uint32_t offset = 0; offset < kBlockBytes; offset += 4)
    {
        any |= reg(address + offset);
    }
    __asm__ volatile("dsb\n\tisb");
    const bool failed = (reg(kCfsr) & kBusFaultBits) != 0;
    reg(kCfsr) = kBusFaultBits;
    reg(kCcr) = control;
    __asm__ volatile("dsb\n\tisb");
    if ((faultmask & 1u) == 0)
    {
        __asm__ volatile("cpsie f");
    }
    return failed ? -1 : (any != 0 ? 1 : 0);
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
        step();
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

        // Timeline in slots of 0.3 s. The value's number: 4 per ten (3 on, 1 off), then 2 per
        // unit (1 on, 1 off). Then for each of the hundreds, tens and units of the value a gap
        // of 3 and 2 per flash.
        constexpr uint32_t kSlotSamples = kSampleRate * 3 / 10;
        const int index = selected;
        if (readoutIndex != index)
        {
            readoutIndex = index;
            const int value = values[index];
            readoutValue = value < 0 ? 0 : (value > 999 ? 999 : value);
            readoutStart = time;
        }
        const uint32_t number = static_cast<uint32_t>(readoutIndex + 1);
        const uint32_t longSlots = 4u * (number / 10u);
        const uint32_t shortSlots = 2u * (number % 10u);
        const uint32_t digits[3] = { static_cast<uint32_t>(readoutValue / 100),
                                     static_cast<uint32_t>(readoutValue / 10 % 10),
                                     static_cast<uint32_t>(readoutValue % 10) };
        const Color colors[3] = { Color::kLightGreen, Color::kBlue, Color::kLightYellow };
        const uint32_t length =
          longSlots + shortSlots + 9u + 2u * (digits[0] + digits[1] + digits[2]) + 2u;
        uint32_t slot = (time - readoutStart) / kSlotSamples;
        if (slot >= length)
        {
            // Start again, with whatever the latest survey found.
            readoutIndex = -1;
            return Color::kDimWhite;
        }
        if (slot < longSlots)
        {
            return (slot & 3u) != 3u ? Color::kMagenta : Color::kDimWhite;
        }
        slot -= longSlots;
        if (slot < shortSlots)
        {
            return (slot & 1u) == 0 ? Color::kMagenta : Color::kDimWhite;
        }
        slot -= shortSlots;
        for (int d = 0; d < 3; ++d)
        {
            if (slot < 3u)
            {
                return Color::kDimWhite;
            }
            slot -= 3u;
            if (slot < 2u * digits[d])
            {
                return (slot & 1u) == 0 ? colors[d] : Color::kDimWhite;
            }
            slot -= 2u * digits[d];
        }
        return Color::kDimWhite;
    }

  private:
    // Surveys a few blocks; works the values out again when a survey ends.
    void step()
    {
        if (!allowedChecked)
        {
            allowed = (reg(kMpuCtrl) & 3u) != 3u;
            allowedChecked = true;
        }
        if (!allowed)
        {
            return;
        }
        for (int i = 0; i < kBlocksPerCall && block < kBlocks; ++i, ++block)
        {
            const int result =
              scanBlock(kBase + static_cast<uint32_t>(block) * kBlockBytes);
            // A block that cannot be read counts as used.
            if (result != 0 && !used[block])
            {
                used[block] = true;
                grew = true;
            }
        }
        if (block < kBlocks)
        {
            return;
        }
        block = 0;
        if (grew && surveys > 0)
        {
            growths = growths < 99 ? growths + 1 : 99;
        }
        grew = false;
        surveys = surveys < 999 ? surveys + 1 : 999;

        int usedBlocks = 0;
        int stretches4 = 0;
        int stretches16 = 0;
        int stretches32 = 0;
        int total16 = 0;
        int longest = 0;
        int run = 0;
        int perChunk[8] = {};
        for (int b = 0; b <= kBlocks; ++b)
        {
            if (b < kBlocks && !used[b])
            {
                ++run;
                continue;
            }
            stretches4 += run >= 4 ? 1 : 0;
            stretches16 += run >= 16 ? 1 : 0;
            stretches32 += run >= 32 ? 1 : 0;
            total16 += run >= 16 ? run : 0;
            longest = run > longest ? run : longest;
            run = 0;
            if (b < kBlocks)
            {
                ++usedBlocks;
                ++perChunk[b / 64];
            }
        }
        values[0] = usedBlocks;
        values[1] = stretches4;
        values[2] = stretches16;
        values[3] = stretches32;
        values[4] = total16;
        values[5] = longest;
        values[6] = growths;
        for (int c = 0; c < 8; ++c)
        {
            values[7 + c] = perChunk[c];
        }
        values[15] = surveys;
        measured = true;
    }

    bool allowed = false;
    bool allowedChecked = false;
    int block = 0;
    bool used[kBlocks] = {};
    bool grew = false;
    int growths = 0;
    int surveys = 0;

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
