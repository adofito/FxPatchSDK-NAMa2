// Bank probe for the Endless: how the processor's on-chip RAM is divided up.
//
// The i.MX RT1050 has 512 KB of on-chip RAM in sixteen banks of 32 KB, and the firmware assigns
// each bank to ITCM (tightly coupled, for code), DTCM (tightly coupled, for data), OCRAM (on the
// AXI bus, through the cache) or nothing. This probe reads that assignment from the chip's
// configuration registers (IOMUXC_GPR17, GPR16 and GPR14). It only reads, with faults masked and
// bus faults ignored as in ChipProbe.cpp. The signal passes through unchanged.
//
// The footswitch steps through the values. The LED shows the value's number as long magenta
// flashes, then the value: one green flash per hundred, one blue flash per ten and one yellow
// flash per unit. Dim white is the gap between flashes. A value of zero shows no flashes
// after the magenta ones.
//
//   1. Banks assigned to ITCM.
//   2. Banks assigned to DTCM.
//   3. Banks assigned to OCRAM.
//   4. Banks assigned to nothing.
//   5. Where the assignment comes from: 1 for the register read for values 1 to 4, 2 for the
//      chip's fuses (then 1 to 4 do not describe what is in use). Empty means the registers
//      could not be read, and then every value is empty.
//   6. ITCM size the processor is told, in KB.
//   7. DTCM size the processor is told, in KB.
//
// Values 1 to 4 add up to 16.
//
// Results on one pedal, November 2026: 11, 4, 1, 0, 1, 512 and 512. So 352 KB is ITCM, 128 KB
// DTCM and 32 KB OCRAM, set by the firmware through the register, and no bank is left
// unassigned. (The two sizes the processor is told are the largest the fields can hold, not
// the sizes of the memories.)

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

constexpr int kValueCount = 7;

// Reads a word that may not exist. Returns whether the read succeeded.
[[gnu::noinline]] bool probe(uint32_t address, uint32_t& value)
{
    uint32_t faultmask;
    __asm__ volatile("mrs %0, faultmask\n\tcpsid f" : "=r"(faultmask));
    const uint32_t control = reg(kCcr);
    reg(kCcr) = control | kIgnoreBusFaults;
    reg(kCfsr) = kBusFaultBits; // these bits are cleared by writing ones
    __asm__ volatile("dsb\n\tisb");
    const uint32_t read = reg(address);
    __asm__ volatile("dsb\n\tisb");
    const uint32_t status = reg(kCfsr) & kBusFaultBits;
    reg(kCfsr) = kBusFaultBits;
    reg(kCcr) = control;
    __asm__ volatile("dsb\n\tisb");
    if ((faultmask & 1u) == 0)
    {
        __asm__ volatile("cpsie f");
    }
    value = read;
    return status == 0;
}

int yesNo(bool yes)
{
    return yes ? 1 : 2;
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
            measure();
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

        // Timeline in slots of 0.3 s: 4 per number flash (3 on, 1 off), then for each of the
        // hundreds, tens and units a gap of 3 and 2 per flash.
        constexpr uint32_t kSlotSamples = kSampleRate * 3 / 10;
        const int index = selected;
        if (readoutIndex != index)
        {
            readoutIndex = index;
            const int value = values[index];
            readoutValue = value < 0 ? 0 : (value > 999 ? 999 : value);
            readoutStart = time;
        }
        const uint32_t digits[3] = { static_cast<uint32_t>(readoutValue / 100),
                                     static_cast<uint32_t>(readoutValue / 10 % 10),
                                     static_cast<uint32_t>(readoutValue % 10) };
        const Color colors[3] = { Color::kLightGreen, Color::kBlue, Color::kLightYellow };
        const uint32_t markerSlots = 4u * static_cast<uint32_t>(readoutIndex + 1);
        const uint32_t length = markerSlots + 9u + 2u * (digits[0] + digits[1] + digits[2]);
        uint32_t slot = (time - readoutStart) / kSlotSamples;
        if (slot >= length)
        {
            readoutStart = time;
            slot = 0;
        }
        if (slot < markerSlots)
        {
            return (slot & 3u) != 3u ? Color::kMagenta : Color::kDimWhite;
        }
        slot -= markerSlots;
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
    void measure()
    {
        if ((reg(kMpuCtrl) & 3u) == 3u)
        {
            return;
        }
        uint32_t banks = 0;
        uint32_t select = 0;
        uint32_t sizes = 0;
        if (!probe(0x400AC044u, banks) || !probe(0x400AC040u, select) ||
            !probe(0x400AC038u, sizes))
        {
            return;
        }
        int counts[4] = {}; // 0 nothing, 1 OCRAM, 2 DTCM, 3 ITCM
        for (int bank = 0; bank < 16; ++bank)
        {
            ++counts[(banks >> (2 * bank)) & 3u];
        }
        values[0] = counts[3];
        values[1] = counts[2];
        values[2] = counts[1];
        values[3] = counts[0];
        values[4] = yesNo((select & 4u) != 0);
        // Size fields: 0 for none, otherwise 2^(field - 1) KB.
        const uint32_t itcm = (sizes >> 16) & 0xFu;
        const uint32_t dtcm = (sizes >> 20) & 0xFu;
        values[5] = itcm == 0 ? 0 : 1 << (itcm - 1);
        values[6] = dtcm == 0 ? 0 : 1 << (dtcm - 1);
    }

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
