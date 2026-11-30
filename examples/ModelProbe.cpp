// Model probe for the Endless: is the processor an i.MX RT1050 or an RT1060?
//
// ChipProbe.cpp showed an NXP i.MX RT of the family that covers both. They differ in on-chip
// RAM: the RT1060 has a fixed 512 KB at 0x20200000 on top of its configurable banks, the RT1050
// has only the banks. This probe reads things that, according to NXP's device descriptions,
// exist only on the RT1060. It only reads, with faults masked and bus faults ignored as in
// ChipProbe.cpp. The signal passes through unchanged.
//
// The footswitch steps through the values. The LED shows the value's number as long magenta
// flashes, then the value: one green flash per hundred, one blue flash per ten and one yellow
// flash per unit. Dim white is the gap between flashes.
//
//   1. Probing allowed: 1 for yes, 2 for no (then every other value is empty).
//   2. The GPIO6 block at 0x42000000 answers: 1 for yes, 2 for no. The RT1060 has GPIO6 to
//      GPIO9 there; the RT1050 has nothing at that address.
//   3. Clock gate register 7 (0x400FC084) holds something: 1 for yes, 2 for no. The RT1050's
//      gate registers stop at 6. A 2 does not rule out an RT1060 whose firmware has switched
//      all of those clocks off.
//   4. The boot ROM answers past its first 96 KB (at 0x00218000): 1 for yes, 2 for no. The
//      RT1050's ROM is 96 KB, the RT1060's 128 KB.
//   5. That part of the ROM holds something other than all zeros or all ones in its first
//      4 KB: 1 for yes, 2 for no (empty if value 4 is 2).
//   6. Memory at 0x20280000 answers: 1 for yes, 2 for no. On an RT1060 the bank configured as
//      OCRAM sits there, after the fixed 512 KB.
//   7. Low byte of the chip's revision word (USB_ANALOG_DIGPROG), plus one.
//
// 1s for values 2, 3 and 4 mean an RT1060; 2s mean an RT1050.
//
// Results on one pedal, November 2026: 1, 2, 1, 2, empty, 2 and 2. No GPIO6, a 96 KB ROM and
// nothing at 0x20280000: an RT1050. The revision word settles it: NXP documents 0x006A0001 for
// the RT1050 and 0x006C0000 for the RT1060, and the pedal reads 0x6A (ChipProbe.cpp, value 8)
// with a low byte of 1. Value 3 is the exception: 0x400FC084 is documented as reserved on the
// RT1050 but did not read as zero, so that test does not tell the models apart.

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
        const uint32_t mpu = reg(kMpuCtrl);
        const bool allowed = (mpu & 3u) != 3u;
        values[0] = yesNo(allowed);
        if (!allowed)
        {
            return;
        }
        uint32_t word = 0;
        values[1] = yesNo(probe(0x42000000u, word));
        values[2] = yesNo(probe(0x400FC084u, word) && word != 0);
        const bool rom = probe(0x00218000u, word);
        values[3] = yesNo(rom);
        if (rom)
        {
            bool data = false;
            for (uint32_t offset = 0; offset < 4096; offset += 4)
            {
                if (probe(0x00218000u + offset, word) && word != 0 && word != 0xFFFFFFFFu)
                {
                    data = true;
                    break;
                }
            }
            values[4] = yesNo(data);
        }
        values[5] = yesNo(probe(0x20280000u, word));
        if (probe(0x400D8260u, word))
        {
            values[6] = static_cast<int>(word & 0xFFu) + 1;
        }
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
