// Chip probe for the Endless.
//
// Works out which processor family the pedal uses and whether it has on-chip RAM besides the
// block the stack is in. It only reads; nothing is written to memory or to any device register
// other than the processor's own fault controls. The signal passes through unchanged.
//
// Some of the addresses it reads exist on one chip family and not on the other. Reading an
// address that does not exist normally raises a bus fault, which would lock the pedal, so each
// read is done with faults masked and with the processor told to ignore bus faults meanwhile
// (FAULTMASK and CCR.BFHFNMIGN); the fault status register then says whether the read failed.
// That only covers bus faults. If the firmware keeps memory protection on while faults are
// masked (MPU_CTRL.HFNMIENA), a read could raise a fault that cannot be ignored, so in that case
// nothing is probed and value 1 reads 2.
//
// The footswitch steps through the values. The LED shows the value's number as long magenta
// flashes, then the value: one green flash per hundred, one blue flash per ten and one yellow
// flash per unit. Dim white is the gap between flashes.
//
//    1. Probing allowed: 1 for yes, 2 for no (then every other value is empty).
//    2. NXP i.MX RT clock block at 0x400D8000 answers: 1 for yes, 2 for no.
//    3. STM32H7 debug block at 0x5C001000 answers: 1 for yes, 2 for no.
//    4. Memory at 0x20200000 answers (i.MX RT on-chip RAM, "OCRAM"): 1 for yes, 2 for no.
//    5. Memory at 0x24000000 answers (STM32H7 AXI SRAM): 1 for yes, 2 for no.
//    6. i.MX RT only: the processor clock's multiplier (DIV_SELECT). The clock is 12 MHz times
//       this, divided by value 7.
//    7. i.MX RT only: the processor clock's divider.
//    8. i.MX RT only: chip family code (106 for the RT1050, which is 0x6A; 108 for the RT1060).
//    9. i.MX RT only: 32 KB banks of on-chip RAM set up as DTCM (data, tightly coupled).
//   10. i.MX RT only: 32 KB banks set up as OCRAM (on the AXI bus, through the cache).
//   11. i.MX RT only: where the bank setup comes from: 1 for the register read for values 9 and
//       10, 2 for the chip's fuses (then 9 and 10 do not describe what is in use).
//   12. STM32H7 only: device code, read as written in hexadecimal (450 for the H742/743/753,
//       483 for the H72x/73x, 480 for the H7A3/7B3).
//
// Values 6 to 12 are empty (no flashes after the magenta ones) when their chip did not answer.
//
// Results on one pedal, November 2026: 1, 1, 2, 1, 2, 60, 1, 106, 4, 1, 1 and empty. So the
// processor is an NXP i.MX RT1050 (ModelProbe.cpp agrees), clocked at 12 x 60 / 1 = 720 MHz (it is rated for
// 600 MHz). Four banks, 128 KB, are DTCM, which is the block at 0x20000000 that holds the stack;
// one bank is OCRAM, and memory at 0x20200000 answers.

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

constexpr int kValueCount = 12;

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
        uint32_t pll = 0;
        uint32_t idcode = 0;
        const bool imx = probe(0x400D8000u, pll);
        const bool stm = probe(0x5C001000u, idcode);
        values[1] = yesNo(imx);
        values[2] = yesNo(stm);
        values[3] = yesNo(probe(0x20200000u, word));
        values[4] = yesNo(probe(0x24000000u, word));
        if (imx)
        {
            values[5] = static_cast<int>(pll & 0x7Fu);
            if (probe(0x400FC010u, word)) // CCM_CACRR: ARM_PODF
            {
                values[6] = static_cast<int>(word & 7u) + 1;
            }
            if (probe(0x400D8260u, word)) // USB_ANALOG_DIGPROG
            {
                values[7] = static_cast<int>((word >> 16) & 0xFFu);
            }
            uint32_t select = 0;
            if (probe(0x400AC044u, word) && probe(0x400AC040u, select)) // IOMUXC_GPR17, GPR16
            {
                int dtcm = 0;
                int ocram = 0;
                for (int bank = 0; bank < 16; ++bank)
                {
                    const uint32_t use = (word >> (2 * bank)) & 3u;
                    dtcm += use == 2u ? 1 : 0;
                    ocram += use == 1u ? 1 : 0;
                }
                values[8] = dtcm;
                values[9] = ocram;
                values[10] = yesNo((select & 4u) != 0);
            }
        }
        if (stm)
        {
            values[11] = static_cast<int>(((idcode >> 8) & 0xFu) * 100u +
                                          ((idcode >> 4) & 0xFu) * 10u + (idcode & 0xFu));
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
