// On-chip RAM survey for the Endless.
//
// The pedal's processor is an NXP i.MX RT1050 (see ChipProbe.cpp), which has on-chip RAM on
// the AXI bus ("OCRAM") starting at 0x20200000. This probe finds how much answers there and how
// much of it holds nothing but zeros. Beware of what it cannot show: on this chip only the
// banks the firmware has configured as OCRAM are memory (one, 32 KB), and the addresses after
// them answer with zeros all the same. See CLAUDE.md. It only reads. Zero does not mean free: the firmware may simply not have written
// there yet, or may keep zeros there. The signal passes through unchanged.
//
// The memory is read 4 KB at a time, a few pages per audio call, with faults masked and bus
// faults ignored as in ChipProbe.cpp, so a page that does not exist ends the survey instead of
// locking the pedal. The survey stops at the first page that does not answer, or after 1 MB.
// It then starts again, so the values follow what the firmware does; value 6 counts surveys.
//
// The footswitch steps through the values. The LED shows the value's number as long magenta
// flashes, then the value: one green flash per hundred, one blue flash per ten and one yellow
// flash per unit. Dim white is the gap between flashes, and steady dim white means the first
// survey is still running.
//
//   1. Memory that answers, from 0x20200000 upwards, in units of 32 KB.
//   2. Of that, the total that is zero, in units of 8 KB.
//   3. The longest stretch of zeros, in KB (999 means 999 or more).
//   4. Where that stretch starts, in KB above 0x20200000.
//   5. The largest of value 3 seen so far minus the smallest: 0 means it has not changed.
//   6. Surveys completed (99 means 99 or more).
//
// It also reads how the firmware's memory protection treats that memory and, if reading it the
// ordinary way is allowed, times how long a cache line takes to arrive from it:
//
//   7. Memory protection (MPU) on: 1 for yes, 2 for no.
//   8. Number of the MPU region that governs 0x20200000, plus one; empty if none does.
//   9. That region's access field plus one (4 is full access, 2 is privileged code only).
//  10. That region's cache field plus one: TEX x 4 + C x 2 + B. 8 or 4 is cached memory, 5 is
//      memory that is not cached, 2 is treated as a device.
//  11. Cycles for a cache line that is not in the cache to arrive from 0x20200000 upwards.
//  12. The same for the patch's working buffer in external RAM, for comparison.
//
// For values 11 and 12 a call reads one word from each of 512 lines of a 16 KB window twice;
// the shortest first pass seen minus the shortest second pass, per line, is the cost of a miss.
// The window moves on every call so that it has left the cache when its turn comes again, and
// surveying pauses meanwhile. They stay empty if the MPU does not allow privileged code to read that memory.
//
// Results on one pedal, November 2026, with nothing else done to the pedal meanwhile: 16, 62,
// 480, 32, 0 and 99 for the survey, so 512 KB answer (of which only the first 32 KB is memory), 496 KB of it is zero, and the
// longest stretch of zeros is 480 KB starting at 0x20208000 and did not change over a hundred
// surveys. (Value 3 was first read as 48; RamMapProbe.cpp showed it to be 480.) Then 1, 8, 4, 4: the MPU is on and its region 7 gives that memory full access,
// cached. And 12 and 176 for the timing. The 12 is the shortest time over the whole 512 KB,
// most of which is not memory; OcramTimeProbe.cpp times the real 32 KB alone (also 12).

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

constexpr uint32_t kBase = 0x20200000u;
constexpr uint32_t kPageBytes = 4096;
constexpr uint32_t kMaxPages = 256; // 1 MB
constexpr uint32_t kPagesPerCall = 2;

constexpr uint32_t kMpuType = 0xE000ED90;
constexpr uint32_t kMpuRnr = 0xE000ED98;
constexpr uint32_t kMpuRbar = 0xE000ED9C;
constexpr uint32_t kMpuRasr = 0xE000EDA0;

constexpr uint32_t kDemcr = 0xE000EDFC;
constexpr uint32_t kDwtCtrl = 0xE0001000;
constexpr uint32_t kDwtCyccnt = 0xE0001004;
constexpr uint32_t kDwtLar = 0xE0001FB0;

constexpr uint32_t kWindowBytes = 16384;
constexpr uint32_t kWindowLines = kWindowBytes / 32;
constexpr uint32_t kWindows = 32; // 512 KB

// Finds the MPU region that governs `address`: the highest-numbered enabled region containing
// it. Returns its number and attribute register, or -1.
int findRegion(uint32_t address, uint32_t& attributes)
{
    uint32_t primask;
    __asm__ volatile("mrs %0, primask\n\tcpsid i" : "=r"(primask));
    const uint32_t saved = reg(kMpuRnr);
    const int count = static_cast<int>((reg(kMpuType) >> 8) & 0xFFu);
    int found = -1;
    for (int r = 0; r < count; ++r)
    {
        reg(kMpuRnr) = static_cast<uint32_t>(r);
        const uint32_t base = reg(kMpuRbar) & ~0x1Fu;
        const uint32_t rasr = reg(kMpuRasr);
        if ((rasr & 1u) == 0)
        {
            continue;
        }
        const uint32_t sizeField = (rasr >> 1) & 0x1Fu; // region is 2^(field + 1) bytes
        if (sizeField < 4)
        {
            continue;
        }
        const uint32_t offset = address - base;
        if (sizeField < 31 && offset >= (2u << sizeField))
        {
            continue;
        }
        if (sizeField >= 7)
        {
            // Regions of 256 bytes and more have eight subregions that can be switched off.
            const uint32_t subregion = (offset >> (sizeField - 2)) & 7u;
            if (((rasr >> (8 + subregion)) & 1u) != 0)
            {
                continue;
            }
        }
        found = r;
        attributes = rasr;
    }
    reg(kMpuRnr) = saved;
    __asm__ volatile("msr primask, %0" : : "r"(primask));
    return found;
}

// Reads one word from each of `lines` consecutive cache lines and returns the cycles taken.
[[gnu::noinline]] uint32_t sweep(const volatile uint32_t* memory, uint32_t lines, uint32_t& sum)
{
    const uint32_t start = reg(kDwtCyccnt);
    uint32_t total = 0;
    for (uint32_t i = 0; i < lines; ++i)
    {
        total += memory[i * 8];
    }
    sum += total;
    return reg(kDwtCyccnt) - start;
}

// Shortest times seen for a first pass over a window (lines not in the cache) and for a second
// pass straight after (lines in the cache). Shortest, because an interrupt can lengthen either.
struct MissTiming
{
    uint32_t cold = 0xFFFFFFFFu;
    uint32_t warm = 0xFFFFFFFFu;

    void measure(uint32_t address)
    {
        uint32_t sum = 0;
        const auto* memory = reinterpret_cast<const volatile uint32_t*>(address);
        const uint32_t first = sweep(memory, kWindowLines, sum);
        const uint32_t second = sweep(memory, kWindowLines, sum);
        cold = first < cold ? first : cold;
        warm = second < warm ? second : warm;
    }

    // Cycles per line that a miss costs.
    int perLine() const
    {
        const uint32_t cost = cold > warm ? (cold - warm + kWindowLines / 2) / kWindowLines : 0;
        return cost > 999 ? 999 : static_cast<int>(cost);
    }
};

// Reads one page with faults masked. Returns false if any read failed. Otherwise adds the
// page's zero words to `zeroWords` and extends or restarts the current run of zero words:
// `run` is its length in words and `runStart` the address it began at; the longest run seen is
// kept in `best` and `bestStart`.
struct Survey
{
    uint32_t zeroWords;
    uint32_t run;
    uint32_t runStart;
    uint32_t best;
    uint32_t bestStart;
};

[[gnu::noinline]] bool scanPage(uint32_t address, Survey& survey)
{
    uint32_t faultmask;
    __asm__ volatile("mrs %0, faultmask\n\tcpsid f" : "=r"(faultmask));
    const uint32_t control = reg(kCcr);
    reg(kCcr) = control | kIgnoreBusFaults;
    reg(kCfsr) = kBusFaultBits; // these bits are cleared by writing ones
    __asm__ volatile("dsb\n\tisb");
    // The first word alone, so that a page that does not exist costs one failed read.
    const uint32_t first = reg(address);
    (void)first;
    __asm__ volatile("dsb\n\tisb");
    bool ok = (reg(kCfsr) & kBusFaultBits) == 0;
    if (ok)
    {
        Survey s = survey;
        for (uint32_t offset = 0; offset < kPageBytes; offset += 4)
        {
            if (reg(address + offset) == 0)
            {
                if (s.run == 0)
                {
                    s.runStart = address + offset;
                }
                ++s.run;
                ++s.zeroWords;
                if (s.run > s.best)
                {
                    s.best = s.run;
                    s.bestStart = s.runStart;
                }
            }
            else
            {
                s.run = 0;
            }
        }
        __asm__ volatile("dsb\n\tisb");
        ok = (reg(kCfsr) & kBusFaultBits) == 0;
        if (ok)
        {
            survey = s;
        }
    }
    reg(kCfsr) = kBusFaultBits;
    reg(kCcr) = control;
    __asm__ volatile("dsb\n\tisb");
    if ((faultmask & 1u) == 0)
    {
        __asm__ volatile("cpsie f");
    }
    return ok;
}
} // namespace

class PatchImpl : public Patch
{
  public:
    void setWorkingBuffer(std::span<float, kWorkingBufferSize> buffer) override
    {
        external = reinterpret_cast<uint32_t>(buffer.data());
    }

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
            // Start again, with whatever the latest survey found.
            readoutIndex = -1;
            return Color::kDimWhite;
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
    // Surveys a few pages; publishes the results when a survey ends.
    void step()
    {
        if (!allowedChecked)
        {
            const uint32_t mpu = reg(kMpuCtrl);
            allowed = (mpu & 3u) != 3u;
            allowedChecked = true;

            const bool mpuOn = (mpu & 1u) != 0;
            uint32_t attributes = 0;
            const int region = mpuOn ? findRegion(kBase, attributes) : -1;
            const uint32_t access = (attributes >> 24) & 7u;
            values[6] = mpuOn ? 1 : 2;
            if (region >= 0)
            {
                values[7] = region + 1;
                values[8] = static_cast<int>(access) + 1;
                values[9] = static_cast<int>(((attributes >> 19) & 7u) * 4u +
                                             ((attributes >> 17) & 1u) * 2u +
                                             ((attributes >> 16) & 1u)) + 1;
            }
            // Privileged code may read it if the MPU is off, if its region says so, or if no
            // region governs it and the default map applies to privileged code (bit 2).
            timingAllowed = !mpuOn || (region >= 0 ? (access != 0 && access != 4)
                                                   : (mpu & 4u) != 0);
            reg(kDemcr) = reg(kDemcr) | (1u << 24);
            reg(kDwtLar) = 0xC5ACCE55u;
            reg(kDwtCtrl) = reg(kDwtCtrl) | 1u;
        }
        // Surveying and timing take turns, so that the survey's reads do not leave lines of
        // the timed window in the cache: kSurveysPerTurn surveys, then every window twice.
        if (timingCalls > 0)
        {
            const uint32_t offset = (timingCalls % kWindows) * kWindowBytes;
            onChip.measure(kBase + offset);
            outside.measure(external + offset);
            if (--timingCalls == 0)
            {
                values[10] = onChip.perLine();
                values[11] = outside.perLine();
            }
            return;
        }
        if (!allowed)
        {
            return;
        }
        for (uint32_t i = 0; i < kPagesPerCall; ++i)
        {
            const bool more = page < kMaxPages && scanPage(kBase + page * kPageBytes, survey);
            if (more)
            {
                ++page;
                continue;
            }
            const int longestKb = static_cast<int>(survey.best / 256u);
            smallest = longestKb < smallest ? longestKb : smallest;
            largest = longestKb > largest ? longestKb : largest;
            surveys = surveys < 99 ? surveys + 1 : 99;
            values[0] = static_cast<int>(page / 8u);
            values[1] = static_cast<int>(survey.zeroWords / 2048u);
            values[2] = longestKb;
            values[3] = survey.best == 0 ? 0 : static_cast<int>((survey.bestStart - kBase) / 1024u);
            values[4] = largest - smallest;
            values[5] = surveys;
            measured = true;
            if (timingAllowed && external != 0 && surveys % kSurveysPerTurn == 0)
            {
                timingCalls = 2 * kWindows;
            }
            page = 0;
            survey = Survey{};
            break;
        }
    }

    bool allowed = false;
    bool allowedChecked = false;
    bool timingAllowed = false;
    uint32_t external = 0;
    static constexpr int kSurveysPerTurn = 4;
    uint32_t timingCalls = 0;
    MissTiming onChip;
    MissTiming outside;
    uint32_t page = 0;
    Survey survey = {};
    int smallest = 1 << 30;
    int largest = 0;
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
