// Fetch time of on-chip RAM for the Endless.
//
// RamProbe.cpp timed how long a cache line takes to arrive from the 512 KB of addresses at
// 0x20200000, but only the first 32 KB of those are memory (BankProbe.cpp), and it kept the
// shortest time seen anywhere in the range. This probe times the real 32 KB alone, with
// external RAM for comparison, and shows the raw times. It reads the on-chip RAM and writes
// only to the patch's own working buffer. The signal passes through unchanged.
//
// The footswitch steps through the values. The LED shows the value's number as long magenta
// flashes, then the value: one green flash per hundred, one blue flash per ten and one yellow
// flash per unit. Dim white is the gap between flashes, and steady dim white means it is still
// measuring (about two seconds).
//
// All values are cycles per cache line, for reading one word from each of the 512 lines of a
// 16 KB window. "First pass" is with the lines not in the cache, "second pass" is the same
// reads again straight after, so the difference is the cost of a miss.
//
// With the cache full of lines that were only read:
//   1. On-chip RAM (0x20200000 to 0x20207FFF), first pass.
//   2. On-chip RAM, second pass.
//   3. External RAM (the working buffer), first pass.
//   4. External RAM, second pass.
// With the cache full of lines that were written to, which the cache has to write back to
// external RAM before it can reuse their places:
//   5 to 8. The same four.
// And the time to fill the cache beforehand, also per line:
//   9. Reading 96 KB of the working buffer.
//  10. Writing one word to each line of the same 96 KB.
//
// Each audio call measures one window. It first reads or writes 96 KB of the working buffer,
// three times the size of the data cache, so that the lines about to be timed are no longer in
// the cache. Each time shown is the shortest seen of the middle one of three consecutive
// measurements, which sets aside both a call lengthened by an interrupt and a single call
// that came out short. The values stay empty if the firmware's memory protection does not let
// privileged code read the on-chip RAM the ordinary way.
//
// An earlier version of this probe showed first pass minus second pass. On one pedal, November
// 2026, with only-read lines in the cache: 12 for the on-chip RAM, 19 for the addresses after
// it that have no memory behind them, and 89 for external RAM. RamProbe.cpp, which does not
// prepare the cache, read 176 for external RAM. The difference is not explained. With
// written lines in the cache that version showed 1, 1 and 3, which is not believable; the
// version below was built to look into it and has not been read on a pedal.

#include "Patch.h"

namespace
{
inline volatile uint32_t& reg(uint32_t address)
{
    return *reinterpret_cast<volatile uint32_t*>(address);
}

constexpr uint32_t kMpuCtrl = 0xE000ED94;
constexpr uint32_t kMpuType = 0xE000ED90;
constexpr uint32_t kMpuRnr = 0xE000ED98;
constexpr uint32_t kMpuRbar = 0xE000ED9C;
constexpr uint32_t kMpuRasr = 0xE000EDA0;

constexpr uint32_t kDemcr = 0xE000EDFC;
constexpr uint32_t kDwtCtrl = 0xE0001000;
constexpr uint32_t kDwtCyccnt = 0xE0001004;
constexpr uint32_t kDwtLar = 0xE0001FB0;

constexpr int kValueCount = 10;

constexpr uint32_t kBase = 0x20200000u;
constexpr uint32_t kWindowBytes = 16384;
constexpr uint32_t kWindowLines = kWindowBytes / 32;
constexpr uint32_t kRealWindows = 2;   // the one 32 KB bank that is memory
constexpr uint32_t kFlushLines = 3 * 32768 / 32;
// Where in the working buffer the timed windows start, clear of the part read to empty the cache.
constexpr uint32_t kExternalOffset = 1u << 20;
constexpr uint32_t kExternalWindows = 32;
constexpr uint32_t kCallsBeforeReadout = 768;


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

// Writes one word to each of `lines` consecutive cache lines, which leaves them modified, and
// returns the cycles taken.
[[gnu::noinline]] uint32_t dirty(volatile uint32_t* memory, uint32_t lines)
{
    const uint32_t start = reg(kDwtCyccnt);
    for (uint32_t i = 0; i < lines; ++i)
    {
        memory[i * 8] = i;
    }
    return reg(kDwtCyccnt) - start;
}

// Keeps the shortest seen of the middle one of each three consecutive times.
struct Shortest
{
    uint32_t last[3] = {};
    uint32_t count = 0;
    uint32_t best = 0xFFFFFFFFu;

    void add(uint32_t cycles)
    {
        last[count % 3u] = cycles;
        ++count;
        if (count < 3)
        {
            return;
        }
        const uint32_t a = last[0], b = last[1], c = last[2];
        const uint32_t low = a < b ? a : b;
        const uint32_t high = a < b ? b : a;
        const uint32_t middle = c < low ? low : (c > high ? high : c);
        best = middle < best ? middle : best;
    }

    int perLine(uint32_t lines) const
    {
        if (best == 0xFFFFFFFFu)
        {
            return 0;
        }
        const uint32_t cycles = (best + lines / 2) / lines;
        return cycles > 999 ? 999 : static_cast<int>(cycles);
    }
};

struct PassTimes
{
    Shortest first;
    Shortest second;

    void measure(uint32_t address)
    {
        uint32_t sum = 0;
        const auto* memory = reinterpret_cast<const volatile uint32_t*>(address);
        first.add(sweep(memory, kWindowLines, sum));
        second.add(sweep(memory, kWindowLines, sum));
    }
};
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
            // Start again, with the latest measurement.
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
    void step()
    {
        if (!checked)
        {
            checked = true;
            const uint32_t mpu = reg(kMpuCtrl);
            const bool mpuOn = (mpu & 1u) != 0;
            // Privileged code may read an address if the MPU is off, if its region says so, or
            // if no region governs it and the default map applies to privileged code (bit 2).
            // Both ends of each part are checked.
            const uint32_t ends[2] = { kBase, kBase + kRealWindows * kWindowBytes - 4u };
            allowed = external != 0;
            for (uint32_t address : ends)
            {
                uint32_t attributes = 0;
                const int region = mpuOn ? findRegion(address, attributes) : -1;
                const uint32_t access = (attributes >> 24) & 7u;
                allowed = allowed && (!mpuOn || (region >= 0 ? (access != 0 && access != 4)
                                                             : (mpu & 4u) != 0));
            }
            reg(kDemcr) = reg(kDemcr) | (1u << 24);
            reg(kDwtLar) = 0xC5ACCE55u;
            reg(kDwtCtrl) = reg(kDwtCtrl) | 1u;
        }
        if (!allowed)
        {
            measured = true;
            return;
        }

        // Empty the cache of whatever is about to be timed, leaving it full of lines of the
        // working buffer: only read (set 0) or written to (set 1).
        const uint32_t turn = calls / 4u;
        const uint32_t set = (calls / 2u) % 2u;
        if (set == 0)
        {
            uint32_t sum = 0;
            fill[0].add(
                sweep(reinterpret_cast<const volatile uint32_t*>(external), kFlushLines, sum));
        }
        else
        {
            fill[1].add(dirty(reinterpret_cast<volatile uint32_t*>(external), kFlushLines));
        }
        if (calls % 2u == 0)
        {
            real[set].measure(kBase + (turn % kRealWindows) * kWindowBytes);
        }
        else
        {
            outside[set].measure(external + kExternalOffset +
                                 (turn % kExternalWindows) * kWindowBytes);
        }
        ++calls;
        if (calls >= kCallsBeforeReadout)
        {
            for (int i = 0; i < 2; ++i)
            {
                values[4 * i] = real[i].first.perLine(kWindowLines);
                values[4 * i + 1] = real[i].second.perLine(kWindowLines);
                values[4 * i + 2] = outside[i].first.perLine(kWindowLines);
                values[4 * i + 3] = outside[i].second.perLine(kWindowLines);
                values[8 + i] = fill[i].perLine(kFlushLines);
            }
            measured = true;
        }
    }

    bool checked = false;
    bool allowed = false;
    uint32_t external = 0;
    uint32_t calls = 0;
    PassTimes real[2];
    PassTimes outside[2];
    Shortest fill[2];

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
