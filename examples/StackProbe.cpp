// Stack probe for the Endless.
//
// Estimates how much stack the firmware gives a patch, without writing anything: it reports
// where the stack pointer is and what the memory below it looks like. Many firmwares fill their
// stacks with a fixed byte when they start, so that a long run of that byte below the stack
// pointer is stack that has never been used, and its length is the free space. The signal passes
// through unchanged.
//
// The footswitch steps through the values. The LED shows the value's number as long magenta
// flashes, then the value: one green flash per hundred, one blue per ten, one yellow per unit.
// Dim white is the gap between flashes. A value of 999 means 999 or more.
//
//   1. Which stack the audio call runs on: 1 the main stack, inside an interrupt handler;
//      2 the main stack, outside one; 3 a thread's own stack.
//   2. Where the stack pointer is, in KB above the start of on-chip RAM (0x20000000).
//   3. The fill byte of the longest run of one repeated non-zero byte below the stack pointer,
//      as a decimal number (165 is 0xA5, which FreeRTOS uses; 239 is 0xEF, which ThreadX uses).
//      0 means no such run of at least 256 bytes was found.
//   4. How far below the stack pointer that run starts, in hundreds of bytes. This is how deep
//      the stack has been used below this point before.
//   5. How long that run is, in hundreds of bytes. Values 4 and 5 together are the free stack.
//   6. As 4, for the longest run of zero bytes. Zeros are a weaker sign: they may be unused
//      stack or just empty memory.
//   7. As 5, for the longest run of zero bytes.
//   8. How far below the stack pointer the probe looked, in KB. It stops after 256 KB, at the
//      start of on-chip RAM, or at memory the processor's protection unit would not let it read.
//   9. How far above the stack pointer the top of the main stack is, in hundreds of bytes: what
//      is already in use above the audio call. Only meaningful if value 1 is 1 or 2.
//
// Results on one pedal, November 2026: 1, 126, 0, 0, 0, 914, 46, 126 and 16. The audio call runs
// in an interrupt handler on the main stack, which starts at the top of 128 KB of on-chip RAM,
// with 1.6 KB in use above the call. There is no fill pattern and no long run of zeros, so the
// size of the stack cannot be told this way.

#include "Patch.h"

namespace stackprobe
{
struct Run
{
    uint32_t value = 0;
    uint32_t topOffset = 0; // bytes below the starting point at which the run begins
    uint32_t bytes = 0;
};

struct Result
{
    Run pattern; // longest run of a repeated non-zero byte
    Run zeros;   // longest run of zeros
    uint32_t scannedBytes = 0;
};

// Whether all four bytes of a word are the same and not zero.
inline bool isFill(uint32_t word)
{
    const uint32_t byte = word & 0xFFu;
    return word != 0 && word == byte * 0x01010101u;
}

// Looks at `words` words going down in memory from just below `top`, and finds the longest runs.
inline Result scan(const uint32_t* top, uint32_t words)
{
    Result result;
    Run current;
    auto close = [&]() {
        Run& best = current.value == 0 ? result.zeros : result.pattern;
        if ((current.value == 0 || isFill(current.value)) && current.bytes > best.bytes)
        {
            best = current;
        }
    };
    for (uint32_t i = 0; i < words; ++i)
    {
        const uint32_t word = *(top - 1 - i);
        if (i == 0 || word != current.value)
        {
            if (i != 0)
            {
                close();
            }
            current.value = word;
            current.topOffset = i * 4;
            current.bytes = 0;
        }
        current.bytes += 4;
    }
    if (words > 0)
    {
        close();
    }
    // Short runs are coincidence, not a fill.
    if (result.pattern.bytes < 256)
    {
        result.pattern = Run{};
    }
    if (result.zeros.bytes < 256)
    {
        result.zeros = Run{};
    }
    result.scannedBytes = words * 4;
    return result;
}
} // namespace stackprobe

#if defined(__arm__)

namespace
{
inline volatile uint32_t& reg(uint32_t address)
{
    return *reinterpret_cast<volatile uint32_t*>(address);
}

constexpr uint32_t kRamStart = 0x20000000;
constexpr uint32_t kScanLimit = 256 * 1024;
constexpr uint32_t kChunk = 256;

constexpr uint32_t kVtor = 0xE000ED08;    // address of the vector table
constexpr uint32_t kMpuType = 0xE000ED90; // number of protection regions
constexpr uint32_t kMpuCtrl = 0xE000ED94; // bit 0 enabled, bit 2 default map for privileged code
constexpr uint32_t kMpuRnr = 0xE000ED98;  // region selection
constexpr uint32_t kMpuRbar = 0xE000ED9C; // selected region's base
constexpr uint32_t kMpuRasr = 0xE000EDA0; // selected region's size and permissions

constexpr int kValueCount = 9;

// The memory protection unit's regions, read once so the probe can tell what it may read.
struct Protection
{
    bool enabled = false;
    bool privilegedDefault = true;
    int regions = 0;
    uint32_t base[16] = {};
    uint32_t attributes[16] = {};

    void read()
    {
        const uint32_t control = reg(kMpuCtrl);
        enabled = (control & 1u) != 0;
        privilegedDefault = (control & 4u) != 0;
        regions = static_cast<int>((reg(kMpuType) >> 8) & 0xFFu);
        regions = regions > 16 ? 16 : regions;

        // The region selection register is shared, so interrupts are held off while it is used
        // and it is put back afterwards.
        uint32_t primask;
        __asm__ volatile("mrs %0, primask\n\tcpsid i" : "=r"(primask));
        const uint32_t saved = reg(kMpuRnr);
        for (int i = 0; i < regions; ++i)
        {
            reg(kMpuRnr) = static_cast<uint32_t>(i);
            base[i] = reg(kMpuRbar);
            attributes[i] = reg(kMpuRasr);
        }
        reg(kMpuRnr) = saved;
        __asm__ volatile("msr primask, %0" : : "r"(primask));
    }

    // Whether privileged code may read `address`. The highest-numbered region that covers an
    // address decides.
    bool readable(uint32_t address) const
    {
        if (!enabled)
        {
            return true;
        }
        for (int i = regions - 1; i >= 0; --i)
        {
            const uint32_t rasr = attributes[i];
            if ((rasr & 1u) == 0)
            {
                continue;
            }
            const uint32_t sizeField = (rasr >> 1) & 0x1Fu;
            if (sizeField < 4)
            {
                continue; // not a valid size
            }
            const uint32_t mask = sizeField >= 31 ? 0xFFFFFFFFu : (2u << sizeField) - 1u;
            const uint32_t start = base[i] & ~mask & ~0x1Fu;
            if ((address & ~mask) != start)
            {
                continue;
            }
            // Regions of 256 bytes or more are split into eight parts that can be switched off
            // one by one; a part that is off does not count as covered.
            if (sizeField >= 7)
            {
                const uint32_t part = ((address - start) >> (sizeField - 2)) & 7u;
                if ((rasr & (1u << (8 + part))) != 0)
                {
                    continue;
                }
            }
            const uint32_t access = (rasr >> 24) & 7u;
            return access != 0 && access != 4;
        }
        return privilegedDefault;
    }
};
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

        // Timeline in slots of 0.3 s: 4 per number flash (3 on, 1 off), 1 gap, then for hundreds,
        // tens and units: 2 per flash followed by a gap of 3.
        constexpr uint32_t kSlotSamples = kSampleRate * 3 / 10;
        uint32_t slot = (time - readoutStart) / kSlotSamples;
        const uint32_t digits = static_cast<uint32_t>(readoutValue / 100 + (readoutValue / 10) % 10 +
                                                      readoutValue % 10);
        const uint32_t length = 4u * static_cast<uint32_t>(readoutIndex + 1) + 10u + 2u * digits;
        const int index = selected;
        if (readoutIndex < 0 || slot >= length || index != readoutIndex)
        {
            readoutIndex = index;
            readoutValue = values[index] > 999 ? 999 : values[index];
            readoutStart = time;
            slot = 0;
        }
        const uint32_t markerSlots = 4u * static_cast<uint32_t>(readoutIndex + 1);
        const uint32_t counts[3] = { static_cast<uint32_t>(readoutValue / 100),
                                     static_cast<uint32_t>((readoutValue / 10) % 10),
                                     static_cast<uint32_t>(readoutValue % 10) };
        const Color colors[3] = { Color::kLightGreen, Color::kBlue, Color::kLightYellow };

        if (slot < markerSlots)
        {
            return (slot & 3u) != 3u ? Color::kMagenta : Color::kDimWhite;
        }
        slot -= markerSlots + 1u;
        for (int d = 0; d < 3; ++d)
        {
            if (slot < 2u * counts[d])
            {
                return (slot & 1u) == 0 ? colors[d] : Color::kDimWhite;
            }
            if (slot < 2u * counts[d] + 3u)
            {
                return Color::kDimWhite;
            }
            slot -= 2u * counts[d] + 3u;
        }
        return Color::kDimWhite;
    }

#if defined(STACK_PROBE_TEST)
    int valueForTest(int index) const { return values[index]; }
#endif

  private:
    [[gnu::noinline]] void measure()
    {
        uint32_t sp;
        uint32_t ipsr;
        uint32_t control;
        __asm__ volatile("mov %0, sp" : "=r"(sp));
        __asm__ volatile("mrs %0, ipsr" : "=r"(ipsr));
        __asm__ volatile("mrs %0, control" : "=r"(control));

        const bool handler = (ipsr & 0x1FFu) != 0;
        const bool mainStack = handler || (control & 2u) == 0;
        values[0] = handler ? 1 : (mainStack ? 2 : 3);
        values[1] = sp >= kRamStart ? static_cast<int>((sp - kRamStart) / 1024u) : 999;

        // Look only at on-chip RAM below the stack pointer, a chunk at a time, stopping at the
        // start of that RAM or at anything the protection unit would not let us read.
        Protection protection;
        protection.read();
        uint32_t top = sp & ~3u;
        uint32_t bottom = top;
        if (sp >= kRamStart && sp < kRamStart + 0x00100000u)
        {
            const uint32_t lowest = top - kRamStart > kScanLimit ? top - kScanLimit : kRamStart;
            while (bottom - lowest >= kChunk && protection.readable(bottom - kChunk) &&
                   protection.readable(bottom - 4))
            {
                bottom -= kChunk;
            }
        }
        const stackprobe::Result result =
          stackprobe::scan(reinterpret_cast<const uint32_t*>(top), (top - bottom) / 4u);

        values[2] = static_cast<int>(result.pattern.value & 0xFFu);
        values[3] = static_cast<int>(result.pattern.topOffset / 100u);
        values[4] = static_cast<int>(result.pattern.bytes / 100u);
        values[5] = static_cast<int>(result.zeros.topOffset / 100u);
        values[6] = static_cast<int>(result.zeros.bytes / 100u);
        values[7] = static_cast<int>(result.scannedBytes / 1024u);

        // The first entry of the vector table is where the main stack starts.
        const uint32_t mainTop = *reinterpret_cast<const uint32_t*>(reg(kVtor));
        values[8] = mainTop > sp && mainTop - sp < 99900u ? static_cast<int>((mainTop - sp) / 100u)
                                                         : 0;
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

#endif // __arm__
