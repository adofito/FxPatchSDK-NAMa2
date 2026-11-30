// Neural Amp Modeler A2-Lite inference, written for the Polyend Endless.
//
// A2-Lite is a WaveNet with 3 channels and 23 dilated-convolution layers, followed by a 16-tap
// head. This engine has no heap use and no dependencies; all signal history lives in memory
// supplied by the caller.
//
// The history of each layer can be kept as 32-bit floats or as 16-bit half floats. On the
// Endless, reading history is the largest cost, because the history of the long-dilation layers
// does not fit in the data cache; half floats halve that traffic at the price of ~11 bits of
// precision per stored value. Layers whose dilation is at least `halfFromDilation` use half
// floats; the rest use floats.
//
// The layer kernel works on tiles of six samples at a time, with every group of loads placed
// ahead of the multiply-accumulates that use them. On the Cortex-M7 a load that follows a
// multiply-accumulate stalls behind it, so this ordering matters more than anything else for
// speed. The structure follows the generated kernels of tone-3000/embedded (MIT).
//
// Reading a cache line that is not in the cache costs about 186 CPU cycles on the Endless, but a
// prefetch issued ahead of time hides nearly all of it. The data the model touches per block
// does not fit in the 32 KB data cache, so fetching old history keeps evicting weights and
// recent history. While the engine computes one layer it therefore prefetches everything the
// next layers will touch: their weights, the part of the ring they write, and the history they
// read.

#pragma once

#include <cstddef>
#include <cstdint>

// The kernels are written with every group of loads ahead of its multiply-accumulates. GCC's late
// scheduler would interleave them again.
#if defined(__arm__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize("no-schedule-insns2")
#endif

namespace a2lite
{
#if defined(__arm__)
using Half = __fp16;
#else
using Half = _Float16;
#endif

constexpr int kChannels = 3;
constexpr int kLayers = 23;
constexpr int kHeadTaps = 16;
constexpr int kTile = 6;

// The most samples taken through all the layers in one go. Measured on the pedal, blocks of 48,
// 96 and 132 samples cost the same CPU and blocks of 24 cost six points more; 48 needs the least
// stack and memory. Define A2LITE_MAX_BLOCK to try another size; it must be a multiple of kTile
// and even.
#if !defined(A2LITE_MAX_BLOCK)
#define A2LITE_MAX_BLOCK 48
#endif
constexpr int kMaxBlock = A2LITE_MAX_BLOCK;
static_assert(kMaxBlock % kTile == 0);

constexpr uint8_t kKernel[kLayers] = { 6, 6, 6, 6, 6, 6, 6, 6, 6,  6, 6, 6,
                                       6, 6, 15, 15, 6, 6, 6, 6, 6, 6, 6 };
constexpr uint8_t kDilation[kLayers] = { 1, 3,   7,   17, 41, 101, 239, 1,  3,  7,  17, 41,
                                         101, 239, 1, 13, 1,  3,   7,   17, 41, 101, 239 };

// Weights of one layer in a .nam file: conv (K*C*C), conv bias (C), input mixin (C), 1x1 (C*C),
// 1x1 bias (C).
constexpr int layerWeightCount(int kernel)
{
    return kernel * kChannels * kChannels + 3 * kChannels + kChannels * kChannels;
}

constexpr int totalWeightCount()
{
    int total = kChannels; // input rechannel
    for (int i = 0; i < kLayers; ++i)
    {
        total += layerWeightCount(kKernel[i]);
    }
    return total + kHeadTaps * kChannels + 1 + 1; // head conv, head bias, head scale
}

// 1871 for A2-Lite.
constexpr int kWeightCount = totalWeightCount();

// Samples of silence to run after a reset so that the output starts settled (the receptive
// field of the network).
constexpr int kPrewarmSamples = 6347;

// How far back a layer reads, in samples.
constexpr int lookback(int layer)
{
    return (kKernel[layer] - 1) * kDilation[layer];
}

// Live columns in a layer's history ring. Enough that writing a block never overwrites a column
// the same block still has to read, and an even number: a column of half floats is six bytes, so
// columns alternate between starting on a word and starting in the middle of one, and wrapping
// round an even ring keeps that alternation intact.
constexpr int ringColumns(int layer)
{
    const int columns = lookback(layer) + kMaxBlock;
    return columns + (columns & 1);
}

// The word-at-a-time reads rely on consecutive taps being an odd number of columns apart.
constexpr bool dilationsAreOdd()
{
    for (int i = 0; i < kLayers; ++i)
    {
        if (kDilation[i] % 2 == 0)
        {
            return false;
        }
    }
    return true;
}
static_assert(dilationsAreOdd());
static_assert(kMaxBlock % 2 == 0 && kTile % 2 == 0);

// Bytes used by a layer's ring: the live columns plus a mirror of the first kMaxBlock columns
// after the end, so that a block can always be read without wrapping.
constexpr size_t ringBytes(int layer, bool half)
{
    const size_t valueSize = half ? sizeof(Half) : sizeof(float);
    const size_t bytes = static_cast<size_t>(ringColumns(layer) + kMaxBlock) * kChannels * valueSize;
    // Rounded up to whole words, plus one more: half floats are read a word at a time, and a read
    // that starts in the middle of a word runs two bytes past the last column.
    return ((bytes + 3u) & ~size_t(3)) + 4u;
}

// Bytes of history memory needed for a given half-float threshold.
constexpr size_t stateBytes(int halfFromDilation)
{
    size_t bytes = 0;
    for (int i = 0; i < kLayers; ++i)
    {
        bytes += ringBytes(i, kDilation[i] >= halfFromDilation);
    }
    return bytes;
}

// Whether half floats go to and from memory two at a time, as one 32-bit word in an FP register
// that is then converted in place. On the Cortex-M7 the obvious way, a 16-bit load into a core
// register and a move to the FPU, costs four cycles per value, because the move alone takes about
// three; the word-at-a-time way costs one (measured with examples/MicroBench.cpp). Define as 0
// to get the plain code on ARM too, which the emulator test does to compare the two.
#if !defined(A2LITE_PAIRED_HALVES)
#if defined(__arm__)
#define A2LITE_PAIRED_HALVES 1
#else
#define A2LITE_PAIRED_HALVES 0
#endif
#endif

#if A2LITE_PAIRED_HALVES
namespace detail
{
// A float-sized object that may overlay memory of another type.
using Word = float __attribute__((may_alias));

// The low or the high half of the word at `address`, as a float. `address` must be a multiple of
// four. The load and the conversion are one piece of assembly so that the compiler cannot keep
// the loaded word for a later use: the kernels have no register to spare for that, and would
// spill accumulators to the stack.
[[gnu::always_inline]] inline float lowHalfAt(const uint8_t* address)
{
    float value;
    __asm__("vldr %0, %1\n\tvcvtb.f32.f16 %0, %0"
            : "=t"(value)
            : "Uv"(*reinterpret_cast<const Word*>(address)));
    return value;
}

[[gnu::always_inline]] inline float highHalfAt(const uint8_t* address)
{
    float value;
    __asm__("vldr %0, %1\n\tvcvtt.f32.f16 %0, %0"
            : "=t"(value)
            : "Uv"(*reinterpret_cast<const Word*>(address)));
    return value;
}

#if defined(A2LITE_CHECK_ALIGNMENT)
// Test builds count the word reads that would not have been aligned.
inline int misalignedReads = 0;
#endif

// Stores two values as the two halves of one word. `address` must be a multiple of four.
[[gnu::always_inline]] inline void storeHalfPair(uint8_t* address, float low, float high)
{
    float word;
    __asm__("vcvtb.f16.f32 %0, %1\n\tvcvtt.f16.f32 %0, %2" : "=&t"(word) : "t"(low), "t"(high));
    *reinterpret_cast<Word*>(address) = word;
}
} // namespace detail
#endif

// Use as `halfFromDilation` to keep every layer in floats.
constexpr int kNoHalf = 1000;

class Engine
{
  public:
    // Loads a capture. `fileOrder` is the "weights" array of the A2-Lite sub-model of a .nam
    // file, kWeightCount values long.
    void loadWeights(const float* fileOrder)
    {
        const float* src = fileOrder;
        for (int c = 0; c < kChannels; ++c)
        {
            rechannel[c] = *src++;
        }
        float* dst = layerWeights;
        for (int i = 0; i < kLayers; ++i)
        {
            const int K = kKernel[i];
            layerOffset[i] = static_cast<int>(dst - layerWeights);
            // The file stores the conv as [out][in][tap]; the kernels want [tap][in][out].
            for (int k = 0; k < K; ++k)
            {
                for (int in = 0; in < kChannels; ++in)
                {
                    for (int o = 0; o < kChannels; ++o)
                    {
                        *dst++ = src[(o * kChannels + in) * K + k];
                    }
                }
            }
            src += K * kChannels * kChannels;
            // Conv bias and input mixin are already in the order wanted.
            for (int j = 0; j < 2 * kChannels; ++j)
            {
                *dst++ = *src++;
            }
            // The file stores the 1x1 as [out][in]; the kernels want [in][out].
            for (int in = 0; in < kChannels; ++in)
            {
                for (int o = 0; o < kChannels; ++o)
                {
                    *dst++ = src[o * kChannels + in];
                }
            }
            src += kChannels * kChannels;
            // 1x1 bias.
            for (int j = 0; j < kChannels; ++j)
            {
                *dst++ = *src++;
            }
        }
        // The file stores the head as [in][tap]; the kernel wants [tap][in].
        for (int k = 0; k < kHeadTaps; ++k)
        {
            for (int c = 0; c < kChannels; ++c)
            {
                headWeights[k * kChannels + c] = src[c * kHeadTaps + k];
            }
        }
        src += kHeadTaps * kChannels;
        headBias = *src++;
        headScale = *src++;
    }

    // Binds the history memory (stateBytes(halfFromDilation) bytes, 4-byte aligned) and clears
    // the signal state.
    void setState(void* memory, int halfFromDilation)
    {
        auto* next = static_cast<uint8_t*>(memory);
        for (int i = 0; i < kLayers; ++i)
        {
            const bool half = kDilation[i] >= halfFromDilation;
            rings[i].data = next;
            rings[i].columns = ringColumns(i);
            rings[i].half = half;
            next += ringBytes(i, half);
        }
        stateBegin = static_cast<uint8_t*>(memory);
        stateEnd = next;
        reset();
    }

    // Clears the signal state.
    void reset()
    {
        for (uint8_t* p = stateBegin; p != stateEnd; ++p)
        {
            *p = 0;
        }
        for (float& value : headHistory)
        {
            value = 0.0f;
        }
        for (Ring& ring : rings)
        {
            ring.writePosition = 0;
        }
    }

    // Runs silence through the network so the output starts without a transient.
    void prewarm()
    {
        float silence[kMaxBlock];
        int remaining = kPrewarmSamples;
        while (remaining > 0)
        {
            const int n = remaining < kMaxBlock ? remaining : kMaxBlock;
            for (int i = 0; i < n; ++i)
            {
                silence[i] = 0.0f;
            }
            processBlock(silence, silence, n);
            remaining -= n;
        }
    }

    // Prefetching: `leadLayers` is how many layers ahead of the one being computed may be
    // prefetched; 0 switches prefetching off. Measured on the pedal: two layers ahead is best,
    // further ahead gains nothing. How many cache lines are requested per tap is fixed in
    // layerBlock: one for half-float history, two for float history.
    void setPrefetch(int leadLayers) { prefetchLead = leadLayers; }

    // For timing measurements only: takes at most this many samples through the layers at a
    // time, where normally it is kMaxBlock. This lets one build compare block sizes; the rings
    // stay sized for kMaxBlock.
    void setBlockLimit(int samples)
    {
        blockLimit = samples < kTile ? kTile : (samples > kMaxBlock ? kMaxBlock : samples);
    }

    // For timing measurements only: a positive value replaces every layer's dilation, which keeps
    // the history that is read inside the data cache. The output is then meaningless.
    void setDilationOverride(int dilation) { dilationOverride = dilation; }

    // For timing measurements only: reads the layers' weights from a copy somewhere else (for
    // example on the stack) when not null.
    void setWeightSource(const float* copy) { weightSource = copy; }
    const float* layerWeightData() const { return layerWeights; }
    static constexpr int kLayerWeightCount = kWeightCount;

    // Processes `count` mono samples; `out` may be the same buffer as `in`.
    void process(const float* in, float* out, int count)
    {
        while (count > 0)
        {
            const int n = count < blockLimit ? count : blockLimit;
            processBlock(in, out, n);
            in += n;
            out += n;
            count -= n;
        }
    }

  private:
    struct Ring
    {
        uint8_t* data;
        int columns;
        int writePosition;
        bool half;
    };

    // The memory each layer will touch during one block, as byte ranges, and a cursor that walks
    // through them one cache line at a time, in the order the layers run. The kernels call tick()
    // for every tap they compute, which spreads the requests out over the arithmetic. tick() runs
    // about 26 times per sample, so it is kept to a handful of instructions; everything else is
    // in advance().
    struct Prefetcher
    {
        static constexpr int kMaxRanges = 7; // weights, ring write, and up to five taps
        static constexpr uintptr_t kLineBytes = 32;

        struct Range
        {
            const uint8_t* begin;
            const uint8_t* end;
        };

        Range ranges[kLayers][kMaxRanges];
        int rangeCount[kLayers];

        int lead = 0;
        int currentLayer = 0;

        // Cursor: the next line to request and the end of its range. While there is nothing to
        // request (prefetching off, finished, or far enough ahead), `next` and `end` are both
        // null, so that tick() falls through to advance().
        int layer = kLayers;
        int range = 0;
        const uint8_t* next = nullptr;
        const uint8_t* end = nullptr;

        void add(int i, const void* begin, int bytes)
        {
            const auto* p = static_cast<const uint8_t*>(begin);
            ranges[i][rangeCount[i]++] = { p, p + bytes };
        }

        // Called when layer `i` starts: prefetching continues from the layer after it.
        void beginLayer(int i)
        {
            currentLayer = i;
            if (lead > 0 && layer <= i)
            {
                layer = i + 1;
                range = 0;
                load();
            }
        }

        // `lines` is how many cache lines to request: a constant at each call.
        [[gnu::always_inline]] void tick(int lines)
        {
            if (next >= end)
            {
                advance();
                return;
            }
            __builtin_prefetch(next);
            if (lines == 2)
            {
                __builtin_prefetch(next + kLineBytes);
                next += kLineBytes;
            }
            next += kLineBytes;
        }

      private:
        // Moves to the next range, or waits if that would be too far ahead. Inlined although it
        // rarely runs: a call inside the kernels would clobber the caller-saved FP registers, and
        // the compiler would then shuffle and spill the accumulators around it on every tap.
        [[gnu::always_inline]] void advance()
        {
            if (lead == 0 || layer >= kLayers)
            {
                return;
            }
            if (next != nullptr)
            {
                ++range;
            }
            load();
        }

        // Points the cursor at ranges[layer][range], skipping layers that have none.
        [[gnu::always_inline]] void load()
        {
            next = nullptr;
            end = nullptr;
            while (layer < kLayers && range >= rangeCount[layer])
            {
                ++layer;
                range = 0;
            }
            if (layer >= kLayers || layer > currentLayer + lead)
            {
                return;
            }
            const Range& r = ranges[layer][range];
            next = reinterpret_cast<const uint8_t*>(reinterpret_cast<uintptr_t>(r.begin) &
                                                    ~(kLineBytes - 1));
            end = r.end;
        }
    };

#if A2LITE_PAIRED_HALVES
    // Converts `count` floats to consecutive halves, two at a time where the address allows.
    static void storeHalves(Half* destination, const float* source, int count)
    {
        int i = 0;
        if (count > 0 && (reinterpret_cast<uintptr_t>(destination) & 2u) != 0)
        {
            destination[0] = static_cast<Half>(source[0]);
            i = 1;
        }
        uint8_t* bytes = reinterpret_cast<uint8_t*>(destination + i);
        for (; i + 2 <= count; i += 2, bytes += 4)
        {
            detail::storeHalfPair(bytes, source[i], source[i + 1]);
        }
        if (i < count)
        {
            destination[i] = static_cast<Half>(source[i]);
        }
    }
#endif

    // Appends a block of layer inputs to a ring, keeping the mirror up to date.
    template <typename T>
    static void pushBlock(T* ring, int position, int columns, const float* h, int n)
    {
#if A2LITE_PAIRED_HALVES
        if constexpr (sizeof(T) == sizeof(Half))
        {
            // The columns up to the end of the ring, then the ones that wrap round to its start.
            // Whatever lands in the first kMaxBlock columns is written to the mirror as well.
            const int first = n < columns - position ? n : columns - position;
            storeHalves(ring + position * 3, h, first * 3);
            if (position < kMaxBlock)
            {
                const int mirrored = first < kMaxBlock - position ? first : kMaxBlock - position;
                storeHalves(ring + (position + columns) * 3, h, mirrored * 3);
            }
            const int rest = n - first;
            if (rest > 0)
            {
                storeHalves(ring, h + first * 3, rest * 3);
                storeHalves(ring + columns * 3, h + first * 3, rest * 3);
            }
            return;
        }
#endif
        for (int f = 0; f < n; ++f)
        {
            int c = position + f;
            if (c >= columns)
            {
                c -= columns;
            }
            const T v0 = static_cast<T>(h[f * 3 + 0]);
            const T v1 = static_cast<T>(h[f * 3 + 1]);
            const T v2 = static_cast<T>(h[f * 3 + 2]);
            T* column = ring + c * 3;
            column[0] = v0;
            column[1] = v1;
            column[2] = v2;
            if (c < kMaxBlock)
            {
                T* mirror = column + columns * 3;
                mirror[0] = v0;
                mirror[1] = v1;
                mirror[2] = v2;
            }
        }
    }

// Keeps the listed values in FP registers at this point, so the loads that produced them stay
// together ahead of the multiply-accumulates. Without it GCC sinks each load to its first use.
#if defined(__arm__)
#define A2LITE_PIN9(a, b, c, d, e, f, g, h, i)                                                    \
    __asm__ volatile("" : "+w"(a), "+w"(b), "+w"(c), "+w"(d), "+w"(e), "+w"(f), "+w"(g), "+w"(h), \
                     "+w"(i))
#else
#define A2LITE_PIN9(a, b, c, d, e, f, g, h, i) ((void)0)
#endif

// Stops the compiler moving loads across this point. Placed at the start of each group, it keeps
// a group's loads from being hoisted into the previous group's multiply-accumulates, where each
// would stall (a load behind a multiply-accumulate costs about three cycles).
#if defined(__arm__)
#define A2LITE_LOADS_AFTER_HERE __asm__ volatile("" : : : "memory")
#else
#define A2LITE_LOADS_AFTER_HERE ((void)0)
#endif

// acc[frame][out] += weight[out] * value[frame], for six frames and three outputs.
#define A2LITE_MAC18(acc, w0, w1, w2, x0, x1, x2, x3, x4, x5)                                     \
    acc##00 = __builtin_fmaf(w0, x0, acc##00);                                                    \
    acc##10 = __builtin_fmaf(w0, x1, acc##10);                                                    \
    acc##20 = __builtin_fmaf(w0, x2, acc##20);                                                    \
    acc##30 = __builtin_fmaf(w0, x3, acc##30);                                                    \
    acc##40 = __builtin_fmaf(w0, x4, acc##40);                                                    \
    acc##50 = __builtin_fmaf(w0, x5, acc##50);                                                    \
    acc##01 = __builtin_fmaf(w1, x0, acc##01);                                                    \
    acc##11 = __builtin_fmaf(w1, x1, acc##11);                                                    \
    acc##21 = __builtin_fmaf(w1, x2, acc##21);                                                    \
    acc##31 = __builtin_fmaf(w1, x3, acc##31);                                                    \
    acc##41 = __builtin_fmaf(w1, x4, acc##41);                                                    \
    acc##51 = __builtin_fmaf(w1, x5, acc##51);                                                    \
    acc##02 = __builtin_fmaf(w2, x0, acc##02);                                                    \
    acc##12 = __builtin_fmaf(w2, x1, acc##12);                                                    \
    acc##22 = __builtin_fmaf(w2, x2, acc##22);                                                    \
    acc##32 = __builtin_fmaf(w2, x3, acc##32);                                                    \
    acc##42 = __builtin_fmaf(w2, x4, acc##42);                                                    \
    acc##52 = __builtin_fmaf(w2, x5, acc##52)

// Applies `M(frame, out)` to all eighteen accumulators of a tile.
#define A2LITE_EACH18(M)                                                                          \
    M(0, 0) M(0, 1) M(0, 2) M(1, 0) M(1, 1) M(1, 2) M(2, 0) M(2, 1) M(2, 2)                       \
    M(3, 0) M(3, 1) M(3, 2) M(4, 0) M(4, 1) M(4, 2) M(5, 0) M(5, 1) M(5, 2)

    // One layer over a block. `ring` already holds this block's inputs, starting at column
    // `position`. `h` is the layer input on entry and the next layer's input on exit; `head`
    // accumulates the activations of every layer. Weights: conv [tap][in][out], conv bias,
    // mixin, 1x1 [in][out], 1x1 bias.
    // `FirstTapOdd` says whether the oldest tap starts in the middle of a word (half floats only).
    template <int K, typename T, bool FirstTapOdd>
    [[gnu::noinline]] static void layerBlock(const float* __restrict w, const T* __restrict ring,
                                             int position, int columns, int dilation,
                                             const float* __restrict x, float* __restrict h,
                                             float* __restrict head, int n, bool last,
                                             Prefetcher& prefetcher)
    {
        // Cache lines requested per tap. Float history moves twice the bytes of half floats, and
        // two lines per tap measured two points better for it on the pedal; for half floats two
        // lines measured slower.
        constexpr int kPrefetchLines = sizeof(T) == sizeof(float) ? 2 : 1;
        const T* tap[K];
        for (int k = 0; k < K; ++k)
        {
            int c = position - (K - 1 - k) * dilation;
            if (c < 0)
            {
                c += columns;
            }
            tap[k] = ring + c * 3;
        }
        const float* __restrict bias = w + K * 9;
        const float* __restrict mixin = bias + 3;
        const float* __restrict l = mixin + 3;
        const float* __restrict lb = l + 9;

        int f = 0;
        for (; f + kTile <= n; f += kTile)
        {
            // Dilated convolution: 18 accumulators, a[frame][out].
#define A2LITE_INIT(t, o) float a##t##o = bias[o];
            A2LITE_EACH18(A2LITE_INIT)
#undef A2LITE_INIT
            const float* __restrict wk = w;
// One tap: six columns starting at `xk`, three channels each, against nine weights.
#define A2LITE_TAP(xk)                                                                            \
    for (int j = 0; j < kChannels; ++j)                                                           \
    {                                                                                             \
        A2LITE_LOADS_AFTER_HERE;                                                                  \
        float x0 = (xk)[j];                                                                       \
        float x1 = (xk)[3 + j];                                                                   \
        float x2 = (xk)[6 + j];                                                                   \
        float x3 = (xk)[9 + j];                                                                   \
        float x4 = (xk)[12 + j];                                                                  \
        float x5 = (xk)[15 + j];                                                                  \
        float w0 = wk[0];                                                                         \
        float w1 = wk[1];                                                                         \
        float w2 = wk[2];                                                                         \
        wk += 3;                                                                                  \
        A2LITE_PIN9(x0, x1, x2, x3, x4, x5, w0, w1, w2);                                          \
        A2LITE_MAC18(a, w0, w1, w2, x0, x1, x2, x3, x4, x5);                                      \
    }
#if A2LITE_PAIRED_HALVES
// The same for half floats, read a word at a time. `base` is a word-aligned address and `first`
// the position, counted in halves from it, of the group's first value; the six values of a group
// are three halves apart. Odd positions are the high half of their word.
#define A2LITE_HALF(base, index)                                                                  \
    (((index) & 1) != 0 ? detail::highHalfAt((base) + 4 * ((index) >> 1))                         \
                        : detail::lowHalfAt((base) + 4 * ((index) >> 1)))
#define A2LITE_HALF_GROUP(base, first)                                                            \
    {                                                                                             \
        A2LITE_LOADS_AFTER_HERE;                                                                  \
        float x0 = A2LITE_HALF(base, (first));                                                    \
        float x1 = A2LITE_HALF(base, (first) + 3);                                                \
        float x2 = A2LITE_HALF(base, (first) + 6);                                                \
        float x3 = A2LITE_HALF(base, (first) + 9);                                                \
        float x4 = A2LITE_HALF(base, (first) + 12);                                               \
        float x5 = A2LITE_HALF(base, (first) + 15);                                               \
        float w0 = wk[0];                                                                         \
        float w1 = wk[1];                                                                         \
        float w2 = wk[2];                                                                         \
        wk += 3;                                                                                  \
        A2LITE_PIN9(x0, x1, x2, x3, x4, x5, w0, w1, w2);                                          \
        A2LITE_MAC18(a, w0, w1, w2, x0, x1, x2, x3, x4, x5);                                      \
    }
#define A2LITE_HALF_TAP(base, offset)                                                             \
    A2LITE_HALF_GROUP(base, (offset))                                                             \
    A2LITE_HALF_GROUP(base, (offset) + 1)                                                         \
    A2LITE_HALF_GROUP(base, (offset) + 2)
#if defined(A2LITE_CHECK_ALIGNMENT)
#define A2LITE_COUNT_MISALIGNED(address)                                                          \
    detail::misalignedReads += (reinterpret_cast<uintptr_t>(address) & 3u) != 0 ? 1 : 0;
#else
#define A2LITE_COUNT_MISALIGNED(address)
#endif
#endif
// One tap read from the ring. For half floats, `odd` says whether its tile starts in the middle
// of a word, in which case reading starts from the word that contains its first half.
#if A2LITE_PAIRED_HALVES
#define A2LITE_RING_TAP(k, odd)                                                                   \
    {                                                                                             \
        prefetcher.tick(kPrefetchLines);                                                                        \
        const T* __restrict xk = tap[k] + f * 3;                                                  \
        if constexpr (sizeof(T) == sizeof(Half))                                                  \
        {                                                                                         \
            const uint8_t* word = reinterpret_cast<const uint8_t*>(xk) - ((odd) ? 2 : 0);         \
            A2LITE_COUNT_MISALIGNED(word)                                                         \
            if (odd)                                                                              \
            {                                                                                     \
                A2LITE_HALF_TAP(word, 1)                                                          \
            }                                                                                     \
            else                                                                                  \
            {                                                                                     \
                A2LITE_HALF_TAP(word, 0)                                                          \
            }                                                                                     \
        }                                                                                         \
        else                                                                                      \
        {                                                                                         \
            A2LITE_TAP(xk)                                                                        \
        }                                                                                         \
    }
#else
#define A2LITE_RING_TAP(k, odd)                                                                   \
    {                                                                                             \
        prefetcher.tick(kPrefetchLines);                                                                        \
        const T* __restrict xk = tap[k] + f * 3;                                                  \
        A2LITE_TAP(xk)                                                                            \
    }
#endif
            // Consecutive taps alternate between the two alignments, so they are taken in pairs
            // and no tap has to test which one it is.
            const int ringTaps = K - 1;
            int k = 0;
            for (; k + 2 <= ringTaps; k += 2)
            {
                A2LITE_RING_TAP(k, FirstTapOdd)
                A2LITE_RING_TAP(k + 1, !FirstTapOdd)
            }
            if (k < ringTaps)
            {
                A2LITE_RING_TAP(k, FirstTapOdd)
            }
#undef A2LITE_RING_TAP
            {
                // The newest tap would read what this block has just put in the ring. The same
                // values are still in `h`, in full precision and with no conversion to do, so it
                // reads them there: two points of CPU less on the pedal than reading them back,
                // and no rounding of that tap. The residual below only overwrites this tile's
                // part of `h` once its convolution is done.
                prefetcher.tick(kPrefetchLines);
                const float* __restrict xk = h + f * 3;
                A2LITE_TAP(xk)
            }
#undef A2LITE_TAP
#if A2LITE_PAIRED_HALVES
#undef A2LITE_HALF
#undef A2LITE_HALF_GROUP
#undef A2LITE_HALF_TAP
#undef A2LITE_COUNT_MISALIGNED
#endif

            // Input mixin.
            {
                A2LITE_LOADS_AFTER_HERE;
                float x0 = x[f];
                float x1 = x[f + 1];
                float x2 = x[f + 2];
                float x3 = x[f + 3];
                float x4 = x[f + 4];
                float x5 = x[f + 5];
                float w0 = mixin[0];
                float w1 = mixin[1];
                float w2 = mixin[2];
                A2LITE_PIN9(x0, x1, x2, x3, x4, x5, w0, w1, w2);
                A2LITE_MAC18(a, w0, w1, w2, x0, x1, x2, x3, x4, x5);
            }

            // LeakyReLU(0.01): max(z, 0.01 z) is z for z >= 0 and 0.01 z otherwise.
#define A2LITE_LEAKY(t, o) a##t##o = __builtin_fmaxf(a##t##o, 0.01f * a##t##o);
            A2LITE_EACH18(A2LITE_LEAKY)
#undef A2LITE_LEAKY

            // Keep the activations for the residual, and add them to the head.
            float act[kTile * 3];
            float* __restrict headF = head + f * 3;
#define A2LITE_STORE(t, o) act[t * 3 + o] = a##t##o;
            A2LITE_EACH18(A2LITE_STORE)
#undef A2LITE_STORE
#define A2LITE_HEAD(t, o) headF[t * 3 + o] += a##t##o;
            A2LITE_EACH18(A2LITE_HEAD)
#undef A2LITE_HEAD

            if (!last)
            {
                // Residual: h += 1x1(activation) + bias.
                float* __restrict hf = h + f * 3;
#define A2LITE_RINIT(t, o) float r##t##o = hf[t * 3 + o] + lb[o];
                A2LITE_EACH18(A2LITE_RINIT)
#undef A2LITE_RINIT
                for (int j = 0; j < kChannels; ++j)
                {
                    A2LITE_LOADS_AFTER_HERE;
                    float x0 = act[j];
                    float x1 = act[3 + j];
                    float x2 = act[6 + j];
                    float x3 = act[9 + j];
                    float x4 = act[12 + j];
                    float x5 = act[15 + j];
                    float w0 = l[j * 3];
                    float w1 = l[j * 3 + 1];
                    float w2 = l[j * 3 + 2];
                    A2LITE_PIN9(x0, x1, x2, x3, x4, x5, w0, w1, w2);
                    A2LITE_MAC18(r, w0, w1, w2, x0, x1, x2, x3, x4, x5);
                }
#define A2LITE_RSTORE(t, o) hf[t * 3 + o] = r##t##o;
                A2LITE_EACH18(A2LITE_RSTORE)
#undef A2LITE_RSTORE
            }
        }

        // Frames left over when the block is not a multiple of the tile size.
        for (; f < n; ++f)
        {
            float z0 = bias[0];
            float z1 = bias[1];
            float z2 = bias[2];
            for (int k = 0; k < K; ++k)
            {
                const float* wk = w + k * 9;
                float p0;
                float p1;
                float p2;
                if (k == K - 1)
                {
                    p0 = h[f * 3];
                    p1 = h[f * 3 + 1];
                    p2 = h[f * 3 + 2];
                }
                else
                {
                    const T* p = tap[k] + f * 3;
                    p0 = p[0];
                    p1 = p[1];
                    p2 = p[2];
                }
                z0 += wk[0] * p0 + wk[3] * p1 + wk[6] * p2;
                z1 += wk[1] * p0 + wk[4] * p1 + wk[7] * p2;
                z2 += wk[2] * p0 + wk[5] * p1 + wk[8] * p2;
            }
            const float xf = x[f];
            z0 += mixin[0] * xf;
            z1 += mixin[1] * xf;
            z2 += mixin[2] * xf;
            z0 = z0 >= 0.0f ? z0 : 0.01f * z0;
            z1 = z1 >= 0.0f ? z1 : 0.01f * z1;
            z2 = z2 >= 0.0f ? z2 : 0.01f * z2;
            head[f * 3 + 0] += z0;
            head[f * 3 + 1] += z1;
            head[f * 3 + 2] += z2;
            if (!last)
            {
                float* hf = h + f * 3;
                hf[0] += lb[0] + l[0] * z0 + l[3] * z1 + l[6] * z2;
                hf[1] += lb[1] + l[1] * z0 + l[4] * z1 + l[7] * z2;
                hf[2] += lb[2] + l[2] * z0 + l[5] * z1 + l[8] * z2;
            }
        }
    }

#undef A2LITE_PIN9
#undef A2LITE_LOADS_AFTER_HERE
#undef A2LITE_MAC18
#undef A2LITE_EACH18

    template <int K, typename T>
    static void runLayer(const float* w, Ring& ring, int dilation, const float* x, float* h,
                         float* head, int n, bool last, Prefetcher& prefetcher)
    {
        T* data = reinterpret_cast<T*>(ring.data);
        pushBlock<T>(data, ring.writePosition, ring.columns, h, n);
        // Whether the oldest tap's first column starts in the middle of a word. The ring starts
        // on a word and has an even number of columns, so this is just the column's parity.
        const bool firstTapOdd =
          sizeof(T) == sizeof(Half) && ((ring.writePosition - (K - 1) * dilation) & 1) != 0;
        const int position = ring.writePosition;
        const int columns = ring.columns;
        if (firstTapOdd)
        {
            layerBlock<K, T, true>(w, data, position, columns, dilation, x, h, head, n, last,
                                   prefetcher);
        }
        else
        {
            layerBlock<K, T, false>(w, data, position, columns, dilation, x, h, head, n, last,
                                    prefetcher);
        }
        ring.writePosition += n;
        if (ring.writePosition >= ring.columns)
        {
            ring.writePosition -= ring.columns;
        }
    }

    void processBlock(const float* in, float* out, int n)
    {
        float x[kMaxBlock];
        float h[kMaxBlock * kChannels];
        // The head needs the previous kHeadTaps - 1 columns in front of this block's.
        float* head = headHistory + (kHeadTaps - 1) * kChannels;
        const float* weightBase = weightSource != nullptr ? weightSource : layerWeights;

        for (int f = 0; f < n; ++f)
        {
            const float xf = in[f];
            x[f] = xf;
            h[f * kChannels + 0] = rechannel[0] * xf;
            h[f * kChannels + 1] = rechannel[1] * xf;
            h[f * kChannels + 2] = rechannel[2] * xf;
            head[f * kChannels + 0] = 0.0f;
            head[f * kChannels + 1] = 0.0f;
            head[f * kChannels + 2] = 0.0f;
        }

        // Plan the prefetches for this block.
        Prefetcher prefetcher;
        prefetcher.lead = prefetchLead;
        for (int i = 0; i < kLayers; ++i)
        {
            prefetcher.rangeCount[i] = 0;
            if (prefetchLead == 0)
            {
                continue;
            }
            const int K = kKernel[i];
            const int dilation = dilationOverride > 0 ? dilationOverride : kDilation[i];
            const Ring& ring = rings[i];
            const int columnBytes =
              kChannels * (ring.half ? static_cast<int>(sizeof(Half)) : static_cast<int>(sizeof(float)));
            // Adds `count` columns starting `back` columns before this block. A stretch that
            // runs off the end of the ring continues into the mirror, as the reads do; anything
            // past the mirror is left out.
            auto addColumns = [&](int back, int count) {
                int c = ring.writePosition - back;
                if (c < 0)
                {
                    c += ring.columns;
                }
                const int available = ring.columns + kMaxBlock - c;
                prefetcher.add(i, ring.data + c * columnBytes,
                               (count < available ? count : available) * columnBytes);
            };

            prefetcher.add(i, weightBase + layerOffset[i],
                           layerWeightCount(K) * static_cast<int>(sizeof(float)));
            // The columns this block writes.
            addColumns(0, n);
            if (K == 6 && dilation >= n)
            {
                // The older taps read separate stretches of history.
                for (int k = 0; k < K - 1; ++k)
                {
                    addColumns((K - 1 - k) * dilation, n);
                }
            }
            else
            {
                // The taps overlap: one stretch from the oldest column up to the block.
                addColumns((K - 1) * dilation, (K - 1) * dilation);
            }
        }
        prefetcher.layer = prefetchLead > 0 ? 0 : kLayers;

        for (int i = 0; i < kLayers; ++i)
        {
            const float* w = weightBase + layerOffset[i];
            Ring& ring = rings[i];
            const bool last = i == kLayers - 1;
            const int dilation = dilationOverride > 0 ? dilationOverride : kDilation[i];
            prefetcher.beginLayer(i);
            if (ring.half)
            {
                if (kKernel[i] == 6)
                {
                    runLayer<6, Half>(w, ring, dilation, x, h, head, n, last, prefetcher);
                }
                else
                {
                    runLayer<15, Half>(w, ring, dilation, x, h, head, n, last, prefetcher);
                }
            }
            else if (kKernel[i] == 6)
            {
                runLayer<6, float>(w, ring, dilation, x, h, head, n, last, prefetcher);
            }
            else
            {
                runLayer<15, float>(w, ring, dilation, x, h, head, n, last, prefetcher);
            }
        }

        // Head: 16-tap convolution over the summed activations. Tap 15 is the current sample.
        for (int f = 0; f < n; ++f)
        {
            const float* column = headHistory + f * kChannels;
            float y = headBias;
            for (int k = 0; k < kHeadTaps; ++k)
            {
                const float* p = column + k * kChannels;
                const float* wk = headWeights + k * kChannels;
                y += wk[0] * p[0] + wk[1] * p[1] + wk[2] * p[2];
            }
            out[f] = headScale * y;
        }

        // Keep the last kHeadTaps - 1 columns for the next block.
        const int keep = (kHeadTaps - 1) * kChannels;
        for (int j = 0; j < keep; ++j)
        {
            headHistory[j] = headHistory[n * kChannels + j];
        }
    }

    float rechannel[kChannels] = {};
    float layerWeights[kWeightCount] = {};
    int layerOffset[kLayers] = {};
    float headWeights[kHeadTaps * kChannels] = {};
    float headBias = 0.0f;
    float headScale = 0.0f;

    Ring rings[kLayers] = {};
    int dilationOverride = 0;
    int blockLimit = kMaxBlock;
    const float* weightSource = nullptr;
    int prefetchLead = 1;
    uint8_t* stateBegin = nullptr;
    uint8_t* stateEnd = nullptr;
    float headHistory[(kHeadTaps - 1 + kMaxBlock) * kChannels] = {};
};
} // namespace a2lite

#if defined(__arm__) && defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif
