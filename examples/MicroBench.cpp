// Instruction timing probe for the Endless.
//
// Measures how many CPU cycles short sequences of floating-point instructions take on the
// pedal's Cortex-M7, to find out which arrangement of loads and arithmetic is fastest. The
// method is the one used at https://www.quinapalus.com/cm7cycles.html: each sequence is run in
// a loop twice, once with one copy per iteration and once with three, and the difference gives
// the cost of the sequence free of loop overhead. The smallest time seen over a second is used,
// which discards runs disturbed by interrupts.
//
// The footswitch steps through the tests. The LED shows the test number as long magenta flashes,
// then the result in tenths of a cycle: one blue flash per whole cycle and one yellow flash per
// tenth. Example: test 3 at 1.2 cycles is 3 magenta, 1 blue, 2 yellow. Steady dim white means the
// test is still being measured. The signal passes through unchanged.
//
// Registers in the sequences: s0 to s17 are the 18 accumulators of a tile, s18 to s23 the six
// history values, s24 to s26 the three weights, s27 to s31 spare. All data is zero.
//
// Results on one pedal, November 2026, for tests 1 to 8: 1.0, 1.6, 2.5, 2.4, 3.3, 4.0, 4.0 and
// 1.0 cycles. CLAUDE.md says what follows from them.
//
//   1. 18 multiply-accumulates into 18 different registers. Result: cycles per multiply-accumulate.
//   2. Float history: 9 loads, then 18 multiply-accumulates. Result: cycles per multiply-accumulate.
//   3. Float history: the same 9 loads, each placed after an unrelated multiply-accumulate. Result: cycles per multiply-accumulate.
//   4. Half history: load, move and convert 6 values, 3 loads, then 18 multiply-accumulates. Result: cycles per multiply-accumulate.
//   5. Half history: the same work, staggered between the multiply-accumulates. Result: cycles per multiply-accumulate.
//   6. A multiply-accumulate followed by an unrelated core-to-FPU move. Result: cycles per pair.
//   7. Load a half, move it to the FPU, convert it. Result: cycles per value.
//   8. One 32-bit FP load, then convert its two halves. Result: cycles per value.

#include "Patch.h"

extern "C"
{
void mb_test1a(const void* data, int loops);
void mb_test1b(const void* data, int loops);
void mb_test2a(const void* data, int loops);
void mb_test2b(const void* data, int loops);
void mb_test3a(const void* data, int loops);
void mb_test3b(const void* data, int loops);
void mb_test4a(const void* data, int loops);
void mb_test4b(const void* data, int loops);
void mb_test5a(const void* data, int loops);
void mb_test5b(const void* data, int loops);
void mb_test6a(const void* data, int loops);
void mb_test6b(const void* data, int loops);
void mb_test7a(const void* data, int loops);
void mb_test7b(const void* data, int loops);
void mb_test8a(const void* data, int loops);
void mb_test8b(const void* data, int loops);
}

// clang-format off
__asm__(R"(
.syntax unified
.thumb
@ Test 1: 18 multiply-accumulates into 18 different registers
.macro MB_UNIT_1
    vfma.f32 s0, s24, s18
    vfma.f32 s3, s24, s19
    vfma.f32 s6, s24, s20
    vfma.f32 s9, s24, s21
    vfma.f32 s12, s24, s22
    vfma.f32 s15, s24, s23
    vfma.f32 s1, s25, s18
    vfma.f32 s4, s25, s19
    vfma.f32 s7, s25, s20
    vfma.f32 s10, s25, s21
    vfma.f32 s13, s25, s22
    vfma.f32 s16, s25, s23
    vfma.f32 s2, s26, s18
    vfma.f32 s5, s26, s19
    vfma.f32 s8, s26, s20
    vfma.f32 s11, s26, s21
    vfma.f32 s14, s26, s22
    vfma.f32 s17, s26, s23
.endm
.section .text.mb_test1a, "ax", %progbits
.balign 32
.global mb_test1a
.thumb_func
.type mb_test1a, %function
mb_test1a:
    push {r4-r11, lr}
    vpush {d8-d15}
    vldmia r0, {d0-d15}
    mov r12, r1
1:
    MB_UNIT_1
    subs r12, r12, #1
    bne.w 1b
    vpop {d8-d15}
    pop {r4-r11, pc}

.section .text.mb_test1b, "ax", %progbits
.balign 32
.global mb_test1b
.thumb_func
.type mb_test1b, %function
mb_test1b:
    push {r4-r11, lr}
    vpush {d8-d15}
    vldmia r0, {d0-d15}
    mov r12, r1
1:
    MB_UNIT_1
    MB_UNIT_1
    MB_UNIT_1
    subs r12, r12, #1
    bne.w 1b
    vpop {d8-d15}
    pop {r4-r11, pc}

@ Test 2: float history: 9 loads, then 18 multiply-accumulates
.macro MB_UNIT_2
    vldr s18, [r0, #0]
    vldr s19, [r0, #12]
    vldr s20, [r0, #24]
    vldr s21, [r0, #36]
    vldr s22, [r0, #48]
    vldr s23, [r0, #60]
    vldr s24, [r0, #72]
    vldr s25, [r0, #76]
    vldr s26, [r0, #80]
    vfma.f32 s0, s24, s18
    vfma.f32 s3, s24, s19
    vfma.f32 s6, s24, s20
    vfma.f32 s9, s24, s21
    vfma.f32 s12, s24, s22
    vfma.f32 s15, s24, s23
    vfma.f32 s1, s25, s18
    vfma.f32 s4, s25, s19
    vfma.f32 s7, s25, s20
    vfma.f32 s10, s25, s21
    vfma.f32 s13, s25, s22
    vfma.f32 s16, s25, s23
    vfma.f32 s2, s26, s18
    vfma.f32 s5, s26, s19
    vfma.f32 s8, s26, s20
    vfma.f32 s11, s26, s21
    vfma.f32 s14, s26, s22
    vfma.f32 s17, s26, s23
.endm
.section .text.mb_test2a, "ax", %progbits
.balign 32
.global mb_test2a
.thumb_func
.type mb_test2a, %function
mb_test2a:
    push {r4-r11, lr}
    vpush {d8-d15}
    vldmia r0, {d0-d15}
    mov r12, r1
1:
    MB_UNIT_2
    subs r12, r12, #1
    bne.w 1b
    vpop {d8-d15}
    pop {r4-r11, pc}

.section .text.mb_test2b, "ax", %progbits
.balign 32
.global mb_test2b
.thumb_func
.type mb_test2b, %function
mb_test2b:
    push {r4-r11, lr}
    vpush {d8-d15}
    vldmia r0, {d0-d15}
    mov r12, r1
1:
    MB_UNIT_2
    MB_UNIT_2
    MB_UNIT_2
    subs r12, r12, #1
    bne.w 1b
    vpop {d8-d15}
    pop {r4-r11, pc}

@ Test 3: float history: the same 9 loads, each placed after an unrelated multiply-accumulate
.macro MB_UNIT_3
    vfma.f32 s0, s24, s18
    vldr s23, [r0, #60]
    vfma.f32 s1, s25, s18
    vfma.f32 s2, s26, s18
    vfma.f32 s3, s24, s19
    vldr s18, [r0, #0]
    vfma.f32 s4, s25, s19
    vfma.f32 s5, s26, s19
    vfma.f32 s6, s24, s20
    vldr s19, [r0, #12]
    vfma.f32 s7, s25, s20
    vldr s27, [r0, #72]
    vfma.f32 s8, s26, s20
    vfma.f32 s9, s24, s21
    vldr s20, [r0, #24]
    vfma.f32 s10, s25, s21
    vldr s28, [r0, #76]
    vfma.f32 s11, s26, s21
    vfma.f32 s12, s24, s22
    vldr s21, [r0, #36]
    vfma.f32 s13, s25, s22
    vldr s29, [r0, #80]
    vfma.f32 s14, s26, s22
    vfma.f32 s15, s24, s23
    vldr s22, [r0, #48]
    vfma.f32 s16, s25, s23
    vfma.f32 s17, s26, s23
.endm
.section .text.mb_test3a, "ax", %progbits
.balign 32
.global mb_test3a
.thumb_func
.type mb_test3a, %function
mb_test3a:
    push {r4-r11, lr}
    vpush {d8-d15}
    vldmia r0, {d0-d15}
    mov r12, r1
1:
    MB_UNIT_3
    subs r12, r12, #1
    bne.w 1b
    vpop {d8-d15}
    pop {r4-r11, pc}

.section .text.mb_test3b, "ax", %progbits
.balign 32
.global mb_test3b
.thumb_func
.type mb_test3b, %function
mb_test3b:
    push {r4-r11, lr}
    vpush {d8-d15}
    vldmia r0, {d0-d15}
    mov r12, r1
1:
    MB_UNIT_3
    MB_UNIT_3
    MB_UNIT_3
    subs r12, r12, #1
    bne.w 1b
    vpop {d8-d15}
    pop {r4-r11, pc}

@ Test 4: half history: load, move and convert 6 values, 3 loads, then 18 multiply-accumulates
.macro MB_UNIT_4
    ldrh r2, [r0, #0]
    vmov s27, r2
    vcvtb.f32.f16 s18, s27
    ldrh r2, [r0, #6]
    vmov s27, r2
    vcvtb.f32.f16 s19, s27
    ldrh r2, [r0, #12]
    vmov s27, r2
    vcvtb.f32.f16 s20, s27
    ldrh r2, [r0, #18]
    vmov s27, r2
    vcvtb.f32.f16 s21, s27
    ldrh r2, [r0, #24]
    vmov s27, r2
    vcvtb.f32.f16 s22, s27
    ldrh r2, [r0, #30]
    vmov s27, r2
    vcvtb.f32.f16 s23, s27
    vldr s24, [r0, #72]
    vldr s25, [r0, #76]
    vldr s26, [r0, #80]
    vfma.f32 s0, s24, s18
    vfma.f32 s3, s24, s19
    vfma.f32 s6, s24, s20
    vfma.f32 s9, s24, s21
    vfma.f32 s12, s24, s22
    vfma.f32 s15, s24, s23
    vfma.f32 s1, s25, s18
    vfma.f32 s4, s25, s19
    vfma.f32 s7, s25, s20
    vfma.f32 s10, s25, s21
    vfma.f32 s13, s25, s22
    vfma.f32 s16, s25, s23
    vfma.f32 s2, s26, s18
    vfma.f32 s5, s26, s19
    vfma.f32 s8, s26, s20
    vfma.f32 s11, s26, s21
    vfma.f32 s14, s26, s22
    vfma.f32 s17, s26, s23
.endm
.section .text.mb_test4a, "ax", %progbits
.balign 32
.global mb_test4a
.thumb_func
.type mb_test4a, %function
mb_test4a:
    push {r4-r11, lr}
    vpush {d8-d15}
    vldmia r0, {d0-d15}
    mov r12, r1
1:
    MB_UNIT_4
    subs r12, r12, #1
    bne.w 1b
    vpop {d8-d15}
    pop {r4-r11, pc}

.section .text.mb_test4b, "ax", %progbits
.balign 32
.global mb_test4b
.thumb_func
.type mb_test4b, %function
mb_test4b:
    push {r4-r11, lr}
    vpush {d8-d15}
    vldmia r0, {d0-d15}
    mov r12, r1
1:
    MB_UNIT_4
    MB_UNIT_4
    MB_UNIT_4
    subs r12, r12, #1
    bne.w 1b
    vpop {d8-d15}
    pop {r4-r11, pc}

@ Test 5: half history: the same work, staggered between the multiply-accumulates
.macro MB_UNIT_5
    vfma.f32 s0, s24, s18
    ldrh r2, [r0, #0]
    vmov s23, r7
    vfma.f32 s1, s25, s18
    vcvtb.f32.f16 s23, s23
    vfma.f32 s2, s26, s18
    vfma.f32 s3, s24, s19
    ldrh r3, [r0, #6]
    vmov s18, r2
    vfma.f32 s4, s25, s19
    vcvtb.f32.f16 s18, s18
    vfma.f32 s5, s26, s19
    vfma.f32 s6, s24, s20
    ldrh r4, [r0, #12]
    vmov s19, r3
    vfma.f32 s7, s25, s20
    vcvtb.f32.f16 s19, s19
    vfma.f32 s8, s26, s20
    vldr s27, [r0, #72]
    vfma.f32 s9, s24, s21
    ldrh r5, [r0, #18]
    vmov s20, r4
    vfma.f32 s10, s25, s21
    vcvtb.f32.f16 s20, s20
    vfma.f32 s11, s26, s21
    vldr s28, [r0, #76]
    vfma.f32 s12, s24, s22
    ldrh r6, [r0, #24]
    vmov s21, r5
    vfma.f32 s13, s25, s22
    vcvtb.f32.f16 s21, s21
    vfma.f32 s14, s26, s22
    vldr s29, [r0, #80]
    vfma.f32 s15, s24, s23
    ldrh r7, [r0, #30]
    vmov s22, r6
    vfma.f32 s16, s25, s23
    vcvtb.f32.f16 s22, s22
    vfma.f32 s17, s26, s23
.endm
.section .text.mb_test5a, "ax", %progbits
.balign 32
.global mb_test5a
.thumb_func
.type mb_test5a, %function
mb_test5a:
    push {r4-r11, lr}
    vpush {d8-d15}
    vldmia r0, {d0-d15}
    mov r12, r1
1:
    MB_UNIT_5
    subs r12, r12, #1
    bne.w 1b
    vpop {d8-d15}
    pop {r4-r11, pc}

.section .text.mb_test5b, "ax", %progbits
.balign 32
.global mb_test5b
.thumb_func
.type mb_test5b, %function
mb_test5b:
    push {r4-r11, lr}
    vpush {d8-d15}
    vldmia r0, {d0-d15}
    mov r12, r1
1:
    MB_UNIT_5
    MB_UNIT_5
    MB_UNIT_5
    subs r12, r12, #1
    bne.w 1b
    vpop {d8-d15}
    pop {r4-r11, pc}

@ Test 6: a multiply-accumulate followed by an unrelated core-to-FPU move
.macro MB_UNIT_6
    vfma.f32 s0, s24, s18
    vmov s27, r2
    vfma.f32 s3, s24, s19
    vmov s28, r2
    vfma.f32 s6, s24, s20
    vmov s29, r2
    vfma.f32 s9, s24, s21
    vmov s30, r2
    vfma.f32 s12, s24, s22
    vmov s31, r2
    vfma.f32 s15, s24, s23
    vmov s27, r2
.endm
.section .text.mb_test6a, "ax", %progbits
.balign 32
.global mb_test6a
.thumb_func
.type mb_test6a, %function
mb_test6a:
    push {r4-r11, lr}
    vpush {d8-d15}
    vldmia r0, {d0-d15}
    mov r12, r1
1:
    MB_UNIT_6
    subs r12, r12, #1
    bne.w 1b
    vpop {d8-d15}
    pop {r4-r11, pc}

.section .text.mb_test6b, "ax", %progbits
.balign 32
.global mb_test6b
.thumb_func
.type mb_test6b, %function
mb_test6b:
    push {r4-r11, lr}
    vpush {d8-d15}
    vldmia r0, {d0-d15}
    mov r12, r1
1:
    MB_UNIT_6
    MB_UNIT_6
    MB_UNIT_6
    subs r12, r12, #1
    bne.w 1b
    vpop {d8-d15}
    pop {r4-r11, pc}

@ Test 7: load a half, move it to the FPU, convert it
.macro MB_UNIT_7
    ldrh r2, [r0, #0]
    vmov s27, r2
    vcvtb.f32.f16 s18, s27
    ldrh r2, [r0, #6]
    vmov s27, r2
    vcvtb.f32.f16 s19, s27
    ldrh r2, [r0, #12]
    vmov s27, r2
    vcvtb.f32.f16 s20, s27
    ldrh r2, [r0, #18]
    vmov s27, r2
    vcvtb.f32.f16 s21, s27
    ldrh r2, [r0, #24]
    vmov s27, r2
    vcvtb.f32.f16 s22, s27
    ldrh r2, [r0, #30]
    vmov s27, r2
    vcvtb.f32.f16 s23, s27
.endm
.section .text.mb_test7a, "ax", %progbits
.balign 32
.global mb_test7a
.thumb_func
.type mb_test7a, %function
mb_test7a:
    push {r4-r11, lr}
    vpush {d8-d15}
    vldmia r0, {d0-d15}
    mov r12, r1
1:
    MB_UNIT_7
    subs r12, r12, #1
    bne.w 1b
    vpop {d8-d15}
    pop {r4-r11, pc}

.section .text.mb_test7b, "ax", %progbits
.balign 32
.global mb_test7b
.thumb_func
.type mb_test7b, %function
mb_test7b:
    push {r4-r11, lr}
    vpush {d8-d15}
    vldmia r0, {d0-d15}
    mov r12, r1
1:
    MB_UNIT_7
    MB_UNIT_7
    MB_UNIT_7
    subs r12, r12, #1
    bne.w 1b
    vpop {d8-d15}
    pop {r4-r11, pc}

@ Test 8: one 32-bit FP load, then convert its two halves
.macro MB_UNIT_8
    vldr s27, [r0, #0]
    vcvtb.f32.f16 s18, s27
    vcvtt.f32.f16 s19, s27
    vldr s27, [r0, #4]
    vcvtb.f32.f16 s20, s27
    vcvtt.f32.f16 s21, s27
    vldr s27, [r0, #8]
    vcvtb.f32.f16 s22, s27
    vcvtt.f32.f16 s23, s27
.endm
.section .text.mb_test8a, "ax", %progbits
.balign 32
.global mb_test8a
.thumb_func
.type mb_test8a, %function
mb_test8a:
    push {r4-r11, lr}
    vpush {d8-d15}
    vldmia r0, {d0-d15}
    mov r12, r1
1:
    MB_UNIT_8
    subs r12, r12, #1
    bne.w 1b
    vpop {d8-d15}
    pop {r4-r11, pc}

.section .text.mb_test8b, "ax", %progbits
.balign 32
.global mb_test8b
.thumb_func
.type mb_test8b, %function
mb_test8b:
    push {r4-r11, lr}
    vpush {d8-d15}
    vldmia r0, {d0-d15}
    mov r12, r1
1:
    MB_UNIT_8
    MB_UNIT_8
    MB_UNIT_8
    subs r12, r12, #1
    bne.w 1b
    vpop {d8-d15}
    pop {r4-r11, pc}

)");
// clang-format on

namespace
{
struct Test
{
    void (*shortRun)(const void*, int);
    void (*longRun)(const void*, int);
    int units; // instructions or groups that the result is divided by
};
constexpr Test kTests[] = {
    { mb_test1a, mb_test1b, 18 }, // 1: per multiply-accumulate
    { mb_test2a, mb_test2b, 18 }, // 2: per multiply-accumulate
    { mb_test3a, mb_test3b, 18 }, // 3: per multiply-accumulate
    { mb_test4a, mb_test4b, 18 }, // 4: per multiply-accumulate
    { mb_test5a, mb_test5b, 18 }, // 5: per multiply-accumulate
    { mb_test6a, mb_test6b, 6 }, // 6: per pair
    { mb_test7a, mb_test7b, 6 }, // 7: per value
    { mb_test8a, mb_test8b, 6 }, // 8: per value
};
constexpr int kTestCount = sizeof(kTests) / sizeof(kTests[0]);

constexpr int kLoops = 100;
constexpr int kRunsPerCall = 4;
// The long run has two more copies of the sequence per iteration than the short one.
constexpr int kExtraCopies = 2;

inline volatile uint32_t& reg(uint32_t address)
{
    return *reinterpret_cast<volatile uint32_t*>(address);
}

constexpr uint32_t kDemcr = 0xE000EDFC;
constexpr uint32_t kDwtCtrl = 0xE0001000;
constexpr uint32_t kDwtCyccnt = 0xE0001004;
constexpr uint32_t kDwtLar = 0xE0001FB0;

// Zeros for the sequences to load.
alignas(32) uint32_t zeros[64];
} // namespace

class PatchImpl : public Patch
{
  public:
    void setWorkingBuffer(std::span<float, kWorkingBufferSize> /* buffer */) override {}

    void init() override {}

    void processAudio(std::span<float> audioBufferLeft,
                      std::span<float> /* audioBufferRight */) override
    {
        if (!counterEnabled)
        {
            reg(kDemcr) = reg(kDemcr) | (1u << 24);
            reg(kDwtLar) = 0xC5ACCE55u;
            reg(kDwtCtrl) = reg(kDwtCtrl) | 1u;
            counterEnabled = true;
        }

        const int test = requestedTest;
        if (test != activeTest)
        {
            activeTest = test;
            result = -1;
            windowSamples = 0;
            shortest[0] = shortest[1] = 0xFFFFFFFFu;
        }

        const Test& t = kTests[activeTest];
        for (int run = 0; run < kRunsPerCall; ++run)
        {
            uint32_t start = reg(kDwtCyccnt);
            t.shortRun(zeros, kLoops);
            uint32_t cycles = reg(kDwtCyccnt) - start;
            shortest[0] = cycles < shortest[0] ? cycles : shortest[0];

            start = reg(kDwtCyccnt);
            t.longRun(zeros, kLoops);
            cycles = reg(kDwtCyccnt) - start;
            shortest[1] = cycles < shortest[1] ? cycles : shortest[1];
        }

        const int samples = static_cast<int>(audioBufferLeft.size());
        time += static_cast<uint32_t>(samples);
        windowSamples += samples;
        if (windowSamples >= kSampleRate)
        {
            // Tenths of a cycle per unit, rounded.
            const uint32_t extra = shortest[1] > shortest[0] ? shortest[1] - shortest[0] : 0;
            const uint32_t divisor = static_cast<uint32_t>(kExtraCopies * kLoops * t.units);
            result = static_cast<int>((extra * 10u + divisor / 2u) / divisor);
            windowSamples = 0;
            shortest[0] = shortest[1] = 0xFFFFFFFFu;
        }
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
            requestedTest = (requestedTest + 1) % kTestCount;
        }
    }

    Color getStateLedColor() override
    {
        if (result < 0 || requestedTest != activeTest)
        {
            readoutTest = -1;
            return Color::kDimWhite;
        }

        // Timeline in slots of 0.3 s: 4 per test-number flash (3 on, 1 off), 1 gap, 2 per whole
        // cycle, 3 gap, 2 per tenth, 3 gap.
        constexpr uint32_t kSlotSamples = kSampleRate * 3 / 10;
        uint32_t slot = (time - readoutStart) / kSlotSamples;
        const uint32_t length = 4u * static_cast<uint32_t>(readoutTest + 1) + 7u +
                                2u * static_cast<uint32_t>(readoutValue / 10 + readoutValue % 10);
        if (readoutTest < 0 || slot >= length)
        {
            readoutTest = activeTest;
            readoutValue = result > 99 ? 99 : result;
            readoutStart = time;
            slot = 0;
        }
        const uint32_t markerSlots = 4u * static_cast<uint32_t>(readoutTest + 1);
        const uint32_t wholeSlots = 2u * static_cast<uint32_t>(readoutValue / 10);
        const uint32_t tenthSlots = 2u * static_cast<uint32_t>(readoutValue % 10);

        if (slot < markerSlots)
        {
            return (slot & 3u) != 3u ? Color::kMagenta : Color::kDimWhite;
        }
        slot -= markerSlots + 1u;
        if (slot < wholeSlots)
        {
            return (slot & 1u) == 0 ? Color::kBlue : Color::kDimWhite;
        }
        if (slot < wholeSlots + 3u)
        {
            return Color::kDimWhite;
        }
        slot -= wholeSlots + 3u;
        if (slot < tenthSlots)
        {
            return (slot & 1u) == 0 ? Color::kLightYellow : Color::kDimWhite;
        }
        return Color::kDimWhite;
    }

  private:
    bool counterEnabled = false;
    int requestedTest = 0;
    int activeTest = -1;
    int result = -1;
    int windowSamples = 0;
    uint32_t shortest[2] = { 0xFFFFFFFFu, 0xFFFFFFFFu };

    uint32_t time = 0;
    uint32_t readoutStart = 0;
    int readoutTest = -1;
    int readoutValue = 0;
};

static PatchImpl patch;

Patch* Patch::getInstance()
{
    return &patch;
}
