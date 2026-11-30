// Minimal start-up for QEMU's mps2-an500 board (a Cortex-M7): vector table, FPU on, and text
// output through semihosting.
#include <stdint.h>

extern int main(void);
extern uint32_t __stack_top;

static int semihost(int operation, const void* argument)
{
    register int r0 __asm__("r0") = operation;
    register const void* r1 __asm__("r1") = argument;
    __asm__ volatile("bkpt 0xAB" : "+r"(r0) : "r"(r1) : "memory");
    return r0;
}

void put(const char* text)
{
    semihost(0x04, text); // SYS_WRITE0
}

void quit(int code)
{
    uint32_t block[2] = { 0x20026, (uint32_t)code };
    semihost(0x20, block); // SYS_EXIT_EXTENDED
    for (;;)
    {
    }
}

void Reset_Handler(void)
{
    *(volatile uint32_t*)0xE000ED88 |= 0xFu << 20; // CPACR: enable the FPU
    __asm__ volatile("dsb\nisb");
    quit(main());
}

void Fault_Handler(void)
{
    put("FAULT\n");
    quit(1);
}

__attribute__((section(".vectors"), used)) static const void* const vectors[16] = {
    &__stack_top,  Reset_Handler, Fault_Handler, Fault_Handler,
    Fault_Handler, Fault_Handler, Fault_Handler,
};

void __cxa_pure_virtual(void)
{
    Fault_Handler();
}
void* __dso_handle = 0;
