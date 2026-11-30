MEMORY { MEM (rwx) : ORIGIN = 0x00000000, LENGTH = 4M }
ENTRY(Reset_Handler)
SECTIONS
{
  .text : { KEEP(*(.vectors)) *(.text*) *(.rodata*) *(.init_array*) } > MEM
  .data : { *(.data*) } > MEM
  .bss : { *(.bss*) *(COMMON) } > MEM
  __stack_top = ORIGIN(MEM) + LENGTH(MEM);
  /DISCARD/ : { *(.ARM.exidx*) *(.comment*) *(.note*) }
}
