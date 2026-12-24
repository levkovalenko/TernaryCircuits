.section .rodata
.balign 64
.global selectors
.hidden selectors
selectors:
.incbin "data/s5t"
.balign 64
.global scale16
.hidden scale16
scale16:
.incbin "data/scales"
.section .note.GNU-stack,"",@progbits
