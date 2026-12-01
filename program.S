# out/perf-gemm/gemm-2048/program.bin: 108 words, reassembled by npu_model to the same words
lui x12, 526336
addi x10, x0, 0
addi x27, x12, 0
addi x12, x10, 0
dma.config x0, ch0
addi x2, x0, 1024
lui x11, 524288
jal x0, 2
addi x10, x27, 0
sltiu x13, x12, 64
bne x13, x0, 4
addi x0, x0, 0
jal x0, 93
addi x0, x0, 0
jal x0, 2
addi x0, x0, 0
addi x13, x0, 0
addi x15, x13, 0
lui x14, 525312
jal x0, 2
addi x13, x10, 0
sltiu x16, x15, 64
bne x16, x0, 4
addi x0, x0, 0
jal x0, 72
addi x0, x0, 0
jal x0, 2
addi x0, x0, 0
vli.all m32, 0
addi x16, x0, 0
addi x19, x16, 0
addi x17, x11, 0
delay 58
jal x0, 2
addi x16, x14, 0
sltiu x18, x19, 64
bne x18, x0, 4
addi x0, x0, 0
jal x0, 36
addi x0, x0, 0
jal x0, 2
addi x0, x0, 0
addi x7, x16, 0
addi x9, x0, 1024
lui x4, 32
dma.load x4, x7, x9, ch0
lui x4, 32
addi x7, x17, 0
addi x4, x4, 512
dma.load x4, x7, x9, ch1
lui x4, 32
vmatpush.acc.bf16.mxu0 acc0, m32
addi x18, x19, 1
addi x19, x17, 1024
addi x17, x16, 1024
addi x16, x17, 0
addi x17, x19, 0
dma.wait ch0
delay 21
vload m0, 0(x4)
lui x4, 32
addi x4, x4, 512
delay 31
vmatpush.weight.mxu0 w0, m0
dma.wait ch1
delay 26
vload m0, 0(x4)
delay 33
vmatmul.acc.mxu0 acc0, m0, w0
delay 62
vmatpop.bf16.acc.mxu0 m32, acc0
delay 29
jal x0, -37
addi x19, x18, 0
lui x4, 32
vstore m32, 0(x4)
lui x4, 32
addi x4, x4, 256
lui x16, 1
addi x16, x16, 2048
addi x7, x13, 0
addi x9, x16, 0
addi x17, x15, 1
lui x18, 16
add x15, x14, x18
add x14, x13, x16
addi x13, x14, 0
addi x14, x15, 0
delay 21
vstore m33, 0(x4)
lui x4, 32
delay 32
dma.store x7, x4, x9, ch1
dma.wait ch1
jal x0, -73
addi x15, x17, 0
addi x13, x12, 1
lui x14, 16
add x12, x11, x14
lui x11, 32
add x14, x10, x11
addi x11, x12, 0
addi x12, x13, 0
jal x0, -94
addi x10, x14, 0
addi x1, x0, 1
csrrw x0, 3088, x1
ecall
