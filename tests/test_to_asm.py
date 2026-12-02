"""Canonical assembly formatting reuses the parser's operand definitions."""

import io

import pytest

from npu_model.configs import isa_definition as isa
from npu_model.configs import programs
from npu_model.isa import IsaSpec, SBType, UJType
from npu_model.isa_types import Bundled
from npu_model.util.converter import input_to_program


def parse(source):
    return input_to_program(io.StringIO(source)).instructions[0]


@pytest.mark.parametrize(
    "source",
    [
        "dma.store x17, x3, x6, ch0",
        "dma.load x1, x2, x3, ch7",
        "dma.config x30, ch0",
        "dma.wait ch5",
        "addi x1, x2, -1",
        "slli x3, x4, 31",
        "srai x3, x4, 0",
        "srai x3, x4, 31",
        "lw x1, -8(x2)",
        "sw x3, 20(x4)",
        "seld e1, -1(x2)",
        "vload m5, 7(x6)",
        "vstore m63, 0(x31)",
        "vmatpush.weight.mxu0 w1, m2",
        "vmatpop.bf16.acc.mxu1 m4, acc1",
        "vmatpop.fp8.acc.mxu0 m4, acc1, e3",
        "vmatmul.mxu0 acc0, m5, w0",
        "vmul.bf16 m2, m4, m6",
        "vpack.bf16.fp8 m4, m6, e0",
        "vli.all m7, -3",
        "csrrw x1, 768, x2",
        "csrrwi x1, 768, 31",
        "delay 4095",
        "ecall",
        "ebreak",
    ],
)
def test_assembly_operands_retain_syntax_and_order(source):
    instruction = parse(source)
    assert instruction.to_asm() == source
    assert parse(instruction.to_asm()).to_bytecode() == instruction.to_bytecode()


@pytest.mark.parametrize(
    "mnemonic,operands,offsets",
    [
        ("beq", "x1, x2, ", [-2048, -1, 0, 1, 2047]),
        ("jal", "x1, ", [-524288, -1, 0, 1, 524287]),
        ("jalr", "x1, x2, ", [-2048, -1, 0, 1, 2047]),
    ],
)
def test_control_flow_offsets_invert_the_parser_scaling(mnemonic, operands, offsets):
    for offset in offsets:
        source = f"{mnemonic} {operands}{offset}"
        instruction = parse(source)
        assert instruction.to_asm() == source
        assert parse(instruction.to_asm()).to_bytecode() == instruction.to_bytecode()


def test_unsigned_encoded_control_flow_offsets_are_sign_extended():
    for instruction, expected in [
        (isa.BEQ(rs1=1, rs2=2, imm=0x1FFE), "beq x1, x2, -1"),
        (isa.JAL(rd=1, imm=0x1FFFFE), "jal x1, -1"),
    ]:
        assert instruction.to_asm() == expected
        assert parse(expected).to_bytecode() == instruction.to_bytecode()


@pytest.mark.parametrize(
    "instruction", list(IsaSpec.operations.values()), ids=lambda cls: cls.mnemonic
)
def test_every_registered_instruction_roundtrips(instruction):
    fields = [
        f
        for p in instruction.params
        for f in ([p.imm, p.reg] if isinstance(p, Bundled) else [p])
    ]
    for high in (False, True):
        values = {
            f.repr: f.inner(
                f.inner.upper_bound
                - (
                    2
                    if issubclass(instruction, (SBType, UJType)) and f.repr == "imm"
                    else 1
                )
                if high
                else 0
            )
            for f in fields
        }
        original = instruction(**values)
        assert parse(original.to_asm()).to_bytecode() == original.to_bytecode()


def test_all_existing_program_instructions_roundtrip():
    seen = set()
    for name in programs.__all__:
        for instruction in getattr(programs, name)().instructions:
            key = type(instruction), instruction.to_bytecode()
            if key in seen:
                continue
            seen.add(key)
            text = instruction.to_asm()
            assert parse(text).to_bytecode() == instruction.to_bytecode(), (name, text)
    assert seen


def test_formatting_ignores_incidental_instance_attributes():
    instruction = isa.DMA_STORE(rd=17, rs1=3, rs2=6, ch=0)
    instruction.debug_note = "not an operand"
    assert instruction.to_asm() == "dma.store x17, x3, x6, ch0"
