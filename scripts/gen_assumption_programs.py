#!/usr/bin/env python3
"""Generate RTL power microbenchmarks that test the energy model's assumptions.

The per-op energy model rests on four assumptions; each family of programs here
tests one of them on the RTL (Cadence Joules), by comparing RTL energies with
each other, not with the model:

* **additivity**: E(A and B) = E(A) + E(B). Pairs of MXU commands (weight push,
  matmul, accumulator pop), each pair run long-gap, back-to-back (B issues when
  A has finished) and overlapped (B at the earliest cycle the issue rules
  allow), plus A alone, B alone and an idle program.
* **independence**: an instruction's energy does not depend on what ran before
  it. One instruction repeated with no delay (earliest legal issue), just
  enough delay (each repetition runs alone) and a long delay.
* **data**: energy does not depend on operand values. One instruction repeated,
  each repetition alone, on zeros, narrow-range and wide-range data.
* **background**: idle power is one constant per unit. Delay-only windows of
  several lengths and delay counts, a scalar-only window and DMA waits.

Comparisons are exact by construction:

* Every program in a group (``manifest.json`` lists the groups) has the same
  window length and the same number of window instructions, and starts from the
  same setup and data, so background and fixed costs cancel when two of them
  are subtracted. A command left out of a variant is replaced by a nop at its
  issue cycle; delays are split so every variant has the same delay count.
* In an additivity group, E(both) + E(idle) - E(A alone) - E(B alone) counts the
  same instructions on both sides. Repetition ``i`` uses weight slot,
  accumulator and source register ``i % 2``, and the setup leaves each slot and
  accumulator holding what the pair writes into it, so A alone and B alone
  read exactly the data they read in the pair.

Data classes (setup fills VMEM with xorshift32 words, ``(x & mask) + add``):

* zeros: every byte 0.
* narrow: BF16 sign, exponent 120..127 (+-[2^-7, 2)); E4M3 exponent 4..7
  (+-[2^-3, 2)). The old per-instruction set's data, and the base point here.
* wide: BF16 sign, exponent 112..143 (+-[2^-15, 2^17)); E4M3 every encoding
  but NaN (mantissa LSB 0: zero, subnormals, up to +-448).
* actpos: narrow with every sign bit cleared (the same seeds give the same
  magnitudes). Separates the cost of sign flips, which narrow and wide share,
  from the other bits: kernel intermediates after softmax or ReLU are positive.

Programs reuse ``gen_energy_programs.py``'s register layout and instruction
bodies, and its window markers: CSR_DBG1 <- start mcycle opens the window,
CSR_DBG1 <- window cycles closes it, then CSR_DBG0 <- 1 and ecall. Every program
is simulated after it is written (``--no-check`` skips it): it must halt on
ecall with every unit idle at both markers, issue each tensor command at its
planned cycle and have its planned window length (``@WINDOW_CYCLES``: model
cycles from the first CSR_DBG1 write to the second; ``dma`` when DMA timing
sets it). ``manifest.json`` lists every program and group.

    python scripts/gen_assumption_programs.py --out build/energy_assumptions
    python scripts/gen_assumption_programs.py --family additivity --ops mxu0 --out build/x
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import zlib
from collections import Counter
from dataclasses import dataclass, field, replace
from io import StringIO
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
MODEL = SCRIPTS.parent
for path in (MODEL, SCRIPTS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import gen_energy_programs as base  # noqa: E402
import npu_model.configs.hardware as hardware_configs  # noqa: E402
from npu_model.energy import CSR_DBG1  # noqa: E402
from npu_model.geometry import MXU_MNEMONICS, VPU_OPS, Geometry  # noqa: E402
from npu_model.scheduling import Scheduler, min_gap, op_from_instruction  # noqa: E402
from npu_model.util.converter import stream_to_instrs  # noqa: E402

FAMILIES = ("additivity", "independence", "data", "background")
DEFAULT_HARDWARE = "DefaultHardwareConfig"

LONG_GAP = 256
"""Idle cycles added after a command has finished for the "long" spacings. It has
to exceed any idle time after which the RTL clock-gates a unit for a long gap
to differ from a just-drained one."""
REPS = (8, 32)
"""Repetition counts of the additivity and independence programs."""
DATA_REPS = 16
"""Repetitions of a data program."""
SEEDS = 2
"""Seeds per random data class."""
MAX_DELAY = 2000
"""Largest stall one ``delay`` emits (its immediate is 12-bit signed)."""
NOP = "    addi  x0, x0, 0"

DATA = {
    # kind: (mask, add) per class; "bf16+" is the positive-only BF16 pool.
    "zeros": {"bf16": (0, 0), "bf16+": (0, 0), "fp8": (0, 0), "word": (0, 0)},
    "narrow": dict(base.FILL),
    "wide": {"bf16": (0x8FFF8FFF, 0x38003800), "bf16+": (0x0FFF0FFF, 0x38003800),
             "fp8": (0xFEFEFEFE, 0), "word": (0xFFFFFFFF, 0)},
    "actpos": {"bf16": base.FILL["bf16+"], "bf16+": base.FILL["bf16+"],
               "fp8": (base.FILL["fp8"][0] & 0x7F7F7F7F, base.FILL["fp8"][1]), "word": base.FILL["word"]},
}

VPU_SAMPLE = ("vadd.bf16", "vmul.bf16", "vredsum.row.bf16", "vredmax.bf16", "vexp.bf16",
              "vrecip.bf16", "vmov", "vpack.bf16.fp8", "vunpack.fp8.bf16", "vli.all")
"""One VPU op per timing class (two-input, row and column reduce, unary, convert,
immediate), plus a second two-input and transcendental op."""
OTHER_TENSOR = ("vload", "vstore", "vtrpose.xlu")
INDEPENDENCE_OPS = MXU_MNEMONICS + VPU_SAMPLE + OTHER_TENSOR
DATA_OPS = MXU_MNEMONICS + tuple(m for m in VPU_SAMPLE if m != "vli.all") + OTHER_TENSOR
"""vli's only operand is its immediate."""

PAIRS = {
    # name: (A, B) as functions of (unit, k) -> instruction, k = repetition % 2.
    "push_matmul": (lambda u, k: f"vmatpush.weight.mxu{u} w{k}, m{8 + k}",
                    lambda u, k: f"vmatmul.mxu{u} acc{k}, m{10 + k}, w{k}"),
    "matmul_pop": (lambda u, k: f"vmatmul.mxu{u} acc{k}, m{10 + k}, w{k}",
                   lambda u, k: f"vmatpop.bf16.acc.mxu{u} m{32 + 2 * k}, acc{k}"),
    "matmul_push": (lambda u, k: f"vmatmul.mxu{u} acc{k}, m{10 + k}, w{k}",
                    lambda u, k: f"vmatpush.weight.mxu{u} w{1 - k}, m{9 - k}"),
}
"""push_matmul and matmul_pop are the chains a kernel runs (the matmul reads the
slot just pushed; the pop reads the accumulator just written); matmul_push
pushes the other slot while the matmul runs, with no data between them.
Weight slot k always receives m(8 + k) and accumulator k always m(10 + k) x
w(k), so the setup below leaves every slot and accumulator as the pair does."""
VARIANTS = ("long", "back_to_back", "overlap", "a_only", "b_only", "idle")


@dataclass
class Plan:
    """One program: its tensor commands at window cycles, and its group."""

    family: str
    group: str
    variant: str
    reps: int
    data: str
    seed: int
    setup: base.Setup
    events: list[tuple[int, str]]
    """(cycle, instruction) inside the window; cycle 0 is the first CSR_DBG1 write."""
    length: int
    """Window cycle of the instruction that stamps the window end."""
    ops: tuple[str, ...] = ()
    meta: dict = field(default_factory=dict)
    delays: int = 0
    """Delay instructions in the window; set per group."""
    timed: bool = True
    """Every window cycle is planned (False when a dma.wait makes it the memory system's)."""

    @property
    def name(self) -> str:
        if self.family == "background":
            return "__".join((self.family, self.group, self.variant))
        return "__".join((self.family, self.group, f"r{self.reps}", self.variant))


# --------------------------------------------------------------------------
# Timing
# --------------------------------------------------------------------------

def latency(mnemonic: str, g: Geometry) -> int:
    if mnemonic in MXU_MNEMONICS:
        return g.mxu_latency(mnemonic)
    if mnemonic in VPU_OPS:
        return g.vpu_latency(mnemonic)
    if mnemonic in ("vload", "vstore"):
        return g.vls_latency
    if mnemonic == "vtrpose.xlu":
        return g.transpose_cycles
    raise KeyError(mnemonic)


def done(mnemonic: str, g: Geometry) -> int:
    """Issue gap after which ``mnemonic`` has finished: the old set's isolated spacing
    (``delay latency + SLACK``)."""
    return latency(mnemonic, g) + base.SLACK + 2


def mnemonic_of(line: str) -> str:
    return line.split()[0]


def to_op(line: str, L: base.Layout):
    xrf = [0] * 32
    if L.scratch_base == "x9":
        xrf[9] = L.scratch // 4
    return op_from_instruction(stream_to_instrs(StringIO(line))[0], xrf, geometry=L.g)


def gap_bounds(gap: int) -> tuple[int, int]:
    """Fewest and most delay instructions that can fill an issue gap."""
    if gap < 1:
        raise ValueError(f"issue gap {gap}")
    return (0, 0) if gap == 1 else (-(-(gap - 1) // (MAX_DELAY + 1)), gap - 1)


def window_events(plan: Plan) -> list[tuple[int, str]]:
    marks = [(0, "    csrrw x0, 0xC11, x29         # CSR_DBG1 <- start cycle: window start")]
    return marks + sorted(plan.events) + [(plan.length, "    csrrs x30, 0xC00, x0")]


def min_delays(plan: Plan) -> int:
    events = window_events(plan)
    return sum(gap_bounds(b[0] - a[0])[0] for a, b in zip(events, events[1:]))


def window_lines(plan: Plan) -> list[str]:
    """The window's instructions, with ``plan.delays`` delays issuing each at its cycle."""
    events = window_events(plan)
    gaps = [b[0] - a[0] for a, b in zip(events, events[1:])]
    count = [gap_bounds(g)[0] for g in gaps]
    extra = plan.delays - sum(count)
    if extra < 0:
        raise ValueError(f"{plan.name}: needs {sum(count)} delays, has {plan.delays}")
    # Each extra delay splits the gap whose delays are longest, so equal gaps split alike.
    for _ in range(extra):
        open_ = [i for i in range(len(gaps)) if count[i] < gap_bounds(gaps[i])[1]]
        if not open_:
            raise ValueError(f"{plan.name}: cannot place {plan.delays} delays")
        count[max(open_, key=lambda i: (gaps[i] / (count[i] + 1), -i))] += 1
    lines = []
    for (_, line), gap, k in zip(events, gaps, count):
        lines.append(line)
        stall, split = gap - 1 - k, k
        for j in range(k):
            lines.append(f"    delay {stall // split + (j < stall % split)}")
    lines.append(events[-1][1])
    return lines


def check_legal(plan: Plan, L: base.Layout) -> None:
    scheduler = Scheduler(L.g)
    for cycle, line in sorted(plan.events):
        if line == NOP or not mnemonic_of(line).startswith("v"):
            continue
        found = scheduler.check(to_op(line, L), cycle)
        if found:
            raise ValueError(f"{plan.name}: {line.strip()} at {cycle}: {found[0]}")


# --------------------------------------------------------------------------
# Families
# --------------------------------------------------------------------------

def additivity(L: base.Layout, long_gap: int, reps: tuple[int, ...], units=(0, 1)) -> list[Plan]:
    g, plans = L.g, []
    for u in units:
        setup = base.Setup(pools=("fp8",), weights=f"mxu{u}", lines=tuple(
            line for k in (0, 1) for line in (f"    {PAIRS['matmul_pop'][0](u, k)}",
                                               L.tensor_delay(g.mxu_latency(f'vmatmul.mxu{u}')))))
        for pair, (a_of, b_of) in PAIRS.items():
            a, b = a_of(u, 0), b_of(u, 0)
            ma, mb = mnemonic_of(a), mnemonic_of(b)
            overlap = min_gap(to_op(a, L), to_op(b, L), geometry=g)[0]
            long_b = done(ma, g) + long_gap
            slot = long_b + done(mb, g) + long_gap
            offset = {"long": long_b, "back_to_back": done(ma, g), "overlap": overlap,
                      "a_only": long_b, "b_only": long_b, "idle": long_b}
            for n in reps:
                for variant in VARIANTS:
                    events = []
                    for i in range(n):
                        k, start = i % 2, 1 + i * slot
                        events.append((start, NOP if variant in ("b_only", "idle") else f"    {a_of(u, k)}"))
                        events.append((start + offset[variant],
                                       NOP if variant in ("a_only", "idle") else f"    {b_of(u, k)}"))
                    plans.append(Plan("additivity", f"mxu{u}_{pair}", variant, n, "narrow", 1, setup,
                                      events, 1 + n * slot, ops=(ma, mb),
                                      meta={"b_offset": offset[variant], "slot": slot}))
    return plans


def spec_lines(spec: base.Spec, reps: int, seed: int) -> list[str]:
    """The tensor command of each repetition of ``spec``."""
    rng = random.Random(seed)
    return [spec.body(i, rng, {})[0] for i in range(reps)]


def independence(L: base.Layout, long_gap: int, reps: tuple[int, ...], ops) -> list[Plan]:
    g, plans = L.g, []
    specs = {s.mnemonic: s for s in base.specs(L)}
    for m in ops:
        spec = specs[m]
        iso = done(m, g)
        for n in reps:
            lines = spec_lines(spec, n, 1)
            scheduler = Scheduler(g)
            dense = [scheduler.place(to_op(line, L), not_before=1)[0] for line in lines]
            cycles = {"dense": dense, "isolated": [1 + i * iso for i in range(n)],
                      "long": [1 + i * (iso + long_gap) for i in range(n)]}
            for variant, at in cycles.items():
                plans.append(Plan("independence", base.stem(m), variant, n, "narrow", 1, spec.setup,
                                  list(zip(at, lines)), 1 + n * (iso + long_gap), ops=(m,),
                                  meta={"gaps": sorted(set(b - a for a, b in zip(at, at[1:])))}))
    return plans


def data(L: base.Layout, reps: int, seeds: int, ops) -> list[Plan]:
    g, plans = L.g, []
    specs = {s.mnemonic: s for s in base.specs(L)}
    classes = [("zeros", 1)] + [(c, s) for c in ("narrow", "wide", "actpos") for s in range(1, seeds + 1)]
    for m in ops:
        spec, iso = specs[m], done(m, g)
        lines = spec_lines(spec, reps, 1)
        for cls, s in classes:
            plans.append(Plan("data", base.stem(m), f"{cls}_s{s}", reps, cls, s, spec.setup,
                              [(1 + i * iso, line) for i, line in enumerate(lines)], 1 + reps * iso,
                              ops=(m,)))
    return plans


def background(L: base.Layout) -> list[Plan]:
    plans = []
    none = base.Setup(mregs=False)
    for length, count in ((1024, 0), (4096, 0), (16384, 0), (4096, 64), (4096, 1024)):
        plan = Plan("background", "delay", f"t{length}_k{count or 'min'}", 1, "narrow", 1, none, [], length)
        plan.delays = max(count, min_delays(plan))
        plan.meta = {"state": "delay"}
        plans.append(plan)
    # The core issues a scalar instruction every cycle; tensor units are idle.
    rng = random.Random(1)
    busy = [(1 + i, f"    add   x{base.DST_X[i % 2]}, x{rng.choice(base.SRC_X)}, x{rng.choice(base.SRC_X)}")
            for i in range(4094)]
    plans.append(Plan("background", "scalar", "t4096", 1, "narrow", 1, base.Setup(mregs=False, scalars=True),
                      busy, 4096, meta={"state": "scalar"}))
    # The core waits on DMA transfers of the largest size, one channel, each waited.
    regs = [base.li("x31", 1), "    dma.config x31, ch0", base.li("x18", L.dma_max_transfer),
            base.li("x10", L.bf16_pool // 4), base.li("x14", 0), base.li("x22", L.scratch // 4)]
    seed_dram = ("    dma.store x14, x10, x18, ch0", "    dma.wait ch0")
    for direction, command in (("load", "dma.load x22, x14, x18, ch0"), ("store", "dma.store x14, x10, x18, ch0")):
        for count in (1, 4):
            events = []
            for i in range(count):
                events += [(1 + 2 * i, f"    {command}"), (2 + 2 * i, "    dma.wait ch0")]
            plan = Plan("background", f"dma_{direction}", f"x{count}", 1, "narrow", 1,
                        base.Setup(pools=("bf16",), mregs=False, lines=tuple(regs) + seed_dram),
                        events, 1 + 2 * count, timed=False,
                        meta={"state": "dma.wait", "bytes": count * L.dma_max_transfer})
            plans.append(plan)
    for plan in plans:
        plan.delays = max(plan.delays, min_delays(plan))
    return plans


# --------------------------------------------------------------------------
# Assembly
# --------------------------------------------------------------------------

def fill(label: str, vmem: int, nbytes: int, mask: int, add: int, seed: int) -> list[str]:
    """xorshift32 words ``(x & mask) + add`` into VMEM[vmem, vmem + nbytes)."""
    return [
        f"    # VMEM[0x{vmem:04x}, 0x{vmem + nbytes:04x}): (xorshift32 & 0x{mask:08x}) + 0x{add:08x}, "
        f"seed 0x{seed:08x}",
        base.li("x2", vmem), base.li("x3", vmem + nbytes), base.li("x4", seed), base.li("x5", mask),
        base.li("x6", add),
        f"{label}:",
        "    slli  x7, x4, 13", "    xor   x4, x4, x7",
        "    srli  x7, x4, 17", "    xor   x4, x4, x7",
        "    slli  x7, x4, 5", "    xor   x4, x4, x7",
        "    and   x7, x4, x5", "    add   x7, x7, x6",
        "    sw    x7, 0(x2)",
        "    addi  x2, x2, 4",
        f"    blt   x2, x3, {label}",
        base.nop("branch delay slot"),
    ]


def setup_lines(plan: Plan, L: base.Layout) -> list[str]:
    setup = plan.setup
    where = {"bf16": L.bf16_pool, "bf16+": L.bf16_pool, "fp8": L.fp8_pool, "word": L.word_pool}
    size = {"bf16": 8 * L.tile, "bf16+": 8 * L.tile, "fp8": 4 * L.tile, "word": base.WORD_BYTES}
    seed = zlib.crc32(f"{plan.seed}".encode()) or 1
    lines: list[str] = []
    for n, kind in enumerate(setup.pools):
        mask, add = DATA[plan.data][kind]
        lines += fill(f"fill_{n}", where[kind], size[kind], mask, add,
                      (seed + n * 0x9E3779B9) & 0xFFFFFFFF or 1)
    if setup.mregs:
        for kind in setup.pools:
            if kind in ("bf16", "bf16+"):
                lines += [line for k in range(8) for line in L.vload(k, L.bf16_pool + L.tile * k)]
            elif kind == "fp8":
                lines += [line for k, m in enumerate(base.FP8_TILES)
                          for line in L.vload(m, L.fp8_pool + L.tile * k)]
    if setup.scalars:
        rng = random.Random(seed)
        lines += [base.li(f"x{r}", rng.getrandbits(32)) for r in base.SRC_X]
    if setup.scale:
        lines.append(f"    seli  e{base.SCALE}, 127")
    if setup.weights:
        m = f"vmatpush.weight.{setup.weights}"
        for w, src in enumerate(base.FP8_TILES[:2]):
            lines += [f"    {m} w{w}, m{src}", L.tensor_delay(L.g.mxu_latency(m))]
    if setup.accumulators:
        m = f"vmatpush.acc.bf16.{setup.accumulators}"
        for a, src in enumerate(base.BF16_PAIRS[:2]):
            lines += [f"    {m} acc{a}, m{src}", L.tensor_delay(L.g.mxu_latency(m))]
    return lines + list(setup.lines)


HEADER = """# {name}.S: energy-assumption microbenchmark ({family}).
# Window: the first CSR_DBG1 write (DBG1 <- start mcycle) to the second (DBG1 <- window cycles).
# Generated by npu-model/scripts/gen_assumption_programs.py; do not edit.
# @FAMILY {family}
# @GROUP {group}
# @VARIANT {variant}
# @OPS {ops}
# @REPS {reps}
# @DATA {data}
# @SEED {seed}
# @WINDOW_CYCLES {window}
# @TIMEOUT {timeout}
# @HARDWARE {hardware}
# @TILE {rows} {row_bytes}
# @PERF_REPORT
"""


def assemble(plan: Plan, L: base.Layout) -> str:
    head = HEADER.format(name=plan.name, family=plan.family, group=plan.group, variant=plan.variant,
                         ops=" ".join(plan.ops) or "-", reps=plan.reps, data=plan.data, seed=plan.seed,
                         window=plan.length + 2 if plan.timed else "dma", timeout=L.timeout,
                         hardware=L.hardware, rows=L.g.rows, row_bytes=L.g.row_bytes)
    body = (["    # ---- setup ----"] + setup_lines(plan, L)
            + [f"    delay {L.setup_drain}                    # setup drains before the window",
               "    # ---- measurement window ----", "    csrrs x29, 0xC00, x0"]
            + window_lines(plan)
            + ["    sub   x30, x30, x29",
               "    csrrw x0, 0xC11, x30         # CSR_DBG1 <- window cycles: window end",
               "    # ---- end ----", "    addi  x31, x0, 1", "    csrrw x0, 0xC10, x31", "    ecall", ""])
    return head + "\n".join(body)


def plans_for(L: base.Layout, families, ops_filter, long_gap: int, reps, data_reps: int, seeds: int) -> list[Plan]:
    def keep(ops):
        return [m for m in ops if not ops_filter or any(f in m for f in ops_filter)]

    plans: list[Plan] = []
    if "additivity" in families:
        units = tuple(u for u in (0, 1) if not ops_filter or any(f in f"mxu{u}" for f in ops_filter))
        plans += additivity(L, long_gap, reps, units)
    if "independence" in families:
        plans += independence(L, long_gap, reps, keep(INDEPENDENCE_OPS))
    if "data" in families:
        plans += data(L, data_reps, seeds, keep(DATA_OPS))
    if "background" in families:
        plans += background(L)
    return finalize(plans, L)


def finalize(plans: list[Plan], L: base.Layout) -> list[Plan]:
    """Give every program of a group the same delay count, and check every schedule
    against the issue rules."""
    for (family, _, _), members in group_by(plans).items():
        if family == "background":
            continue
        count = max(min_delays(p) for p in members)
        for plan in members:
            plan.delays = count
    for plan in plans:
        check_legal(plan, L)
    return plans


def group_by(plans: list[Plan]) -> dict[tuple, list[Plan]]:
    groups: dict[tuple, list[Plan]] = {}
    for plan in plans:
        groups.setdefault((plan.family, plan.group, plan.reps), []).append(plan)
    return groups


# --------------------------------------------------------------------------
# Checking against the model
# --------------------------------------------------------------------------

@dataclass
class Run:
    halt: str | None
    idle: list[bool]
    issued: list[tuple[int, str]]
    """(cycle from the first CSR_DBG1 write, instruction) of every window instruction."""
    window: int | None
    """Cycles from the first CSR_DBG1 write to the second."""


def simulate(text: str, config, max_cycles: int) -> Run:
    import contextlib
    import io
    import tempfile

    from npu_model.logging import LoggerConfig
    from npu_model.simulation import Simulation
    from npu_model.util.converter import input_to_program

    run = Run(None, [], [], None)
    marks: list[int] = []
    with tempfile.TemporaryDirectory() as scratch, contextlib.redirect_stdout(io.StringIO()):
        sim = Simulation(hardware_config=config, program=input_to_program(StringIO(text)),
                         logger_config=LoggerConfig(filename=str(Path(scratch) / "trace.json")))
        core, tick = sim.core, sim.core.tick

        def traced() -> None:
            tick()
            uop = core.issued_uop
            if uop is None:
                return
            if uop.insn.mnemonic == "csrrw" and int(uop.insn.imm) == CSR_DBG1:
                marks.append(core.cycle_count)
                run.idle.append(not any(exu.has_in_flight for exu in core.exus))
            elif len(marks) == 1:
                run.issued.append((core.cycle_count - marks[0], uop.insn.mnemonic))

        core.tick = traced
        try:
            sim.run(max_cycles=max_cycles)
            run.halt = core.arch_state.halt_reason
        finally:
            sim.close()
    if len(marks) == 2:
        run.window = marks[1] - marks[0]
    return run


def check(plan: Plan, text: str, config, L: base.Layout) -> list[str]:
    """What is wrong with ``plan``'s program when the model runs it."""
    run = simulate(text, config, L.timeout)
    problems = []
    if run.halt != "ecall":
        problems.append(f"halted with {run.halt}")
    if run.idle != [True, True]:
        problems.append(f"units idle at the markers: {run.idle}")
    planned = [(c, mnemonic_of(line)) for c, line in sorted(plan.events)
               if line != NOP and mnemonic_of(line) != "dma.wait"]
    issued = [(c, m) for c, m in run.issued if m not in ("delay", "addi", "csrrs", "sub", "dma.wait")]
    if plan.timed and issued != planned:
        at = next(i for i in range(max(len(planned), len(issued)))
                  if planned[i:i + 1] != issued[i:i + 1])
        problems.append(f"command {at}: planned {planned[at:at + 1]}, issued {issued[at:at + 1]}")
    if plan.timed and run.window != plan.length + 2:
        problems.append(f"window {run.window} cycles, planned {plan.length + 2}")
    plan.meta["model_window_cycles"] = run.window
    plan.meta["window_instructions"] = len(run.issued)
    return problems


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def verify(plans: list[Plan], texts: dict[str, str], config, L: base.Layout) -> list[str]:
    """Run every program on the model (``check``); also every group must share its
    window length and instruction count. Returns what is wrong, one line each."""
    problems = [f"{plan.name}: {'; '.join(found)}" for plan in plans
                if (found := check(plan, texts[plan.name], config, L))]
    for key, members in group_by(plans).items():
        windows = {p.meta.get("model_window_cycles") for p in members}
        counts = {p.meta.get("window_instructions") for p in members}
        if key[0] != "background" and (len(windows) > 1 or len(counts) > 1):
            problems.append(f"{'__'.join(map(str, key))}: windows {windows}, instruction counts {counts}")
    return problems


def manifest(plans: list[Plan], L: base.Layout, long_gap: int, reps, data_reps: int) -> dict:
    groups: dict[str, dict] = {}
    for plan in plans:
        key = f"{plan.family}__{plan.group}__r{plan.reps}" if plan.family != "background" else "background"
        entry = groups.setdefault(key, {"family": plan.family, "group": plan.group, "reps": plan.reps,
                                        "ops": list(plan.ops), "programs": {}})
        entry["programs"][plan.variant if plan.family != "background" else f"{plan.group}__{plan.variant}"] = plan.name
    return {
        "hardware": L.hardware, "tile": [L.g.rows, L.g.row_bytes], "long_gap": long_gap,
        "reps": list(reps), "data_reps": data_reps, "data_classes": DATA,
        "programs": {plan.name: {"family": plan.family, "group": plan.group, "variant": plan.variant,
                                 "ops": list(plan.ops), "reps": plan.reps, "data": plan.data, "seed": plan.seed,
                                 "window_cycles": plan.length + 2 if plan.timed else None,
                                 "delays": plan.delays, **plan.meta}
                     for plan in plans},
        "groups": groups,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--hardware", default=DEFAULT_HARDWARE)
    parser.add_argument("--family", action="append", choices=FAMILIES,
                        help="family to generate (repeatable; default all)")
    parser.add_argument("--ops", action="append", default=[],
                        help="keep only ops (or MXUs, for additivity) whose mnemonic contains this (repeatable)")
    parser.add_argument("--long-gap", type=int, default=LONG_GAP)
    parser.add_argument("--reps", type=int, nargs="+", default=list(REPS))
    parser.add_argument("--data-reps", type=int, default=DATA_REPS)
    parser.add_argument("--seeds", type=int, default=SEEDS)
    parser.add_argument("--no-check", action="store_true", help="skip simulating the programs")
    args = parser.parse_args()

    config = getattr(hardware_configs, args.hardware)()
    L = base.Layout.of(config, "isolated")
    plans = plans_for(L, args.family or FAMILIES, args.ops, args.long_gap, tuple(args.reps),
                      args.data_reps, args.seeds)
    texts = {plan.name: assemble(plan, L) for plan in plans}
    problems = [] if args.no_check else verify(plans, texts, config, L)
    for problem in problems:
        print(problem)
    args.out.mkdir(parents=True, exist_ok=True)
    for old in args.out.glob("*.S"):
        old.unlink()
    for name, text in texts.items():
        (args.out / f"{name}.S").write_text(text)
    (args.out / "manifest.json").write_text(
        json.dumps(manifest(plans, L, long_gap=args.long_gap, reps=args.reps, data_reps=args.data_reps),
                   indent=1) + "\n")
    by_family = Counter(plan.family for plan in plans)
    cycles = sum(p.length for p in plans)
    print(f"{len(plans)} programs in {args.out} ({', '.join(f'{f} {n}' for f, n in by_family.items())}); "
          f"{cycles:,} planned window cycles")
    if problems:
        sys.exit(f"{len(problems)} programs or groups failed the model check")


if __name__ == "__main__":
    main()
