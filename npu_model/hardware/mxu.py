"""Port sequencers and row pipelines corresponding to the two RTL MXUs.

Every window is R rows long and the MXU0 skew follows its W x W array; the
rules are in ``geometry.py`` (two-stage IPT on MXU1). Values come from
Instruction.exec; this unit decides only when rows are read and written.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .exu import ExecutionUnit, StagedExecution
from ..logging.logger import Logger
from .arch_state import ArchState
from ..software.instruction import Uop
from ..isa import EXU
from .config import HardwareConfig

PORT_CHOICES = {
    "compute": ((0,),),
    "push_bf16": ((0, 1),),
    "push_weight": ((1,), (0,)),
    "push_fp8": ((1,), (0,)),
    "pop_fp8": ((2,),),
    "pop_bf16": ((2, 3),),
}
"""Sequencer ports each command kind can take, in order of preference: read
ports 0 and 1, write ports 2 and 3."""
_PORTS_BUSY = {
    "compute": "compute issued while read port or in-flight tracker is busy",
    "push_bf16": "BF16 push issued while read ports are busy",
    "push_weight": "push issued while read ports are busy",
    "push_fp8": "push issued while read ports are busy",
    "pop_fp8": "pop issued while write ports are busy",
    "pop_bf16": "pop issued while write ports are busy",
}


@dataclass
class _Operation:
    uop: Uop
    issued: int
    kind: str
    ports: tuple[int, ...]
    mreg: int
    acc: int
    weight: int
    owner: str
    staged: StagedExecution
    mreg_released: bool = False

    @property
    def banks(self) -> tuple[int, ...]:
        return (self.mreg, self.mreg + 1) if self.kind in {"push_bf16", "pop_bf16"} else (self.mreg,)


class _MatrixExecutionUnit(ExecutionUnit):
    mxu: str
    unit: int
    exu_type: EXU

    def __init__(self, name: str, logger: Logger, arch_state: ArchState,
                 lane_id: int = 0, config: HardwareConfig | None = None) -> None:
        super().__init__(name, logger, arch_state, lane_id, config)
        g = self.geometry
        self.rows = g.rows
        self.compute_first = g.mxu_compute_first(self.unit)
        """Issue offset at which a matmul's accumulator row 0 lands."""
        self.inflight_depth = g.MXU_INFLIGHT_DEPTH[self.unit]
        # PE(i, j) of the systolic array, by weight row i and column j.
        self._grid = torch.arange(g.row_bytes)
        self.reset()

    def can_handle(self, uop: Uop) -> bool:
        return uop.insn.exu == self.exu_type

    def reset(self) -> None:
        self.cycle = 0
        self._ops: list[_Operation] = []
        self._pending_completions: list[Uop] = []
        self._complete_count = 0
        self._total_instructions = 0
        self._busy_cycles = 0
        self._last_compute: dict[int, int] = {}
        self._last_compute_issue: int | None = None

    @property
    def in_flight(self) -> list[Uop]:
        return [op.uop for op in self._ops]

    def abort(self) -> None:
        for op in self._ops:
            self.arch_state.conflict_checker.release_mreg(op.owner)
        self._ops = []
        self._pending_completions = []

    def _execution_latency(self, uop: Uop) -> int:
        return self.geometry.mxu_latency(uop.insn.mnemonic)

    @staticmethod
    def _kind(mnemonic: str) -> str:
        if mnemonic.startswith("vmatmul"):
            return "compute"
        if mnemonic.startswith("vmatpush.weight"):
            return "push_weight"
        if mnemonic.startswith("vmatpush"):
            return "push_bf16" if "bf16" in mnemonic else "push_fp8"
        return "pop_bf16" if "bf16" in mnemonic else "pop_fp8"

    @staticmethod
    def _push_path(kind: str) -> str | None:
        """Weight and accumulator pushes each write through one output mux,
        which writes a single push per cycle and drops the others' rows."""
        return "weight" if kind == "push_weight" else "accumulator" if kind.startswith("push") else None

    def _streamed_flips(self, insn, kind: str) -> dict[str, float]:
        """``operand_flips`` of the operand this command streams through the unit: a
        matmul's activations (the weights stay put), a push's source registers, a pop's
        accumulator."""
        from ..energy import operand_flips

        if kind.startswith("pop"):
            acc = self.arch_state.acc[self.mxu][int(insn.vs2) & 1]
            return operand_flips([acc.contiguous().view(torch.int16)], "bf16")
        source = int(insn.vs1)
        if kind == "push_bf16":
            return self._operand_flips((source, source + 1), "bf16")
        return self._operand_flips((source,), "fp8")

    def _accept(self, uop: Uop) -> None:
        assert uop.insn.exu == self.exu_type, "Instruction sent to wrong MXU"
        insn, kind = uop.insn, self._kind(uop.insn.mnemonic)
        params = {"mnemonic": insn.mnemonic, "rows": self.rows, "columns": self.geometry.mxu_n}
        if kind == "compute":
            # Array cycles this matmul adds to the unit's busy time: a matmul keeps the
            # array busy for its latency, so one issued before the previous one drained
            # adds only the gap between them (gate-level energy follows these cycles).
            latency = self._execution_latency(uop)
            last = self._last_compute_issue
            params["cycles"] = latency if last is None else min(self.cycle - last, latency)
            self._last_compute_issue = self.cycle
        params["flips"] = self._streamed_flips(insn, kind)
        uop.energy_ops.record(f"{self.mxu}.{kind}", **params)
        pop = kind.startswith("pop")
        acc = int(insn.vs2 if pop else insn.vd) & 1
        weight = int(insn.vs2 if kind == "compute" else insn.vd) & 1
        mreg = int(insn.vd if pop else insn.vs1)
        active = [op for op in self._ops if self.cycle - op.issued < self.geometry.mxu_port_cycles]
        compute = [op for op in self._ops if op.kind == "compute"]
        free = lambda port: not any(port in op.ports for op in active)
        if kind != "push_weight" and any(op.acc == acc and self.cycle - op.issued <= self.compute_first for op in compute):
            raise RuntimeError(f"{self.mxu}: command issued before previous compute row-0 writeback")
        # Take the first choice whose ports are all free.
        ports = None
        for choice in PORT_CHOICES[kind]:
            if all(free(port) for port in choice):
                ports = choice
                break
        if ports is None or (kind == "compute" and len(compute) >= self.inflight_depth):
            raise RuntimeError(f"{self.mxu}: {_PORTS_BUSY[kind]}")
        if self.mxu == "mxu0" and kind == "push_weight":
            if weight in self._last_compute and self.cycle - self._last_compute[weight] <= self.geometry.mxu0_wslot_drain:
                raise RuntimeError("mxu0: weight push issued before previous matmul on same slot drained")
        if self.mxu == "mxu1":
            weight_pushes = [op for op in active if op.kind == "push_weight" and op.weight == weight]
            acc_pushes = [op for op in self._ops if self._push_path(op.kind) == "accumulator" and op.acc == acc
                          and self.cycle - op.issued <= self.geometry.mxu1_acc_push_gate]
            if kind == "push_weight" and (weight_pushes or any(op.kind == "compute" and op.weight == weight for op in active)):
                raise RuntimeError("mxu1: weight slot busy")
            if kind == "compute" and (weight_pushes or acc_pushes):
                raise RuntimeError("mxu1: compute reads buffer with an active push")
            if kind == "push_fp8" and acc_pushes:
                raise RuntimeError("mxu1: accumulation push target busy")
        path = self._push_path(kind)
        if path and any(self._push_path(op.kind) == path for op in active):
            raise RuntimeError(f"{self.mxu}: {path} push issued while another {path} push is still writing")
        # A reader one cycle behind a push would read each row just before it lands.
        if (pop or (kind == "compute" and ".acc." in insn.mnemonic)) and any(
                self._push_path(op.kind) == "accumulator" and op.acc == acc and self.cycle - op.issued < 2
                for op in self._ops):
            raise RuntimeError(f"{self.mxu}: accumulator read issued the cycle after a push to it")
        owner = f"{self.name}:{uop.id}"
        banks = frozenset({mreg, mreg + 1}) if kind in {"push_bf16", "pop_bf16"} else frozenset({mreg})
        self.arch_state.conflict_checker.reserve_mreg(owner, reads=frozenset() if pop else banks,
                                                     writes=banks if pop else frozenset())
        mregs = [("mrf", bank) for bank in sorted(banks)]
        accumulator, weights = ("acc", self.mxu, acc), ("wb", self.mxu, weight)
        if pop:
            reads, writes = [accumulator], mregs
        elif kind == "push_weight":
            reads, writes = mregs, [weights]
        elif kind == "compute":
            reads = mregs + [weights] + ([accumulator] if ".acc." in insn.mnemonic else [])
            writes = [accumulator]
        else:
            reads, writes = mregs, [accumulator]
        staged = StagedExecution(uop, self.arch_state, reads, writes, self.mxu)
        self._ops.append(_Operation(uop, self.cycle, kind, ports, mreg, acc, weight, owner, staged))
        if kind == "compute":
            self._last_compute[weight] = self.cycle
        uop.execute_delay = self._execution_latency(uop)
        self._total_instructions += 1
        self.logger.log_stage_start(uop.id, "E", lane=self.lane_id, cycle=self.cycle)

    def _sample(self, op: _Operation, row: int) -> None:
        state = self.arch_state
        accumulator = ("acc", self.mxu, op.acc)
        if accumulator in op.staged.operands:
            op.staged.sample(accumulator, row, state.acc[self.mxu][op.acc][row])
        if op.kind.startswith("pop"):
            return
        for bank in op.banks:
            self._access_mreg(op.uop, self.mxu, bank, row, False, op.owner)
            op.staged.sample(("mrf", bank), row, state.read_mrf_u8(bank)[row])

    def _weight_uses(self, age: int) -> tuple[torch.Tensor, torch.Tensor]:
        """(output column, inner) weights read at this age, and which are row 0's."""
        if self.mxu == "mxu1":
            # Each IPT row reads the whole tile, row r at age r + 1.
            width = len(self._grid)
            used = torch.full((width, width), 1 <= age <= self.rows)
            return used, used & (age == 1)
        # SA PE(i, j) evaluates row r at T+1+r+i+j, reading the weight
        # present at that PE's use cycle.
        row = age - 1 - self._grid[:, None] - self._grid[None, :]
        return (row >= 0) & (row < self.rows), row == 0

    def _sample_weights(self, op: _Operation, age: int) -> None:
        """Every use of a weight follows row 0's, so a change seen there is
        exact to re-run; any later change would give rows different weights,
        which no legal push schedule produces."""
        location = ("wb", self.mxu, op.weight)
        live = self.arch_state.read_wb_u8(self.mxu, op.weight)
        used, first = self._weight_uses(age)
        changed = used & (live != op.staged.operands[location])
        if (changed & ~first).any():
            raise RuntimeError(f"{self.mxu}: weights changed while a matmul was using them")
        if changed.any():
            op.staged.sample(location, changed, live[changed])

    def _pop_row(self, op: _Operation, row: int) -> None:
        for bank in op.banks:
            self._access_mreg(op.uop, self.mxu, bank, row, True, op.owner)
        for bank in op.banks:
            self.arch_state.read_mrf_u8(bank)[row] = op.staged.result(("mrf", bank))[row]

    def tick(self, uop: Uop | None) -> None:
        self.cycle += 1
        self.arch_state.conflict_checker.begin_cycle(self.cycle)
        self.flush_completions()
        self._complete_count = 0
        if uop is not None:
            self._accept(uop)
        if self._ops:
            self._busy_cycles += 1
        # Read all SRAM operands before applying this edge's writes. Each
        # accumulator has one read port, shared by pops and accumulate-mode
        # computes; an overwrite compute never reads it.
        readers: dict[int, str] = {}
        for op in self._ops:
            age = self.cycle - op.issued
            if 0 <= age < self.rows:
                if ("acc", self.mxu, op.acc) in op.staged.operands:
                    if op.acc in readers:
                        raise RuntimeError(f"{self.mxu}: compute and pop read the same accumulator")
                    readers[op.acc] = op.owner
                self._sample(op, age)
        for op in self._ops:
            if op.kind == "compute":
                self._sample_weights(op, self.cycle - op.issued)
        # A shared sequencer output mux prefers ReadP1 over ReadP0 for pushes.
        weight_push = None
        acc_push = None
        compute_writes: list[tuple[_Operation, int]] = []
        for op in self._ops:
            age = self.cycle - op.issued
            if op.kind == "compute" and self.compute_first <= age < self.compute_first + self.rows:
                compute_writes.append((op, age - self.compute_first))
            if 1 <= age <= self.rows:
                if op.kind == "push_weight":
                    if weight_push is None or op.ports[0] > weight_push.ports[0]:
                        weight_push = op
                elif op.kind.startswith("push") and (acc_push is None or op.ports[0] > acc_push.ports[0]):
                    acc_push = op
                elif op.kind.startswith("pop"):
                    self._pop_row(op, age - 1)
        if acc_push is not None and any(op.acc == acc_push.acc for op, _ in compute_writes):
            raise RuntimeError(f"{self.mxu}: compute and push write the same accumulator")
        for op, row in compute_writes:
            self.arch_state.acc[self.mxu][op.acc][row] = op.staged.result(("acc", self.mxu, op.acc))[row]
        if weight_push is not None:
            row = self.cycle - weight_push.issued - 1
            location = ("wb", self.mxu, weight_push.weight)
            self.arch_state.read_wb_u8(self.mxu, weight_push.weight)[row] = weight_push.staged.result(location)[row]
        if acc_push is not None:
            row = self.cycle - acc_push.issued - 1
            location = ("acc", self.mxu, acc_push.acc)
            self.arch_state.acc[self.mxu][acc_push.acc][row] = acc_push.staged.result(location)[row]
        remaining = []
        for op in self._ops:
            age = self.cycle - op.issued
            if age == self.rows and not op.mreg_released:
                self.arch_state.conflict_checker.release_mreg(op.owner)
                op.mreg_released = True
            last = self.compute_first + self.rows - 1 if op.kind == "compute" else self.rows
            if age == last:
                self._complete_count += 1
                self._pending_completions.append(op.uop)
            else:
                remaining.append(op)
        self._ops = remaining

    def flush_completions(self) -> None:
        for uop in self._pending_completions:
            self.logger.log_stage_end(uop.id, "E", lane=self.lane_id, cycle=self.cycle)
            self.logger.log_retire(uop.id)
        self._pending_completions = []

    def is_busy(self) -> bool:
        return self.has_in_flight

    @property
    def has_in_flight(self) -> bool:
        return bool(self._ops)

    @property
    def complete_count(self) -> int:
        return self._complete_count

    @property
    def total_instructions(self) -> int:
        return self._total_instructions

    @property
    def busy_cycles(self) -> int:
        return self._busy_cycles


class MatrixExecutionUnitSystolic(_MatrixExecutionUnit):
    mxu = "mxu0"
    unit = 0
    exu_type = EXU.MATRIX_SYSTOLIC


class MatrixExecutionUnitInner(_MatrixExecutionUnit):
    mxu = "mxu1"
    unit = 1
    exu_type = EXU.MATRIX_INNER
