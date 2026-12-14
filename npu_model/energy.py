"""Technology-parameterized energy estimation from simulator activity."""
from dataclasses import dataclass, field
from collections import Counter
from typing import Any, Callable
from typing import Mapping


UNITS = ("scalar", "imem", "lsu", "dma", "xlu", "mreg", "vmem", "mxu0", "mxu1", "vpu")

UNATTRIBUTED = "unattributed"
"""Unit for energy of an op kind with no entry in ``_UNIT_OF``."""

_UNIT_OF = {"issue": "scalar", "instruction_fetch": "imem", "scalar": "scalar", "lsu": "lsu",
            "dma": "dma", "xlu": "xlu", "mrf": "mreg", "vmem": "vmem", "mxu0": "mxu0",
            "mxu1": "mxu1", "vpu": "vpu"}


def unit_of(kind: str) -> str:
    """The unit an op kind's energy is charged to, by full kind or by prefix before the first dot."""
    return _UNIT_OF.get(kind) or _UNIT_OF.get(kind.split(".", 1)[0], UNATTRIBUTED)


@dataclass
class EnergyParameters:
    """Energy costs supplied by characterization or PDK analysis.

    Dynamic models are keyed by op kind and return the energy of one occurrence:
    joules, charged to ``unit_of(kind)``, or a mapping of unit -> joules that
    splits it (issuing an instruction costs energy in every unit).
    """

    clock_period_seconds: float = 1.0
    dynamic_joules_per_activity: Mapping[str, Any] = field(default_factory=dict)
    background_power_w: Mapping[str, float] = field(default_factory=dict)
    """Unit -> power drawn every cycle whatever executes (leakage, ungated clock)."""


@dataclass
class EnergyEstimator:
    """Evaluate recorded energy ops plus per-unit background power."""

    parameters: EnergyParameters

    def estimate_ops(self, ops, cycles: int) -> dict:
        """Evaluate a stream of EnergyOps with named analytical models.

        Models are registered by operation kind and accept the op's parameter
        mapping (see ``EnergyParameters``). Missing models are retained as
        unmodeled counts so instrumentation can be developed before
        characterization. Background power is charged for all ``cycles``.
        """
        if cycles < 0:
            raise ValueError("cycles must be non-negative")
        evaluated = Counter()
        energy_by_kind: dict[str, float] = {}
        dynamic_by_unit: dict[str, float] = {}
        for op in ops:
            evaluated[op.kind] += 1
            model = self.parameters.dynamic_joules_per_activity.get(op.kind)
            if not callable(model):
                continue
            result = model(op.parameters)
            parts = result.items() if isinstance(result, Mapping) else ((unit_of(op.kind), result),)
            energy_by_kind.setdefault(op.kind, 0.0)
            for unit, joules in parts:
                energy_by_kind[op.kind] += float(joules)
                dynamic_by_unit[unit] = dynamic_by_unit.get(unit, 0.0) + float(joules)
        energy = sum(energy_by_kind.values())
        elapsed = cycles * self.parameters.clock_period_seconds
        background = {unit: float(power) * elapsed
                      for unit, power in self.parameters.background_power_w.items()}
        by_unit = dict(dynamic_by_unit)
        for unit, joules in background.items():
            by_unit[unit] = by_unit.get(unit, 0.0) + joules
        total = energy + sum(background.values())
        return {"cycles": cycles, "elapsed_seconds": elapsed,
                "average_power_w": total / elapsed if elapsed else 0.0,
                "op_counts": dict(evaluated),
                "energy_by_kind_joules": energy_by_kind,
                "dynamic_energy_by_unit_joules": dynamic_by_unit,
                "background_energy_by_unit_joules": background,
                "energy_by_unit_joules": by_unit,
                "unmodeled_ops": sorted(kind for kind in evaluated if kind not in energy_by_kind),
                "total_dynamic_joules": energy,
                "total_background_joules": sum(background.values()),
                "total_joules": total}

def fit_at(fit: Mapping, tile: int) -> dict:
    """``fit`` (written by ``scripts/fit_energy.py``) evaluated at tile size ``tile``.

    Every fitted value in ``fit`` is a curve in the tile size N, ``{exponent: coefficient}``
    for ``value(N) = sum(coefficient * (N / reference) ** exponent)``, where
    ``reference`` is ``fit["scaling"]["reference"]``. It sits wherever a single
    number would: a background power, an op cost, or each unit's share of an op
    split across units. The result has a number in its place and is what
    ``models_from_fit`` reads.
    """
    n = tile / fit["scaling"]["reference"]

    def value(curve: Mapping) -> float:
        # Exponents are JSON keys: "0", "2", or fitted from data, e.g. "3.15".
        return sum(coefficient * n ** float(exponent) for exponent, coefficient in curve.items())

    def cost(node: Mapping) -> Any:
        # A curve's values are numbers; a split cost's values are curves.
        if all(isinstance(v, (int, float)) for v in node.values()):
            return value(node)
        return {unit: value(curve) for unit, curve in node.items()}

    ops = {}
    for kind, spec in fit["ops"].items():
        ops[kind] = {"by": spec["by"], "joules": {key: cost(node) for key, node in spec["joules"].items()}}
        if "joules_per_cycle" in spec:
            ops[kind]["joules_per_cycle"] = {key: cost(node) for key, node in spec["joules_per_cycle"].items()}
        if "data" in spec:
            ops[kind]["data"] = spec["data"]
    return {"clock_period_seconds": fit["clock_period_seconds"], "ops": ops,
            "background_power_w": {unit: value(curve) for unit, curve in fit["background_power_w"].items()}}


FLIP_FIELDS = ("sign", "exponent", "mantissa")
_FIELD_MASKS = {"fp8": (0x80, 0x78, 0x07), "bf16": (0x8000, 0x7F80, 0x007F)}
_POPCOUNT = None


def operand_flips(tiles: list, fmt: str) -> dict[str, float]:
    """Mean bits that flip per element between consecutive rows of the operand ``tiles``
    (each a 2-D tensor of raw ``fmt`` encodings, one row per row the datapath streams),
    by field: an E4M3 (``fp8``) or BF16 element's sign, exponent and mantissa bits.

    Gate-level energy depends on which bits switch: a sign flip turns every product
    and adder it feeds between adding and subtracting, which costs far more than a
    mantissa or exponent flip (attention's all-positive softmax P costs mxu1 about a
    quarter less than random-sign data with the same overall flip rate)."""
    import torch

    global _POPCOUNT
    if _POPCOUNT is None:
        _POPCOUNT = torch.tensor([bin(i).count("1") for i in range(256)], dtype=torch.float64)
    masks = _FIELD_MASKS[fmt]
    sums = [0.0, 0.0, 0.0]
    for tile in tiles:
        x = tile.to(torch.int32) & (0xFF if fmt == "fp8" else 0xFFFF)
        changed = x[1:] ^ x[:-1]
        for i, mask in enumerate(masks):
            bits = changed & mask
            count = _POPCOUNT[bits & 0xFF] + _POPCOUNT[(bits >> 8) & 0xFF]
            sums[i] += float(count.mean())
    return {field: total / max(len(tiles), 1) for field, total in zip(FLIP_FIELDS, sums)}


def data_factor(model: Mapping[str, float], flips: Mapping[str, float]) -> float:
    """Scale of an op's narrow-data cost on operands with ``flips`` (``operand_flips``):
    ``intercept + sum(coefficient * flips per field)``, 1 on the narrow calibration data,
    never below 0."""
    return max(0.0, model["intercept"] + sum(model[f] * flips[f] for f in FLIP_FIELDS))


def models_from_fit(fit: Mapping) -> dict[str, Callable[[Mapping[str, Any]], Any]]:
    """Op models from a fit evaluated at one tile size (``fit_at``).

    ``fit["ops"][kind]`` is ``{"by": parameter or None, "joules": {value: cost}}``;
    a cost is joules, or unit -> joules for an op split across units. ``"*"`` is
    the cost for any value without its own entry. An optional
    ``"joules_per_cycle": {value: cost}`` adds that cost times the op's ``cycles``
    parameter (``delay``'s stall, an MXU matmul's array cycles). An optional
    ``"data": {value: model}`` scales the cost by ``data_factor`` of the op's
    ``flips`` parameter (``"*"``: any value without its own model).
    """
    def model(kind: str, spec: Mapping) -> Callable[[Mapping[str, Any]], Any]:
        by, joules, per_cycle = spec["by"], spec["joules"], spec.get("joules_per_cycle", {})
        data = spec.get("data", {})

        def evaluate(parameters: Mapping[str, Any]) -> Any:
            key = parameters[by] if by else "*"
            cost = joules.get(key, joules.get("*"))
            if cost is None:
                raise KeyError(f"no fitted energy for {kind} with {by}={key!r}")
            cost = dict(cost) if isinstance(cost, Mapping) else cost
            per = per_cycle.get(key)
            if per is not None:
                cycles = parameters["cycles"]
                if isinstance(cost, dict):
                    for unit, joules_per in per.items():
                        cost[unit] = cost.get(unit, 0.0) + joules_per * cycles
                else:
                    cost += per * cycles
            flips = parameters.get("flips")
            factor_model = data.get(key, data.get("*")) if flips is not None else None
            if factor_model is not None:
                factor = data_factor(factor_model, flips)
                cost = {u: j * factor for u, j in cost.items()} if isinstance(cost, dict) else cost * factor
            return cost
        return evaluate
    return {kind: model(kind, spec) for kind, spec in fit["ops"].items()}


def apply_energy_fit(config: Any, fit: Mapping) -> Any:
    """Set ``config``'s clock period, op models and background power from ``fit``,
    evaluated at the config's tile size; returns ``config``.

    Assigns on the instance, so class-level defaults are untouched. Warns when the
    tile size lies outside the sizes the fit was made from.
    """
    import warnings

    tile = config.arch_state_config.mrf_depth  # tile N: N rows of N bytes
    sizes = sorted(int(size) for size in fit["sizes"])
    if not sizes[0] <= tile <= sizes[-1]:
        warnings.warn(f"energy fit made at tile sizes {sizes}; tile {tile} is outside them, so its "
                      "costs are extrapolated", stacklevel=2)
    at = fit_at(fit, tile)
    config.clock_period_seconds = at["clock_period_seconds"]
    config.energy_op_models = models_from_fit(at)
    config.energy_background_power_w = at["background_power_w"]
    return config


@dataclass(frozen=True)
class EnergyOp:
    """One modeled hardware operation emitted by a dynamic instruction."""

    kind: str
    parameters: Mapping[str, Any] = field(default_factory=dict)


class EnergyOpLog:
    """Per-Uop operation log; op payloads deliberately contain no timestamps."""

    def __init__(self) -> None:
        self._ops: list[EnergyOp] = []

    def record(self, kind: str, **parameters: Any) -> EnergyOp:
        op = EnergyOp(kind, dict(parameters))
        self._ops.append(op)
        return op

    @property
    def ops(self) -> tuple[EnergyOp, ...]:
        return tuple(self._ops)

    def __iter__(self):
        return iter(self._ops)


CSR_DBG1 = 0xC11
"""Characterization programs write it at the start and end of their window."""


@dataclass
class MeasurementWindow:
    """What issued between a characterization program's two CSR_DBG1 writes
    (``npu_model/configs/programs/energy``)."""

    uops: list = field(default_factory=list)
    """Uops issued strictly between the two writes, in issue order."""
    inspected: list = field(default_factory=list)
    """``inspect(uop, arch_state)`` for each of ``uops``, at its issue."""
    idle: list[bool] = field(default_factory=list)
    """For each CSR_DBG1 write: every unit was idle when it issued."""
    cycles: int | None = None
    """What the program wrote at the second CSR_DBG1 write: its window length in
    cycles, measured the same way on the RTL."""
    halt_reason: str | None = None


def measure_window(program: Any, config: Any, max_cycles: int,
                   inspect: Callable[[Any, Any], Any] | None = None) -> MeasurementWindow:
    """Run ``program`` on ``config`` and record its measurement window."""
    import contextlib
    import io
    import tempfile
    from pathlib import Path

    from npu_model.logging import LoggerConfig
    from npu_model.simulation import Simulation

    window = MeasurementWindow()
    quiet = contextlib.redirect_stdout(io.StringIO())
    with tempfile.TemporaryDirectory() as scratch, quiet:
        sim = Simulation(hardware_config=config, program=program,
                         logger_config=LoggerConfig(filename=str(Path(scratch) / "trace.json")))
        core = sim.core
        tick = core.tick

        def traced_tick() -> None:
            tick()
            uop = core.issued_uop
            if uop is None:
                return
            if uop.insn.mnemonic == "csrrw" and int(uop.insn.imm) == CSR_DBG1:
                window.idle.append(not any(exu.has_in_flight for exu in core.exus))
                if len(window.idle) == 2:
                    window.cycles = core.arch_state.xrf[int(uop.insn.rs1)]
            elif len(window.idle) == 1:
                window.uops.append(uop)
                window.inspected.append(inspect(uop, core.arch_state) if inspect else None)

        core.tick = traced_tick
        try:
            sim.run(max_cycles=max_cycles)
            window.halt_reason = core.arch_state.halt_reason
        finally:
            sim.close()
    return window
