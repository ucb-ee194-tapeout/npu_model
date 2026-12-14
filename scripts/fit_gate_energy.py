#!/usr/bin/env python3
"""Fit the energy model to gate-level power results and test it on a kernel.

    python scripts/fit_gate_energy.py build/energy_assumptions/manifest.json \\
        assumptions-gate-results/assumptions_gate_energy.csv --out calibration/energy_gate \\
        --validate build/long_kernels/attention_tile32.S=attention_tile32_validation/per_unit.csv

Training data: the programs ``gen_assumption_programs.py`` writes (``manifest.json``
next to their ``.S`` files) and one gate-level Joules CSV with a row per program
(``op``, ``window_ns``, ``Ewin_<unit>_pJ``). Every program is simulated on the
manifest's hardware config and the EnergyOps issued in its window are counted;
then, for every unit in ``npu_model.energy.UNITS``:

    Ewin[unit] = background_power[unit] * window_ns
                 + sum over op (kind, key) of count * cost
                 + sum over MXU compute ops of array cycles * cost per cycle

``issue`` (every instruction) is charged to every unit except ``imem``, split
between ``delay`` and everything else. MXU compute ops carry ``cycles``, the
array cycles they add to the unit's busy time (``hardware/mxu.py``): a matmul
issued while the previous one is still in the array shares its pipeline, which
the gate-level data shows costs much less (``analyze_assumptions.py``,
independence). One cost per cycle is fitted per MXU.

Costs are non-negative least squares with each row divided by its measured
energy, so every program weighs the same. Programs on zero or wide-range data
(``data`` family) are left out of the fit by default: the model has no data
term, and the narrow class is the base point.

Writes ``<out>/fit.json`` (load with ``npu_model.energy.apply_energy_fit``) and
``<out>/predictions.csv``, and prints error per family and unit against each
program's energy above background. ``--validate KERNEL.S=PER_UNIT.csv`` also
runs a kernel on the model and compares one query tile's dynamic energy per
unit with gate level (``gate_dyn_uJ_per_tile`` in the CSV).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from io import StringIO
from pathlib import Path

import numpy as np

MODEL = Path(__file__).resolve().parents[1]
if str(MODEL) not in sys.path:
    sys.path.insert(0, str(MODEL))

import npu_model.configs.hardware as hardware_configs  # noqa: E402
import npu_model.configs.isa_definition  # noqa: E402,F401  (registers the ISA)
from npu_model.energy import (FLIP_FIELDS, UNITS, EnergyEstimator, EnergyParameters,  # noqa: E402
                              apply_energy_fit, data_factor, fit_at, measure_window, models_from_fit,
                              unit_of)

BY = {"scalar.execute": "mnemonic", "vpu.compute": "mnemonic", "lsu.scalar": "mnemonic",
      "lsu.vector": "mnemonic", "mrf.read": "port", "mrf.write": "port", "vmem.read": "port",
      "vmem.write": "port", "dma.beat": "direction", "issue": "mnemonic"}
"""Op kind -> the parameter its cost is tabulated by (MXU kinds: mnemonic). Others cost the same every time."""
ISSUE_UNITS = tuple(unit for unit in UNITS if unit != "imem")
"""Issuing an instruction costs energy in every unit; imem's share is ``instruction_fetch``."""
PER_CYCLE = "cycles"
"""Key of the per-array-cycle cost column of an MXU's compute ops."""
EXCLUDED_DATA = ("zeros", "wide", "actpos")
"""Data classes left out of the fit (the model has no data term)."""
ALIASES = {"vsub.bf16": "vadd.bf16", "vminimum.bf16": "vmaximum.bf16", "vredmin.bf16": "vredmax.bf16",
           "vredmin.row.bf16": "vredmax.row.bf16", "vli.col": "vli.all", "vli.row": "vli.all",
           "vli.one": "vli.all"}
"""VPU mnemonics with no gate-level program that run on the same datapath as one: they take its cost."""
WINDOW_OVERHEAD_CYCLES = 2
"""The model's window length counts the two marker writes the power window doesn't."""


def by_param(kind: str) -> str | None:
    return "mnemonic" if kind.startswith(("mxu0.", "mxu1.")) else BY.get(kind)


def issue_key(op) -> str:
    return "delay" if op.parameters["mnemonic"] == "delay" else "*"


def features(ops) -> dict[str, Counter]:
    """Unit -> Counter of (kind, key): counts per tabulated op, plus (kind, ``PER_CYCLE``)
    for the array cycles of MXU compute ops."""
    out = {unit: Counter() for unit in UNITS}
    for op in ops:
        if op.kind == "issue":
            for unit in ISSUE_UNITS:
                out[unit][("issue", issue_key(op))] += 1
            continue
        by = by_param(op.kind)
        unit = unit_of(op.kind)
        out[unit][(op.kind, op.parameters[by] if by else "*")] += 1
        if op.kind.endswith(".compute") and PER_CYCLE in op.parameters:
            out[unit][(op.kind, PER_CYCLE)] += op.parameters[PER_CYCLE]
    return out


def flip_sums(ops) -> dict[str, list[float]]:
    """"kind|key" -> [count, summed flips per field] over ops that carry ``flips``."""
    out: dict[str, list[float]] = {}
    for op in ops:
        flips = op.parameters.get("flips")
        if flips is None:
            continue
        by = by_param(op.kind)
        entry = out.setdefault(f"{op.kind}|{op.parameters[by] if by else '*'}", [0.0] * (1 + len(FLIP_FIELDS)))
        entry[0] += 1
        for i, field in enumerate(FLIP_FIELDS, 1):
            entry[i] += flips[field]
    return out


# --------------------------------------------------------------------------
# Simulation
# --------------------------------------------------------------------------

def header(text: str, field: str) -> str | None:
    match = re.search(rf"^# @{field} (.+)$", text, re.MULTILINE)
    return match.group(1).strip() if match else None


def simulate_program(args: tuple[str, str, str]) -> tuple[str, dict]:
    """(name, program text, hardware) -> (name, {"features", "window_cycles", "problem"})."""
    from npu_model.util.converter import input_to_program

    name, text, hardware = args
    config = getattr(hardware_configs, hardware)()
    window = measure_window(input_to_program(StringIO(text)), config, int(header(text, "TIMEOUT") or 10**6))
    problem = None
    if window.halt_reason != "ecall" or window.idle != [True, True]:
        problem = f"halt {window.halt_reason}, idle at markers {window.idle}"
    ops = [op for uop in window.uops for op in uop.energy_ops]
    feats = features(ops)
    return name, {"features": {u: [[k, key, n] for (k, key), n in c.items()] for u, c in feats.items()},
                  "flips": flip_sums(ops), "window_cycles": window.cycles, "problem": problem}


def collect(manifest_path: Path, cache_path: Path, jobs: int) -> dict[str, dict]:
    """Every manifest program's window features, from the cache where its text and the
    model sources are unchanged."""
    manifest = json.loads(manifest_path.read_text())
    sources = hashlib.sha256(b"".join(p.read_bytes() for p in sorted((MODEL / "npu_model").rglob("*.py"))))
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    if cache.get("model") != sources.hexdigest():
        cache = {"model": sources.hexdigest(), "programs": {}}
    todo = []
    for name in manifest["programs"]:
        text = (manifest_path.parent / f"{name}.S").read_text()
        digest = hashlib.sha256(text.encode()).hexdigest()
        if cache["programs"].get(name, {}).get("digest") != digest:
            todo.append((name, text, manifest["hardware"], digest))
    if todo:
        print(f"simulating {len(todo)} programs on the model ({jobs} jobs)...", file=sys.stderr)
        with ProcessPoolExecutor(jobs) as pool:
            for (name, result), (_, _, _, digest) in zip(
                    pool.map(simulate_program, [t[:3] for t in todo], chunksize=4), todo):
                cache["programs"][name] = {**result, "digest": digest}
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache))
    out = {}
    for name in manifest["programs"]:
        entry = cache["programs"][name]
        out[name] = {"features": {u: Counter({(k, key): n for k, key, n in rows})
                                  for u, rows in entry["features"].items()},
                     "flips": entry["flips"], "window_cycles": entry["window_cycles"],
                     "problem": entry["problem"]}
    return out


# --------------------------------------------------------------------------
# Fit
# --------------------------------------------------------------------------

def nnls(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Lawson-Hanson non-negative least squares on column-normalized A."""
    norms = np.linalg.norm(A, axis=0)
    norms[norms == 0] = 1.0
    A = A / norms
    n = A.shape[1]
    passive = np.zeros(n, dtype=bool)
    x = np.zeros(n)
    w = A.T @ (b - A @ x)
    tol = 1e-12 * max(1.0, np.abs(w).max())
    for _ in range(10 * n):
        if passive.all() or w[~passive].max() <= tol:
            break
        passive[np.argmax(np.where(passive, -np.inf, w))] = True
        while True:
            s = np.zeros(n)
            s[passive] = np.linalg.lstsq(A[:, passive], b, rcond=None)[0]
            if s[passive].min() > 0:
                break
            shrink = passive & (s <= 0)
            alpha = np.min(x[shrink] / (x[shrink] - s[shrink]))
            x = x + alpha * (s - x)
            passive &= x > tol
        x = s
        w = A.T @ (b - A @ x)
    return x / norms


def merge_collinear(columns: list, X: np.ndarray) -> tuple[list[list], np.ndarray]:
    """Group columns that are proportional over every program (the data can't tell them
    apart) into one, so they share a cost per count."""
    groups: list[list] = []
    merged: list[np.ndarray] = []
    for name, col in zip(columns, X.T):
        for i, ref in enumerate(merged):
            if np.array_equal(col != 0, ref != 0) and np.linalg.matrix_rank(np.column_stack([ref, col])) == 1:
                groups[i].append(name)
                merged[i] = ref + col
                break
        else:
            groups.append([name])
            merged.append(col.astype(float))
    return groups, np.column_stack(merged)


BACKGROUND = ("background", "*")


def fit_unit(unit: str, names: list[str], feats: dict, window_ns: dict, energy: dict) -> tuple[dict, list]:
    """Unit's background power (mW, under ``BACKGROUND``) and costs (pJ per count or per
    array cycle) from ``names``; plus the column groups that had to share a coefficient."""
    columns = sorted({key for n in names for key in feats[n][unit]})
    X = np.array([[window_ns[n]] + [feats[n][unit][c] for c in columns] for n in names], dtype=float)
    y = np.array([energy[n][unit] for n in names])
    groups, Xm = merge_collinear([BACKGROUND] + columns, X)
    weight = 1.0 / np.maximum(np.abs(y), 1e-9)
    coef = nnls(Xm * weight[:, None], y * weight)
    values = {}
    for group, value in zip(groups, coef):
        for name in group:
            values[name] = value
    return values, [g for g in groups if len(g) > 1]


def predict(values: dict, feats: Counter, ns: float) -> tuple[float, float]:
    """(background, dynamic) energy in pJ."""
    background = values.get(BACKGROUND, 0.0) * ns
    return background, sum(values.get(key, 0.0) * n for key, n in feats.items())


def read_rtl_vpu(path: Path) -> dict[str, float]:
    """VPU mnemonic -> RTL energy per op on the vpu unit (pJ), from an old per-instruction
    RTL CSV (``Eop_vpu_pJ``; columns may be space-padded)."""
    with open(path, newline="") as f:
        reader = csv.reader(f)
        head = [h.strip() for h in next(reader)]
        rows = [{k: v.strip() for k, v in zip(head, row)} for row in reader]
    return {r["op"]: float(r["Eop_vpu_pJ"]) for r in rows if r["op"].startswith("v")
            and float(r["Eop_vpu_pJ"]) > 0}


def transfer_vpu(fits: dict, rtl: dict[str, float]) -> dict[str, dict]:
    """Costs for VPU mnemonics the gate-level programs don't cover: an alias's gate cost
    (``ALIASES``), else the RTL cost times the median gate/RTL ratio over the covered
    mnemonics. Adds them to ``fits["vpu"]``; returns mnemonic -> how it was set."""
    vpu = fits["vpu"]
    covered = {key: v for (kind, key), v in vpu.items() if kind == "vpu.compute"}
    ratios = [covered[m] / rtl[m] for m in covered if m in rtl and covered[m] > 0]
    ratio = float(np.median(ratios)) if ratios else 1.0
    how = {}
    for mnemonic in sorted(set(rtl) | set(ALIASES)):
        if mnemonic in covered or not _is_vpu(mnemonic):
            continue
        alias = ALIASES.get(mnemonic)
        if alias in covered:
            vpu[("vpu.compute", mnemonic)] = covered[alias]
            how[mnemonic] = {"from": f"gate cost of {alias}"}
        elif mnemonic in rtl:
            vpu[("vpu.compute", mnemonic)] = rtl[mnemonic] * ratio
            how[mnemonic] = {"from": f"RTL x {ratio:.3f} (median gate/RTL over {len(ratios)} gate-measured VPU ops)"}
    # A second pass: aliases of ops that were themselves transferred.
    for mnemonic, alias in ALIASES.items():
        if ("vpu.compute", mnemonic) not in vpu and ("vpu.compute", alias) in vpu:
            vpu[("vpu.compute", mnemonic)] = vpu[("vpu.compute", alias)]
            how[mnemonic] = {"from": f"cost of {alias} ({how.get(alias, {}).get('from', 'gate')})"}
    return how


def _is_vpu(mnemonic: str) -> bool:
    from npu_model.geometry import VPU_OPS
    return mnemonic in VPU_OPS


# --------------------------------------------------------------------------
# fit.json
# --------------------------------------------------------------------------

def to_fit_json(fits: dict[str, dict], clock_s: float, hardware: str, tile: int, source: str,
                programs: str) -> dict:
    """``fits`` (unit -> fitted values) in ``apply_energy_fit``'s format, at one tile size."""
    J = 1e-12
    ops: dict[str, dict] = {}
    for unit, values in fits.items():
        for (kind, key), value in values.items():
            if (kind, key) == BACKGROUND:
                continue
            spec = ops.setdefault(kind, {"by": by_param(kind), "joules": {}})
            if key == PER_CYCLE:
                continue
            if kind == "issue":
                spec["joules"].setdefault(key, {})[unit] = {"0": value * J}
            else:
                spec["joules"][key] = {"0": value * J}
    # A tabulated kind's value for keys no program measured: the median of the measured
    # ones (scalar mnemonics, mostly; their energy is small). VPU mnemonics are set by
    # transfer_vpu instead, and an MXU mnemonic is always measured.
    for kind, spec in ops.items():
        if spec["by"] and kind != "issue" and not kind.startswith(("vpu.", "mxu0.", "mxu1.")) \
                and "*" not in spec["joules"]:
            spec["joules"]["*"] = {"0": float(np.median([c["0"] for c in spec["joules"].values()]))}
    # Per-cycle MXU costs apply to every compute mnemonic of that MXU.
    for unit, values in fits.items():
        for (kind, key), value in values.items():
            if key == PER_CYCLE:
                ops[kind]["joules_per_cycle"] = {m: {"0": value * J} for m in ops[kind]["joules"]}
    return {
        "scaling": {"variable": "tile", "reference": tile, "form": "constant: one tile size"},
        "sizes": {str(tile): {"hardware": hardware, "source": source, "programs": programs,
                              "truth": "gate level (post-synthesis, unit delay), Joules"}},
        "clock_period_seconds": clock_s,
        "background_power_w": {unit: {"0": values.get(BACKGROUND, 0.0) * 1e-3} for unit, values in fits.items()},
        "ops": ops,
    }


# --------------------------------------------------------------------------
# Kernel validation
# --------------------------------------------------------------------------

def dram_inputs(text: str) -> list[tuple[int, int]]:
    """(offset, bytes) of the DRAM input regions a ``gen_long_kernels.py`` kernel lists in its
    header (``#   Q   0x00000000    133120 B  fp8``)."""
    regions = []
    for line in text.splitlines():
        parts = line.split()
        if line.startswith("#   ") and len(parts) == 6 and parts[4] == "B" and parts[5] == "fp8":
            regions.append((int(parts[2], 16), int(parts[3])))
    return regions


def kernel_tile_ops(path: Path, hardware: str, label: str, index: int, cache: Path) -> dict:
    """Simulate a kernel and return the ops of repetition ``index`` of the loop at ``label``
    (uops from one issue of the label's first instruction to the next), as
    ``[kind, parameters, count]`` for each distinct op.

    The kernel's DRAM inputs hold ``gen_long_kernels.py --run``'s random E4M3 data (seeds
    1, 2, ...), so the data statistics the ops carry are those of that data. The gate-level
    attention run's FSDB shows the same per-bit flip rates on mxu1's activations."""
    from gen_long_kernels import random_fp8
    from npu_model.software.program import InstantiableProgram
    from npu_model.util.converter import load_asm

    text = path.read_text()
    digest = hashlib.sha256(text.encode() + f"{label}:{index}:random_fp8".encode()).hexdigest()
    if cache.exists():
        stored = json.loads(cache.read_text())
        if stored.get("digest") == digest:
            return stored
    pcs, pc = {}, 0
    for line in (line.split("#", 1)[0].strip() for line in text.splitlines()):
        if line.endswith(":"):
            pcs[line[:-1]] = pc
        elif line:
            pc += 1
    config = getattr(hardware_configs, hardware)()
    geometry = config.arch_state_config
    program = InstantiableProgram(load_asm(path))
    program.tile = (geometry.mrf_depth, geometry.mrf_width)
    program.memory_regions = [(offset, random_fp8(size, seed=i + 1)) for i, (offset, size) in enumerate(dram_inputs(text))]
    print(f"simulating {path.name} (minutes)...", file=sys.stderr)
    window = measure_window(program, config, 50_000_000)
    starts = [i for i, uop in enumerate(window.uops) if uop.pc == pcs[label]]
    if index + 1 >= len(starts):
        sys.exit(f"{path}: loop {label} has {max(len(starts) - 1, 0)} complete repetitions, asked for {index}")
    ops = Counter((op.kind, json.dumps(op.parameters, sort_keys=True))
                  for uop in window.uops[starts[index]:starts[index + 1]] for op in uop.energy_ops)
    stored = {"digest": digest, "ops": [[kind, json.loads(params), n] for (kind, params), n in ops.items()]}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(stored))
    return stored


def kernel_energy(ops_data: dict, fit: dict, hardware: str) -> tuple[dict, list]:
    """Dynamic energy by unit (J) of a kernel tile's ops under ``fit``; and its ops with no cost."""
    from npu_model.energy import EnergyOp

    config = apply_energy_fit(getattr(hardware_configs, hardware)(), fit)
    ops = [EnergyOp(kind, params) for kind, params, n in ops_data["ops"] for _ in range(n)]
    result = EnergyEstimator(EnergyParameters(clock_period_seconds=config.clock_period_seconds,
                                              dynamic_joules_per_activity=config.energy_op_models)).estimate_ops(ops, 0)
    return result["dynamic_energy_by_unit_joules"], result["unmodeled_ops"]


def validate(ops_data: dict, truth_csv: str, fits: dict[str, dict], hardware: str) -> list[list]:
    """Per unit: gate dynamic energy of the tile (uJ), each fit's (name -> fit.json), and the old
    RTL per-op model's, from the validation CSV."""
    with open(truth_csv, newline="") as f:
        truth = {row["unit"]: row for row in csv.DictReader(f)}
    models = {}
    for name, fit in fits.items():
        models[name], unmodeled = kernel_energy(ops_data, fit, hardware)
        if unmodeled:
            print(f"kernel ops with no fitted cost: {', '.join(unmodeled)}", file=sys.stderr)
    rows = []
    for unit in [u for u in UNITS if u in truth] + ["sum"]:
        units = [u for u in UNITS if u in truth] if unit == "sum" else [unit]
        g = sum(float(truth[u]["gate_dyn_uJ_per_tile"]) for u in units)
        old = sum(float(truth[u]["model_rtl_perop_uJ_per_tile"]) for u in units)
        rows.append([unit, g] + [sum(m.get(u, 0.0) for u in units) * 1e6 for m in models.values()] + [old])
    return rows


# --------------------------------------------------------------------------
# Data models
# --------------------------------------------------------------------------

def data_points(manifest: dict, names: list[str], sims: dict, fits: dict, energy: dict, ns: dict) -> dict:
    """(kind, mnemonic) -> [(data class, mean flips per field, own-unit energy per op in pJ)] for
    every data-family program: the unit's energy above background, less the model's cost of
    the window's other ops, per repetition of the op."""
    points = defaultdict(list)
    for n in names:
        p = manifest["programs"][n]
        if p["family"] != "data":
            continue
        mnemonic = p["ops"][0]
        keys = [k for k in sims[n]["flips"] if k.split("|", 1)[1] == mnemonic]
        if not keys:
            continue
        kind = keys[0].split("|", 1)[0]
        count, *sums = sims[n]["flips"][keys[0]]
        unit = unit_of(kind)
        if unit not in energy[n]:
            continue
        values, feats = fits[unit], sims[n]["features"][unit]
        background, dynamic = predict(values, feats, ns[n])
        own = values.get((kind, mnemonic), 0.0) * feats[(kind, mnemonic)] \
            + values.get((kind, PER_CYCLE), 0.0) * feats.get((kind, PER_CYCLE), 0)
        measured = energy[n][unit] - background - (dynamic - own)
        points[(kind, mnemonic)].append((p["data"], [x / count for x in sums], measured / count))
    return points


def class_means(points: list) -> dict[str, tuple[np.ndarray, float]]:
    out = {}
    for cls in {c for c, _, _ in points}:
        sel = [(f, e) for c, f, e in points if c == cls]
        out[cls] = (np.mean([f for f, _ in sel], axis=0), float(np.mean([e for _, e in sel])))
    return out


def fit_data_model(points: list, ratio: np.ndarray | None) -> dict | None:
    """``E = E0 + sum(alpha_f * flips_f)`` through an op's data classes, as a relative model
    (``npu_model.energy.data_factor``) that is 1 at the narrow class. With classes whose flips
    span all four terms the alphas are free; otherwise their per-bit ``ratio`` is fixed and
    only E0 and a scale are fitted."""
    means = class_means(points)
    if "narrow" not in means:
        return None
    F = np.array([[1.0, *f] for f, _ in means.values()])
    y = np.array([e for _, e in means.values()])
    if np.linalg.matrix_rank(F, tol=1e-2) >= 1 + len(FLIP_FIELDS):
        coef, how = nnls(F, y), "free"
    elif ratio is not None:
        c = nnls(np.column_stack([F[:, 0], F[:, 1:] @ ratio]), y)
        coef, how = np.concatenate([[c[0]], c[1] * ratio]), "per-bit ratio fixed"
    else:
        return None
    reference = coef[0] + coef[1:] @ means["narrow"][0]
    if reference <= 0:
        return None
    model = {"intercept": coef[0] / reference, **{f: c / reference for f, c in zip(FLIP_FIELDS, coef[1:])}}
    model["fit"] = how
    model["classes"] = {cls: {"measured": e / reference, "model": data_factor(model, dict(zip(FLIP_FIELDS, f)))}
                        for cls, (f, e) in sorted(means.items())}
    return model


def mean_flips(ops_data: dict, kind: str, mnemonic: str) -> np.ndarray:
    rows = [(params["flips"], n) for k, params, n in ops_data["ops"]
            if k == kind and params.get("mnemonic") == mnemonic and "flips" in params]
    total = sum(n for _, n in rows)
    return np.array([sum(f[field] * n for f, n in rows) / total for field in FLIP_FIELDS])


def data_models(points: dict, anchor: tuple | None) -> tuple[dict, np.ndarray | None]:
    """(kind, mnemonic) -> relative data model, and the per-bit cost ratio (sign, exponent,
    mantissa; mantissa = 1) the underdetermined ops share.

    Ops whose data classes span every term (zeros, narrow, wide and actpos) are fitted
    freely; the ratio is the median of theirs. ``anchor`` is (kind, mnemonic, flips, factor):
    a measured factor on other data (a kernel's) that serves as an op's missing class when
    no actpos program has been measured for it."""
    free = {key: m for key, pts in points.items() if (m := fit_data_model(pts, None))}
    if anchor is not None and (anchor[0], anchor[1]) not in free:
        kind, mnemonic, flips, factor = anchor
        narrow = class_means(points[(kind, mnemonic)])["narrow"][1]
        m = fit_data_model(points[(kind, mnemonic)] + [("anchor", list(flips), factor * narrow)], None)
        if m:
            free[(kind, mnemonic)] = {**m, "fit": "free, with the kernel anchor"}
    ratios = [np.array([m[f] / m["mantissa"] for f in FLIP_FIELDS]) for m in free.values() if m["mantissa"] > 0]
    ratio = np.median(ratios, axis=0) if ratios else None
    models = {key: m for key, pts in points.items() if key not in free and (m := fit_data_model(pts, ratio))}
    return {**models, **free}, ratio


def add_data_models(fit: dict, models: dict) -> None:
    """Put the relative data models into ``fit``; VPU mnemonics without a data program take an
    alias's model, or the median VPU model."""
    keep = ("intercept",) + FLIP_FIELDS
    for (kind, key), model in models.items():
        fit["ops"][kind].setdefault("data", {})[key] = {k: float(model[k]) for k in keep}
    vpu = fit["ops"].get("vpu.compute", {}).get("data", {})
    if vpu:
        vpu["*"] = {k: float(np.median([m[k] for m in vpu.values()])) for k in keep}
        for mnemonic, alias in ALIASES.items():
            if alias in vpu and mnemonic not in vpu:
                vpu[mnemonic] = dict(vpu[alias])


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def read_csv(path: Path) -> tuple[dict, dict]:
    """Program -> {unit: window energy in pJ} and program -> window ns. A unit with no
    ``Ewin_<unit>_pJ`` column (a supplementary result that reports some units) is left out."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    energy = {r["op"]: {u: float(r[f"Ewin_{u}_pJ"]) for u in UNITS if r.get(f"Ewin_{u}_pJ")} for r in rows}
    ns = {r["op"]: float(r["window_ns"]) for r in rows}
    return energy, ns


def family(name: str, manifest: dict) -> str:
    p = manifest["programs"][name]
    fam = p["family"]
    if fam == "independence":
        return f"independence/{p['variant']}"
    if fam == "additivity":
        return "additivity/" + ("single" if p["variant"] in ("a_only", "b_only", "idle") else "pair")
    if fam == "data":
        return f"data/{p['data']}"
    return f"background/{p.get('state', '')}"


def pct(x: float) -> str:
    return f"{100 * x:+.1f}%"


def main() -> None:
    from tabulate import tabulate

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("manifest", type=Path)
    parser.add_argument("results", type=Path, help="gate-level CSV, one row per program")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=MODEL / "build/energy_gate",
                        help="where simulated window and kernel ops are cached")
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--include-data", action="store_true",
                        help="also fit on the zero and wide-range data programs")
    parser.add_argument("--rtl", type=Path,
                        help="old per-instruction RTL CSV: costs for VPU ops with no gate-level program")
    parser.add_argument("--validate", action="append", default=[], metavar="KERNEL.S=PER_UNIT.csv")
    parser.add_argument("--tile-index", type=int, default=1,
                        help="loop repetition the validation CSV measured (0-based; default 1, the second)")
    parser.add_argument("--loop-label", default="query_tile_1")
    parser.add_argument("--extra-results", type=Path, action="append", default=[],
                        help="supplementary gate-level CSV (same columns, any subset of units); its "
                             "programs are used only for the data term")
    parser.add_argument("--anchor", metavar="MNEMONIC",
                        help="calibrate this op's per-bit data costs (sign, exponent, mantissa) on the "
                             "first --validate kernel too, and give the ratio to ops whose data programs "
                             "can't separate them (until a sign-cleared data program exists)")
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text())
    energy, ns = read_csv(args.results)
    sims = collect(args.manifest, args.cache / "features.json", args.jobs)
    bad = {n: s["problem"] for n, s in sims.items() if s["problem"]}
    for name, problem in bad.items():
        print(f"skipping {name}: {problem}", file=sys.stderr)
    extra_energy, extra_ns = {}, {}
    for path in args.extra_results:
        e, t = read_csv(path)
        extra_energy.update(e)
        extra_ns.update(t)
    names = [n for n in manifest["programs"] if n in energy and n not in bad]
    data_names = names + [n for n in manifest["programs"] if n in extra_energy and n not in energy and n not in bad]
    fit_names = [n for n in names if args.include_data or manifest["programs"][n]["data"] not in EXCLUDED_DATA]
    feats = {n: sims[n]["features"] for n in names}

    fits, shared = {}, {}
    for unit in UNITS:
        fits[unit], shared[unit] = fit_unit(unit, fit_names, feats, ns, energy)

    transferred = transfer_vpu(fits, read_rtl_vpu(args.rtl)) if args.rtl else {}

    # Predictions and error against energy above background, per repetition.
    rows, errors = [], defaultdict(lambda: defaultdict(list))
    for n in names:
        p = manifest["programs"][n]
        bg_sum = dyn_sum = meas_sum = 0.0
        for unit in UNITS:
            bg, dyn = predict(fits[unit], feats[n][unit], ns[n])
            meas = energy[n][unit]
            rows.append({"program": n, "family": family(n, manifest), "unit": unit, "measured_pJ": meas,
                         "background_pJ": bg, "dynamic_model_pJ": dyn, "dynamic_measured_pJ": meas - bg,
                         "in_fit": n in fit_names})
            bg_sum, dyn_sum, meas_sum = bg_sum + bg, dyn_sum + dyn, meas_sum + meas
            if meas - bg > 0.05 * meas and unit in ("mxu0", "mxu1", "vpu", "mreg", "vmem"):
                errors[family(n, manifest)][unit].append((dyn - (meas - bg)) / (meas - bg))
        if meas_sum - bg_sum > 0:
            errors[family(n, manifest)]["sum"].append((dyn_sum - (meas_sum - bg_sum)) / (meas_sum - bg_sum))

    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "predictions.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    clock = ns[names[0]] / (sims[names[0]]["window_cycles"] - WINDOW_OVERHEAD_CYCLES) if sims[names[0]]["window_cycles"] else 2e-9
    clock_s = round(clock * 1e-9, 15)
    fit = to_fit_json(fits, clock_s, manifest["hardware"], manifest["tile"][0], str(args.results), str(args.manifest.parent))
    fit["quality"] = {"programs_fitted": len(fit_names), "programs_predicted": len(names),
                      "estimated_vpu_costs": transferred,
                      "shared_coefficients": {u: [[list(c) for c in g] for g in gs] for u, gs in shared.items() if gs}}
    (args.out / "fit.json").write_text(json.dumps(fit, indent=1) + "\n")

    print("Background power (mW)")
    print(tabulate([[u, f"{fits[u].get(BACKGROUND, 0):.4f}"] for u in UNITS], headers=["unit", "P"]))
    print("\nMXU compute: cost per op and per array cycle (pJ)")
    for unit in ("mxu0", "mxu1"):
        v = fits[unit]
        per = {key: val for (kind, key), val in v.items() if kind == f"{unit}.compute"}
        print(f"  {unit}: " + ", ".join(f"{k} {val:.1f}" for k, val in sorted(per.items())))
    units = ["mxu0", "mxu1", "vpu", "mreg", "vmem", "sum"]
    table = []
    for fam in sorted(errors):
        table.append([fam] + [("" if not errors[fam][u] else
                               f"{pct(float(np.median(errors[fam][u])))} / {pct(max(errors[fam][u], key=abs))}")
                              for u in units])
    print("\nModel dynamic energy vs measured above background: median / worst, per family")
    print(tabulate(table, headers=["family"] + units))
    for unit, groups in shared.items():
        for g in groups:
            print(f"{unit}: columns share one cost (data can't separate them): {g}")

    kernels = []
    for spec in args.validate:
        kernel, truth_csv = spec.split("=", 1)
        path = Path(kernel)
        kernels.append((path, truth_csv, kernel_tile_ops(path, manifest["hardware"], args.loop_label,
                                                         args.tile_index, args.cache / f"{path.stem}.ops.json")))

    # Data models: per-op factor on the streamed operand's bit flips, from the data programs.
    points = data_points(manifest, data_names, sims, fits, {**extra_energy, **energy}, {**extra_ns, **ns})
    anchor = None
    if args.anchor and kernels:
        path, truth_csv, ops_data = kernels[0]
        kind = next(k for k, _ in points if _ == args.anchor)
        unit = unit_of(kind)
        with open(truth_csv, newline="") as f:
            gate = {r["unit"]: float(r["gate_dyn_uJ_per_tile"]) for r in csv.DictReader(f)}[unit] * 1e-6
        model, _ = kernel_energy(ops_data, fit, manifest["hardware"])
        own = sum(1 for k, p, n in ops_data["ops"] for _ in range(n) if k == kind and p.get("mnemonic") == args.anchor)
        op_model = models_from_fit(fit_at(fit, int(manifest["tile"][0])))[kind]
        own_e = sum(op_model(p) * n for k, p, n in ops_data["ops"] if k == kind and p.get("mnemonic") == args.anchor)
        factor = (gate - (model[unit] - own_e)) / own_e
        anchor = (kind, args.anchor, mean_flips(ops_data, kind, args.anchor), factor)
        print(f"\nanchor: {args.anchor} on {path.name} costs {factor:.3f}x its narrow-data cost "
              f"({own} ops, flips {dict(zip(FLIP_FIELDS, [round(float(x), 3) for x in anchor[2]]))})")
    dmodels, ratio = data_models(points, anchor)
    data_fit = json.loads(json.dumps(fit))
    add_data_models(data_fit, dmodels)
    data_fit["quality"]["data_models"] = {
        f"{k}|{m}": {"fit": v["fit"], "classes": v["classes"]} for (k, m), v in sorted(dmodels.items())}
    if ratio is not None:
        data_fit["quality"]["data_models_per_bit_ratio"] = dict(zip(FLIP_FIELDS, ratio.round(4).tolist()))
    (args.out / "fit.json").write_text(json.dumps(data_fit, indent=1) + "\n")
    print("\nData models: factor = intercept + sum(coefficient x flips per element), 1 on narrow data")
    print(tabulate([[f"{k}|{m}", f"{v['intercept']:.3f}"] + [f"{v[f]:.4f}" for f in FLIP_FIELDS]
                    + [" ".join(f"{c} {x['measured']:.2f}/{x['model']:.2f}" for c, x in v["classes"].items()), v["fit"]]
                    for (k, m), v in sorted(dmodels.items())],
                   headers=["op", "intercept"] + list(FLIP_FIELDS) + ["class: measured/model", "fit"]))
    if ratio is not None:
        print(f"per-bit cost ratio (mantissa = 1): {dict(zip(FLIP_FIELDS, [round(float(x), 2) for x in ratio]))}")

    # Predictions for data programs with no gate-level result yet, written before they're run.
    pending = []
    for n, p in manifest["programs"].items():
        if p["family"] != "data" or n in energy or n in extra_energy or n in bad:
            continue
        keys = [k for k in sims[n]["flips"] if k.split("|", 1)[1] == p["ops"][0]]
        if not keys:
            continue
        kind, mnemonic = keys[0].split("|", 1)
        spec = data_fit["ops"].get(kind, {}).get("data", {})
        model = spec.get(mnemonic, spec.get("*"))
        if model is None or (kind, mnemonic) not in points:
            continue
        count, *sums = sims[n]["flips"][keys[0]]
        flips = dict(zip(FLIP_FIELDS, [x / count for x in sums]))
        factor = data_factor(model, flips)
        narrow = class_means(points[(kind, mnemonic)])["narrow"][1]
        pending.append({"program": n, "unit": unit_of(kind), "data": p["data"],
                        **{f"flips_{f}": round(v, 4) for f, v in flips.items()},
                        "factor_vs_narrow": round(factor, 4), "narrow_pJ_per_op": round(narrow, 1),
                        "predicted_pJ_per_op": round(factor * narrow, 1)})
    if pending:
        with open(args.out / "pending_predictions.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(pending[0]))
            writer.writeheader()
            writer.writerows(pending)
        print(f"\nPredictions for {len(pending)} data programs with no result yet: pending_predictions.csv "
              f"(the unit's energy per op above background)")
        shown = [r for r in pending if r["data"] == "actpos" and r["program"].endswith("_s1")]
        print(tabulate([[r["program"], r["unit"], r["factor_vs_narrow"], r["predicted_pJ_per_op"]] for r in shown],
                       headers=["program", "unit", "x narrow", "pJ per op"]))

    for path, truth_csv, ops_data in kernels:
        vrows = validate(ops_data, truth_csv, {"no data term": fit, "data term": data_fit}, manifest["hardware"])
        print(f"\nKernel {path}: dynamic energy of one loop repetition (uJ)")
        print(tabulate([[u, f"{g:.4f}", f"{a:.4f}", pct(a / g - 1), f"{b:.4f}", pct(b / g - 1), pct(o / g - 1)]
                        for u, g, a, b, o in vrows],
                       headers=["unit", "gate", "no data term", "error", "data term", "error", "old RTL model"]))


if __name__ == "__main__":
    main()
