"""Energy-assumption microbenchmarks (scripts/gen_assumption_programs.py) and
their analysis (scripts/analyze_assumptions.py).

* A sample of every family runs on the model: each program halts on ecall with
  every unit idle at both window markers and issues each tensor command at its
  planned cycle, and every program of a group has the same window length and
  window instruction count.
* RTL results from a cost model that satisfies every assumption analyze to
  zero effect; an injected overlap interaction, data dependence and
  idle-state power each show up where they were put, at their size.
"""
import sys
import zlib
from collections import Counter
from functools import cache
from pathlib import Path

import pytest

import npu_model.configs.hardware as hardware_configs
from npu_model.geometry import VPU_OPS

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import analyze_assumptions as analysis  # noqa: E402
import gen_assumption_programs as generator  # noqa: E402

CLOCK_NS = 2.0


@cache
def sample():
    config = hardware_configs.DefaultHardwareConfig()
    L = generator.base.Layout.of(config, "isolated")
    plans = generator.finalize(
        generator.additivity(L, long_gap=16, reps=(2, 4), units=(1,))
        + generator.independence(L, long_gap=16, reps=(2,), ops=("vmatmul.mxu0", "vexp.bf16"))
        + generator.data(L, reps=2, seeds=1, ops=("vexp.bf16", "vmatpop.bf16.acc.mxu1"))
        + generator.background(L), L)
    texts = {plan.name: generator.assemble(plan, L) for plan in plans}
    problems = generator.verify(plans, texts, config, L)
    return plans, generator.manifest(plans, L, long_gap=16, reps=(2, 4), data_reps=2), problems


def test_every_sampled_program_runs_as_planned():
    plans, manifest, problems = sample()
    assert not problems
    assert {plan.family for plan in plans} == set(generator.FAMILIES)
    assert len(manifest["programs"]) == len(plans)


def test_additivity_variants_differ_only_in_which_commands_issue_and_when():
    plans, _, _ = sample()
    group = {p.variant: p for p in plans if p.group == "mxu1_matmul_pop" and p.reps == 4}
    commands = {v: [line for _, line in sorted(p.events)] for v, p in group.items()}
    assert commands["long"] == commands["overlap"] == commands["back_to_back"]
    a, b = commands["long"][0::2], commands["long"][1::2]
    assert commands["a_only"] == [x for pair in zip(a, [generator.NOP] * 4) for x in pair]
    assert commands["b_only"] == [x for pair in zip([generator.NOP] * 4, b) for x in pair]
    offsets = {v: p.meta["b_offset"] for v, p in group.items()}
    assert offsets["overlap"] < offsets["back_to_back"] < offsets["long"]


def synthetic_results(plans, overlap_pj=0.0, wide_factor=1.0, dma_mw=0.0) -> dict[str, dict[str, float]]:
    """RTL results from an additive, context-free, data-independent cost model with
    constant background power, plus the given effects."""
    def units_of(m: str) -> tuple[str, ...]:
        if ".mxu" in m:
            return (m[-4:], "mreg", "imem")
        if m in VPU_OPS:
            return ("vpu", "mreg", "imem")
        if m in ("vload", "vstore"):
            return ("lsu", "vmem", "mreg", "imem")
        if m == "vtrpose.xlu":
            return ("xlu", "mreg", "imem")
        if m.startswith("dma"):
            return ("dma", "vmem", "imem")
        return ("scalar", "imem")

    def cost(m: str, unit: str) -> float:
        return (zlib.crc32(f"{m}/{unit}".encode()) % 1000) / 10.0 if unit in units_of(m) else 0.0

    out = {}
    for plan in plans:
        t = (plan.meta["model_window_cycles"] or plan.length) * CLOCK_NS
        counts = Counter(generator.mnemonic_of(line) for _, line in plan.events)
        energy = {}
        for unit in analysis.UNITS:
            e = 50.0 + (1 + analysis.UNITS.index(unit)) * 0.1 * t + 0.3 * plan.delays
            factor = wide_factor if plan.data == "wide" and unit == "vpu" else 1.0
            e += sum(n * cost(m, unit) * (factor if m.startswith("v") else 1.0) for m, n in counts.items())
            if unit == "mxu1" and plan.variant == "overlap":
                e += overlap_pj * plan.reps
            if unit == "mxu0" and plan.meta.get("state") == "dma.wait":
                e += dma_mw * t
            energy[unit] = e
        energy[analysis.TOTAL] = sum(energy[u] for u in analysis.UNITS)
        energy["t"] = t
        out[plan.name] = energy
    return out


def analyze(results):
    _, manifest, _ = sample()
    res = analysis.Results(manifest, results)
    fit, states = analysis.background(res)
    return (fit, states, analysis.additivity(res, 0.05)[1], analysis.spacing(res, fit, 0.05)[1],
            analysis.data(res, fit, 0.05)[1], res.missing)


def test_results_that_meet_every_assumption_show_no_effect():
    plans, _, _ = sample()
    fit, states, additive, spacing, data, missing = analyze(synthetic_results(plans))
    assert not missing
    assert fit["mxu0"]["P_mW"] == pytest.approx(0.8)
    assert fit["mxu0"]["c_pJ_per_delay"] == pytest.approx(0.3)
    effects = [row[u] for row in states for u in ("mxu0", "mxu1", "vpu", "xlu")]
    effects += [row[v] for row in additive for v in ("long", "back_to_back", "overlap")]
    effects += [row[v] for row in spacing for v in ("dense", "long")]
    effects += [row[v] for row in data for v in row if v not in ("group", "unit", "dynamic_pJ_per_rep")]
    effects = [e for e in effects if e == e]  # NaN: a share of a unit with no dynamic energy
    assert effects and max(abs(e) for e in effects) < 1e-9


def test_injected_effects_show_up_where_they_were_put():
    plans, _, _ = sample()
    _, states, additive, _, data, _ = analyze(
        synthetic_results(plans, overlap_pj=5.0, wide_factor=1.25, dma_mw=0.4))
    for row in additive:
        if not row["dynamic_pJ"]:
            continue  # a share of nothing; real units always draw some
        expected = 5.0 / row["dynamic_pJ_per_rep"] if row["unit"] in ("mxu1", "sum") else 0.0
        assert row["overlap"] == pytest.approx(expected, abs=1e-9)
        assert row["long"] == pytest.approx(0.0, abs=1e-9)
    vexp = {row["unit"]: row for row in data if row["group"].startswith("data__vexp_bf16")}
    assert vexp["vpu"]["wide_s1"] == pytest.approx(0.25)
    assert vexp["vpu"]["zeros_s1"] == pytest.approx(0.0, abs=1e-9)
    assert vexp["mxu0"]["wide_s1"] == pytest.approx(0.0, abs=1e-9)
    for row in states:
        assert row["mxu1"] == pytest.approx(0.0, abs=1e-9)
        assert (row["mxu0"] > 0.1) == (row["state"] == "dma.wait")
