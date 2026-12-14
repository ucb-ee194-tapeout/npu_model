import io
from collections import Counter

from npu_model.energy import (UNATTRIBUTED, UNITS, EnergyEstimator, EnergyOp, EnergyOpLog,
                               EnergyParameters, unit_of)
import pytest


def test_energy_op_log_keeps_kind_and_parameters_without_timestamps():
    log = EnergyOpLog()
    recorded = log.record("dma.beat", direction="read", bytes=32)

    assert recorded == EnergyOp("dma.beat", {"direction": "read", "bytes": 32})
    assert log.ops == (recorded,)
    assert not hasattr(recorded, "cycle")


def test_estimator_applies_registered_model_and_reports_unknown_ops():
    estimator = EnergyEstimator(EnergyParameters(
        clock_period_seconds=2e-9,
        dynamic_joules_per_activity={
            "instruction_fetch": lambda params: 1e-12,
            "dma.beat": lambda params: params["bytes"] * 2e-15,
        },
    ))
    result = estimator.estimate_ops([
        EnergyOp("instruction_fetch"),
        EnergyOp("dma.beat", {"bytes": 32}),
        EnergyOp("vpu.add"),
    ], cycles=100)

    assert result["op_counts"] == {"instruction_fetch": 1, "dma.beat": 1, "vpu.add": 1}
    assert result["unmodeled_ops"] == ["vpu.add"]
    assert result["total_dynamic_joules"] == 1e-12 + 64e-15
    assert result["average_power_w"] == pytest.approx(result["total_dynamic_joules"] / 200e-9)


def test_estimator_charges_units_splits_mapping_models_and_adds_background():
    estimator = EnergyEstimator(EnergyParameters(
        clock_period_seconds=2e-9,
        dynamic_joules_per_activity={
            "issue": lambda params: {"scalar": 4e-12, "mreg": 2e-12},
            "mrf.read": lambda params: 1e-12,
            "mystery.op": lambda params: 5e-12,
        },
        background_power_w={"imem": 1e-3, "vpu": 2e-3},
    ))
    result = estimator.estimate_ops([
        EnergyOp("issue", {"mnemonic": "add"}),
        EnergyOp("mrf.read"),
        EnergyOp("mystery.op"),
    ], cycles=100)

    assert result["energy_by_kind_joules"] == pytest.approx({"issue": 6e-12, "mrf.read": 1e-12, "mystery.op": 5e-12})
    assert result["dynamic_energy_by_unit_joules"] == pytest.approx(
        {"scalar": 4e-12, "mreg": 3e-12, UNATTRIBUTED: 5e-12})
    assert result["background_energy_by_unit_joules"] == pytest.approx({"imem": 2e-10, "vpu": 4e-10})
    assert result["energy_by_unit_joules"] == pytest.approx(
        {"scalar": 4e-12, "mreg": 3e-12, UNATTRIBUTED: 5e-12, "imem": 2e-10, "vpu": 4e-10})
    assert result["total_dynamic_joules"] == pytest.approx(12e-12)
    assert result["total_background_joules"] == pytest.approx(6e-10)
    assert result["total_joules"] == pytest.approx(12e-12 + 6e-10)
    assert result["average_power_w"] == pytest.approx(result["total_joules"] / 200e-9)
    assert result["unmodeled_ops"] == []


@pytest.mark.parametrize("kind,unit", [
    ("issue", "scalar"), ("instruction_fetch", "imem"), ("scalar.execute", "scalar"),
    ("lsu.scalar", "lsu"), ("lsu.vector", "lsu"), ("dma.beat", "dma"), ("xlu.transpose", "xlu"),
    ("mrf.read", "mreg"), ("mrf.write", "mreg"), ("vmem.read", "vmem"), ("vmem.write", "vmem"),
    ("mxu0.compute", "mxu0"), ("mxu1.pop_fp8", "mxu1"), ("vpu.compute", "vpu"), ("mystery.op", UNATTRIBUTED),
])
def test_every_op_kind_is_charged_to_its_power_report_unit(kind: str, unit: str):
    assert unit_of(kind) == unit
    assert unit == UNATTRIBUTED or unit in UNITS


def _issued_ops(source: str) -> dict[str, list[list[EnergyOp]]]:
    """Mnemonic -> the ops of each issued occurrence, in issue order."""
    from npu_model.configs.hardware import DefaultHardwareConfig
    from npu_model.util.converter import input_to_program
    from tests.helpers import run_simulation

    sim = run_simulation(input_to_program(io.StringIO(source)), DefaultHardwareConfig(), max_cycles=1000)
    issued: dict[str, list[list[EnergyOp]]] = {}
    for uop in sim._energy_uops:
        issued.setdefault(uop.insn.mnemonic, []).append(list(uop.energy_ops))
    return issued


def _census(ops: list[EnergyOp], prefix: str = "") -> Counter:
    """Ops (except instruction_fetch and issue) whose kind starts with ``prefix``, by kind and parameters."""
    return Counter((op.kind, tuple(sorted(op.parameters.items()))) for op in ops
                   if op.kind not in ("instruction_fetch", "issue") and op.kind.startswith(prefix))


ISSUE_PROGRAM = """
    addi  x30, x0, 1
    dma.config x30, ch0
    add   x5, x30, x30
    delay 7
    vli.all m2, 0x3f80
    delay 66
    dma.wait ch0
"""


def test_every_issued_instruction_records_one_issue_op():
    ops = _issued_ops(ISSUE_PROGRAM)
    for mnemonic, occurrences in ops.items():
        for occurrence in occurrences:
            issues = [op for op in occurrence if op.kind == "issue"]
            assert len(issues) == 1, f"{mnemonic} records {len(issues)} issue ops"
            assert issues[0].parameters["mnemonic"] == mnemonic
    assert [op.parameters["cycles"] for occ in ops["delay"] for op in occ if op.kind == "issue"] == [7, 66]
    # The power report shows nothing for these beyond what issuing any instruction costs.
    for mnemonic in ("delay", "dma.config", "dma.wait"):
        assert all(not _census(occurrence) for occurrence in ops[mnemonic]), mnemonic


def test_simulation_reports_energy_by_unit_from_the_config():
    from npu_model.configs.hardware import DefaultHardwareConfig
    from npu_model.util.converter import input_to_program
    from tests.helpers import run_simulation

    config = DefaultHardwareConfig()
    config.clock_period_seconds = 2e-9
    config.energy_op_models = {"issue": lambda params: {"scalar": 4e-12, "mreg": 2e-12},
                               "instruction_fetch": lambda params: 1e-12}
    config.energy_background_power_w = {"imem": 1e-3}
    sim = run_simulation(input_to_program(io.StringIO(ISSUE_PROGRAM)), config, max_cycles=1000)
    energy = sim.get_stats().energy
    issued = len(sim._energy_uops)

    assert energy["op_counts"]["issue"] == issued
    assert energy["background_energy_by_unit_joules"] == pytest.approx({"imem": 1e-3 * energy["elapsed_seconds"]})
    assert energy["energy_by_unit_joules"]["scalar"] == pytest.approx(4e-12 * issued)
    assert energy["energy_by_unit_joules"]["mreg"] == pytest.approx(2e-12 * issued)
    assert energy["total_joules"] == pytest.approx(
        energy["total_dynamic_joules"] + 1e-3 * energy["elapsed_seconds"])
    assert DefaultHardwareConfig.energy_background_power_w == {}


def _op(kind: str, count: int = 1, **parameters) -> Counter:
    return Counter({(kind, tuple(sorted(parameters.items()))): count})


def test_lsu_records_its_command_and_every_vmem_and_mrf_access():
    ops = _issued_ops("""
        li     x8, 0x40004       # bank 1 (256 KiB banks)
        sw     x8, 0(x8)
        sb     x8, 1(x8)
        lw     x9, 0(x8)
        delay  3
        seld   e1, 0(x8)
        delay  3
        vload  m0, 0(x0)         # VMEM 0x0000, bank 0
        delay  34
        vstore m0, 8(x0)         # VMEM 0x0400, bank 0
        delay  34
    """)
    for load in ("lw", "seld"):
        assert _census(ops[load][0]) == (
            _op("lsu.scalar", mnemonic=load) + _op("vmem.read", port="scalar", bank=1, bytes=32))
    for store, enabled in (("sw", 4), ("sb", 1)):
        assert _census(ops[store][0]) == (
            _op("lsu.scalar", mnemonic=store)
            + _op("vmem.write", port="scalar", bank=1, bytes=32, mask_bytes=enabled))
    assert _census(ops["vload"][0]) == (
        _op("lsu.vector", mnemonic="vload", rows=32, beats=32)
        + _op("vmem.read", 32, port="vector", bank=0, bytes=32)
        + _op("mrf.write", 32, port="lsu", bank=0, bytes=32))
    assert _census(ops["vstore"][0]) == (
        _op("lsu.vector", mnemonic="vstore", rows=32, beats=32)
        + _op("vmem.write", 32, port="vector", bank=0, bytes=32, mask_bytes=32)
        + _op("mrf.read", 32, port="lsu", bank=0, bytes=32))


def test_every_mrf_client_records_each_physical_row_access():
    ops = _issued_ops("""
        vli.all   m2, 0x3f80
        delay     66
        vadd.bf16 m4, m2, m6
        delay     66
        vadd.bf16 m8, m2, m2      # both operands read the same row: one physical read
        delay     66
        vtrpose.xlu m10, m2
        delay     66
        vmatpush.weight.mxu0 w0, m2
        delay     33
        vmatpop.bf16.acc.mxu1 m12, acc0
        delay     33
        vli.all   m34, 0x3f80     # m34 and m35 live in physical banks 2 and 3
        delay     66
    """)

    def rows(kind, port, *banks):
        return sum((_op(kind, 32, port=port, bank=bank, bytes=32) for bank in banks), Counter())

    assert _census(ops["vli.all"][0], "mrf.") == rows("mrf.write", "vpu", 2, 3)
    assert _census(ops["vadd.bf16"][0], "mrf.") == (
        rows("mrf.read", "vpu", 2, 3, 6, 7) + rows("mrf.write", "vpu", 4, 5))
    assert _census(ops["vadd.bf16"][1], "mrf.") == (
        rows("mrf.read", "vpu", 2, 3) + rows("mrf.write", "vpu", 8, 9))
    assert _census(ops["vtrpose.xlu"][0], "mrf.") == (
        rows("mrf.read", "xlu", 2) + rows("mrf.write", "xlu", 10))
    assert _census(ops["vmatpush.weight.mxu0"][0], "mrf.") == rows("mrf.read", "mxu0", 2)
    assert _census(ops["vmatpop.bf16.acc.mxu1"][0], "mrf.") == rows("mrf.write", "mxu1", 12, 13)
    assert _census(ops["vli.all"][1], "mrf.") == rows("mrf.write", "vpu", 2, 3)


def test_mxu_compute_records_the_array_cycles_it_adds():
    """A matmul keeps its array busy for its latency; one issued before the previous one
    drained adds only the gap between them (gate level shows energy follows these cycles)."""
    from npu_model.geometry import Geometry
    from npu_model.configs.hardware import DefaultHardwareConfig

    config = DefaultHardwareConfig()
    latency = Geometry.of(config.arch_state_config, config).mxu_latency("vmatmul.mxu0")
    ops = _issued_ops("""
        vmatmul.mxu0 acc0, m10, w0
        delay     30
        vmatmul.mxu0 acc1, m11, w1
        delay     400
        vmatmul.mxu0 acc0, m10, w0
        delay     200
    """)
    cycles = [op.parameters["cycles"] for occ in ops["vmatmul.mxu0"] for op in occ if op.kind == "mxu0.compute"]
    assert cycles == [latency, 32, latency]


def test_operand_flips_counts_flipped_bits_per_field_between_rows():
    """Sign, exponent and mantissa flips are counted apart: they cost differently at gate level."""
    import torch
    from npu_model.energy import operand_flips

    # E4M3: 0x38 = +1.0, 0xB8 = -1.0 (sign), 0x40 = +2.0 (exponent 0111 -> 1000: 4 bits), 0x39 (1 mantissa bit).
    fp8 = torch.tensor([[0x38, 0x38], [0xB8, 0x40], [0xB9, 0x41]], dtype=torch.uint8)
    flips = operand_flips([fp8], "fp8")
    # Rows 0->1: element 0 flips the sign, element 1 four exponent bits; rows 1->2: one mantissa bit each.
    assert flips == pytest.approx({"sign": 0.25, "exponent": 1.0, "mantissa": 0.5})
    # BF16 as raw int16: 0x3F80 = +1.0, 0xBF80 = -1.0, 0x3F81 (mantissa), 0x4000 = +2.0.
    bf16 = torch.tensor([[0x3F80, 0x3F80], [-0x4080, 0x3F81]], dtype=torch.int16)
    assert operand_flips([bf16], "bf16") == pytest.approx({"sign": 0.5, "exponent": 0.0, "mantissa": 0.5})
    assert operand_flips([torch.zeros((4, 8), dtype=torch.uint8)] * 2, "fp8") == {
        "sign": 0.0, "exponent": 0.0, "mantissa": 0.0}


def test_data_model_scales_an_ops_cost_by_its_operand_flips():
    from npu_model.energy import models_from_fit

    data = {"intercept": 0.5, "sign": 0.1, "exponent": 0.05, "mantissa": 0.02}
    fit = {"ops": {"vpu.compute": {"by": "mnemonic", "joules": {"vexp.bf16": 100e-12, "*": 50e-12},
                                   "data": {"vexp.bf16": data, "*": {**data, "intercept": 1.0}}},
                   "issue": {"by": "mnemonic", "joules": {"*": {"vpu": 2e-12, "mreg": 4e-12}},
                             "data": {"*": data}}}}
    models = models_from_fit(fit)
    flips = {"sign": 2.0, "exponent": 4.0, "mantissa": 10.0}   # factor 0.5 + 0.2 + 0.2 + 0.2 = 1.1
    assert models["vpu.compute"]({"mnemonic": "vexp.bf16", "flips": flips}) == pytest.approx(110e-12)
    assert models["vpu.compute"]({"mnemonic": "vexp.bf16"}) == pytest.approx(100e-12)   # no data: unscaled
    assert models["vpu.compute"]({"mnemonic": "vmul.bf16", "flips": flips}) == pytest.approx(80e-12)
    assert models["issue"]({"mnemonic": "add", "flips": flips}) == pytest.approx({"vpu": 2.2e-12, "mreg": 4.4e-12})
    assert models["vpu.compute"]({"mnemonic": "vexp.bf16", "flips": {
        "sign": 0.0, "exponent": -20.0, "mantissa": 0.0}}) == 0.0   # never negative


def test_mxu_and_vpu_ops_record_their_streamed_operand_flips():
    ops = _issued_ops("""
        vmatmul.mxu0 acc0, m10, w0
        delay     100
        vexp.bf16 m4, m2
        delay     100
    """)
    for mnemonic, kind in (("vmatmul.mxu0", "mxu0.compute"), ("vexp.bf16", "vpu.compute")):
        (op,) = [op for op in ops[mnemonic][0] if op.kind == kind]
        assert set(op.parameters["flips"]) == {"sign", "exponent", "mantissa"}
        assert all(value >= 0 for value in op.parameters["flips"].values())


def test_dma_records_its_vmem_line_accesses_as_vmem_ops():
    ops = _issued_ops("""
        addi  x30, x0, 1
        dma.config x30, ch0
        li    x10, 0x10000        # VMEM word 0x10000 = byte 0x40000, bank 1
        addi  x11, x0, 0          # DRAM offset 0
        addi  x12, x0, 64         # two 32-byte beats
        dma.store x11, x10, x12, ch0
        dma.wait ch0
        dma.load  x10, x11, x12, ch1
        dma.wait ch1
    """)
    assert _census(ops["dma.store"][0]) == (
        _op("dma.beat", direction="write", bytes=32, index=0)
        + _op("dma.beat", direction="write", bytes=32, index=1)
        + _op("vmem.read", 2, port="dma", bank=1, bytes=32))
    assert _census(ops["dma.load"][0]) == (
        _op("dma.beat", direction="read", bytes=32, index=0)
        + _op("dma.beat", direction="read", bytes=32, index=1)
        + _op("vmem.write", 2, port="dma", bank=1, bytes=32, mask_bytes=32))


def test_fitted_models_tabulate_split_and_add_per_cycle_costs():
    from npu_model.configs.hardware import DefaultHardwareConfig, Tile16HardwareConfig, Tile64HardwareConfig
    from npu_model.energy import apply_energy_fit, fit_at, models_from_fit

    fit = {"clock_period_seconds": 2e-9, "background_power_w": {"imem": 2.7e-3},
           "ops": {"instruction_fetch": {"by": None, "joules": {"*": 4e-12}},
                   "mrf.read": {"by": "port", "joules": {"vpu": 10e-12, "lsu": 9e-12}},
                   "issue": {"by": "mnemonic", "joules": {"*": {"scalar": 4e-12}, "delay": {"scalar": 6e-12}},
                             "joules_per_cycle": {"delay": {"scalar": 0.02e-12, "mreg": 0.2e-12}}}}}
    models = models_from_fit(fit)
    assert models["instruction_fetch"]({"pc": 3}) == 4e-12
    assert models["mrf.read"]({"port": "lsu", "bank": 0}) == 9e-12
    with pytest.raises(KeyError, match="mrf.read with port='xlu'"):
        models["mrf.read"]({"port": "xlu"})
    assert models["issue"]({"mnemonic": "add"}) == {"scalar": 4e-12}
    assert models["issue"]({"mnemonic": "delay", "cycles": 10}) == pytest.approx({"scalar": 6.2e-12, "mreg": 2e-12})

    # A fit as written: every value a curve in N, here evaluated at tile 16 (n = 1/2).
    scaled = {"scaling": {"reference": 32}, "sizes": {"16": {}, "32": {}}, "clock_period_seconds": 2e-9,
              "background_power_w": {"mreg": {"0": 1e-3, "2": 2e-3}},
              "ops": {"mrf.read": {"by": "port", "joules": {"vpu": {"0": 4e-12, "1": 6e-12}}},
                      "issue": {"by": "mnemonic", "joules": {"*": {"scalar": {"0": 4e-12}, "mreg": {"2": 2e-12},
                                                                   "vpu": {"1.5": 4e-12}}}}}}
    at = fit_at(scaled, 16)
    assert at["ops"]["mrf.read"]["joules"]["vpu"] == pytest.approx(7e-12)
    # Exponents fitted from data needn't be whole numbers.
    assert at["ops"]["issue"]["joules"]["*"] == pytest.approx(
        {"scalar": 4e-12, "mreg": 0.5e-12, "vpu": 4e-12 * 0.5 ** 1.5})
    config = apply_energy_fit(Tile16HardwareConfig(), scaled)
    assert config.energy_op_models["mrf.read"]({"port": "vpu"}) == pytest.approx(7e-12)
    assert config.clock_period_seconds == 2e-9
    assert config.energy_background_power_w == pytest.approx({"mreg": 1.5e-3})
    with pytest.warns(UserWarning, match="tile 64 is outside"):
        apply_energy_fit(Tile64HardwareConfig(), scaled)
    assert DefaultHardwareConfig.energy_op_models == {} and DefaultHardwareConfig.clock_period_seconds == 1.0


def test_measure_window_reports_the_cycles_the_program_measures():
    from npu_model.configs.hardware import DefaultHardwareConfig
    from npu_model.configs.programs.energy import PROGRAMS
    from npu_model.energy import measure_window

    cls = PROGRAMS["add"]
    window = measure_window(cls(), DefaultHardwareConfig(), cls.kernel_max_cycles)
    assert window.cycles == 65  # 64 back-to-back adds plus the opening cycle stamp, as on the RTL


def _fit_script():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "fit_gate_energy.py"
    spec = importlib.util.spec_from_file_location("fit_gate_energy", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_fit_nnls_keeps_costs_non_negative_and_recovers_exact_ones():
    import numpy as np

    nnls = _fit_script().nnls
    A = np.array([[1.0, 0, 2], [0, 1, 1], [1, 1, 0], [2, 0, 1]])
    assert nnls(A, A @ np.array([3.0, 0.5, 1.0])) == pytest.approx([3.0, 0.5, 1.0])
    x = nnls(A, A @ np.array([3.0, -2.0, 1.0]))
    assert (x >= 0).all()


def test_fit_shares_one_cost_between_columns_the_data_cannot_separate():
    import numpy as np

    merge = _fit_script().merge_collinear
    X = np.array([[32, 32, 1], [0, 0, 2], [64, 64, 0]])
    groups, merged = merge(["read", "write", "other"], X)
    assert groups == [["read", "write"], ["other"]]
    assert merged.tolist() == [[64, 1], [0, 2], [128, 0]]


def test_fit_data_model_is_one_on_narrow_data_and_fits_per_bit_costs():
    """With classes spanning every term the per-bit costs are free; with fewer they keep a
    given ratio between fields and only the intercept and a scale are fitted."""
    import numpy as np
    from npu_model.energy import data_factor

    fit = _fit_script()
    truth = lambda f: 100.0 + 40.0 * f[0] + 4.0 * f[1] + 2.0 * f[2]
    classes = {"zeros": [0.0, 0.0, 0.0], "narrow": [0.5, 0.3, 1.5], "wide": [0.5, 1.4, 1.5],
               "signless": [0.0, 1.0, 1.5]}
    points = [(c, f, truth(f)) for c, f in classes.items()]
    model = fit.fit_data_model(points, None)
    assert model["fit"] == "free"
    narrow = truth(classes["narrow"])
    for cls, f in classes.items():
        assert data_factor(model, dict(zip(("sign", "exponent", "mantissa"), f))) == pytest.approx(truth(f) / narrow)
    assert model["classes"]["narrow"]["model"] == pytest.approx(1.0)

    three = [p for p in points if p[0] != "signless"]
    assert fit.fit_data_model(three, None) is None
    ratio = np.array([20.0, 2.0, 1.0])
    fixed = fit.fit_data_model(three, ratio)
    assert fixed["fit"] == "per-bit ratio fixed"
    assert fixed["sign"] / fixed["mantissa"] == pytest.approx(20.0)
    assert fixed["classes"]["narrow"]["model"] == pytest.approx(1.0)


def test_data_models_fit_ops_with_an_actpos_class_freely_and_lend_their_ratio():
    """An op measured on sign-cleared (actpos) data has a class that separates the sign
    cost; ops measured only on zeros/narrow/wide take its per-bit ratio."""
    import numpy as np

    fit = _fit_script()
    classes = {"zeros": [0.0, 0.0, 0.0], "narrow": [0.5, 1.0, 1.5], "wide": [0.5, 2.0, 1.0],
               "actpos": [0.0, 1.0, 1.5]}
    a = lambda f: 100.0 + 50.0 * f[0] + 15.0 * f[1] + 25.0 * f[2]
    b = lambda f: 300.0 + 2 * (50.0 * f[0] + 15.0 * f[1] + 25.0 * f[2])
    points = {("mxu1.compute", "vmatmul.mxu1"): [(c, f, a(f)) for c, f in classes.items()],
              ("vpu.compute", "vexp.bf16"): [(c, f, b(f)) for c, f in classes.items() if c != "actpos"]}
    models, ratio = fit.data_models(points, None)
    assert models[("mxu1.compute", "vmatmul.mxu1")]["fit"] == "free"
    assert ratio == pytest.approx(np.array([2.0, 0.6, 1.0]))
    vexp = models[("vpu.compute", "vexp.bf16")]
    assert vexp["fit"] == "per-bit ratio fixed"
    assert [vexp[f] / vexp["mantissa"] for f in ("sign", "exponent", "mantissa")] == pytest.approx([2.0, 0.6, 1.0])
    assert vexp["intercept"] == pytest.approx(300.0 / b(classes["narrow"]))
