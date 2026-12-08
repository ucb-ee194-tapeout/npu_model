"""Native object methods produce the common raw trace on the model's clock."""

import io
import os
import subprocess
from pathlib import Path

import pytest

from npu_model.configs.hardware.default import DefaultHardwareConfig
from npu_model.logging import Logger, LoggerConfig
from npu_model.logging.logger import MANIFEST
from npu_model.simulation import Simulation
from npu_model.util.converter import input_to_program


def program(text):
    return input_to_program(io.StringIO(text))


def dump(path):
    binary = os.environ.get("EVENTTRACE_BIN")
    if binary is None:
        pytest.skip("set EVENTTRACE_BIN for raw reader interoperability")
    manifest = Path(path).parent / MANIFEST
    return subprocess.check_output(
        [binary, "dump", str(manifest), str(path)], text=True
    ).splitlines()


def test_instruction_identity_stalls_and_counters(tmp_path):
    path = tmp_path / "run.eventtrace.gz"
    sim = Simulation(
        DefaultHardwareConfig(),
        LoggerConfig(str(path)),
        program("delay 3\naddi x1, x0, 7\necall"),
        verbose=False,
    )
    sim.run(100)
    assert sim.core.arch_state.read_xrf(1) == 7
    lines = dump(path)
    fetch = next(
        line
        for line in lines
        if "instruction.fetch" in line and "pc=0x00000001" in line
    )
    subject = next(word for word in fetch.split() if word.startswith("subject="))
    assert any("instruction.enter_s1" in line and subject in line for line in lines)
    waits = [
        line for line in lines if "instruction.blocked" in line and subject in line
    ]
    assert len(waits) == 1
    assert "cycle=3 " in waits[0]
    issued = next(
        line for line in lines if "instruction.issue" in line and subject in line
    )
    assert "cycle=6 " in issued
    assert any("instruction.complete" in line and subject in line for line in lines)
    assert any(
        "RegisterTrace.write" in line
        and "regfile=xrf" in line
        and "value=0x0000000000000007" in line
        and "cycle=6 " in line
        for line in lines
    )
    sim.close()


def test_limit_leaves_instruction_unfinished(tmp_path):
    path = tmp_path / "limit.eventtrace"
    sim = Simulation(
        DefaultHardwareConfig(),
        LoggerConfig(str(path)),
        program("delay 100\naddi x1, x0, 7"),
        verbose=False,
    )
    sim.run(4)
    lines = dump(path)
    fetch = next(
        line
        for line in lines
        if "instruction.fetch" in line and "pc=0x00000001" in line
    )
    subject = next(word for word in fetch.split() if word.startswith("subject="))
    assert not any("instruction.complete" in line and subject in line for line in lines)
    rows, slices, _, _ = views(path, tmp_path)
    assert rows[1]["end"] is None
    assert rows[1]["segments"][1][:2] == (3, 1)  # Still resident in S1.
    assert any(
        label.startswith("0x00000001") and begin == 3 and stage == "S1"
        for label, begin, _, stage in slices
    )
    sim.close()


def test_suppressed_fault_aborts_subject(tmp_path):
    path = tmp_path / "fault.eventtrace"
    sim = Simulation(
        DefaultHardwareConfig(),
        LoggerConfig(str(path)),
        program("beq x0, x0, 2\njal x0, 2\necall"),
        verbose=False,
        ignore_runtime_errors=True,
    )
    sim.run(20)
    assert any(
        "instruction.abort" in line and "cause=RuntimeError" in line
        for line in dump(path)
    )
    sim.close()


def test_exception_finalizes_last_cycle(tmp_path):
    path = tmp_path / "exception.eventtrace"
    sim = Simulation(
        DefaultHardwareConfig(),
        LoggerConfig(str(path)),
        program("beq x0, x0, 2\njal x0, 2\necall"),
        verbose=False,
    )
    with pytest.raises(RuntimeError, match="delay-slot"):
        sim.run(20)
    assert sim.logger.writer._closed
    assert dump(path)
    sim.close()


def test_disabled_recording_creates_no_sidecar():
    logger = Logger(LoggerConfig(os.devnull))
    assert logger.writer is None
    assert logger.manifest_path is None
    logger.registers.et.write(0, object(), 0, 0)  # disabled methods do no extraction
    logger.close()


def views(path, tmp_path):
    """Read both real exporters through protoc, without a Python protobuf dependency."""
    import json
    import re
    import shutil

    binary = os.environ.get("EVENTTRACE_BIN")
    if binary is None or shutil.which("protoc") is None:
        pytest.skip("set EVENTTRACE_BIN and install protoc for exporter checks")
    if shutil.which("atlas-dasm") is None:
        pytest.skip("install atlas-dasm, which view.json names, for exporter checks")
    # EVENTTRACE_BIN is <checkout>/reader/target/release/eventtrace; that checkout's
    # proto/ holds the schemas of the outputs this reader writes.
    root = Path(binary).resolve().parents[3]
    manifest = Path(path).parent / MANIFEST
    decoded = {}
    for command, message in [
        ("waterfall", "illilouette.Waterfall"),
        ("perfetto", "perfetto.protos.Trace"),
    ]:
        output = tmp_path / command
        subprocess.run(
            [
                binary,
                command,
                str(Path(__file__).resolve().parents[1] / "npu_model/logging/view.json"),
                str(manifest),
                str(path),
                str(output),
            ],
            check=True,
        )
        decoded[command] = subprocess.check_output(
            [
                "protoc",
                f"--decode={message}",
                f"--proto_path={root / 'proto'}",
                f"{command}.proto",
            ],
            input=output.read_bytes(),
        ).decode()
    text = decoded["waterfall"]
    assert text.startswith("version: 1\n")
    strings = [
        json.loads('"' + s + '"')
        for s in re.findall(r'^strings: "(.*)"$', text, re.MULTILINE)
    ]
    rows = []
    for body in re.findall(r"^rows \{\n(.*?)^\}", text, re.MULTILINE | re.DOTALL):
        segments = []
        for segment in re.findall(
            r"^  segments \{\n(.*?)^  \}", body, re.MULTILINE | re.DOTALL
        ):
            fields = {
                k: int(v) for k, v in re.findall(r"(from|stage|held): (\d+)", segment)
            }
            segments.append(tuple(fields.get(k, 0) for k in ("from", "stage", "held")))
        end = re.search(r"^  end: (\d+)", body, re.MULTILINE)
        labels = [
            strings[int(i)] for i in re.findall(r"^  label: (\d+)", body, re.MULTILINE)
        ]
        rows.append(
            {
                "labels": labels,
                "segments": segments,
                "end": int(end[1]) if end else None,
            }
        )
    tracks, active, slices, instants, counters = {}, {}, [], [], []
    for body in re.findall(
        r"^packet \{\n(.*?)^\}", decoded["perfetto"], re.MULTILINE | re.DOTALL
    ):
        if "track_descriptor {" in body:
            uuid = int(re.search(r"^    uuid: (\d+)", body, re.MULTILINE)[1])
            tracks[uuid] = json.loads(
                '"' + re.search(r'^    name: "(.*)"', body, re.MULTILINE)[1] + '"'
            )
            continue
        timestamp = int(re.search(r"^  timestamp: (\d+)", body, re.MULTILINE)[1])
        track = int(re.search(r"^    track_uuid: (\d+)", body, re.MULTILINE)[1])
        kind = re.search(r"type: TYPE_(\w+)", body)[1]
        name = re.search(r'^    name: "(.*)"', body, re.MULTILINE)
        if kind == "SLICE_BEGIN":
            active[track] = timestamp, json.loads('"' + name[1] + '"')
        elif kind == "SLICE_END":
            begin, label = active.pop(track)
            slices.append((label, begin, timestamp, tracks[track].split()[0]))
        elif kind == "INSTANT":
            instants.append((name[1], timestamp))
        elif kind == "COUNTER":
            value = int(re.search(r"counter_value: (-?\d+)", body)[1])
            counters.append((tracks[track], timestamp, value))
    assert not active
    return rows, slices, instants, counters


def test_scalar_views_match_the_execution_edge(tmp_path):
    path = tmp_path / "scalar.eventtrace"
    sim = Simulation(
        DefaultHardwareConfig(),
        LoggerConfig(str(path)),
        program("addi x1, x0, 7\naddi x2, x1, 3\necall"),
        verbose=False,
    )
    sim.run(20)
    rows, slices, _, counters = views(path, tmp_path)
    assert rows[0]["segments"] == [(1, 0, 0), (2, 1, 0)]  # Fetch, S1
    assert rows[0]["end"] == 3
    assert rows[0]["labels"][1] == "addi x1, x0, 7"
    assert rows[1]["segments"] == [(2, 0, 0), (3, 1, 0)]
    assert rows[1]["end"] == 4
    assert sorted(
        (begin, end, stage)
        for label, begin, end, stage in slices
        if label.startswith("0x00000000")
    ) == [(1, 2, "Fetch"), (2, 3, "S1")]
    assert ("npu.core xrf.1", 2, 7) in counters
    lines = dump(path)
    assert any(
        "instruction.issue" in line
        and "unit=Scalar0" in line
        and "location=S1" in line
        and "cycle=2 " in line
        for line in lines
    )
    assert all(
        "location=" not in line for line in lines if "instruction.enter_s1" in line
    )
    sim.close()


def test_delay_shading_marks_waiting_cycles_not_the_release_cycle(tmp_path):
    path = tmp_path / "delay.eventtrace"
    sim = Simulation(
        DefaultHardwareConfig(),
        LoggerConfig(str(path)),
        program("delay 3\naddi x1, x0, 7\necall"),
        verbose=False,
    )
    sim.run(100)
    rows, slices, instants, counters = views(path, tmp_path)
    assert rows[1]["segments"] == [(2, 0, 0), (3, 1, 3)]
    assert rows[1]["end"] == 7
    assert sorted(
        (begin, end, stage)
        for label, begin, end, stage in slices
        if label.startswith("0x00000001")
    ) == [(2, 3, "Fetch"), (3, 7, "S1")]
    assert ("blocked", 3) in instants
    assert ("npu.core xrf.1", 6, 7) in counters
    sim.close()


@pytest.mark.parametrize(
    "engine,operation,completion",
    [
        ("Scalar0", "scalar", 1),
        ("DMA0", "config", 1),
        ("DMA0", "dma", 7),
        ("LSU", "store", 2),
        ("LSU", "load", 4),
        ("Matrix0", "weight0", 33),
        ("Matrix1", "weight1", 33),
        ("Vector0", "vector", 65),
        ("XLU", "transpose", 66),
    ],
)
@pytest.mark.parametrize("continue_after", [False, True], ids=["stop", "continue"])
def test_engine_completion_uses_real_edge(
    tmp_path, engine, operation, completion, continue_after
):
    from dataclasses import replace

    from npu_model.configs import isa_definition as isa
    from npu_model.hardware.core import Core
    from npu_model.hardware.memory_backend import FixedLatencyBackend
    from npu_model.software import m, w, x
    from npu_model.software.instruction import Uop

    path = tmp_path / "engine.eventtrace"
    config = DefaultHardwareConfig()
    config.arch_state_config = replace(
        config.arch_state_config,
        dram_base=0,
        dram_size=4096,
        vmem_size=4096,
        numerics="rtl",
    )
    logger = Logger(LoggerConfig(str(path)))
    core = Core(config, logger)
    state = core.arch_state
    unit = next(unit for unit in core.exus if unit.name == engine)
    instructions = {
        "scalar": lambda: isa.ADDI(x(1), x(0), 7),
        "config": lambda: isa.DMA_CONFIG(ch=0, rs1=x(0)),
        "dma": lambda: isa.DMA_LOAD(ch=0, rd=x(1), rs1=x(2), rs2=x(4)),
        "store": lambda: isa.SW(rs1=x(0), rs2=x(0), imm=0),
        "load": lambda: isa.LW(rd=x(1), rs1=x(0), imm=0),
        "weight0": lambda: isa.VMATPUSH_WEIGHT_MXU0(vd=w(0), vs1=m(0)),
        "weight1": lambda: isa.VMATPUSH_WEIGHT_MXU1(vd=w(0), vs1=m(0)),
        "vector": lambda: isa.VLI_ALL(vd=m(4), imm=0x3F80),
        "transpose": lambda: isa.VTRPOSE_XLU(vd=m(4), vs1=m(0)),
    }
    if operation == "dma":
        state.write_xrf(2, 0x100)
        state.write_xrf(4, 64)
        state.set_flag(0)
        unit.backend = FixedLatencyBackend(latency=4)
    uop = Uop(instructions[operation](), trace=logger.writer)
    uop.et.fetch(0)
    actual_completions = []
    for cycle in range(1, completion + (3 if continue_after else 0) + 1):
        state.cycle = cycle
        unit.tick(uop if cycle == 1 else None)
        if unit.complete_count:
            actual_completions.append(cycle)
    if operation != "config":
        assert actual_completions == [completion]
    assert not unit.has_in_flight
    core.stop()  # Must neither defer nor synthesize a second completion.
    logger.close()
    lines = dump(path)
    finished = [line for line in lines if "instruction.complete" in line]
    assert len(finished) == 1
    assert f"cycle={completion} " in finished[0]
    rows, slices, _, _ = views(path, tmp_path)
    assert rows[0]["end"] == completion + 1
    if completion == 1:
        expected = [(0, 0, 0), (1, 1, 0)]
        assert sorted((begin, end, stage) for _, begin, end, stage in slices) == [
            (0, 1, "Fetch"),
            (1, 2, "S1"),
        ]
    else:
        from npu_model.logging.types import Location

        expected = [(0, 0, 0), (1, 1, 0), (2, Location[engine].value, 0)]
        assert sorted((begin, end, stage) for _, begin, end, stage in slices) == [
            (0, 1, "Fetch"),
            (1, 2, "S1"),
            (2, completion + 1, engine),
        ]
    assert rows[0]["segments"] == expected
    core.close()


def test_inflight_engine_remains_unfinished_at_recording_limit(tmp_path):
    from dataclasses import replace

    from npu_model.configs import isa_definition as isa
    from npu_model.hardware.core import Core
    from npu_model.software import m
    from npu_model.software.instruction import Uop

    path = tmp_path / "inflight.eventtrace"
    config = DefaultHardwareConfig()
    config.arch_state_config = replace(
        config.arch_state_config, dram_size=4096, numerics="rtl"
    )
    logger = Logger(LoggerConfig(str(path)))
    core = Core(config, logger)
    unit = next(unit for unit in core.exus if unit.name == "XLU")
    uop = Uop(isa.VTRPOSE_XLU(vd=m(4), vs1=m(0)), trace=logger.writer)
    uop.et.fetch(0)
    for cycle in range(1, 5):
        core.arch_state.cycle = cycle
        unit.tick(uop if cycle == 1 else None)
    assert unit.has_in_flight
    core.stop()
    logger.close()
    assert not any("instruction.complete" in line for line in dump(path))
    rows, _, _, _ = views(path, tmp_path)
    assert rows[0]["end"] is None
    assert rows[0]["segments"][-1][1] == 6  # XLU, with no fabricated completion.
    core.close()
