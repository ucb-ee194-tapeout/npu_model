#!/usr/bin/env python3
"""
NPU Performance Model - Simulation Runner

Usage:
    uv run scripts/run.py [options]

Options:
    -o, --output    Output trace file
    --logger        Logger backend: kanata or perfetto
    --max-cycles    Maximum cycles to simulate
    --numerics      Instruction arithmetic: pytorch (default) or rtl (bit-exact)
    --energy-fit    fit.json (calibration/energy_gate, from scripts/fit_gate_energy.py): print energy per unit after the run
"""

import argparse
import json
from dataclasses import replace
from typing import Any

import npu_model
from npu_model.energy import apply_energy_fit
from npu_model.logging import LoggerConfig
from npu_model.simulation import Simulation
from npu_model.util.converter import input_to_program

from npu_model.configs.programs import *  # noqa: F401, F403
from npu_model.configs.hardware import *  # noqa: F401, F403
from npu_model.configs.isa_definition import *  # noqa: F401, F403


def print_energy(energy: dict | None) -> None:
    """Energy per unit, as estimated with the fit loaded by --energy-fit."""
    print("\nEnergy (fitted)")
    print("-" * 45)
    if not energy:
        print("No instructions issued; nothing to estimate.")
        return
    total = energy["total_joules"]
    print(f"{'Total Energy (nJ)':<30} {total * 1e9:>15.2f}")
    print(f"{'Average Power (mW)':<30} {energy['average_power_w'] * 1e3:>15.2f}")
    print(
        f"{'Background Share':<30} {energy['total_background_joules'] / total if total else 0.0:>15.1%}"
    )
    dynamic = energy["dynamic_energy_by_unit_joules"]
    background = energy["background_energy_by_unit_joules"]
    by_unit = energy["energy_by_unit_joules"]
    print(f"\n  {'Unit':<14} {'Dynamic nJ':>10} {'Background nJ':>14} {'Total nJ':>10}")
    for unit in sorted(by_unit, key=lambda u: -by_unit[u]):
        print(
            f"  {unit:<14} {dynamic.get(unit, 0.0) * 1e9:>10.2f} "
            f"{background.get(unit, 0.0) * 1e9:>14.2f} {by_unit[unit] * 1e9:>10.2f}"
        )
    if energy["unmodeled_ops"]:
        print(
            f"\033[1;91mWARNING: no fitted energy for {', '.join(energy['unmodeled_ops'])}; "
            "counted as zero\033[0m"
        )


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="NPU Performance Model Simulator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python scripts/run.py
    python scripts/run.py -o my_trace.json
    python scripts/run.py --max-cycles 5000
        """,
    )
    parser.add_argument(
        "--hardware_config",
        type=str,
        default="DefaultHardwareConfig",
        help="Hardware configuration",
    )
    parser.add_argument(
        "-p",
        "--program",
        type=str,
        default="AddiProgram",
        help="Program to run",
    )
    parser.add_argument(
        "-o", "--output", default="trace.json", help="Output trace file"
    )
    parser.add_argument(
        "--max-cycles", type=int, default=10000, help="Maximum cycles to simulate"
    )
    parser.add_argument(
        "--numerics",
        choices=("pytorch", "rtl"),
        default="pytorch",
        help="Instruction arithmetic: PyTorch or bit-exact RTL (timing is identical)",
    )
    parser.add_argument(
        "--ignore-runtime-errors",
        action="store_true",
        help="Bypass runtime assertions/exceptions, print bright red warnings, and continue execution",
    )
    parser.add_argument(
        "--energy-fit",
        metavar="FIT_JSON",
        help="Energy fit from scripts/fit_energy.py (e.g. calibration/energy/fit.json), evaluated at "
        "the hardware config's tile size; prints energy per unit after the run",
    )

    args = parser.parse_args()

    print("=" * 60)
    print("NPU Performance Model - Simulation")
    print("=" * 60)

    # Create simulation environment
    try:
        hardware_config = eval(args.hardware_config)()
    except NameError:
        print(f"Hardware config '{args.hardware_config}' not found.")
        print("available options are:")
        print(f"  {', '.join(npu_model.configs.hardware.__all__)}")  # type: ignore
        return
    hardware_config.arch_state_config = replace(
        hardware_config.arch_state_config, numerics=args.numerics
    )
    if args.energy_fit:
        with open(args.energy_fit) as f:
            # Evaluated at this config's tile size; warns if the fit doesn't cover it.
            apply_energy_fit(hardware_config, json.load(f))
    try:
        program = eval(args.program)()
    except NameError:
        try:
            # If that doesn't work, try opening it as a file and parsing it
            with open(args.program) as f:
                program: Any = input_to_program(f)

        except NameError:
            print(f"Program '{args.program}' not found.")
            print("available options are a .S file or:")
            print(f"  {', '.join(npu_model.configs.programs.__all__)}")  # type: ignore
            return

    sim = Simulation(
        hardware_config=hardware_config,
        logger_config=LoggerConfig(filename=args.output),
        program=program,
        ignore_runtime_errors=args.ignore_runtime_errors,
    )
    sim.run(max_cycles=args.max_cycles)

    if (
        hasattr(program, "golden_result")
        and program.golden_result
        and sim.core is not None
    ):
        output_base, golden_tensor = program.golden_result
        size = golden_tensor.numel() * golden_tensor.element_size()
        print(
            sim.core.arch_state.read_dram(program.dram_base + output_base, size).view(
                golden_tensor.dtype
            )
        )

    if args.energy_fit:
        print_energy(sim.get_stats().energy)


if __name__ == "__main__":
    main()
