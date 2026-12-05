#!/usr/bin/env python3
"""
NPU Performance Model - Simulation Runner

Usage:
    uv run scripts/run.py [options]

Options:
    -o, --output    Raw EventTrace recording (.eventtrace or .eventtrace.gz), in a
                    folder of its own, the recording's bundle, where the model's
                    manifest goes beside it; default: <program>/<program>.eventtrace
    --max-cycles    Maximum cycles to simulate
    --numerics      Instruction arithmetic: pytorch (default) or rtl (bit-exact)
"""

import argparse
from dataclasses import replace
from pathlib import Path
from typing import Any

import npu_model
from npu_model.logging import LoggerConfig
from npu_model.simulation import Simulation
from npu_model.util.converter import input_to_program

from npu_model.configs.programs import *  # noqa: F401, F403
from npu_model.configs.hardware import *  # noqa: F401, F403
from npu_model.configs.isa_definition import *  # noqa: F401, F403

def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="NPU Performance Model Simulator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python scripts/run.py
    python scripts/run.py -o my_trace.eventtrace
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
        "-o",
        "--output",
        help="Raw EventTrace output (.gz enables gzip), in a folder of its own, its "
        "bundle; default: <program>/<program>.eventtrace",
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
        print(f"  {', '.join(npu_model.configs.hardware.__all__)}") # type: ignore
        return
    hardware_config.arch_state_config = replace(
        hardware_config.arch_state_config, numerics=args.numerics
    )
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
        logger_config=LoggerConfig(
            filename=args.output
            or f"{Path(args.program).stem}/{Path(args.program).stem}.eventtrace"
        ),
        program=program,
        ignore_runtime_errors=args.ignore_runtime_errors,
    )
    sim.run(max_cycles=args.max_cycles)

    if hasattr(program, "golden_result") and program.golden_result and sim.core is not None:
        output_base, golden_tensor = program.golden_result
        size = golden_tensor.numel() * golden_tensor.element_size()
        print(
            sim.core.arch_state.read_dram(program.dram_base + output_base, size).view(golden_tensor.dtype)
        )


if __name__ == "__main__":
    main()
