# NPU-Model

[![Tests](https://github.com/ucb-ee194-tapeout/npu_model/actions/workflows/test.yml/badge.svg)](https://github.com/ucb-ee194-tapeout/npu_model/actions/workflows/test.yml)

An execution-driven, tick-based model of the Atlas NPU.
The scalar frontend, instruction memory, LSU, MXU, VPU, XLU and DMA engine follow
the default RTL in `../src/main/scala`, with cycle/data regressions against actual
Verilator traces. The off-chip memory behind the DMA's TileLink port is a
parameterized backend (`npu_model/hardware/memory_backend.py`). See
[RTL timing and validation](docs/rtl-timing.md) for timing, layouts, numerical
behavior and validation boundaries, and [trace regeneration](tests/rtl/README.md)
for the reproducible RTL harnesses.

### Tick Based vs Event Based
These two terms primarily discerns the execution model of the simulator.

A tick-based performance model specifies hardware behavior per cycle.
At every cycle, every FU is "ticked" one by one.
This is easier to write but usually slower.

An event based performance model specifies hardware behavior as events.
Classically, there exists a global event queue.
Producers insert events into this queue to invoke its consumers.
Consumers are invoked when their invocation is poped from the queue.
This is harder to write and reason about, but can be faster if done right.

We choose to implement tick-based for its simplicity.

This is execution driven.

### Execution Driven vs Trace Driven
These two terms primarily discerns the frontend behavior of the simulator.

A trace-driven performance model does not require simulating any architectural value.
A trace is a predefined, recorded sequence of instructions and memory access addresses.
Assuming microarchitectural features does not change the ordering and content of the trace, (which may or may not be true), replaying these traces stimulates the uarch.
This allows for faster simulation, and is usually easier to write as the correctness check is loose.

An execution-driven performance model requires simulating all architectural value.
Instead of a trace, its frontend fetch decision is dependent on the actual architectural value.
This is slower and harder to write, and it is easy diverge from realistic execution behaviors.

We choose to do execution driven regardless, because the NPU ISA encodes static delays to avoid dynamic dependency checking.
Hence a functional model for it necessinates simulating timing.
So writing this model in execution-driven fashion achives both goals in one shot.


## Hardware Modeling

The hardware model advances one rising edge per tick:

- **Pipeline Stages**:
  - **IFU (Instruction Fetch Unit)**: Fetches instructions from program memory
  - **S1 (Decode / Execute / Writeback)**: Reads scalar registers, executes scalar operations, and launches engines in the same cycle
  - **Engines**: Continue independently after launch

- **Execution Unit Types**:
  - **ScalarExecutionUnit**: Single-cycle scalar operations (add, sub, branches)
  - **MatrixExecutionUnit**: Multi-cycle matrix operations (matmul)
  - **DmaExecutionUnit**: Memory transfer operations with channel-based synchronization

- **Architectural State**:
  - Scalar register file (XRF)
  - Matrix register file (MRF) with configurable dimensions
  - Memory subsystem
  - Program counter (PC) management

## Software Modeling

Programs are represented as sequences of `Instruction` objects:

- **Instruction Set Architecture (ISA)**: Decorator-based instruction definitions
- **Dynamic Instruction Instances (Uops)**: Runtime instruction tracking with unique IDs
- **Configurable Programs**: Easy creation of test programs and benchmarks
- **Memory Initialization**: Support for pre-loaded memory regions

## Trace Generation

The simulator generates detailed execution traces for visualization:

- **Perfetto-compatible output**: View traces at https://ui.perfetto.dev
- **Per-instruction tracking**: Fetch, Decode, Execute, Retire stages
- **Lane-based visualization**: Separate lanes for each execution unit
- **Cycle-accurate timing**: Precise cycle-by-cycle execution flow

## Functional Assembly

Functional assembly uses named virtual registers and executes instruction
semantics without cycle timing or physical allocation. The compiler-facing ISA
metadata export describes true assembly operands and encodings. See
[Functional assembly (.fs)](docs/functional-assembly.md) for syntax, DMA and
scratchpad behavior, and the functional interpreter/API.


## Usage

### Requirements

- Python >= 3.14
- Dependencies managed via `uv` (see `pyproject.toml`)

### Basic Simulation

Run a simulation with default configuration:

```bash
uv run ./scripts/run.py --program MatmulProgram --hardware_config DefaultHardwareConfig
```

`DefaultHardwareConfig` maps DRAM as the EE290 simulation target does: `64 GiB`
at `0x8000_0000`, materialized page by page on first touch. DMA addresses are
the 64-bit `{dma.base, x[rs]}` the RTL forms, and DMA VMEM operands count
32-bit words, as in `AtlasCore`. The supplied workloads program `dma.config`
with base `1`, so their DRAM layouts (`Program.memory_regions`, `golden_result`)
are offsets from `Program.dram_base = 4 GiB`.

### Custom Configuration

Specify hardware configuration and program:

```bash
uv run scripts/run.py --hardware_config DefaultHardwareConfig -p AddiProgram
```

### Command-Line Options

- `--hardware_config`: Hardware configuration class (default: `DefaultHardwareConfig`)
- `-p, --program`: Program to execute (default: `AddiProgram`)
- `-o, --output`: Output trace file, in a folder of its own (default: `<program>/<program>.eventtrace`, named after `--program`)
- `--max-cycles`: Maximum simulation cycles (default: `1000`)
- `--numerics`: Instruction arithmetic, `pytorch` or `rtl` (bit-exact with the RTL); timing is identical (default: `pytorch`)

### Viewing Traces

The model records an EventTrace bundle, a folder named after the program
(`MatmulProgram/`): the trace, `MatmulProgram.eventtrace`, and beside it the
model's manifest, `atlas.eventtrace.json`. Give each recording a folder of its
own. A `.gz` output suffix compresses the recording.
`LoggerConfig(filename=None)` or `/dev/null` disables recording for profiling. EventTrace's Python producer, the `eventtrace-py` package, comes from git at
the tag `python/v3.0.0` (`[tool.uv.sources]` in `pyproject.toml`); to work on the
producer itself, point that source at a local checkout instead.

`Uop` represents one dynamic instruction and supplies its existing ID. It records
fetch, S1 entry, issue, architectural retirement, completion, stalls, and abnormal
termination through decorated object methods. The model supplies global cycles;
recorded events use the existing EventTrace convention that effects hold from
the next cycle. Stalls emit once on entry (or a changed cause); the waterfall
reader marks the observation's cycle as held and closes the wait before the
stage-changing or completing progress cycle. Stage residence time alone is not a
stall. Architectural counter events carry an explicit model cycle.

A fetch at cycle `c` draws Fetch in `c` and assigns S1 from `c+1`. S1 processing
is observed in its actual cycle. Scalar instructions and `dma.config` execute
and complete in S1; their `issue` event preserves the execution `unit` as metadata.
Asynchronous commands assign their unit location for the cycle after launch and
record completion at the actual final execution edge. Completion timing is the
same whether recording stops immediately or execution continues. For example,
`delay 3; addi ...` draws the ADDI in S1 during cycles 3–6, with only 3–5 held
and its register write at 6. These changes keep the waterfall format at v1 and
require no viewer update; regenerate older NPU recordings to correct their timing.

Instruction labels come from `atlas-dasm`, the Atlas disassembler in
[penguin-perfmodel](https://github.com/ucb-ee194-tapeout/penguin-perfmodel), which
`npu_model/logging/view.json` names. Install it onto your `PATH`:

```bash
cargo install --git https://github.com/ucb-ee194-tapeout/penguin-perfmodel atlas-isa
```

Build EventTrace's Rust reader from a checkout of its matching release, then convert
the recording's bundle:

```bash
git clone --branch reader/v3.0.0 https://github.com/ucb-oet/eventtrace
ET=eventtrace
cargo build --release --manifest-path "$ET/reader/Cargo.toml"
"$ET/reader/target/release/eventtrace" perfetto npu_model/logging/view.json \
  MatmulProgram MatmulProgram/MatmulProgram.perfetto-trace
```

Open `MatmulProgram/MatmulProgram.perfetto-trace` at https://ui.perfetto.dev. The same raw
recording can be converted with `waterfall` and opened in illilouette. An
instruction still executing at the recording limit remains unfinished.

### Speed of Light

`npu_performance/speed_of_light.py` reports the fewest cycles a program's work
could take. It runs the program, charges each throughput-limited resource
(DRAM, each MXU, the VPU, the XLU, the VLOAD and VSTORE paths, and S1) for the
work it did, and compares the largest charge with the measured cycles. The
charges come from the units' own definitions, and DRAM time from the fixed
backend's beat spacing or the curve backend's fastest peak across all read/write
mixes (when pacing is enabled), so the bound follows the model as it changes.

```bash
uv run python -m npu_performance.speed_of_light MatmulProgram
uv run python -m npu_performance.speed_of_light program.S --memory fixed --latency 43 --cycles-per-beat 1
```

The memory backend defaults to the measured Mess curve; `--curve` names
another curve file, and `--memory fixed` selects the fixed-latency link
(`--latency` and `--cycles-per-beat` default to the spec's link parameters).
`--json` prints the report for scripts, and `speed_of_light(program, config)`
returns it from Python.

### Roofline

`npu_performance/roofline.py` is the kernel-independent counterpart: the
machine's compute ceilings (both MXUs in FP8 FLOPs, the VPU in BF16 element
operations) and bandwidth ceilings (DRAM, and VMEM through VLOAD and VSTORE),
taken from the same unit definitions, with each program plotted as a point
under them. A program's arithmetic intensity is its work per byte moved from
DRAM, from VMEM, and in the bytes it declares (its preloaded regions and
golden output, which it may not all load);
its roof is the lowest of the compute ceiling and intensity × bandwidth.

```bash
uv run python -m npu_performance.roofline                      # ceilings and ridge points only
uv run python -m npu_performance.roofline GemmaMlpProgram SmolVLASoftmaxProgram --plot roofline.png
```

It takes the same `--memory`, `--curve`, `--latency` and `--cycles-per-beat`
options as the speed of light. `--clock-ghz` reports rates per second instead
of per cycle, and `--json` prints the ceilings and points for scripts.


### Running tests

```bash
uv run pytest
```

Run the full program sweep with a higher cycle budget:

```bash
uv run pytest tests/test_programs.py --max-cycles 100000
```

Show simulator stdout while debugging:

```bash
uv run pytest tests/test_programs.py --sim-verbose -vv
```

## Architecture

### Pipeline Flow

```
S0: synchronous IMEM fetch → S1: decode / scalar execute / writeback / engine launch
                                  └→ independent multi-cycle engines
```

Cycle 1 fetches word 0; cycle 2 executes it. Taken branches and jumps execute
exactly one sequential delay-slot instruction, then the target. PCs and jump
links are word indices. `delay N` retires immediately, then stalls the following
instruction for N cycles. `dma.wait` holds S1 while its channel is busy.

`Core.last_cycle` exposes the fetch PC, S1 PC, issue, stall, redirect, and halt
signals for comparisons. `StageData` connects the stages and engine launch
ports; decode and launch occur in the same cycle.

## Project Structure

```
npu_model/
├── npu_model/
│   ├── configs/           # Hardware and program configurations
│   │   ├── hardware/      # Hardware configuration classes
│   │   ├── programs/      # Example programs
│   │   └── isa_definition.py  # ISA instruction definitions
│   ├── hardware/          # Hardware components
│   │   ├── core.py        # Core orchestration
│   │   ├── ifu.py         # Instruction Fetch Unit
│   │   ├── idu.py         # Instruction Decode Unit
│   │   ├── exu.py         # Base Execution Unit + Scalar EXU
│   │   ├── mxu.py         # Matrix Execution Unit
│   │   ├── dma.py         # DMA Execution Unit
│   │   ├── arch_state.py  # Architectural state
│   │   └── config.py      # Hardware configuration base
│   ├── software/          # Software representation
│   │   ├── instruction.py # Instruction and Uop classes
│   │   └── program.py     # Program class
│   ├── logging/           # Trace logging
│   │   └── logger.py      # Perfetto trace logger
│   ├── isa.py             # ISA framework
│   └── simulation.py      # Simulation orchestration
├── npu_performance/
│   ├── speed_of_light.py  # Fewest cycles a program's work could take
│   └── roofline.py        # Machine ceilings and programs' roofline points
├── scripts/
│   └── run.py             # Main simulation runner
└── pyproject.toml         # Project dependencies
```


## Creating Custom Programs

Define a new program by subclassing `Program`:

```python
from npu_model.software import Instruction, Program

class MyProgram(Program):
    instructions = [
        Instruction(mnemonic="addi", args={"rd": 1, "rs1": 0, "imm": 5}),
        Instruction(mnemonic="addi", args={"rd": 2, "rs1": 1, "imm": 3}),
        Instruction(mnemonic="delay", args={"imm": 0}),
    ]
```


## Creating Custom Hardware Configurations

Define custom hardware by subclassing `HardwareConfig`:

```python
from npu_model.hardware.config import HardwareConfig
from npu_model.isa import IsaSpec

class MyHardwareConfig(HardwareConfig):
    name = "MyNPU"
    fetch_width = 1
    isa = IsaSpec
    matrix_shape = (32, 32)  # 32x32 matrices
    memory_size = 32 * 32 * 4 * 4
    execution_units = {
        "Scalar0": "ScalarExecutionUnit",
        "Matrix0": "MatrixExecutionUnit",
    }
```

### Pre-commit

Run pre-commit checks:

```bash
uv run pre-commit run --all-files
```

### Adding New Instructions

1. Define instruction effect in `npu_model/configs/isa_definition.py`:

```python
@instr("my_instr", instruction_type=InstructionType.SCALAR)
def my_instr(state: ArchState, args: dict[str, int]) -> None:
    # Implement instruction behavior
    state.set_xrf(args["rd"], ...)
```

2. Use in programs:

```python
Instruction(mnemonic="my_instr", args={"rd": 1, ...})
```

## NPU Design Specification

#### [00. Preface](./npu_spec/00_preface/)

#### [01. Introduction](./npu_spec/01_introduction/)

#### [02. System Parameters](./npu_spec/02_system_parameters/)

#### [03. Registers and Execution State](./npu_spec/03_registers_and_execution_state/)

#### [04. Functional Units](./npu_spec/04_functional_units/)

#### [05. Memory Model](./npu_spec/05_memory_model/)

#### [06. Instruction Set](./npu_spec/06_instruction_set/)
