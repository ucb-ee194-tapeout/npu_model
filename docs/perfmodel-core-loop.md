# Perf model design (proposed)

A design sketch for the rewritten perf model. It keeps three concerns apart:

- **Values.** `exec` computes an instruction's results all at once, on the cycle it
  launches, like an ISA simulator. Nothing else touches register or memory contents.
- **Timing.** Each instruction has a fixed hardware *schedule* (which ports and rows
  it uses on which cycle after launch). A *hazard checker* holds the exact rules for
  how schedules may overlap. In backpressure mode, an *interlock* models the hardware
  that decides stalls. None of these look at values.
- **Observation.** Each instruction gets a trace *record* from fetch to completion.
  *Writers* turn finished records into trace files. Simulation code never calls a
  trace format directly.

## Pieces

| Piece | What it is | Hardware? |
|---|---|---|
| `ArchState` + `exec` | ISA-level register and memory contents, and each instruction's semantics | no (ISA) |
| Schedule | Named phases, each listing the ports and rows used at fixed offsets from launch | yes, transcribed from the RTL sequencers |
| Resource homes | The structure each resource lives in (MRF, VMEM, MXU, ...), holding its conflict rules, physical mapping, arbitration and energy | yes |
| Hazard checker | The exact rules: which instruction claims which port or row on which cycle | no (the hardware/software contract) |
| Interlock | What the hardware tracks and stalls on; backpressure mode only | yes, and a design choice |
| DMA engines | Transfers whose length depends on the memory system | yes |
| Tracer + writers | Instruction records, and their serialization into trace formats | no |

## The loop

```python
def simulate(program, mode):              # mode: STRICT or BACKPRESSURE, fixed at compile time
    values    = ArchState()                # register and memory contents; only exec() changes them
    checker   = HazardChecker()            # the exact rules: who claims which port/row on which cycle
    interlock = Interlock()                # the hardware's stall logic (BACKPRESSURE only)
    engines   = DmaEngines(checker)        # transfers whose length depends on the memory system
    tracer    = Tracer(writers)            # instruction records -> trace files
    cycle     = 0                          # the cycle S1 will try to launch the next instruction on

    while not values.halted:
        # 1. Fetch. The instruction gets its sequence number and trace record here,
        #    so its waterfall row starts at fetch.
        insn = ifu.fetch(values.pc, not_before=cycle)
        record = tracer.open(insn)
        cycle = max(cycle, insn.in_s1)                   # IFU stalls delay S1 too

        # 2. Its fixed hardware schedule: named phases, each listing the ports and
        #    rows it uses as cycle offsets from launch.
        schedule = schedule_for(insn)

        # 3. Let DMA transfers catch up to this cycle, so beats that have landed are claimed.
        engines.run_until(cycle)

        # 4. Pick the launch cycle. This is the only step that depends on the mode.
        if mode == BACKPRESSURE:
            release, reason = interlock.release_cycle(insn, not_before=cycle)
            record.wait(cycle, release, reason)          # shows up in the waterfall
            cycle = release
        conflict = checker.conflict(schedule, launch=cycle)
        if conflict and mode == STRICT:
            raise HazardError(insn, cycle, conflict)     # software launched it too early
        if conflict:
            raise InterlockHole(insn, cycle, conflict)   # the interlock let a hazard through

        # 5. Compute the results now, all at once. exec returns what it wrote.
        writes = insn.exec(values)

        # 6. Claim the schedule's resources in this instruction's name.
        checker.claim(schedule, launch=cycle, insn=insn)
        interlock.update(insn, launch=cycle)
        engines.start(insn, launch=cycle)                # no-op unless it starts a DMA

        # 7. Fill in the trace record: phases from the schedule, and each written value
        #    stamped with the cycle the hardware writes it.
        record.launched(cycle, schedule, writes)

        # 8. Next launch slot: normally cycle + 1. DELAY N and dma.wait hold S1 longer
        #    in both modes, because software asked for the wait.
        cycle = next_launch_cycle(insn, launch=cycle, engines=engines)

    engines.run_until_idle()
    tracer.close()                                       # writers sort and emit
```

Fetch timing is only sketched here (`insn.in_s1`). Modeling the IFU is a separate piece.

## Schedules

A schedule is data, not code, and it's the **only** description of an instruction's
timing. Today the same windows are written twice: once in `profile()` in
`scheduling/issue_rules.py`, and again as age arithmetic in each unit's `tick`.

- **Named phases**, such as `read` / `compute` / `write` or MXU `push` / `systolic` /
  `pop`. The waterfall bars come from these, so the trace can't drift from the timing.
- **Uses as streams** (resource, first offset, stride, count), not expanded rows.
  Otherwise the MXU weight skew alone is W×W uses per matmul. Owners answer queries on
  streams in closed form.
- **Typed resources**, e.g. `Use(mrf, ReadPort(bank=3), row=0, at=5)`, rather than tuples
  like `("mrf", reg)`.
- **One table, several consumers.** The same schedules can drive the simulator in both
  modes, and a compiler scheduler that computes the minimum `DELAY` between two
  instructions.

## Claims and the hazard checker

Every claim is tagged with the **instruction** that made it, not the unit:

- A unit can have several ops in flight (2 VPU slots, 3 MXU0 trackers, several DMA
  channels). A unit tag can't tell apart two VPU ops where one writes m2 and the other
  reads it.
- Whether a conflict is RAW or WAR depends on which instruction is older, and the
  instruction tag carries program order (its sequence number).
- Errors, stall reasons, trace dependencies and energy are all per instruction. The
  unit can be derived from the instruction.
- Agents that aren't instructions (such as host IMEM accesses) get their own tag.

### Rules

| Rule | Example | Constraint |
|---|---|---|
| Port overlap | two ops on the same MRF bank's read port | busy intervals don't overlap |
| Read after write (RAW) | an add reads a row a load is still writing | read ≥ write + 1 |
| Write after read (WAR) | a later op overwrites a row an earlier op hasn't read yet | write ≥ read |
| Register reservations | today's contract, from ScalarCore's MregBankTracker (also prevents WAW) | launch ≥ the reservation's free cycle |
| Sequencer gates and slots | VPU issue-busy bits, MXU in-flight trackers | as in `issue_rules.py` |

Every use sits at a fixed offset from launch, so each rule gives a lower bound on the
launch cycle. A conflict reports the rule, the resource, the cycles involved and the
**blocking instruction**:

```
vadd #13 reads m0 row 0 on cycle 12, but vload #12 writes it on cycle 13 (RAW)
```

Same-cycle ordering is part of the rules (reads happen before writes within a cycle),
not a side effect of which unit the simulator evaluates first. Today `Core.tick` sorts
the units so the LSU runs last.

### Resource homes

Where a resource's rules live is a separate question from who claims it. Each
resource lives in the structure that physically holds it:

| Home | Holds |
|---|---|
| MRF | banks, read/write ports, rows, the register-to-bank mapping (mN and m(N+32) share a bank) |
| VMEM | banks, lines, the grant arbiter (LSU beats DMA; DMA write beats DMA read) |
| MXU | accumulators, weight buffers, in-flight trackers, sequencer gates |
| VPU / XLU | issue slots, busy bits, internal buffers |
| ScalarCore | scalar registers, MREG reservations, the issue slot |
| DMA | channels |

Shared SRAMs (MRF, VMEM) are their own homes rather than belonging to an execution
unit, because several units use them and the arbitration lives in the storage module
in the RTL too (`Vmem.scala`). Each home implements a small interface:

```python
class Home:
    def conflict(self, uses, launch) -> Reason | None    # pure
    def claim(self, uses, launch, insn) -> None
    def energy(self, use) -> EnergyOp                    # cost of one access to this structure
```

Each home keeps two kinds of state apart:

- **Structural:** whether a port or slot is free on a given cycle (interval sets or
  reservation bitmaps).
- **Data:** the last write and last read of each row, with the instruction that made it.

Queries are pure; only `claim` mutates. History older than the oldest in-flight use
is dropped, so the timeline stays small.

## The interlock (backpressure mode)

The checker isn't hardware. On a software-scheduled machine its rules are the
hardware/software contract, and in strict mode it acts as a verification monitor. It
should be exact and as fine-grained as needed.

The interlock **is** hardware. Its state is shaped the way hardware stores it: busy
bits or countdowns per register or bank, not instruction identity. It is almost
certainly coarser than the checker. A register-granular tracker like MregBankTracker
is the obvious starting point.

- The interlock decides the stalls. Its granularity sets backpressure performance.
- The checker runs after it as an assertion. If the checker fires in backpressure
  mode, the interlock design has a hole (`InterlockHole`).
- That makes the interlock a design knob: compare register-level and row-level
  tracking and measure how much chaining each loses, while the checker guarantees each
  candidate is correct.

## Worked example

Numbers and mnemonics are illustrative, with 4-row tiles:

```
A (#12): vload m0, ...       writes m0 row r on launch + 3 + r
B (#13): vadd  m2, m0, m4    reads  m0 row r on launch + 1 + r
```

A launches on cycle 10, so m0's rows land on cycles 13, 14, 15, 16. Software
launches B right after it, on cycle 11:

| m0 row | A writes on | B reads on (launch 11) | read ≥ write + 1? |
|---|---|---|---|
| 0 | 13 | 12 | no |
| 1 | 14 | 13 | no |
| 2 | 15 | 14 | no |
| 3 | 16 | 15 | no |

Row r needs `launch + 1 + r ≥ 13 + r + 1`, so the checker accepts any launch ≥ 13.

- **STRICT:** raises `vadd #13 reads m0 row 0 on cycle 12, but vload #12 writes it on cycle 13 (RAW)`.
- **BACKPRESSURE, row-level interlock:** releases B on cycle 13. B reads rows on
  cycles 14–17, each one cycle after it lands, so B still starts before A finishes
  (chaining).
- **BACKPRESSURE, per-register busy bit:** the bit clears once the last row has
  landed, so B launches on cycle 17. That's four cycles lost to giving up chaining.

In both backpressure cases, B's waterfall row shows it waiting in S1, with the reason
and an arrow to #12.

For values: A's `exec` puts all of m0 into `values` on cycle 10, and B's `exec` reads
it at launch. In hardware B reads each row only after it lands, so it sees the same
data.

## Why computing values at launch is safe

Values computed in program order can differ from the hardware's only if:

- an instruction reads a row before an older instruction's write to it lands (RAW forbids this),
- an instruction overwrites a row before an older instruction has read it (WAR forbids this), or
- a later write lands before an earlier write to the same row (register reservations forbid this).

Ports, gates and slots affect only timing, never values. So in either mode, every
program that runs to completion gets plain sequential values, which is exactly what
`exec` computes. In STRICT mode, programs that would break a rule raise. In
BACKPRESSURE mode, the interlock prevents the break, and the checker confirms it did.

Today's model snapshots operands at launch, re-samples rows as the unit reads them,
and re-runs `exec` when they changed (`StagedExecution` in `hardware/exu.py`). It has
to, because `exec` runs against live state that older instructions are still writing.

## DMA

A DMA transfer has no fixed schedule, because how long it takes depends on the
memory system.

- `engines.start` claims the transfer's channel, VMEM lines and DRAM regions until the
  `dma.wait` that covers it. Touching them before that is a conflict, since software
  can't know when individual beats land.
- `engines.run_until(cycle)` simulates beats only up to the launch frontier. That is
  safe because every LSU access lands at least one cycle after its launch, so a
  later launch can't change a VMEM grant the engine has already decided.
- Each beat records the cycle it touched its line, with its own trace event and energy.
- At `dma.wait`, `next_launch_cycle` runs the engine until the transfer finishes. No
  new instructions launch in between, so this is exact.

## Tracing

The target is a per-instruction waterfall. Everything about an instruction collects
in one record:

```python
@dataclass
class InsnRecord:
    seq: int; pc: int; text: str
    fetched: int
    waits: list[Wait]        # (start, end, reason, blocking_seq): why S1 held it
    launched: int
    phases: list[Phase]      # (name, start, end), taken from the schedule
    writes: list[Write]      # (location, cycle, value): what exec wrote, stamped with hardware write times
    done: int | None         # None until the last DMA beat lands
```

- **Records close late.** A statically scheduled instruction's whole future is known
  at launch. A DMA record stays open until its last beat lands.
- **Every event has an explicit timestamp.** The simulator skips idle cycles, so there
  is no per-cycle `log_cycle` tick.
- **Values keep hardware timing.** Each value `exec` wrote is stamped at the cycle the
  schedule says the hardware writes it, down to the row if needed. Value tracks still
  match the RTL even though values are computed at launch. The write set also lets the
  model check that `exec` writes only what the schedule declares.
- **Writers serialize closed records.** Formats that need events in time order sort
  them on output.

Two views come from the same data:

- **Instruction waterfall** (rows are instructions): fetch, waits with reasons and
  dependency arrows, phases, done. Today's `Logger` API (`log_insn`,
  `log_stage_start`/`end`, `log_retire` with `FLUSH`, `log_dependency`, lanes) mirrors
  the commands of Kanata, the log format of the Konata pipeline viewer, which is built
  for this view.
- **Resource occupancy** (rows are ports, banks and MXU slots, colored by instruction):
  comes for free from instruction-tagged claims, and suits Perfetto.

Row-level events add up quickly: 32 rows × several streams × every instruction. Keep
records compact (phases plus stream descriptors) and expand to rows only in the
writer, behind a trace-level setting.

## Style rules for the rewrite

1. Schedules are the only description of timing; no unit computes `cycle - issued`.
2. The core loop never names a specific unit (including DMA).
3. Resources and uses are typed.
4. Same-cycle ordering is a rule, never call order.
5. Queries are pure; only `claim` mutates.
6. Errors name both instructions, the resource, both cycles and the rule.
7. Simulation code produces records; only writers know trace formats.
8. The mode is a compile-time parameter, and both modes share the checker.

## Mapping to today's code

| Proposed | Today |
|---|---|
| Schedules | `profile()` in `scheduling/issue_rules.py`, with the same windows re-derived in each unit's `tick` |
| Hazard checker | `BankConflictChecker`, the issue-rule engine, and per-unit busy tracking |
| Resource homes | Rules split across `BankConflictChecker` and the units. The VMEM grant is approximated by the LSU publishing next-cycle bank accesses |
| Interlock | Nothing: today every conflict is an error |
| `insn.exec(values)` at launch | `StagedExecution` plus per-row commits in each unit |
| Tracer + writers | `Logger` (Perfetto, per-unit lanes) called from inside units; `log_retire` and `log_dependency` do nothing |
| DMA engines | `hardware/dma.py` and `memory_backend.py` (mostly kept) |

## Open questions

1. **Is "no legal program sees half-written state" the ISA contract?** The RAW/WAR
   rules in `issue_rules.py` say so. A cheap check: run the current test suite through
   a plain sequential simulator and diff final state against the current model. Any
   mismatch on a program that doesn't raise an error is a counterexample.
2. **Issue-time or mid-stream backpressure?** This design models an issue-time
   interlock, which keeps every schedule static. If the RTL will stall partway through a
   stream (row-level ready/valid between units), those units' schedules become dynamic
   and move into the event-driven group with DMA.
3. **DMA under backpressure.** Does the interlock track DMA destinations, or must
   software still `dma.wait` before touching them? With the latter, touching a pending
   line is an error in both modes.
