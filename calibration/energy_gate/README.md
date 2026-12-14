# Energy model calibrated to gate level (tile 32)

`fit.json` is the energy model for `DefaultHardwareConfig` (32 x 32 tiles), fitted to the
gate-level Joules results of the 374 energy-assumption programs
(`scripts/gen_assumption_programs.py`, results in `assumptions-gate-results/`). It replaces
the RTL-calibrated fit on the `energy_modeling` branch, which overestimated the gate-level
attention kernel by 45% in total, and by 137% on mxu1. That kernel is not used in fitting:
this model is within 1.7% of it in total, and 8% on every unit with real energy.

Use it:

    python scripts/run.py <program> --energy-fit calibration/energy_gate/fit.json

or `npu_model.energy.apply_energy_fit(config, json.load(...))` before building a `Simulation`.

## Model

For each unit (`scalar, imem, lsu, dma, xlu, mreg, vmem, mxu0, mxu1, vpu`):

    E = P_background * t + sum over EnergyOps of cost(op)

- **Background.** One power per unit (11.0 mW in total), fitted mostly from the delay-only
  programs. It fits within 0.1% across window lengths and delay counts.
- **Op costs.** The cost of each EnergyOp the simulator records: `mrf.read`/`mrf.write` per row
  (by port), `vmem.read`/`vmem.write` per line, per-mnemonic unit ops (`vpu.compute`, `mxu*.*`,
  `lsu.vector`, `scalar.execute`), `instruction_fetch`, and `issue` (split over units).
- **MXU busy cycles (new).** `mxu*.compute` ops carry `cycles`, the array cycles a matmul adds to
  its unit's busy time: its latency, or the gap since the previous matmul if that one hasn't
  drained yet (`npu_model/hardware/mxu.py`). Cost = per-op + per-cycle x `cycles`.
  - mxu0 (systolic): 7.6-8.0 nJ per op + **143 pJ per cycle**. An isolated matmul (95 cycles)
    costs 21.3 nJ, and back-to-back ones (32-cycle gap) cost about 40% less, as the
    independence family measured.
  - mxu1: 9.0-9.7 nJ + 23 pJ per cycle (35-cycle latency, so overlap barely matters).
- **Operand data: sign-aware (new).** MXU and VPU ops carry `flips`, the mean number of sign,
  exponent and mantissa bits per element that flip between consecutive rows of the operand
  the unit streams (`npu_model.energy.operand_flips`):
  - matmul: the activations (the weights stay put);
  - push: the source registers;
  - pop: the accumulator;
  - VPU op: its source registers.

  Each op's own-unit cost is scaled by

      factor = intercept + a_sign * flips_sign + a_exp * flips_exp + a_mant * flips_mant

  which is 1 on the narrow calibration data. Sign gets its own term because the gate-level
  sims showed it costs most. A sign flip switches every product it feeds, and the adders
  after it, between adding and subtracting. On mxu1, per bit flipped, sign : exponent :
  mantissa costs **2.1 : 0.65 : 1**. The MRF/VMEM accesses an op makes are not scaled.
- **VPU ops with no gate-level program** take the cost of an op on the same datapath (`vsub`
  from `vadd`, `vminimum` from `vmaximum`, `vli.*` from `vli.all`, ...). Otherwise they get
  the old RTL cost (`rtl_per_instruction_tile32.csv`) x 0.825, the median gate/RTL ratio. The
  ratio ranges 0.65-1.19 by op, so these are estimates; `fit.json` lists them under
  `quality.estimated_vpu_costs`. Their data factor is an alias's, or the median VPU one.

Not modeled:
- interactions between overlapping ops (the additivity family found none for MXU pairs);
- background states other than idle (DMA waits and scalar issue show up as op costs instead);
- data effects on MRF/VMEM accesses (smaller: 10-20% less on all-zero data).

## Fit

**Op costs.**
- Non-negative least squares per unit over the 296 programs on narrow-range data (the zero
  and wide data programs are left out). Each row is weighted by 1/measured energy.
- `report.txt` has the errors per family. Against each program's energy above background,
  the median is within 1% for every major unit and family, except:
  - **zero/wide data:** that table leaves out the data term (see below for its fit).
  - **vmem:** ±6-9%. The vstore programs disagree with each other (885 vs 1213 pJ per store
    between window lengths); that is being checked separately.

**Data term.**
- The fit runs per op, through the op's data programs: its measured own-unit energy per op,
  after the model's cost of everything else in the window.
- Data classes: zeros, narrow, wide and actpos (narrow with every sign bit cleared, same
  magnitudes). Narrow and wide flip the sign bit equally often, so only actpos separates
  the sign cost.
- **mxu1 `vmatmul` has all four classes** (actpos from `supplementary_results.csv`, a gate-level
  run reported after the main batch). Its four coefficients are fitted freely. On actpos it
  costs 0.74x narrow (measured 0.737x).
- **Every other op has three classes.** It fits only its intercept and a scale, with the
  per-bit ratio of the freely fitted ops (today mxu1's) held fixed.
- Each class matches within a few % (`report.txt`: "class: measured/model"), except
  `vexp`'s narrow class at 1.12 vs 1.00.
- Nothing from the validation kernel is used. `--anchor MNEMONIC` can still add a kernel tile
  as an op's fourth class, but then that op can't be validated on the kernel.
- `pending_predictions.csv` predicts every data program with no gate-level result yet (the
  actpos programs of every other op). It was written before any of them were run, so it is a
  test of the model.

## Validation: attention, one query tile

`build/long_kernels/attention_tile32.S` is the kernel measured at gate level in
`attention_tile32_validation/`. Its per-tile op counts match `per_op.csv` exactly.
- **DRAM data:** the fitter preloads it with `gen_long_kernels.py`'s `random_fp8` (seeds 1-3).
  That matches the per-bit flip rates the gate-level FSDB shows on mxu1's activations.
- **What's compared:** dynamic energy (above idle) per query tile.

| unit | gate (uJ) | no data term | sign-aware data term | old RTL per-op model |
|---|---|---|---|---|
| mxu0 | 2.630 | -1.9% | -1.4% | +19.8% |
| mreg | 1.388 | +2.2% | +2.2% | +16.4% |
| vmem | 0.255 | -0.7% | -0.7% | +25.9% |
| imem | 0.0127 | -0.6% | -0.6% | -77.3% |
| lsu | 0.0090 | -2.5% | -2.5% | +35.4% |
| mxu1 | 1.034 | +30.7% | **+8.0%** | +137% |
| vpu | 0.434 | +29.8% | **+6.3%** | +84% |
| sum of units | 5.767 | +7.4% | **+1.7%** | +44.9% |

scalar, dma and xlu each carry under 0.003 uJ per tile.

What's left, and why:
- **mxu1 +8% is the exponent coefficient.** With four classes and four coefficients the fit
  is exactly determined, and the exponent cost comes from the narrow-vs-wide difference alone:
  wide has 1 more exponent flip and 0.5 fewer mantissa flips per element (its mantissa LSB is
  fixed), and costs 4% more. That gives 0.17 per exponent flip. Attention's softmax P has the
  same mantissa flips as narrow (1.48), no sign flips, and 0.48 more exponent flips, so the
  model charges 8% over actpos. At gate level attention costs about the same as actpos
  (0.747x vs 0.737x narrow), so exponent flips on that data cost almost nothing. A linear
  per-field model can't fit both wide and attention. Wide also has zeros and subnormals,
  which may be what costs there.
- **The VPU borrows mxu1's ratio.** Softmax keeps VPU signs fixed too (x - max <= 0 into
  `vexp`, P > 0 after it), and the data term removes most of its +30%. The VPU actpos
  programs (predicted in `pending_predictions.csv`) test the borrowed ratio directly.
- **Next measurements that would settle it:**
  1. the VPU actpos programs, so the VPU gets its own sign cost;
  2. a softmax-like class (sign 0, exponent 0..7, random mantissa) for mxu1. A fifth class
     overdetermines the fit, which tests the linear per-field form.
- **Still unmeasured:** mixed-op dense VPU sequences. Only same-op dense VPU issue has been
  measured (-1 to -3%).

## Validation: MLP (GeGLU), one FFN block, predicted before the gate run

`build/long_kernels/mlp_tile32.S` (generator output at 5b1aa36). DRAM: X = `random_fp8(seed=1)`,
W = `random_fp8(seed=2)`. The model's prediction was written to `predictions_mlp_tile32*.csv`
before the gate-level result came back; `validation_mlp_tile32.csv` scores it (FFN block 2,
per op, energy above idle):

| unit | per | gate (pJ) | model (pJ) | error |
|---|---|---|---|---|
| mxu0 | matmul | 22,112 | 21,956 | -0.7% |
| mxu1 | matmul | 8,869 | 11,390 | **+28.4%** |
| vpu | VPU op | 487 | 575 | **+18.0%** |
| mreg | vector instruction | 309 | 322 | +4.1% |
| vmem | vload/vstore | 897 | 968 | +7.9% |
| Atlas tile | instruction | 1,689 | 1,870 | +10.7% |

- **mxu1.** Half its matmuls (the down projection) take the GeGLU output h, which is 40% zero
  bytes. Switching between zero and non-zero flips exponent bits: 1.8 per element vs 1.0 on
  narrow data. The model charges 0.17 per exponent flip, so it prices these matmuls above the
  up projection's. The gate total implies they cost about 0.57x as much. Attention's leftover
  +8% points the same way (softmax P: 1.48 exponent flips). The exponent term, fixed by
  narrow vs wide alone, is wrong for data with many zeros or wide exponent spread.
- **vpu.** 41% of the predicted VPU energy is `vtanh` and `vcube`, which have no gate-level
  program (RTL x 0.825).
- **vmem.** Includes 16 vstores per tile and the open vstore discrepancy.

## Regenerate

    python scripts/fit_gate_energy.py build/energy_assumptions/manifest.json \
        assumptions-gate-results/assumptions_gate_energy.csv --out calibration/energy_gate \
        --rtl calibration/energy_gate/rtl_per_instruction_tile32.csv \
        --extra-results calibration/energy_gate/supplementary_results.csv \
        --validate build/long_kernels/attention_tile32.S=attention_tile32_validation/per_unit.csv \
        > calibration/energy_gate/report.txt

`build/energy_assumptions` comes from `scripts/gen_assumption_programs.py --out
build/energy_assumptions`: 426 programs. The 374 of the main gate-level batch are unchanged,
and the 52 actpos programs are new.

The first run simulates every program (about 1 minute with 8 jobs) and the kernel (about
5 minutes), caching both under `build/energy_gate/`.

Files:
- `fit.json`: the model;
- `predictions.csv`: per program and unit, measured, background and modeled dynamic energy;
- `report.txt`: the printed fit report (data models and their per-class fit, validation);
- `supplementary_results.csv`: gate-level results reported after the main batch (mxu1
  `vmatmul` on actpos data, rebuilt from the per-op energy the sim agent reported);
- `pending_predictions.csv`: the model's predictions for data programs not yet run;
- `rtl_per_instruction_tile32.csv`: the old RTL per-instruction table (from `energy_modeling`),
  used only for VPU ops with no gate-level program.

Only tile 32 has gate-level data. For the 16/64 configs, `apply_energy_fit` warns and applies
the 32 x 32 costs.
