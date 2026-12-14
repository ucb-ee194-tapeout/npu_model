# attention_tile32: gate-level kernel validation

Program: `tests/atlas-attention/npuattn_tile32.atlas.S` (binary `atlas_npuattn_tile32.riscv`, copied from syeon-um's npu-attention-32).

## What was simulated (NOT the full program)

| | full program | gate-level sim | measured window |
|---|---|---|---|
| query tiles | 64 | 2 complete + ~2.5 key-tile iterations of tile 3 (stopped early) | **1 (query tile 2)** |
| key-tile iterations | 64 x 32 = 2,048 | ~66 | **32** |
| mxu0 / mxu1 busy periods | 4,096 / 8,192 | 133 / 264 | **64 / 128** (verified in the gate-level FSDB) |
| time | kernel 9.81 ms (4,907,342 Atlas cycles) | reset to 1.335 ms (stopped with TIMEOUT_CYCLES=1335000; the "timeout" FAIL is expected) | 1,187,475 - 1,326,239 ns = 138,764 ns = 69,382 Atlas cycles |
| share of kernel | 100% | ~13.6% of the kernel's time | **1/64 of the compute phase, ~1.4% of kernel cycles** |

- The kernel is a ~0.92 ms DMA setup phase (matrix units idle), then 64 identical query tiles of 138.8 us each (compute 1.049 - 9.93 ms).
- Only query tile 2 was power-analysed for compute. Tile 1 was skipped to avoid start-up effects.
- The setup phase was measured separately on 284,197 - 437,551 ns (76,677 cycles, ~17% of setup).
- The gate-level and RTL sims are cycle-aligned (first mxu0 busy at 1,048,711 ns in both), so the same window was used for RTL (syeon-um's full-kernel RTL FSDB).
- Full-kernel numbers anywhere are extrapolations: setup x (0.918 ms / 0.153 ms) + 64 x one query tile. Checked against syeon-um's measured full-kernel RTL: extrapolated RTL Atlas-tile energy 691 uJ vs measured 660 uJ (5%).

## Method

- Gate-level: post-synthesis netlist, untimed (unit-delay cell models, `nox.yml`), Joules average power over the window, 100% of nets annotated from the waveform.
- RTL: Joules RTL flow (statistical propagation) on the same window.
- Dynamic energy = (window power - idle power) x 138,764 ns. Idle: gate from syeon-um's gate-level idle tails; RTL from `background__delay__t4096_kmin`.
- "model": sum over the tile's ops of count x per-op energy from syeon-um's RTL microbenchmarks (`/tools/C/syeon-um/npu-energy/npu_energy_per_unit.csv`).

## Files

- `per_unit.csv`: per-unit power, idle, dynamic energy per query tile: gate (truth), RTL on the kernel, per-op model, and ratios.
- `per_op.csv`: per-op energies. Only per-unit totals are measured; the split among a unit's op types uses the RTL microbenchmark ratios, scaled so each unit matches the gate-level total. Matmuls are ~93% of mxu0/mxu1 energy, so those are close to direct; small ops (pushes, pops, individual VPU ops) depend on the apportioning.

## Caveats

- One query tile; per-tile data differs but work is identical.
- Untimed gate-level (no SDF glitches) and post-synthesis (no routed wire capacitance).
- Setup-phase extrapolation assumes the measured 153 us is representative.
