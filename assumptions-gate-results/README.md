# Atlas energy-assumption tests: gate-level power results

All 374 tests in `tests/atlas-energy-assumptions-wrapped/` (families: additivity,
background, data, independence), run 2026-12-05 to 2026-12-11.

Flow: `vlsi/run-npue-gate.sh` with
`BIN=$PWD/../tests/atlas-energy-assumptions-wrapped N=$PWD/assumptions-gate PATTERN='*'`
- post-synthesis gate-level sim, unit delay (nox.yml), FSDB, EE290TapeoutConfig
- Joules on the saved synthesis design (power-syn-rundir/pre_report_power),
  averaged over the DBG1 window marked in each Atlas program

Result: 374/374 sims PASS (each verified to load its own binary), 374/374 Joules OK.

## Contents
- `assumptions_gate_energy.csv` — one row per test, all results in one table:
  - `window_cycles`, `window_ns`: DBG1 window
  - `P_<block>_mW`: average power over the window
  - `Ewin_<block>_pJ` = P * window_ns
  - `Eop_<block>_pJ` = (P - P_idle) * window_ns / reps, with idle = `background__delay__t4096_kmin`
    and reps parsed from `__r<N>__` in the name (1 if absent)
- `reports/<test>/`: `window` (start_ns end_ns cycles kind), `*_window.power.rpt`,
  `*_window.blocks.rpt`, `*_window.hier.power.rpt.gz` (full hierarchy)
- `sim-logs/<test>.sim.log.gz`: gate-level sim logs
- `events.log`: start/end timeline of every sim and Joules run

Regenerate the CSV (e.g. with another baseline):
`./atlas_energy_csv.py assumptions-gate/runs/*/ --baseline background__delay__t4096_kmin -o out.csv`
