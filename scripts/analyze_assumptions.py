#!/usr/bin/env python3
"""Test the energy model's assumptions on RTL power results for the programs
``gen_assumption_programs.py`` writes.

Input: that script's ``manifest.json`` and one CSV of RTL (Joules) results with
a row per program: a key column holding the program name (the file stem;
``--key``, default the first column), ``window_ns``, and ``Ewin_<unit>_pJ`` for
each unit, as the per-unit CSVs of the old flow have.

Every comparison is between programs of one group, which share their window
length, instruction count and data, so background and fixed costs cancel
exactly; nothing here uses the model's energy. "Dynamic" energy is a program's
energy above an idle reference: the group's idle program (additivity), or the
background fit from the delay programs (independence, data).

* background: per unit, E = e0 + P t + c k over the delay programs (t window
  time, k delay instructions). P is background power, c the cost of a delay
  instruction. The scalar and DMA-wait programs report their energy above that
  fit: zero for a unit whose idle power doesn't depend on what the core is
  doing.
* additivity: interaction I = E(pair) + E(idle) - E(A alone) - E(B alone), for
  the long-gap, back-to-back and overlapped pair, as a share of
  E(A alone) + E(B alone) - 2 E(idle). Zero if costs add.
* independence: (E(spacing) - E(isolated)) / dynamic energy of the isolated
  program, for dense and long spacings. Zero if a repetition's energy doesn't
  depend on the gap before it.
* data: (E(class) - E(narrow, seed 1)) / dynamic energy of narrow seed 1, for
  zeros, wide and the second seed (the seed-to-seed spread to compare against).

Each table shows the sum over units and every unit carrying at least
``--material`` of its group's dynamic energy; ``--out`` writes every unit.

    python scripts/analyze_assumptions.py build/energy_assumptions/manifest.json joules.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from tabulate import tabulate

UNITS = ("scalar", "imem", "lsu", "dma", "xlu", "mreg", "vmem", "mxu0", "mxu1", "vpu")
TOTAL = "sum"
COLUMNS = UNITS + (TOTAL,)


def read_results(path: Path, key: str | None) -> dict[str, dict[str, float]]:
    """Program name -> {"t": window ns, unit: window pJ, "sum": pJ over UNITS}."""
    with open(path, newline="") as f:
        rows = [{k.strip(): (v or "").strip() for k, v in row.items()} for row in csv.DictReader(f)]
    if not rows:
        sys.exit(f"{path}: no rows")
    key = key or next(iter(rows[0]))
    out = {}
    for row in rows:
        name = Path(row[key]).name.removesuffix(".S")
        energy = {unit: float(row[f"Ewin_{unit}_pJ"]) for unit in UNITS}
        energy[TOTAL] = sum(energy[unit] for unit in UNITS)
        energy["t"] = float(row["window_ns"])
        out[name] = energy
    return out


class Results:
    def __init__(self, manifest: dict, energy: dict[str, dict[str, float]]) -> None:
        self.manifest, self.energy = manifest, energy
        self.missing: set[str] = set()

    def E(self, name: str) -> dict[str, float] | None:
        if name not in self.energy:
            self.missing.add(name)
            return None
        return self.energy[name]

    def group(self, key: str) -> dict[str, dict[str, float]] | None:
        programs = {variant: self.E(name) for variant, name in self.manifest["groups"][key]["programs"].items()}
        return None if any(v is None for v in programs.values()) else programs


def pct(x: float) -> str:
    return f"{100 * x:+.1f}%"


def material(dynamic: dict[str, float], share: float) -> list[str]:
    total = dynamic[TOTAL]
    return [TOTAL] + [u for u in UNITS if total and dynamic[u] >= share * total]


# --------------------------------------------------------------------------
# Background
# --------------------------------------------------------------------------

def background(res: Results) -> tuple[dict | None, list[dict]]:
    """Per-unit fit (e0, P, c) from the delay programs, and the other idle states above it."""
    programs = res.manifest["programs"]
    delay = [n for n, p in programs.items() if p["family"] == "background" and p.get("state") == "delay"]
    rows = [(programs[n]["delays"], res.E(n)) for n in delay]
    rows = [(k, e) for k, e in rows if e is not None]
    if len(rows) < 3:
        return None, []
    X = np.array([[1.0, e["t"], k] for k, e in rows])
    fit = {}
    for unit in COLUMNS:
        y = np.array([e[unit] for _, e in rows])
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ coef
        fit[unit] = {"e0_pJ": coef[0], "P_mW": coef[1], "c_pJ_per_delay": coef[2],
                     "worst_residual": float(np.max(np.abs(resid) / np.abs(y)))}
    states = []
    for name, p in programs.items():
        if p["family"] != "background" or p.get("state") == "delay" or res.E(name) is None:
            continue
        e = res.E(name)
        row = {"program": name, "state": p["state"], "t_ns": e["t"]}
        for unit in COLUMNS:
            f = fit[unit]
            predicted = f["e0_pJ"] + f["P_mW"] * e["t"] + f["c_pJ_per_delay"] * p["delays"]
            row[unit] = (e[unit] - predicted) / predicted if predicted else float("nan")
        states.append(row)
    return fit, states


def idle_energy(fit: dict | None, e: dict[str, float], delays: int) -> dict[str, float] | None:
    if fit is None:
        return None
    return {u: fit[u]["e0_pJ"] + fit[u]["P_mW"] * e["t"] + fit[u]["c_pJ_per_delay"] * delays for u in COLUMNS}


# --------------------------------------------------------------------------
# Families
# --------------------------------------------------------------------------

def additivity(res: Results, share: float) -> tuple[list[list], list[dict]]:
    table, rows = [], []
    for key, g in res.manifest["groups"].items():
        if g["family"] != "additivity" or (e := res.group(key)) is None:
            continue
        dynamic = {u: e["a_only"][u] + e["b_only"][u] - 2 * e["idle"][u] for u in COLUMNS}
        for unit in COLUMNS:
            row = {"group": key, "unit": unit, "dynamic_pJ": dynamic[unit],
                   "dynamic_pJ_per_rep": dynamic[unit] / g["reps"]}
            for v in ("long", "back_to_back", "overlap"):
                interaction = e[v][unit] + e["idle"][unit] - e["a_only"][unit] - e["b_only"][unit]
                row[f"{v}_pJ_per_rep"] = interaction / g["reps"]
                row[v] = interaction / dynamic[unit] if dynamic[unit] else float("nan")
            rows.append(row)
            if unit in material(dynamic, share):
                table.append([key, unit, f"{row['dynamic_pJ_per_rep']:.1f}",
                              pct(row["long"]), pct(row["back_to_back"]), pct(row["overlap"])])
    return table, rows


def spacing(res: Results, fit: dict | None, share: float) -> tuple[list[list], list[dict]]:
    table, rows = [], []
    programs = res.manifest["programs"]
    for key, g in res.manifest["groups"].items():
        if g["family"] != "independence" or (e := res.group(key)) is None:
            continue
        iso = e["isolated"]
        idle = idle_energy(fit, iso, programs[g["programs"]["isolated"]]["delays"])
        if idle is None:
            continue
        dynamic = {u: iso[u] - idle[u] for u in COLUMNS}
        for unit in COLUMNS:
            row = {"group": key, "unit": unit, "dynamic_pJ_per_rep": dynamic[unit] / g["reps"]}
            for v in ("dense", "long"):
                row[v] = (e[v][unit] - iso[unit]) / dynamic[unit] if dynamic[unit] else float("nan")
            rows.append(row)
            if unit in material(dynamic, share):
                table.append([key, unit, f"{row['dynamic_pJ_per_rep']:.1f}", pct(row["dense"]), pct(row["long"])])
    return table, rows


def data(res: Results, fit: dict | None, share: float) -> tuple[list[list], list[dict]]:
    table, rows = [], []
    programs = res.manifest["programs"]
    for key, g in res.manifest["groups"].items():
        if g["family"] != "data" or (e := res.group(key)) is None:
            continue
        ref = e["narrow_s1"]
        idle = idle_energy(fit, ref, programs[g["programs"]["narrow_s1"]]["delays"])
        if idle is None:
            continue
        dynamic = {u: ref[u] - idle[u] for u in COLUMNS}
        others = [v for v in e if v != "narrow_s1"]
        for unit in COLUMNS:
            row = {"group": key, "unit": unit, "dynamic_pJ_per_rep": dynamic[unit] / g["reps"]}
            for v in others:
                row[v] = (e[v][unit] - ref[unit]) / dynamic[unit] if dynamic[unit] else float("nan")
            rows.append(row)
            if unit in material(dynamic, share):
                table.append([key, unit, f"{row['dynamic_pJ_per_rep']:.1f}"] + [pct(row[v]) for v in others])
    return table, rows


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("manifest", type=Path)
    parser.add_argument("results", type=Path, help="RTL results CSV, one row per program")
    parser.add_argument("--key", help="column holding the program name (default: the first)")
    parser.add_argument("--material", type=float, default=0.05,
                        help="show units with at least this share of a group's dynamic energy")
    parser.add_argument("--out", type=Path, help="directory for one CSV per assumption, every unit")
    args = parser.parse_args()

    res = Results(json.loads(args.manifest.read_text()), read_results(args.results, args.key))
    fit, states = background(res)
    add_table, add_rows = additivity(res, args.material)
    ind_table, ind_rows = spacing(res, fit, args.material)
    data_table, data_rows = data(res, fit, args.material)

    if fit:
        print("Background, from the delay programs: E = e0 + P t + c k")
        print(tabulate([[u, f"{f['P_mW']:.3f}", f"{f['c_pJ_per_delay']:.3f}", f"{f['e0_pJ']:.1f}",
                         pct(f["worst_residual"])] for u, f in fit.items()],
                       headers=["unit", "P (mW)", "c (pJ/delay)", "e0 (pJ)", "worst residual"]))
        print("\nOther idle states: energy above the delay fit, share of it")
        print(tabulate([[s["program"], f"{s['t_ns']:.0f}"] + [pct(s[u]) for u in COLUMNS] for s in states],
                       headers=["program", "t (ns)", *COLUMNS]))
    else:
        print("Background: fewer than three delay programs have results; independence and data need it")
    if add_table:
        print("\nAdditivity: E(pair) + E(idle) - E(A) - E(B), share of E(A) + E(B) - 2 E(idle)")
        print(tabulate(add_table, headers=["group", "unit", "dyn pJ/rep", "long", "back-to-back", "overlap"]))
    if ind_table:
        print("\nIndependence: E(spacing) - E(isolated), share of the isolated program's dynamic energy")
        print(tabulate(ind_table, headers=["group", "unit", "dyn pJ/rep", "dense", "long"]))
    if data_table:
        print("\nData: E(class) - E(narrow s1), share of narrow s1's dynamic energy")
        classes = [k for k in data_rows[0] if k not in ("group", "unit", "dynamic_pJ_per_rep")] if data_rows else []
        print(tabulate(data_table, headers=["group", "unit", "dyn pJ/rep", *classes]))
    if res.missing:
        print(f"\n{len(res.missing)} programs have no results; their groups are skipped")
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        if fit:
            write_csv(args.out / "background_fit.csv", [{"unit": u, **f} for u, f in fit.items()])
            write_csv(args.out / "background_states.csv", states)
        write_csv(args.out / "additivity.csv", add_rows)
        write_csv(args.out / "independence.csv", ind_rows)
        write_csv(args.out / "data.csv", data_rows)


if __name__ == "__main__":
    main()
