#!/usr/bin/env python
"""Build the operator-parameter sensitivity Excel workbook (Risk-R2 revision).

Reads the sensitivity campaign tree (data/sensitivity_r2) plus the frozen
ablation-'full' records as the independent baseline anchor, and writes one
xlsx with: README, per-level detail, per-(param,event) aggregates, and a
base-vs-frozen regression-lock sheet.

Usage:
    python scripts/build_sensitivity_excel.py [--out PATH]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SENS = ROOT / "data" / "sensitivity_r2"
ABLATION = ROOT / "data" / "publication_risk_r2_r39400" / "ablation"
EVENTS = ("P01", "P02", "P03")
SEEDS = tuple(range(5))

METRICS = {
    "f1": "f1: CVaR95 of scenario-mean exceedance ratio",
    "f2": "f2: forced spill + deficit (1e8 m3)",
    "f3": "f3: ramp deviation",
    "exceedance_probability_any": "exceedance probability",
    "tail_peak_ratio_cvar95": "tail-peak CVaR95",
    "peak_reduction_pct": "peak reduction (%)",
    "plan_constraint_violation": "plan constraint violation",
    "hard_physical_violation": "hard physical violation",
    "seconds": "wall time (s)",
}

LEVEL_ORDER = ["base", "narrow", "wide", "upper_only", "inner",
               "L1", "L2", "L8", "p01", "p10", "r10", "r35", "lim15", "lim60"]
PARAM_NAMES = {
    "u_band": "temporal-transfer band U(lo,hi)",
    "lead_window": "lead-transfer window (periods)",
    "pmin": "adaptive scheduler floor pmin",
    "rho": "Q-learning rate rho",
    "limit": "scout threshold limit",
}
LEVEL_DESC = {
    "base": "U(0.03,0.12), lead<=4 (submitted default)",
    "narrow": "U(0.01,0.06)", "wide": "U(0.06,0.18)",
    "upper_only": "U(0.03,0.18)", "inner": "U(0.05,0.10)",
    "L1": "lead<=1", "L2": "lead<=2", "L8": "lead<=8",
    "p01": "pmin=0.01", "p10": "pmin=0.10",
    "r10": "rho=0.10", "r35": "rho=0.35",
    "lim15": "limit=15", "lim60": "limit=60",
}


def load_records() -> pd.DataFrame:
    rows = []
    for event in EVENTS:
        for seed in SEEDS:
            shard = SENS / f"{event}_s{seed:02d}"
            if not shard.exists():
                continue
            for f in sorted(shard.glob("*.json")):
                if f.name == "manifest.json":
                    continue
                d = json.loads(f.read_text(encoding="utf-8"))
                if d.get("stage") != "sensitivity":
                    continue
                rows.append({
                    "event": d["event_id"], "seed": d["seed_index"],
                    "param": d.get("sens_param"), "level": d.get("sens_label"),
                    "u_lo": d.get("sens_u_lo"), "u_hi": d.get("sens_u_hi"),
                    "lead_max": d.get("sens_lead_max"), "pmin": d.get("sens_pmin"),
                    "rho": d.get("sens_rho"), "limit": d.get("sens_limit"),
                    "factor": d.get("factor"),
                    **{m: d.get(m) for m in METRICS},
                    "evaluations": d.get("evaluations"),
                })
    return pd.DataFrame(rows)


def load_frozen_full() -> pd.DataFrame:
    rows = []
    for event in EVENTS:
        for seed in SEEDS:
            f = ABLATION / f"{event}_s{seed:02d}" / \
                f"{event}_matched_full_method_full_MOABC_s{seed:02d}.json"
            if not f.exists():
                continue
            d = json.loads(f.read_text(encoding="utf-8"))
            rows.append({
                "event": d["event_id"], "seed": d["seed_index"],
                "factor": d.get("factor"),
                **{m: d.get(m) for m in METRICS},
            })
    df = pd.DataFrame(rows)
    df["source"] = "frozen ablation full"
    return df


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path,
                    default=ROOT / "data" / "sensitivity_r2" /
                    "operator_sensitivity.xlsx")
    args = ap.parse_args()

    sens = load_records()
    if sens.empty:
        print("No sensitivity records found", file=sys.stderr)
        return 1
    frozen = load_frozen_full()

    # ---- Sheet 2: per-level detail ----
    detail = sens.copy()
    detail["level_f"] = pd.Categorical(detail["level"], categories=LEVEL_ORDER,
                                       ordered=True)
    detail = detail.sort_values(["param", "level_f", "event", "seed"])

    # ---- Sheet 3: per (param, event) aggregates, vs base ----
    base = (sens[sens["level"] == "base"]
            .set_index(["event", "seed"])[list(METRICS)])
    agg_rows = []
    for (param, level), grp in sens.groupby(["param", "level"], sort=False):
        for event in EVENTS:
            sub = grp[grp["event"] == event]
            if sub.empty:
                continue
            row = {"param": param, "param_name": PARAM_NAMES.get(param, param),
                   "level": level, "level_desc": LEVEL_DESC.get(level, level),
                   "event": event, "n_seeds": len(sub)}
            for m in METRICS:
                row[f"{m}_mean"] = float(sub[m].mean())
                row[f"{m}_std"] = float(sub[m].std(ddof=1)) if len(sub) > 1 else 0.0
                b = base.loc[[idx for idx in base.index if idx[0] == event], m]
                if param != "u_band" or level != "base":
                    row[f"delta_{m}_vs_base"] = float(sub[m].mean() - b.mean())
                else:
                    row[f"delta_{m}_vs_base"] = 0.0
            agg_rows.append(row)
    agg = pd.DataFrame(agg_rows)

    # ---- Sheet 4: per-param overall summary (across events) ----
    param_rows = []
    for (param, level), grp in sens.groupby(["param", "level"], sort=False):
        row = {"param": param, "param_name": PARAM_NAMES.get(param, param),
               "level": level, "level_desc": LEVEL_DESC.get(level, level),
               "n_runs": len(grp)}
        for m in ("f1", "exceedance_probability_any", "tail_peak_ratio_cvar95",
                  "peak_reduction_pct", "seconds"):
            row[f"{m}_mean"] = float(grp[m].mean())
            row[f"{m}_std"] = float(grp[m].std(ddof=1))
            base_all = sens[(sens["level"] == "base")]
            row[f"delta_{m}_vs_base"] = float(grp[m].mean() - base_all[m].mean())
            row[f"pct_{m}_vs_base"] = (float(grp[m].mean() - base_all[m].mean())
                                       / (abs(base_all[m].mean()) + 1e-12) * 100)
        # events where level beats base on f1 (mean over seeds)
        wins = 0
        for event in EVENTS:
            lv_m = grp[grp["event"] == event]["f1"].mean()
            bs_m = base.loc[[idx for idx in base.index if idx[0] == event], "f1"].mean()
            if lv_m < bs_m:
                wins += 1
        row["events_level_beats_base_f1"] = wins
        param_rows.append(row)
    param_summary = pd.DataFrame(param_rows)

    # ---- Sheet 5: regression lock base vs frozen ----
    lock_rows = []
    for event in EVENTS:
        for seed in SEEDS:
            srow = sens[(sens["event"] == event) & (sens["seed"] == seed)
                        & (sens["level"] == "base")]
            frow = frozen[(frozen["event"] == event) & (frozen["seed"] == seed)]
            if srow.empty or frow.empty:
                lock_rows.append({"event": event, "seed": seed, "status": "MISSING"})
                continue
            r = {"event": event, "seed": seed, "status": "OK"}
            for m in ("f1", "exceedance_probability_any", "tail_peak_ratio_cvar95"):
                a, b = float(srow[m].iloc[0]), float(frow[m].iloc[0])
                r[f"{m}_base"] = a
                r[f"{m}_frozen"] = b
                r[f"{m}_match"] = "EXACT" if a == b else "DIFF"
                if a != b:
                    r["status"] = "MISMATCH"
            lock_rows.append(r)
    lock = pd.DataFrame(lock_rows)

    # ---- Sheet 1: README ----
    readme = pd.DataFrame({
        "field": [
            "campaign", "purpose", "anchor", "events", "seeds", "profile",
            "levels", "metrics", "sheets", "regression_lock",
            "source_tree", "frozen_baseline", "generated"],
        "value": [
            "Risk-R2 operator-parameter sensitivity (HSJ-2026-1071 revision)",
            "One-factor-at-a-time sensitivity of the MOABC operator parameters "
            "named in the review: temporal-transfer band U(lo,hi), lead-transfer "
            "window, adaptive-scheduler floor pmin, Q-learning rate rho, scout "
            "threshold limit.",
            "P01-P03 matched stress, screening profile, seeds 0-4 - identical "
            "pairing to the frozen ablation campaign",
            "P01, P02, P03 (matched factors 3.5, 5.0, 2.5)",
            "0-4 (5 common seeds per level; optimizer/scenario/evaluation seeds "
            "derived identically per (event, seed))",
            "screening (129 optimization scenarios, 513 evaluation scenarios, "
            "7-day lookahead, 4000 evaluations per solve, rolling)",
            "14 (base reproduces the submitted defaults; 13 perturbed levels)",
            "; ".join(METRICS.values()),
            "README | per-run detail | per (param,event) aggregate | per-param "
            "summary | base-vs-frozen regression lock",
            "base level vs frozen ablation-full records: f1 / exceedance "
            "probability / tail-peak CVaR95 must match exactly",
            str(SENS),
            str(ABLATION),
            pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
        ]})

    with pd.ExcelWriter(args.out, engine="openpyxl") as xw:
        readme.to_excel(xw, sheet_name="README", index=False)
        detail.drop(columns=["level_f"]).to_excel(
            xw, sheet_name="per_run_detail", index=False)
        agg.to_excel(xw, sheet_name="param_event_aggregate", index=False)
        param_summary.to_excel(xw, sheet_name="param_summary", index=False)
        lock.to_excel(xw, sheet_name="regression_lock", index=False)

    print(f"Workbook written: {args.out}")
    print(f"  sensitivity runs: {len(sens)} | frozen baseline runs: {len(frozen)}")
    print(f"  regression lock: {(lock['status'] == 'OK').sum()} OK / "
          f"{(lock['status'] == 'MISMATCH').sum()} MISMATCH / "
          f"{(lock['status'] == 'MISSING').sum()} MISSING")
    return 0


if __name__ == "__main__":
    sys.exit(main())
