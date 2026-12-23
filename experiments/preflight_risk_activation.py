"""Fast downstream-risk activation scan before optimization experiments.

The scan uses the transparent rule-based benchmark and therefore avoids any
optimizer cost.  It answers a single gate question: for which labelled
precipitation multiplier does at least one scenario exceed the downstream
control target?
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from MOABC.risk import RiskBudgetAllocator  # noqa: E402
from MOABC.simulation import ReservoirSimulator, build_default_network  # noqa: E402
from experiments.run_publication_experiments import (  # noqa: E402
    NAMES,
    SAFE_CONTROL_Q,
    Profile,
    build_event_cube,
    load_inputs,
    make_problem,
    parse_csv_values,
    rule_based_schedule,
    select_events,
)


RESULT_FIELDS = (
    "event_id", "event_type", "start", "end", "duration_days",
    "stress_factor", "forcing_type", "scenario_count", "simulation_days",
    "max_control_q_m3s", "max_q_safe_ratio", "minimum_safety_margin_m3s",
    "exceedance_probability_any", "tail_peak_ratio_cvar95",
    "expected_forced_spill_1e8m3", "risk_activated", "elapsed_seconds",
)


def control_risk_metrics(
    control_q: np.ndarray,
    forced_spill: np.ndarray,
    *,
    safe_q: float,
    dt_hours: float,
) -> dict:
    """Return downstream risk diagnostics for time-by-scenario discharge."""
    q = np.asarray(control_q, dtype=float)
    spill = np.asarray(forced_spill, dtype=float)
    if q.ndim != 2 or q.size == 0:
        raise ValueError("control_q must be a non-empty time-by-scenario array")
    if spill.ndim != 3 or spill.shape[2] != q.shape[1]:
        raise ValueError("forced_spill must be reservoir-by-time-by-scenario")
    if safe_q <= 0 or dt_hours <= 0:
        raise ValueError("safe_q and dt_hours must be positive")
    if not np.isfinite(q).all() or not np.isfinite(spill).all():
        raise ValueError("risk diagnostics require finite simulation output")

    scenario_peak = q.max(axis=0)
    peak = float(scenario_peak.max())
    probability = float(np.mean(np.any(q > safe_q, axis=0)))
    expected_forced = float(
        np.mean(spill.sum(axis=(0, 1))) * dt_hours * 3600.0 / 1e8
    )
    return {
        "max_control_q_m3s": peak,
        "max_q_safe_ratio": peak / safe_q,
        "minimum_safety_margin_m3s": safe_q - peak,
        "exceedance_probability_any": probability,
        "tail_peak_ratio_cvar95": RiskBudgetAllocator.compute_cvar(
            scenario_peak / safe_q, 0.95
        ),
        "expected_forced_spill_1e8m3": expected_forced,
        "risk_activated": bool(probability > 0.0),
    }


def summarize_activation(rows: pd.DataFrame) -> dict:
    """Summarize the first activating multiplier for every scanned event."""
    if rows.empty:
        raise ValueError("cannot summarize an empty activation scan")
    required = {"event_id", "stress_factor", "risk_activated"}
    missing = required - set(rows.columns)
    if missing:
        raise ValueError(f"activation rows are missing columns: {sorted(missing)}")

    activated = rows["risk_activated"]
    if activated.dtype != bool:
        activated = activated.astype(str).str.lower().isin({"true", "1", "yes"})
    normalized = rows.assign(
        stress_factor=pd.to_numeric(rows["stress_factor"], errors="raise"),
        risk_activated=activated,
    )
    first_by_event: dict[str, float | None] = {}
    for event_id, group in normalized.groupby("event_id", sort=True):
        factors = group.loc[group["risk_activated"], "stress_factor"]
        first_by_event[str(event_id)] = None if factors.empty else float(factors.min())
    activated_factors = [value for value in first_by_event.values() if value is not None]
    return {
        "events_scanned": len(first_by_event),
        "events_activated": len(activated_factors),
        "lowest_activation_factor_any_event": (
            None if not activated_factors else float(min(activated_factors))
        ),
        "first_activation_factor_by_event": first_by_event,
        "all_events_activate_within_scan": len(activated_factors) == len(first_by_event),
    }


def _write_progress(
    output: Path,
    completed: int,
    total: int,
    *,
    event_id: str,
    stress_factor: float,
    elapsed_seconds: float,
    message: str,
) -> None:
    timestamp = pd.Timestamp.now().isoformat(timespec="seconds")
    percent = 100.0 * completed / max(total, 1)
    row = {
        "timestamp": timestamp,
        "completed": completed,
        "total": total,
        "percent": f"{percent:.2f}",
        "event_id": event_id,
        "stress_factor": stress_factor,
        "elapsed_seconds": f"{elapsed_seconds:.2f}",
        "message": message,
    }
    log_path = output / "progress_log.csv"
    exists = log_path.exists()
    with log_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=row)
        if not exists:
            writer.writeheader()
        writer.writerow(row)
        handle.flush()
    print(
        f"[{timestamp}] preflight {completed}/{total} ({percent:.1f}%) "
        f"event={event_id} stress={stress_factor:g} elapsed={elapsed_seconds:.2f}s "
        f"{message}",
        flush=True,
    )


def run_scan(
    data_dir: Path,
    output: Path,
    *,
    event_ids: list[str] | None,
    stress_factors: list[float],
    scenarios: int,
    post_event_days: int,
) -> pd.DataFrame:
    if scenarios < 2:
        raise ValueError("--scenarios must be at least 2")
    if post_event_days < 0:
        raise ValueError("--post-event-days cannot be negative")
    if not stress_factors or any(value <= 0 for value in stress_factors):
        raise ValueError("all stress factors must be positive")

    forcing, events, calibration = load_inputs(data_dir)
    selected = select_events(events, None, event_ids)
    network = build_default_network()
    simulator = ReservoirSimulator(network, dt=24.0)
    initial = np.array([network.reservoirs[name].S_flood for name in NAMES])

    work_items = [
        (event, float(factor))
        for _, event in selected.iterrows()
        for factor in sorted(set(stress_factors))
    ]
    total = len(work_items)
    rows: list[dict] = []
    results_path = output / "risk_activation_results.csv"
    _write_progress(
        output, 0, total, event_id="-", stress_factor=0.0,
        elapsed_seconds=0.0, message="risk activation scan started",
    )

    for completed, (event, factor) in enumerate(work_items, start=1):
        started = time.perf_counter()
        duration = int(event.get("duration_days", 1))
        simulation_days = max(1, duration + post_event_days)
        profile = Profile(
            n_scen=scenarios,
            horizon=simulation_days,
            execute_steps=1,
            evaluations=1,
            population=1,
            mechanism_seeds=1,
            algorithm_seeds=1,
        )
        cube, metadata = build_event_cube(forcing, calibration, event, profile, factor)
        problem = make_problem(network, cube, initial, "none", metadata)
        schedule = rule_based_schedule(problem)
        result = simulator.simulate(initial, problem.inflow_scenarios, schedule)
        metrics = control_risk_metrics(
            result.control_Q_scen[0], result.forced_spill_scen,
            safe_q=SAFE_CONTROL_Q, dt_hours=problem.dt,
        )
        elapsed = time.perf_counter() - started
        row = {
            "event_id": str(event["event_id"]),
            "event_type": str(event.get("event_type", "")),
            "start": str(pd.Timestamp(event["start"]).date()),
            "end": str(pd.Timestamp(event["end"]).date()),
            "duration_days": duration,
            "stress_factor": factor,
            "forcing_type": metadata["forcing_type"],
            "scenario_count": scenarios,
            "simulation_days": simulation_days,
            **metrics,
            "elapsed_seconds": elapsed,
        }
        rows.append(row)
        pd.DataFrame(rows, columns=RESULT_FIELDS).to_csv(results_path, index=False)
        state = "ACTIVATED" if metrics["risk_activated"] else "inactive"
        _write_progress(
            output, completed, total, event_id=row["event_id"],
            stress_factor=factor, elapsed_seconds=elapsed,
            message=(f"{state}; max_Q/safe_Q={metrics['max_q_safe_ratio']:.3f}; "
                     f"P(any exceedance)={metrics['exceedance_probability_any']:.3f}"),
        )
    return pd.DataFrame(rows, columns=RESULT_FIELDS)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Scan labelled precipitation stresses for downstream-risk activation."
    )
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "data" / "publication_v10" / "risk_activation_preflight",
    )
    parser.add_argument("--event-ids", help="Comma-separated event ids; default scans all")
    parser.add_argument(
        "--stress-factors", default="1.0,1.5,2.0,3.0,4.0,5.0,6.0",
        help="Comma-separated positive precipitation multipliers",
    )
    parser.add_argument("--scenarios", type=int, default=100)
    parser.add_argument("--post-event-days", type=int, default=5)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    factors = parse_csv_values(args.stress_factors, float) or []
    event_ids = parse_csv_values(args.event_ids, str)
    rows = run_scan(
        args.data_dir, args.output, event_ids=event_ids,
        stress_factors=factors, scenarios=args.scenarios,
        post_event_days=args.post_event_days,
    )
    summary = summarize_activation(rows)
    summary.update({
        "safe_control_q_m3s": SAFE_CONTROL_Q,
        "stress_factors": sorted(set(factors)),
        "scenarios": args.scenarios,
        "post_event_days": args.post_event_days,
        "decision": (
            "RISK_ACTIVATED: proceed to mechanism redesign/verification"
            if summary["events_activated"]
            else "RISK_NOT_ACTIVATED: do not run formal optimization"
        ),
    })
    (args.output / "risk_activation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    manifest = {
        "script": str(Path(__file__).resolve()),
        "data_dir": str(args.data_dir.resolve()),
        "output": str(args.output.resolve()),
        "benchmark": "transparent rule-based schedule; not an official operating rule",
        "control_target_m3s": SAFE_CONTROL_Q,
        "simulation_timestep_hours": 24.0,
        "configuration": {
            "event_ids": event_ids or "all",
            "stress_factors": sorted(set(factors)),
            "scenarios": args.scenarios,
            "post_event_days": args.post_event_days,
        },
    }
    (args.output / "preflight_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
