"""Canonical four-layer experiment protocol for the Journal of Hydrology study.

Layers
------
1. Hydrological credibility: native daily IMERG forcing, incremental drainage
   areas, flood-limit initial storage, stable reach routing and explicit data
   provenance.
2. Normal events: observed IMERG forcing; zero exceedance is retained and is
   accompanied by pressure and margin diagnostics.
3. Risk stress tests: 1.5/2.0/3.0 precipitation multipliers are explicitly
   labelled synthetic stresses.
4. Mechanism and algorithm evidence: no/fixed/dynamic/full mechanisms first;
   algorithms use pooled reference fronts and common HV/IGD definitions.

The legacy ``run_formal_experiments_v8.py`` is preserved for provenance but
must not be used to generate publication tables.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from MOABC.core import (  # noqa: E402
    Config, ReservoirSchedulingProblem, common_reference_indicators, run,
)
from MOABC.data.gpm_pipeline import (  # noqa: E402
    PrecipitationScenarioModel, simulate_lumped_runoff_timestep,
)
from MOABC.risk import RiskBudgetAllocator, RiskBudgetConfig  # noqa: E402
from MOABC.simulation import ReservoirSimulator, build_default_network  # noqa: E402


NAMES = ("Wudongde", "Baihetan", "Xiluodu", "Xiangjiaba", "TGD")
# Publicly reported cumulative drainage areas are converted to local
# incremental areas before cascade simulation, preventing double counting.
CUMULATIVE_AREA_KM2 = np.array([406100.0, 430300.0, 454400.0, 458800.0, 1005500.0])
INCREMENTAL_AREA_KM2 = np.diff(np.r_[0.0, CUMULATIVE_AREA_KM2])
CONSEQUENCE_WEIGHT = np.array([1.0, 1.2, 1.5, 2.0, 3.0])
SAFE_CONTROL_Q = 56700.0


@dataclass(frozen=True)
class Profile:
    n_scen: int
    horizon: int
    execute_steps: int
    evaluations: int
    population: int
    mechanism_seeds: int
    algorithm_seeds: int


PROFILES = {
    "smoke": Profile(20, 5, 5, 160, 20, 1, 1),
    "screening_fast": Profile(50, 7, 3, 800, 40, 3, 5),
    "screening": Profile(100, 10, 5, 4000, 60, 5, 10),
    "publication": Profile(200, 15, 10, 20000, 100, 20, 30),
}

STRATEGIES = {
    "no_budget": dict(risk_mode="none", guided=False, adaptive=False, warm_start=False),
    "fixed_budget": dict(risk_mode="fixed", guided=False, adaptive=False, warm_start=False),
    "dynamic_budget": dict(risk_mode="dynamic", guided=False, adaptive=False, warm_start=False),
    "full_method": dict(risk_mode="dynamic", guided=True, adaptive=True, warm_start=True),
}
ALGORITHMS = ("MOABC", "NSGA-II", "NSGA-III", "MOEA/D", "MOPSO", "SPEA2")


PROGRESS_FIELDS = (
    "timestamp", "stage", "phase", "completed", "total", "percent",
    "event_id", "stress_factor", "strategy", "algorithm", "seed_index",
    "elapsed_seconds", "message",
)


def init_progress_log(output: Path, resume: bool = False) -> Path:
    path = output / "progress_log.csv"
    if resume and path.exists():
        return path
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=PROGRESS_FIELDS)
        writer.writeheader()
    return path


def write_progress(
    output: Path, stage: str, phase: str, completed: int, total: int,
    *, event_id: object = "", stress_factor: object = "", strategy: str = "",
    algorithm: str = "", seed_index: object = "", elapsed_seconds: float = 0.0,
    message: str = "",
) -> None:
    total = max(int(total), 1)
    completed = int(completed)
    percent = completed / total * 100.0
    row = {
        "timestamp": pd.Timestamp.now().isoformat(timespec="seconds"),
        "stage": stage,
        "phase": phase,
        "completed": completed,
        "total": total,
        "percent": f"{percent:.2f}",
        "event_id": event_id,
        "stress_factor": stress_factor,
        "strategy": strategy,
        "algorithm": algorithm,
        "seed_index": seed_index,
        "elapsed_seconds": f"{elapsed_seconds:.2f}",
        "message": message,
    }
    path = output / "progress_log.csv"
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=PROGRESS_FIELDS)
        writer.writerow(row)
        handle.flush()
    print(
        f"[{row['timestamp']}] {stage}/{phase} "
        f"{completed}/{total} ({percent:.1f}%) "
        f"event={event_id} stress={stress_factor} "
        f"strategy={strategy or '-'} algorithm={algorithm or '-'} "
        f"seed={seed_index} elapsed={elapsed_seconds:.1f}s {message}",
        flush=True,
    )


def parse_csv_values(text: str | None, cast=str) -> list | None:
    if text is None or text.strip() == "":
        return None
    return [cast(item.strip()) for item in text.split(",") if item.strip()]


def parse_seed_indices(text: str | None, default_count: int) -> list[int]:
    if text is None or text.strip() == "":
        return list(range(default_count))
    values: list[int] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start, end = [int(x.strip()) for x in part.split("-", 1)]
            if end < start:
                raise ValueError(f"Invalid seed range: {part}")
            values.extend(range(start, end + 1))
        else:
            values.append(int(part))
    return sorted(set(values))


def select_events(events: pd.DataFrame, limit_events: int | None,
                  event_ids: list[str] | None) -> pd.DataFrame:
    selected = events.head(limit_events or len(events)).copy()
    if event_ids is not None:
        selected = selected[selected["event_id"].astype(str).isin(event_ids)].copy()
    if selected.empty:
        raise ValueError("No events selected. Check --event-ids and --limit-events.")
    return selected


def stable_seed(*parts: object) -> int:
    return zlib.crc32("|".join(map(str, parts)).encode("utf-8")) & 0x7FFFFFFF


def load_inputs(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    forcing_path = data_dir / "gpm_daily_precipitation.csv"
    if not forcing_path.exists():
        raise FileNotFoundError(
            f"{forcing_path} is required. Native daily IMERG values must be used "
            "without duplication into sub-daily steps."
        )
    forcing = pd.read_csv(forcing_path, parse_dates=["date"])
    forcing["time"] = forcing["date"]
    required = {"date", "window", "precip_mm"}
    if not required.issubset(forcing.columns):
        raise ValueError(f"Daily forcing is missing columns: {sorted(required - set(forcing.columns))}")
    duplicated = forcing.duplicated(["time", "window"])
    if duplicated.any() or forcing["precip_mm"].isna().any():
        raise ValueError("Daily forcing contains duplicate keys or missing precipitation")
    event_path = data_dir / "publication_events_v3.csv"
    if not event_path.exists():
        raise FileNotFoundError(
            f"{event_path} is required. Run scripts/build_publication_event_catalogue.py; "
            "the legacy four-event catalogue is not publication-ready."
        )
    events = pd.read_csv(event_path, parse_dates=["start", "end"])
    with open(data_dir / "calibrated_params_v2.json", encoding="utf-8") as handle:
        calibration = json.load(handle)
    return forcing.sort_values(["time", "window"]), events, calibration


def fit_scenario_model(forcing: pd.DataFrame, event_start: pd.Timestamp) -> PrecipitationScenarioModel:
    # Strictly antecedent records avoid leakage.  2019 is the intended fitting
    # year for 2020+ tests; if more antecedent data exist they are also used.
    training = forcing[forcing["time"] < event_start].copy()
    if len(training["time"].unique()) < 40:
        raise ValueError(f"Insufficient antecedent daily data before {event_start}")
    return PrecipitationScenarioModel.fit(training, NAMES)


def forcing_matrix(forcing: pd.DataFrame, start: pd.Timestamp, steps: int) -> np.ndarray:
    index = pd.date_range(start.normalize(), periods=steps, freq="D")
    frame = (forcing[forcing["time"].isin(index)]
             .pivot(index="time", columns="window", values="precip_mm")
             .reindex(index=index, columns=NAMES))
    if frame.isna().any().any():
        missing = int(frame.isna().sum().sum())
        raise ValueError(f"Event forcing is incomplete at {start}: {missing} cells missing")
    return frame.to_numpy(dtype=float).T


def precipitation_to_incremental_inflow(
    precipitation: np.ndarray, calibration: dict, antecedent: np.ndarray | None = None,
) -> np.ndarray:
    n_res, steps, n_scen = precipitation.shape
    inflow = np.zeros_like(precipitation)
    for k, name in enumerate(NAMES):
        params = calibration[name]
        initial_q = 0.0 if antecedent is None else float(antecedent[k])
        for s in range(n_scen):
            inflow[k, :, s] = simulate_lumped_runoff_timestep(
                precipitation[k, :, s], float(params["runoff_coeff"]),
                float(params["recession"]), INCREMENTAL_AREA_KM2[k], 24.0, initial_q,
            )
    return inflow


def build_event_cube(
    forcing: pd.DataFrame, calibration: dict, event: pd.Series,
    profile: Profile, stress_factor: float,
) -> tuple[np.ndarray, dict]:
    start = pd.Timestamp(event["start"]).normalize()
    total_steps = profile.horizon + profile.execute_steps - 1
    base = forcing_matrix(forcing, start, total_steps) * stress_factor
    model = fit_scenario_model(forcing, start)
    scenario_seed = stable_seed(event["event_id"], stress_factor, "precipitation")
    precipitation = model.generate(base, profile.n_scen, scenario_seed)

    # Thirty antecedent days initialize the linear runoff response.  They are
    # observed forcing only and are never scored as part of the event.
    antecedent_start = start - pd.Timedelta(days=30)
    antecedent_steps = 30
    antecedent_base = forcing_matrix(forcing, antecedent_start, antecedent_steps)
    antecedent_q = np.zeros(len(NAMES))
    for k, name in enumerate(NAMES):
        p = calibration[name]
        antecedent_q[k] = simulate_lumped_runoff_timestep(
            antecedent_base[k], float(p["runoff_coeff"]), float(p["recession"]),
            INCREMENTAL_AREA_KM2[k], 24.0,
        )[-1]
    inflow = precipitation_to_incremental_inflow(precipitation, calibration, antecedent_q)
    metadata = {
        "event_id": str(event["event_id"]), "start": str(start.date()),
        "stress_factor": stress_factor,
        "forcing_type": "historical_forcing" if stress_factor == 1.0 else "synthetic_stress",
        "scenario_seed": scenario_seed, "scenario_provenance": model.provenance,
        "realized_member": 0,
        "forcing_support": "rectangular forcing windows (not sub-basins)",
        "incremental_area_km2": dict(zip(NAMES, INCREMENTAL_AREA_KM2.tolist())),
    }
    return inflow, metadata


def risk_budget(inflow: np.ndarray, mode: str) -> np.ndarray | None:
    if mode == "none":
        return None
    n_res, horizon, _ = inflow.shape
    config = RiskBudgetConfig(scope="per_time", epsilon_sys=0.05, epsilon_min=1e-4)
    if mode == "fixed":
        return np.full((n_res, horizon), config.epsilon_sys / n_res)
    mean = inflow.mean(axis=2)
    spread = inflow.std(axis=2, ddof=1)
    allocator = RiskBudgetAllocator(config)
    continuity = allocator.compute_continuity(spread, window=3)
    return allocator.allocate(mean, spread, continuity=continuity,
                              consequence=CONSEQUENCE_WEIGHT)


def make_problem(network, inflow: np.ndarray, storage: np.ndarray, mode: str,
                 metadata: dict) -> ReservoirSchedulingProblem:
    n_res, horizon, n_scen = inflow.shape
    bounds = np.zeros((n_res, horizon, 2))
    for k, name in enumerate(NAMES):
        p = network.reservoirs[name]
        bounds[k, :, 0], bounds[k, :, 1] = p.min_release, p.max_release
    budget = risk_budget(inflow, mode)
    mean_local = inflow.mean(axis=2)
    release_reference = np.cumsum(mean_local, axis=0)
    release_reference = np.clip(release_reference, bounds[:, :, 0], bounds[:, :, 1])
    return ReservoirSchedulingProblem(
        n_res=n_res, T=horizon, dt=24.0, n_obj=3, n_scen=n_scen,
        bounds=bounds, initial_storage=storage, inflow_scenarios=inflow,
        safe_Q=np.array([SAFE_CONTROL_Q]),
        target_storage=np.array([network.reservoirs[n].S_flood for n in NAMES]),
        risk_budget=budget, release_reference=release_reference,
        risk_mode=mode, forcing_type=metadata["forcing_type"],
        stress_factor=float(metadata["stress_factor"]), event_id=metadata["event_id"],
        name=f"{metadata['event_id']}_{metadata['forcing_type']}_{mode}",
    )


def make_evaluate_fn(simulator: ReservoirSimulator):
    max_release = np.array([simulator.network.reservoirs[n].max_release for n in NAMES])

    def evaluate(problem: ReservoirSchedulingProblem, x: np.ndarray):
        plan = problem.decode(x)
        result = simulator.simulate(problem.initial_storage, problem.inflow_scenarios, plan)
        q = result.control_Q_scen[0]
        loss = np.maximum(q - problem.safe_Q[0], 0.0) / problem.safe_Q[0]
        scenario_loss = loss.mean(axis=0)
        f1 = RiskBudgetAllocator.compute_cvar(scenario_loss, problem.alpha)

        forced_volume = result.forced_spill_scen.sum(axis=(0, 1)) * problem.dt * 3600.0 / 1e8
        terminal_deficit = np.maximum(
            problem.target_storage[:, None] - result.storage_scen[:, -1, :], 0.0
        ).sum(axis=0)
        f2 = float(np.mean(forced_volume + terminal_deficit))
        normalized_ramp = np.abs(np.diff(plan, axis=1, prepend=plan[:, :1])) / max_release[:, None]
        f3 = float(normalized_ramp.mean())

        chance_violation = 0.0
        if problem.risk_budget is not None:
            probability = np.mean(
                result.release_scen > max_release[:, None, None], axis=2
            )
            chance_violation = float(np.maximum(probability - problem.risk_budget, 0.0).mean())
            f1 += 10.0 * chance_violation
        feasible = bool(result.feasible and chance_violation <= 1e-12)
        result.violations["chance_violation_mean"] = chance_violation
        return np.array([f1, f2, f3]), feasible, result

    return evaluate


def _wrap_evaluate_with_progress(base_eval_fn, total_evals, label, log_path=None, progress_fn=None):
    """Wrap an evaluate_fn so that every ``log_interval`` evaluations a progress
    line is printed and appended to ``log_path``.

    This lets the user watch the optimizer grind through 4 000 evaluations
    instead of staring at a frozen terminal for 7 minutes.
    """
    state = {"count": 0}
    interval = 10  # log every 10 evaluations

    def wrapped(problem, x):
        result = base_eval_fn(problem, x)
        state["count"] += 1
        n = state["count"]
        if n % interval == 0 or n == total_evals:
            ts = pd.Timestamp.now().strftime("%H:%M:%S")
            pct = n / total_evals * 100.0
            msg = f"[{ts}] {label}  eval {n}/{total_evals} ({pct:.1f}%)\n"
            print(msg, end="", flush=True)
            if log_path is not None:
                with open(log_path, "a", encoding="utf-8") as fh:
                    fh.write(msg)
                    fh.flush()
            if progress_fn is not None:
                progress_fn("eval_progress", count=n, total=total_evals,
                            percent=pct, message=msg.strip())
        return result

    return wrapped


def select_compromise(solutions: list[dict]) -> dict:
    if not solutions:
        raise ValueError("empty solution archive")
    f = np.asarray([s["f"] for s in solutions], dtype=float)
    lo, hi = f.min(axis=0), f.max(axis=0)
    score = ((f - lo) / np.maximum(hi - lo, 1e-12)).sum(axis=1)
    return solutions[int(np.argmin(score))]


def schedule_diagnostics(problem, simulator, schedule, benchmark_peak=None) -> dict:
    result = simulator.simulate(problem.initial_storage, problem.inflow_scenarios, schedule)
    q = result.control_Q_scen[0]
    peak = float(q.max())
    scenario_peak = q.max(axis=0)
    forced = float(np.mean(result.forced_spill_scen.sum(axis=(0, 1))) * 24 * 3600 / 1e8)
    return {
        "max_control_q_m3s": peak,
        "max_q_safe_ratio": peak / SAFE_CONTROL_Q,
        "minimum_safety_margin_m3s": SAFE_CONTROL_Q - peak,
        "exceedance_probability_any": float(np.mean(np.any(q > SAFE_CONTROL_Q, axis=0))),
        "tail_peak_ratio_cvar95": RiskBudgetAllocator.compute_cvar(
            scenario_peak / SAFE_CONTROL_Q, 0.95
        ),
        "expected_forced_spill_1e8m3": forced,
        "peak_reduction_pct": None if not benchmark_peak else (benchmark_peak - peak) / benchmark_peak * 100.0,
    }


def rule_based_schedule(problem) -> np.ndarray:
    """Transparent benchmark; it is not claimed to reproduce official rules."""
    reference = problem.release_reference.copy()
    # Maintain flood-limit storage in expectation and smooth abrupt releases.
    for k in range(problem.n_res):
        for t in range(1, problem.T):
            reference[k, t] = 0.65 * reference[k, t - 1] + 0.35 * reference[k, t]
    return np.clip(reference, problem.bounds[:, :, 0], problem.bounds[:, :, 1])


def run_open_loop(problem, simulator, method: str, seed: int, cfg: Config) -> dict:
    result = run(problem, method, make_evaluate_fn(simulator), seed=seed, cfg=cfg)
    selected = select_compromise(result["solutions"])
    schedule = problem.decode(np.asarray(selected["x"], dtype=float))
    return {"result": result, "schedule": schedule, "selected_f": selected["f"]}


def run_rolling_strategy(network, cube, metadata, strategy_name, profile, seed,
                         progress_callback=None, output_dir=None):
    settings = STRATEGIES[strategy_name]
    simulator = ReservoirSimulator(network, dt=24.0)
    initial = np.array([network.reservoirs[n].S_flood for n in NAMES])
    current = initial.copy()
    executed = []
    warm_x = None
    solver_seconds = 0.0
    for origin in range(profile.execute_steps):
        if progress_callback is not None:
            progress_callback(
                "origin_start", origin=origin + 1,
                message=f"rolling origin {origin + 1}/{profile.execute_steps} started",
            )
        window = cube[:, origin:origin + profile.horizon, :]
        problem = make_problem(network, window, current, settings["risk_mode"], metadata)
        cfg = Config(
            evaluations=profile.evaluations, population=profile.population,
            archive_size=max(100, profile.population * 2), limit=max(30, profile.population // 2),
            guided=settings["guided"], adaptive=settings["adaptive"],
            feasibility_first=True, warm_start=settings["warm_start"],
        )

        # Wrap evaluate_fn so the user sees per-evaluation progress instead of
        # a multi-minute silence during each rolling-origin solve.
        eval_label = (f"{metadata['event_id']} σ={metadata['stress_factor']} "
                      f"{strategy_name} origin={origin + 1}/{profile.execute_steps}")
        log_file = output_dir / "eval_progress.log" if output_dir else None
        wrapped_eval = _wrap_evaluate_with_progress(
            make_evaluate_fn(simulator), cfg.evaluations, eval_label,
            log_path=log_file, progress_fn=progress_callback,
        )

        started = time.perf_counter()
        solved = run(problem, "MOABC", wrapped_eval,
                     seed=seed + origin, cfg=cfg, warm_x=warm_x)
        origin_seconds = time.perf_counter() - started
        solver_seconds += origin_seconds
        chosen = select_compromise(solved["solutions"])
        plan = problem.decode(np.asarray(chosen["x"], dtype=float))
        executed.append(plan[:, 0])
        warm_x = problem.encode(np.concatenate([plan[:, 1:], plan[:, -1:]], axis=1))
        # Re-simulate the executed prefix from the original state.  This keeps
        # Muskingum memory physically continuous across decision origins.
        prefix_plan = np.stack(executed, axis=1)
        prefix_result = simulator.simulate(initial, cube[:, :origin + 1, :], prefix_plan)
        # Retrospective rolling emulation: member 0 is the unperturbed
        # historical forcing and is treated as the realized observation.
        current = prefix_result.storage_scen[:, -1, 0].copy()
        if progress_callback is not None:
            progress_callback(
                "origin_done", origin=origin + 1, elapsed_seconds=origin_seconds,
                message=f"rolling origin {origin + 1}/{profile.execute_steps} solved "
                        f"({cfg.evaluations} evals in {origin_seconds:.1f}s)",
            )

    schedule = np.stack(executed, axis=1)
    evaluation_problem = make_problem(
        network, cube[:, :profile.execute_steps, :], initial,
        settings["risk_mode"], metadata,
    )
    benchmark = rule_based_schedule(evaluation_problem)
    benchmark_peak = simulator.simulate(initial, evaluation_problem.inflow_scenarios, benchmark).control_Q_scen.max()
    diagnostics = schedule_diagnostics(evaluation_problem, simulator, schedule, benchmark_peak)
    f, feasible, _ = make_evaluate_fn(simulator)(evaluation_problem, evaluation_problem.encode(schedule))
    return {
        "event_id": metadata["event_id"], "stress_factor": metadata["stress_factor"],
        "forcing_type": metadata["forcing_type"], "strategy": strategy_name,
        "seed": seed, "f1": float(f[0]), "f2": float(f[1]), "f3": float(f[2]),
        "feasible": feasible, "solver_seconds": solver_seconds,
        **diagnostics, "schedule": schedule,
    }


def run_mechanisms(
    forcing, events, calibration, profile, output, limit_events,
    event_ids=None, stress_factors=None, strategies=None, seed_indices=None,
    resume=False,
):
    network = build_default_network()
    results_path = output / "mechanism_results.csv"
    if resume and results_path.exists():
        rows = pd.read_csv(results_path).to_dict("records")
    else:
        rows = []
    selected_events = select_events(events, limit_events, event_ids)
    factors = stress_factors or [1.0, 1.5, 2.0, 3.0]
    selected_strategies = strategies or list(STRATEGIES)
    unknown = sorted(set(selected_strategies) - set(STRATEGIES))
    if unknown:
        raise ValueError(f"Unknown strategies: {unknown}. Choose from {list(STRATEGIES)}")
    seeds = seed_indices if seed_indices is not None else list(range(profile.mechanism_seeds))
    work_items = [
        (event, factor, strategy, seed_index)
        for _, event in selected_events.iterrows()
        for factor in factors
        for strategy in selected_strategies
        for seed_index in seeds
    ]
    total = len(work_items)
    completed = 0
    if resume:
        completed = sum(
            (output / f"mechanism_{item[0]['event_id']}_{item[1]}_{item[2]}_{item[3]}.npz").exists()
            for item in work_items
        )
    write_progress(output, "mechanisms", "start", completed, total,
                   message="mechanism experiment started")
    cube_cache: dict[tuple[str, float], tuple[np.ndarray, dict]] = {}
    for event, factor, strategy, seed_index in work_items:
        artifact = output / f"mechanism_{event['event_id']}_{factor}_{strategy}_{seed_index}.npz"
        if resume and artifact.exists():
            write_progress(
                output, "mechanisms", "skip", completed, total,
                event_id=event["event_id"], stress_factor=factor,
                strategy=strategy, seed_index=seed_index,
                message="existing mechanism artifact skipped",
            )
            continue
        started = time.perf_counter()
        cache_key = (str(event["event_id"]), float(factor))
        if cache_key not in cube_cache:
            cube_cache[cache_key] = build_event_cube(forcing, calibration, event, profile, factor)
        cube, metadata = cube_cache[cache_key]
        seed = stable_seed(event["event_id"], factor, strategy, seed_index)
        write_progress(
            output, "mechanisms", "record_start", completed, total,
            event_id=event["event_id"], stress_factor=factor,
            strategy=strategy, seed_index=seed_index,
            message="mechanism record started",
        )

        def origin_progress(phase, origin=0, elapsed_seconds=0.0, message="", **kwargs):
            # eval_progress phases are printed to stdout by the wrapper itself;
            # only structured phases go to the progress log.
            if phase == "eval_progress":
                return
            write_progress(
                output, "mechanisms", phase, completed, total,
                event_id=event["event_id"], stress_factor=factor,
                strategy=strategy, seed_index=seed_index,
                elapsed_seconds=elapsed_seconds, message=message,
            )

        record = run_rolling_strategy(
            network, cube, metadata, strategy, profile, seed,
            progress_callback=origin_progress,
            output_dir=output,
        )
        schedule = record.pop("schedule")
        np.savez_compressed(artifact, release=schedule)
        rows.append(record)
        pd.DataFrame(rows).to_csv(results_path, index=False)
        completed += 1
        write_progress(
            output, "mechanisms", "record", completed, total,
            event_id=event["event_id"], stress_factor=factor,
            strategy=strategy, seed_index=seed_index,
            elapsed_seconds=time.perf_counter() - started,
            message="mechanism result saved",
        )
    return pd.DataFrame(rows)


def run_algorithms(
    forcing, events, calibration, profile, output, limit_events, names,
    event_ids=None, stress_factors=None, seed_indices=None,
):
    network = build_default_network()
    simulator = ReservoirSimulator(network, dt=24.0)
    run_records = []
    selected_events = select_events(events, limit_events, event_ids)
    factors = stress_factors or [1.0, 3.0]
    seeds = seed_indices if seed_indices is not None else list(range(profile.algorithm_seeds))
    total = len(selected_events) * len(factors) * len(seeds) * len(names)
    completed = 0
    write_progress(output, "algorithms", "start", completed, total,
                   message="algorithm experiment started")
    for _, event in selected_events.iterrows():
        # Algorithm convergence is assessed on normal forcing and the labelled
        # 3x stress.  The latter activates the downstream-risk objective in the
        # pre-run pressure audit; 1.5x and 2x remain mechanism-layer gradients.
        for factor in factors:
            group = []
            cube, metadata = build_event_cube(forcing, calibration, event, profile, factor)
            window = cube[:, :profile.horizon, :]
            initial = np.array([network.reservoirs[n].S_flood for n in NAMES])
            problem = make_problem(network, window, initial, "dynamic", metadata)
            cfg = Config(evaluations=profile.evaluations, population=profile.population,
                         archive_size=max(100, profile.population * 2), limit=max(30, profile.population // 2))
            for seed_index in seeds:
                common_seed = stable_seed(event["event_id"], factor, seed_index, "algorithm")
                for method in names:
                    started = time.perf_counter()
                    algo_label = (f"{metadata['event_id']} σ={factor} "
                                  f"{method} seed={seed_index}")
                    wrapped_eval = _wrap_evaluate_with_progress(
                        make_evaluate_fn(simulator), cfg.evaluations, algo_label,
                        log_path=output / "eval_progress.log",
                    )
                    solved = run(problem, method, wrapped_eval, seed=common_seed, cfg=cfg)
                    front = np.asarray(solved["front"], dtype=float)
                    group.append((metadata, method, seed_index, solved, front, problem))
                    completed += 1
                    write_progress(
                        output, "algorithms", "solve", completed, total,
                        event_id=event["event_id"], stress_factor=factor,
                        algorithm=method, seed_index=seed_index,
                        elapsed_seconds=time.perf_counter() - started,
                        message="algorithm solve completed",
                    )

            event_id = metadata["event_id"]
            metrics, reference, ideal, nadir = common_reference_indicators([r[4] for r in group])
            np.savez_compressed(output / f"reference_{event_id}_{factor}.npz",
                                front=reference, ideal=ideal, nadir=nadir,
                                hv_reference=np.array([1.1] * 3))
            for item, metric in zip(group, metrics):
                metadata_i, method, seed_index, solved, front, problem_i = item
                selected = select_compromise(solved["solutions"])
                schedule = problem_i.decode(np.asarray(selected["x"], dtype=float))
                diag = schedule_diagnostics(problem_i, simulator, schedule)
                artifact = output / f"algorithm_{event_id}_{factor}_{method.replace('/', '')}_{seed_index}.npz"
                np.savez_compressed(artifact, front=front, release=schedule,
                                    selected_f=np.asarray(selected["f"]),
                                    evaluations=np.array([solved["evaluations"]]))
                run_records.append({
                    "event_id": event_id, "stress_factor": factor,
                    "forcing_type": metadata_i["forcing_type"], "algorithm": method,
                    "seed_index": seed_index, "evaluations": solved["evaluations"],
                    "seconds": solved["seconds"], "hv_common": metric["hv"],
                    "igd_common": metric["igd"], "front_size": len(front),
                    **diag,
                })
            pd.DataFrame(run_records).to_csv(output / "algorithm_results.csv", index=False)
    result = pd.DataFrame(run_records)
    result.to_csv(output / "algorithm_results.csv", index=False)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=PROFILES, default="smoke")
    parser.add_argument("--stage", choices=("mechanisms", "algorithms", "all"), default="all")
    parser.add_argument("--limit-events", type=int)
    parser.add_argument("--algorithms", default=",".join(ALGORITHMS))
    parser.add_argument("--event-ids", help="Comma-separated event ids, e.g. P01,P02")
    parser.add_argument("--stress-factors", help="Comma-separated stress factors, e.g. 1.0,3.0")
    parser.add_argument("--strategies", help="Comma-separated mechanism strategies")
    parser.add_argument("--seed-indices", help="Seed list/range, e.g. 0,2,4 or 0-4")
    parser.add_argument("--resume", action="store_true",
                        help="Append logs/results and skip existing mechanism artifacts")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "publication_v10")
    args = parser.parse_args()
    profile = PROFILES[args.profile]
    args.output.mkdir(parents=True, exist_ok=True)
    init_progress_log(args.output, resume=args.resume)
    forcing, events, calibration = load_inputs(args.data_dir)
    event_ids = parse_csv_values(args.event_ids, str)
    stress_factors = parse_csv_values(args.stress_factors, float)
    strategies = parse_csv_values(args.strategies, str)
    mechanism_seed_indices = None
    algorithm_seed_indices = None
    if args.seed_indices:
        mechanism_seed_indices = parse_seed_indices(args.seed_indices, profile.mechanism_seeds)
        algorithm_seed_indices = parse_seed_indices(args.seed_indices, profile.algorithm_seeds)

    manifest = {
        "runner": str(Path(__file__).resolve()), "profile": args.profile,
        "profile_parameters": asdict(profile), "stages": args.stage,
        "algorithms": args.algorithms.split(","), "event_count_available": len(events),
        "normal_event_definition": "historical IMERG forcing",
        "stress_definition": "synthetic precipitation multiplier; not a historical event",
        "publication_ready": bool(args.profile == "publication" and len(events) >= 8),
        "legacy_v8_results_accepted": False,
        "temporal_resolution": "24 h (native GPM_3IMERGDF daily product)",
        "data_usage": {
            "GPM_3IMERGDF": "primary precipitation forcing; raw-to-window values audited",
            "CDR2": "sparse reconstructed-flow parameter/reference evidence; not called gauge observation",
            "reservoir_parameters": "storage/release constraints and piecewise public characteristic points",
            "CAMELS_CN": "not used in formal optimization because available basins do not represent the cascade",
        },
        "spatial_support": "rectangular precipitation forcing windows, not delineated sub-basins",
        "control_target_interpretation": "configurable downstream flood-control target, not observed discharge",
        "incremental_area_km2": dict(zip(NAMES, INCREMENTAL_AREA_KM2.tolist())),
    }
    (args.output / "experiment_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if args.stage in ("mechanisms", "all"):
        run_mechanisms(
            forcing, events, calibration, profile, args.output, args.limit_events,
            event_ids=event_ids, stress_factors=stress_factors,
            strategies=strategies, seed_indices=mechanism_seed_indices, resume=args.resume,
        )
    if args.stage in ("algorithms", "all"):
        run_algorithms(forcing, events, calibration, profile, args.output,
                       args.limit_events, tuple(args.algorithms.split(",")),
                       event_ids=event_ids, stress_factors=stress_factors,
                       seed_indices=algorithm_seed_indices)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
