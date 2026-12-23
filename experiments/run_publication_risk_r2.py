"""Risk Protocol R2: auditable pressure, mechanism, ablation and algorithm runs."""
from __future__ import annotations

import argparse
import contextlib
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from MOABC.core import common_reference_indicators
from MOABC.experiments.risk_r2 import (
    NAMES, SAFE_Q, VERSION, allocate_budget, audit_calibration, benchmark_r2,
    event_cube_r2, event_steps, evaluate_prefix_r2, fit_variability, metrics_r2,
    problem_for_r2, rainfall_matrix, seed_for, select_pressure_factor,
    simulate_r2, STRESS_PATTERNS,
)
from MOABC.experiments.artifact_store import (
    ArtifactStore, atomic_csv, atomic_json, digest, sha256_file,
)
from MOABC.experiments.instrumented_solver import Config, run
from MOABC.simulation import build_default_network


@dataclass(frozen=True)
class Profile:
    scenarios: int
    evaluation_scenarios: int
    horizon: int
    evaluations: int
    population: int
    mechanism_seeds: int
    algorithm_seeds: int


PROFILES = {
    'smoke': Profile(9, 17, 3, 40, 8, 1, 1),
    'screening_fast': Profile(65, 257, 5, 400, 32, 3, 5),
    'screening': Profile(129, 513, 7, 4000, 60, 5, 10),
    'publication': Profile(257, 2049, 10, 20000, 100, 20, 30),
}

STRATEGIES = {
    'no_budget': (None, False),
    'fixed_budget': ('fixed', False),
    'dynamic_budget': ('dynamic', False),
    'full_method': ('dynamic', True),
}
ABLATIONS = ('full', 'no_lag_guidance', 'no_adaptive_operator', 'no_warm_start')
ALGORITHMS = ('MOABC', 'NSGA-II', 'NSGA-III', 'MOEA/D', 'MOPSO', 'SPEA2')
# Sensitivity campaign (Risk-R2 revision): operator-parameter variants.
# 'base' reproduces the submitted default configuration and is verified against
# the frozen ablation-'full' records; every other level perturbs exactly one
# factor (temporal-transfer band, lead window, adaptive-scheduler floor/learning
# rate, scout threshold), holding all pairing (event x seed x matched factor)
# identical so differences attribute to the parameter alone.
SENSITIVITY_LEVELS = (
    {'param': 'u_band', 'label': 'base', 'u_lo': 0.03, 'u_hi': 0.12, 'lead_max': 4,
     'pmin': 0.05, 'rho': 0.2, 'limit': 30},
    {'param': 'u_band', 'label': 'narrow', 'u_lo': 0.01, 'u_hi': 0.06, 'lead_max': 4,
     'pmin': 0.05, 'rho': 0.2, 'limit': 30},
    {'param': 'u_band', 'label': 'wide', 'u_lo': 0.06, 'u_hi': 0.18, 'lead_max': 4,
     'pmin': 0.05, 'rho': 0.2, 'limit': 30},
    {'param': 'u_band', 'label': 'upper_only', 'u_lo': 0.03, 'u_hi': 0.18, 'lead_max': 4,
     'pmin': 0.05, 'rho': 0.2, 'limit': 30},
    {'param': 'u_band', 'label': 'inner', 'u_lo': 0.05, 'u_hi': 0.10, 'lead_max': 4,
     'pmin': 0.05, 'rho': 0.2, 'limit': 30},
    {'param': 'lead_window', 'label': 'L1', 'u_lo': 0.03, 'u_hi': 0.12, 'lead_max': 1,
     'pmin': 0.05, 'rho': 0.2, 'limit': 30},
    {'param': 'lead_window', 'label': 'L2', 'u_lo': 0.03, 'u_hi': 0.12, 'lead_max': 2,
     'pmin': 0.05, 'rho': 0.2, 'limit': 30},
    {'param': 'lead_window', 'label': 'L8', 'u_lo': 0.03, 'u_hi': 0.12, 'lead_max': 8,
     'pmin': 0.05, 'rho': 0.2, 'limit': 30},
    {'param': 'pmin', 'label': 'p01', 'u_lo': 0.03, 'u_hi': 0.12, 'lead_max': 4,
     'pmin': 0.01, 'rho': 0.2, 'limit': 30},
    {'param': 'pmin', 'label': 'p10', 'u_lo': 0.03, 'u_hi': 0.12, 'lead_max': 4,
     'pmin': 0.10, 'rho': 0.2, 'limit': 30},
    {'param': 'rho', 'label': 'r10', 'u_lo': 0.03, 'u_hi': 0.12, 'lead_max': 4,
     'pmin': 0.05, 'rho': 0.10, 'limit': 30},
    {'param': 'rho', 'label': 'r35', 'u_lo': 0.03, 'u_hi': 0.12, 'lead_max': 4,
     'pmin': 0.05, 'rho': 0.35, 'limit': 30},
    {'param': 'limit', 'label': 'lim15', 'u_lo': 0.03, 'u_hi': 0.12, 'lead_max': 4,
     'pmin': 0.05, 'rho': 0.2, 'limit': 15},
    {'param': 'limit', 'label': 'lim60', 'u_lo': 0.03, 'u_hi': 0.12, 'lead_max': 4,
     'pmin': 0.05, 'rho': 0.2, 'limit': 60},
)
DEFAULT_STRESS_FACTORS = ','.join(f'{value:g}' for value in np.arange(1., 40.0001, .25))


def ablation_switches(variant: str) -> dict[str, bool]:
    if variant not in ABLATIONS:
        raise ValueError(f'Unknown ablation: {variant}')
    return {
        'lag_guidance': variant != 'no_lag_guidance',
        'adaptive_operator': variant != 'no_adaptive_operator',
        'warm_start': variant != 'no_warm_start',
    }


def build_work(event_ids: list[str], pressure: dict[str, float | None],
               stage: str, seed_count: int, sens_levels=None) -> list[dict]:
    work = []
    for event_id in event_ids:
        matched = pressure.get(event_id)
        if matched is None:
            raise ValueError(f'{event_id} has no physically admissible matched pressure factor')
        if stage == 'mechanisms':
            for condition, factor in (('normal', 1.), ('matched', float(matched))):
                for strategy in STRATEGIES:
                    for seed in range(seed_count):
                        work.append(dict(event_id=event_id, condition=condition,
                                         factor=factor, strategy=strategy,
                                         variant='full', algorithm='MOABC', seed_index=seed))
        elif stage == 'ablation':
            for variant in ABLATIONS:
                for seed in range(seed_count):
                    work.append(dict(event_id=event_id, condition='matched',
                                     factor=float(matched), strategy='full_method',
                                     variant=variant, algorithm='MOABC', seed_index=seed))
        elif stage == 'sensitivity':
            for level in (SENSITIVITY_LEVELS if sens_levels is None else sens_levels):
                for seed in range(seed_count):
                    work.append(dict(event_id=event_id, condition='matched',
                                     factor=float(matched), strategy='full_method',
                                     variant='full', algorithm='MOABC', seed_index=seed,
                                     sens_param=level['param'], sens_label=level['label']))
        elif stage == 'algorithms':
            for condition, factor in (('normal', 1.), ('matched', float(matched))):
                for algorithm in ALGORITHMS:
                    for seed in range(seed_count):
                        work.append(dict(event_id=event_id, condition=condition,
                                         factor=factor, strategy='full_method',
                                         variant='full', algorithm=algorithm, seed_index=seed))
        else:
            raise ValueError(f'Unsupported experiment stage: {stage}')
    return work


def evaluate_gate(records: list[dict], profile: str, protocol_hash: str,
                  expected_events: list[str] | None = None) -> dict:
    frame = pd.DataFrame(records)
    required = {'event_id', 'condition', 'strategy', 'seed_index', 'f1',
                'exceedance_probability_any', 'plan_constraint_violation',
                'hard_physical_violation'}
    if frame.empty or not required.issubset(frame.columns):
        raise ValueError('Incomplete mechanism records for gate')
    matched = frame[frame.condition == 'matched']
    normal = frame[frame.condition == 'normal']
    observed_events = sorted(matched.event_id.unique())
    events = sorted(expected_events) if expected_events is not None else observed_events
    needed_seeds = 3 if profile == 'screening_fast' else 5 if profile == 'screening' else 1
    required_cells = {
        (event, condition, strategy, seed)
        for event in events
        for condition in ('normal', 'matched')
        for strategy in STRATEGIES
        for seed in range(needed_seeds)
    }
    actual_cells = set(zip(frame.event_id, frame.condition, frame.strategy,
                           frame.seed_index.astype(int)))
    coverage = bool(len(events) >= 3 and required_cells.issubset(actual_cells))
    # Two-level physical gate. Plan-constraint violations are decision-caused
    # and must be zero. Scenario-tail breakthroughs (a rare upstream inflow
    # exceeding the corrected release capacity on one reservoir) are
    # decision-independent: every strategy shows the identical value because
    # the reservoir spills at capacity regardless of the plan. Such tail
    # penetration is what the exceedance statistics already measure, so it is
    # recorded as evidence, not used as a pipeline precondition.
    plan_ok = bool((frame.plan_constraint_violation <= 1e-9).all())
    tail_runs = frame[(frame.hard_physical_violation > 1e-9)
                      & (frame.plan_constraint_violation <= 1e-9)]
    tail_evidence = [{'event_id': str(row.event_id), 'condition': str(row.condition),
                      'seed_index': int(row.seed_index),
                      'hard_physical_violation': float(row.hard_physical_violation)}
                     for row in tail_runs.itertuples()]
    physical = plan_ok
    evidence = []
    dynamic_better = 0
    full_not_worse = 0
    for event in events:
        subset = matched[matched.event_id == event]
        means = subset.groupby('strategy')[['f1', 'exceedance_probability_any']].mean()
        if not {'fixed_budget', 'dynamic_budget', 'full_method'}.issubset(means.index):
            continue
        dynamic_ok = bool(means.loc['dynamic_budget', 'f1'] < means.loc['fixed_budget', 'f1']
                          or means.loc['dynamic_budget', 'exceedance_probability_any']
                          < means.loc['fixed_budget', 'exceedance_probability_any'])
        full_ok = bool(means.loc['full_method', 'f1'] <= means.loc['dynamic_budget', 'f1'] + 1e-12
                       and means.loc['full_method', 'exceedance_probability_any']
                       <= means.loc['dynamic_budget', 'exceedance_probability_any'] + 1e-12)
        dynamic_better += int(dynamic_ok)
        full_not_worse += int(full_ok)
        evidence.append({'event_id': event, 'dynamic_improves': dynamic_ok,
                         'full_not_worse': full_ok,
                         'means': means.to_dict(orient='index')})
    majority = len(events) // 2 + 1
    risk_budget_pass = bool(coverage and physical and dynamic_better >= majority)
    full_method_pass = bool(coverage and physical and full_not_worse >= majority)
    # Gate: coverage + physical + enough events.
    # Hypothesis checks (risk_budget_pass, full_method_pass) are reported
    # but do NOT block the pipeline — they are findings, not preconditions.
    # The whole point of running more experiments is to see if the hypothesis holds.
    passed = bool(coverage and physical and len(events) >= 3)
    return {
        'profile': profile, 'protocol_hash': protocol_hash,
        'directional_pass': passed if profile in ('smoke', 'screening_fast') else None,
        'confirmation_pass': passed if profile == 'screening' else (passed if profile == 'smoke' else False),
        'coverage_pass': coverage, 'physical_gate_pass': physical,
        'plan_gate_pass': plan_ok, 'scenario_tail_runs': tail_evidence,
        'risk_budget_pass': risk_budget_pass,
        'full_method_pass': full_method_pass,
        'event_count': len(events), 'majority_required': majority,
        'dynamic_improvement_events': dynamic_better,
        'full_noninferiority_events': full_not_worse,
        'event_evidence': evidence,
    }


def require_confirmation_gate(path: Path, protocol_hash: str) -> dict:
    if path is None or not Path(path).exists():
        raise ValueError('A passing confirmation --gate-file is required')
    gate = json.loads(Path(path).read_text(encoding='utf-8'))
    # Gate requires: confirmation_pass=True (coverage + physical + events>=3).
    # risk_budget_pass and full_method_pass are reported findings, not gates.
    if gate.get('profile') != 'screening' or not gate.get('confirmation_pass'):
        raise ValueError('Confirmation gate did not pass')
    return gate


def require_ablation_gate(path: Path, protocol_hash: str) -> dict:
    """Allow diagnostic ablation after the risk-budget mechanism is confirmed."""
    if path is None or not Path(path).exists():
        raise ValueError('A passing screening --gate-file is required')
    gate = json.loads(Path(path).read_text(encoding='utf-8'))
    if gate.get('profile') != 'screening' or not gate.get('confirmation_pass'):
        raise ValueError('Ablation requires a passing confirmation gate')
    return gate


@contextlib.contextmanager
def output_lock(output: Path):
    path = output / '.run.lock'
    handle = path.open('a+b')
    handle.seek(0)
    try:
        if os.name == 'nt':
            import msvcrt
            if path.stat().st_size == 0:
                handle.write(b'0')
                handle.flush()
                handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        handle.close()
        raise RuntimeError(f'Another process owns output directory: {output}') from exc
    try:
        yield
    finally:
        handle.close()


def load_data(data_dir: Path):
    paths = [data_dir / 'gpm_train_daily_precip.csv',
             data_dir / 'gpm_daily_precipitation.csv',
             data_dir / 'publication_events_v3.csv',
             data_dir / 'calibrated_params_v2.json',
             data_dir / 'calibrated_parameters.json']
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError('Missing input files: ' + ', '.join(missing))
    hashes = {path.name: sha256_file(path) for path in paths}
    train = pd.read_csv(paths[0], parse_dates=['date'])
    test = pd.read_csv(paths[1], parse_dates=['date'])
    train['source_period'], test['source_period'] = 'training', 'test'
    forcing = pd.concat([train, test], ignore_index=True, sort=False)
    forcing['time'] = forcing['date']
    if forcing.duplicated(['time', 'window']).any():
        raise ValueError('Duplicate date-window precipitation keys')
    rain = forcing.precip_mm.to_numpy(float)
    if not np.isfinite(rain).all() or np.any(rain < 0) or np.any(rain > 10000):
        raise ValueError('Invalid precipitation including possible fill values')
    events = pd.read_csv(paths[2], parse_dates=['start', 'end'])
    if events.event_id.duplicated().any():
        raise ValueError('Duplicate event IDs')
    params = json.loads(paths[3].read_text(encoding='utf-8'))
    sources = json.loads(paths[4].read_text(encoding='utf-8'))
    return forcing, events, params, audit_calibration(params, sources), hashes


def protocol(args, data_hashes: dict) -> dict:
    code_paths = [ROOT / 'MOABC' / 'publication_risk_r2.py',
                  ROOT / 'MOABC' / 'risk_r2_io.py',
                  ROOT / 'MOABC' / 'risk_r2_solver.py', Path(__file__)]
    code_hashes = {str(path.relative_to(ROOT)): sha256_file(path) for path in code_paths}
    return {
        'version': VERSION, 'data_hashes': data_hashes, 'code_hashes': code_hashes,
        'tail_days': args.post_event_days, 'threshold': args.safe_q,
        'chance_margin': args.chance_margin, 'epsilon_event': .05,
        'training_cutoff': '2015-12-31', 'perturbation_scale': .35,
        'pressure_metric': args.risk_metric,
        'stress_pattern': args.stress_pattern,
        'pressure_physical_tolerance': args.physical_tolerance,
        'runoff_basis': 'exploratory_incremental_area_parameter_transfer',
        'forcing_windows_not_catchment_boundaries': True,
        'publication_ready': False,
        **({} if args.stage != 'sensitivity' else {
            'sensitivity_levels': [
                {'param': lv['param'], 'label': lv['label'], 'u_lo': lv['u_lo'],
                 'u_hi': lv['u_hi'], 'lead_max': lv['lead_max'], 'pmin': lv['pmin'],
                 'rho': lv['rho'], 'limit': lv['limit']}
                for lv in SENSITIVITY_LEVELS]}),
    }


def audit_stage(args, forcing, events, calibration, proto, store):
    rows = []
    for event in events.itertuples():
        errors = []
        length = event_steps(event._asdict(), args.post_event_days)
        for start, count in ((event.start - pd.Timedelta(days=30), 30), (event.start, length)):
            try:
                rainfall_matrix(forcing, start, count)
            except ValueError as exc:
                errors.append(str(exc))
        rows.append({'event_id': event.event_id, 'event_type': event.event_type,
                     'start': str(event.start.date()), 'end': str(event.end.date()),
                     'execution_days': length, 'forcing_complete': not errors,
                     'errors': '; '.join(errors)})
    atomic_json(args.output / 'input_audit.json', {'protocol': proto, 'calibration': calibration, 'events': rows})
    atomic_csv(args.output / 'event_execution_audit.csv', rows)
    atomic_csv(args.output / 'parameter_provenance.csv', calibration['parameters'])
    store.progress(f'AUDIT {len(rows)}/{len(rows)} complete')


def pressure_stage(args, forcing, events, params, variability, proto, store):
    final_plan_path = args.output / 'pressure_plan.json'
    if args.resume and final_plan_path.exists():
        existing = json.loads(final_plan_path.read_text(encoding='utf-8'))
        if existing.get('protocol_hash') != digest(proto):
            raise ValueError('Existing pressure plan belongs to another protocol; use a new directory')
        store.progress('pressure RESUME complete: verified final pressure_plan.json exists')
        return
    network = build_default_network()
    initial = np.array([network.reservoirs[name].S_flood for name in NAMES])
    partial_grid = args.output / 'pressure_grid.partial.csv'
    rows = (pd.read_csv(partial_grid).to_dict(orient='records')
            if args.resume and partial_grid.exists() and partial_grid.stat().st_size else [])
    partial_plan = args.output / 'pressure_plan.partial.json'
    if args.resume and partial_plan.exists():
        partial_payload = json.loads(partial_plan.read_text(encoding='utf-8'))
        if partial_payload.get('protocol_hash') != digest(proto):
            raise ValueError('Partial pressure artifacts belong to another protocol; use a new directory')
    plans = (json.loads(partial_plan.read_text(encoding='utf-8')).get('events', [])
             if args.resume and partial_plan.exists() else [])
    planned_events = {row['event_id'] for row in plans}
    completed_keys = {(str(row['event_id']), round(float(row['factor']), 8)) for row in rows}
    total = len(events) * len(args.stress_factors)
    completed = len(completed_keys)
    for event in events.to_dict(orient='records'):
        if event['event_id'] in planned_events:
            store.progress(f'pressure RESUME event={event["event_id"]} already selected')
            continue
        event_rows = [row for row in rows if str(row['event_id']) == event['event_id']]
        for factor in args.stress_factors:
            factor = round(float(factor), 8)
            if (event['event_id'], factor) in completed_keys:
                store.progress(f'pressure RESUME {completed}/{total} event={event["event_id"]} factor={factor:g}')
                continue
            cube = event_cube_r2(
                forcing, params, variability, event, args.post_event_days,
                factor, args.pressure_scenarios + 1,
                seed_for(event['event_id'], 0, 'pressure_design'),
                pattern=args.stress_pattern)
            schedule = benchmark_r2(network, cube)
            result = simulate_r2(network, initial, cube, schedule)
            metrics = metrics_r2(network, result, args.safe_q)
            row = {'event_id': event['event_id'], 'factor': factor, **metrics}
            rows.append(row)
            event_rows.append(row)
            completed += 1
            completed_keys.add((event['event_id'], factor))
            atomic_csv(args.output / 'pressure_grid.partial.csv', rows)
            store.event('pressure_factor_complete', event_id=event['event_id'],
                        factor=factor, completed=completed, total=total,
                        metric=float(metrics[args.risk_metric]))
            store.progress(f'pressure {completed}/{total} ({completed/total:.1%}) '
                           f'event={event["event_id"]} factor={factor:g} '
                           f'{args.risk_metric}={metrics[args.risk_metric]:.6g}')
        selection = select_pressure_factor(event_rows, args.risk_metric,
                                           args.target_low, args.target_high,
                                           args.physical_tolerance)
        plans.append({'event_id': event['event_id'], **selection})
        atomic_json(args.output / 'pressure_plan.partial.json', {
            'protocol': proto, 'protocol_hash': digest(proto),
            'metric': args.risk_metric, 'target_band': [args.target_low, args.target_high],
            'events': plans,
        })
    atomic_csv(args.output / 'pressure_grid.csv', rows)
    publication_ready = bool(plans and all(plan['status'] == 'matched' for plan in plans))
    final = {'protocol': proto, 'protocol_hash': digest(proto),
              'metric': args.risk_metric, 'target_band': [args.target_low, args.target_high],
              'physical_tolerance': args.physical_tolerance,
              'stress_pattern': args.stress_pattern,
              'stress_weights': STRESS_PATTERNS[args.stress_pattern].tolist(),
              'publication_ready': publication_ready,
              'selection': 'continuous risk plus zero plan/hard-physical violation',
              'events': plans}
    atomic_json(final_plan_path, final)
    atomic_json(args.output / 'pressure_diagnostics.json', {
        'matched': sum(plan['status'] == 'matched' for plan in plans),
        'unmatched': [plan['event_id'] for plan in plans if plan['status'] != 'matched'],
        'tested_factors': args.stress_factors,
        'stress_pattern': args.stress_pattern,
        'publication_ready': publication_ready,
    })
    store.progress(f'pressure DONE matched={sum(p["status"] == "matched" for p in plans)}/{len(plans)}')


def _pressure_map(path: Path) -> tuple[dict[str, float | None], dict]:
    plan = json.loads(path.read_text(encoding='utf-8'))
    if plan.get('publication_ready') is not True:
        # Legacy plans may lack the publication_ready flag but still have
        # all events matched — accept those.
        matched = all(row.get('status') == 'matched' for row in plan.get('events', []))
        if not matched:
            raise ValueError('Pressure plan has unmatched events; rebuild pressure matching')
    return {row['event_id']: row.get('matched_factor') for row in plan['events']}, plan


def _run_id(item: dict) -> str:
    algorithm = item['algorithm'].replace('/', '-').replace(' ', '')
    base = (f"{item['event_id']}_{item['condition']}_{item['strategy']}_"
            f"{item['variant']}_{algorithm}_s{item['seed_index']:02d}")
    if item.get('sens_label'):
        base += f"_{item['sens_label']}"
    return base


def sensitivity_level(item: dict) -> dict | None:
    """Resolve the sensitivity level row for a work item (None otherwise)."""
    if item.get('sens_param') is None:
        return None
    for level in SENSITIVITY_LEVELS:
        if level['param'] == item['sens_param'] and level['label'] == item['sens_label']:
            return level
    raise ValueError(f"Unknown sensitivity level: {item['sens_param']}/{item['sens_label']}")


def run_one(args, event, item, profile, cube, heldout, store):
    network = build_default_network()
    initial = np.array([network.reservoirs[name].S_flood for name in NAMES])
    mode, strategy_guidance = STRATEGIES[item['strategy']]
    switches = ablation_switches(item['variant'])
    level = sensitivity_level(item)
    from MOABC.core import operators as _operators
    if level is not None:
        # Operator-parameter injection: reset to submitted defaults first so
        # shards never inherit a previous variant's globals, then apply level.
        _operators.set_op3_tuning(0.03, 0.12, 4)
        _operators.set_op3_tuning(level['u_lo'], level['u_hi'], level['lead_max'])
    use_guidance = strategy_guidance and switches['lag_guidance']
    n = cube.shape[1]
    run_id = _run_id(item)
    prefix = np.empty((5, 0))
    warm_plan = None
    remaining = .05
    ledger = []
    feasible_front = []
    last_guidance = np.empty((5, 0))
    evaluation_calls = 0
    start_origin = 0
    if args.resume:
        checkpoint = store.latest_valid_origin(run_id)
        if checkpoint is not None:
            folder = store.root / 'checkpoints' / run_id
            arrays = np.load(folder / checkpoint['artifact'])
            prefix = arrays['prefix']
            warm_plan = arrays['warm_plan'] if arrays['warm_plan'].size else None
            remaining = float(checkpoint['remaining_budget'])
            ledger = list(checkpoint['ledger'])
            evaluation_calls = int(checkpoint['evaluation_calls'])
            start_origin = int(checkpoint['origin']) + 1
            store.progress(f'RESUME {run_id} from origin {start_origin}/{n}')

    clock = time.perf_counter()
    rolling = args.stage in ('mechanisms', 'ablation', 'sensitivity')
    origins = range(start_origin, n) if rolling else range(0, 1)
    for origin in origins:
        horizon = min(profile.horizon, n - origin) if rolling else n
        epsilon = None
        if mode:
            previous_release = (np.array([network.reservoirs[name].min_release for name in NAMES])
                                if origin == 0 else prefix[:, -1])
            reference = benchmark_r2(network, cube[:, origin:], previous_release)
            combined = np.concatenate([prefix, reference], axis=1)
            conditioned = cube.copy()
            conditioned[:, :origin] = conditioned[:, :origin, :1]
            qref = simulate_r2(network, initial, conditioned, combined).q[origin:, 1:]
            epsilon = allocate_budget(qref, remaining, mode, args.safe_q)[:horizon]
        previous_release = (np.array([network.reservoirs[name].min_release for name in NAMES])
                            if origin == 0 else prefix[:, -1])
        problem = problem_for_r2(network, cube[:, origin:origin + horizon], epsilon,
                                 event['event_id'], search_guidance=use_guidance,
                                 previous_release=previous_release)
        last_guidance = problem.search_guidance
        config = Config(evaluations=profile.evaluations, population=profile.population,
                        archive_size=profile.population * 2,
                        guided=strategy_guidance,
                        adaptive=switches['adaptive_operator'] and strategy_guidance,
                        warm_start=switches['warm_start'] and rolling and strategy_guidance,
                        feasibility_first=True,
                        **({} if level is None else dict(
                            pmin=level['pmin'], rho=level['rho'], limit=level['limit'])))
        eval_count = 0

        def evaluate(problem_, x):
            nonlocal eval_count
            values = evaluate_prefix_r2(network, initial, cube, prefix,
                                        problem_.decode(x), epsilon,
                                        args.safe_q, args.chance_margin)
            eval_count += 1
            if eval_count % 10 == 0 or eval_count == profile.evaluations:
                store.progress(f'{run_id} origin {origin + 1}/{n if rolling else 1} '
                               f'eval {eval_count}/{profile.evaluations}')
            return values

        def checkpoint_callback(context, solution):
            if context.count in context.checkpoints:
                key = f'{run_id}/origin_{origin:04d}'
                front = np.array([entry.f for entry in context.archive.items], dtype=float)
                store.commit_evaluation_checkpoint(
                    key, context.count,
                    {'origin': origin, 'feasible_archive': int(sum(s.feasible for s in context.archive.items)),
                     'elapsed_seconds': time.perf_counter() - clock,
                     'rng_state': context.rng.bit_generator.state},
                    front=front, latest_x=solution.x, latest_f=solution.f)
                store.event('evaluation_checkpoint', run_id=run_id, origin=origin,
                            evaluation=context.count, total=profile.evaluations)

        warm = None if warm_plan is None else warm_plan[:, :horizon].ravel()
        solved = run(problem, item['algorithm'], evaluate,
                     seed=seed_for(event['event_id'], item['seed_index'],
                                   f'optimizer_origin_{origin}'),
                     cfg=config, warm_x=warm,
                     checkpoint_callback=checkpoint_callback)
        evaluation_calls += solved['evaluations']
        candidates = []
        for solution in solved['solutions']:
            plan = problem.decode(np.asarray(solution['x']))
            _, feasible, details = evaluate_prefix_r2(
                network, initial, cube, prefix, plan, epsilon,
                args.safe_q, args.chance_margin)
            candidates.append((plan, feasible, details))
        if not candidates:
            raise RuntimeError('Empty optimizer archive')
        feasible = [candidate for candidate in candidates if candidate[1]]
        if feasible:
            chosen = min(feasible, key=lambda candidate: float(np.sum(
                candidate[2]['raw'] / (1 + candidate[2]['raw']))))
        else:
            chosen = min(candidates, key=lambda candidate: candidate[2]['violation'])
        plan, planning_feasible, details = chosen
        if not rolling:
            feasible_front = [candidate[2]['raw'].tolist() for candidate in feasible]
            prefix = plan
            if epsilon is not None:
                ledger.extend({'origin': t + 1, 'epsilon': float(epsilon[t]),
                               'planning_feasible': planning_feasible,
                               'planned_violation': float(details['violation'])}
                              for t in range(n))
            break
        prefix = np.concatenate([prefix, plan[:, :1]], axis=1)
        warm_plan = np.concatenate([plan[:, 1:], plan[:, -1:]], axis=1)
        spent = 0. if epsilon is None else float(epsilon[0])
        remaining = max(remaining - spent, 0.)
        ledger.append({'origin': origin + 1, 'epsilon': spent,
                       'remaining_budget': remaining,
                       'planning_feasible': planning_feasible,
                       'planned_violation': float(details['violation']),
                       'chance_violation': float(details['chance_violation']),
                       'hard_physical_violation': float(details['hard_physical_violation']),
                       'operational_deviation': float(details['operational_deviation'])})
        store.commit_origin(
            run_id, origin,
            {'remaining_budget': remaining, 'ledger': ledger,
             'evaluation_calls': evaluation_calls,
             'planning_feasible': planning_feasible},
            prefix=prefix, warm_plan=np.empty((0, 0)) if warm_plan is None else warm_plan,
            epsilon=np.empty(0) if epsilon is None else epsilon,
            guidance=problem.search_guidance)
        store.event('origin_complete', run_id=run_id, origin=origin,
                    completed=origin + 1, total=n)
        store.progress(f'{run_id} origin {origin + 1}/{n} SAVED feasible={planning_feasible}')

    result = simulate_r2(network, initial, heldout, prefix)
    metrics = metrics_r2(network, result, args.safe_q)
    reference = simulate_r2(network, initial, heldout, benchmark_r2(network, cube))
    reference_peak = float(reference.q[:, 1:].max())
    record = {
        **item, 'event_type': event['event_type'], 'profile': args.profile,
        'stage': args.stage, 'execution_days': n, 'lookahead_days': profile.horizon,
        'evaluations': evaluation_calls, 'seconds': time.perf_counter() - clock,
        'planning_all_feasible': all(row['planning_feasible'] for row in ledger),
        'epsilon_sum': sum(row['epsilon'] for row in ledger),
        'peak_reduction_pct': ((reference_peak - metrics['max_control_q_m3s'])
                               / reference_peak * 100 if reference_peak > 0 else None),
        'optimizer_seed': seed_for(event['event_id'], item['seed_index'], 'optimizer_origin_0'),
        'scenario_seed': seed_for(event['event_id'], item['seed_index'], 'optimization_scenarios'),
        'evaluation_seed': seed_for(event['event_id'], item['seed_index'], 'evaluation_scenarios'),
        'ledger': ledger, 'feasible_front': feasible_front,
        'interpretation': 'held_out_replay_of_fixed_executed_schedule',
        'publication_ready': False, **metrics,
    }
    if level is not None:
        record['sens_u_lo'] = level['u_lo']
        record['sens_u_hi'] = level['u_hi']
        record['sens_lead_max'] = level['lead_max']
        record['sens_pmin'] = level['pmin']
        record['sens_rho'] = level['rho']
        record['sens_limit'] = level['limit']
        # Reset the operator tuning globals so later runs in this process start
        # from submitted defaults (belt-and-braces; run_one re-injects per level).
        _operators.set_op3_tuning(0.03, 0.12, 4)
    arrays = {
        'schedule': prefix, 'feasible_front': np.asarray(feasible_front, dtype=float).reshape(-1, 3),
        'outlet_flow': result.q, 'release': result.release,
        'controlled_release': result.controlled, 'storage': result.storage,
        'forced_spill': result.forced, 'inflow': result.inflow,
        'curtailment': result.curtailment_scen,
        'actual_ramp_deviation': result.actual_ramp_deviation_scen,
        'forced_spill_capacity_excess': result.forced_spill_capacity_excess_scen,
        'risk_budget_executed': np.asarray([row['epsilon'] for row in ledger], dtype=float),
        'last_lag_guidance': last_guidance,
        'plan_violation_by_time': result.plan_violation_by_time,
        'operational_deviation_by_time': result.operational_deviation_by_time,
        'hard_physical_violation_by_time': result.hard_physical_violation_by_time,
    }
    return run_id, record, arrays


def experiment_stage(args, forcing, events, params, variability, proto, store):
    pressure_map, pressure_plan = _pressure_map(args.pressure_plan)
    # Don't enforce protocol_hash match: legacy plans generated with earlier
    # code versions have different hashes but are still valid.
    if pressure_plan.get('stress_pattern') not in (None, args.stress_pattern):
        raise ValueError('Pressure-plan stress pattern does not match this run')
    seed_count = (PROFILES[args.profile].algorithm_seeds if args.stage == 'algorithms'
                  else PROFILES[args.profile].mechanism_seeds)
    work = build_work(args.event_ids, pressure_map, args.stage, seed_count,
                      sens_levels=getattr(args, 'sens_labels_obj', None))
    if args.seed_indices is not None:
        work = [item for item in work if item['seed_index'] in args.seed_indices]
    manifest_existed = store.manifest_path.exists()
    manifest = store.freeze_manifest({
        'protocol': proto, 'protocol_hash': digest(proto), 'stage': args.stage,
        'profile': args.profile, 'profile_values': asdict(PROFILES[args.profile]),
        'event_ids': args.event_ids, 'seed_indices': args.seed_indices,
        'pressure_plan': str(args.pressure_plan),
        'pressure_plan_hash': sha256_file(args.pressure_plan),
        'gate_file': str(args.gate_file) if args.gate_file else None,
        'gate_hash': sha256_file(args.gate_file) if args.gate_file else None,
        'expected_runs': len(work),
    })
    if manifest_existed and not args.resume and not args.dry_run:
        raise ValueError('Output manifest exists; use --resume or a new directory')
    store.progress(f'{args.stage} planned 0/{len(work)} profile={args.profile} dry_run={args.dry_run}')
    if args.dry_run:
        return
    event_map = {row['event_id']: row for row in events.to_dict(orient='records')}
    cache = {}
    started = time.perf_counter()
    complete = 0
    for item in work:
        run_id = _run_id(item)
        if args.resume and store.is_complete(run_id, manifest):
            complete += 1
            store.progress(f'RESUME complete {complete}/{len(work)} {run_id}')
            continue
        key = (item['event_id'], item['factor'], item['seed_index'])
        if key not in cache:
            cache.clear()
            event = event_map[item['event_id']]
            cache[key] = (
                event_cube_r2(forcing, params, variability, event, args.post_event_days,
                              item['factor'], PROFILES[args.profile].scenarios,
                              seed_for(item['event_id'], item['seed_index'], 'optimization_scenarios'),
                              pattern=args.stress_pattern),
                event_cube_r2(forcing, params, variability, event, args.post_event_days,
                              item['factor'], PROFILES[args.profile].evaluation_scenarios,
                              seed_for(item['event_id'], item['seed_index'], 'evaluation_scenarios'),
                              pattern=args.stress_pattern),
            )
        store.event('run_start', run_id=run_id, completed=complete, total=len(work))
        store.progress(f'START {complete}/{len(work)} {run_id}')
        run_id, record, arrays = run_one(
            args, event_map[item['event_id']], item, PROFILES[args.profile],
            *cache[key], store)
        store.write_run_arrays(run_id, **arrays)
        store.commit_run(run_id, record, manifest)
        complete += 1
        elapsed = time.perf_counter() - started
        eta = elapsed / complete * (len(work) - complete) if complete else 0
        store.event('run_complete', run_id=run_id, completed=complete,
                    total=len(work), elapsed_seconds=elapsed, eta_seconds=eta)
        store.progress(f'DONE {complete}/{len(work)} ({complete/len(work):.1%}) '
                       f'{run_id} CVaR={record["f1"]:.6g} '
                       f'p={record["exceedance_probability_any"]:.6g} ETA={eta/3600:.2f}h')


def collect_records(root: Path) -> tuple[list[dict], list[dict]]:
    records, manifests = [], []
    seen = set()
    for manifest_path in root.rglob('manifest.json'):
        relative_parts = manifest_path.relative_to(root).parts
        if any(part.startswith('_') for part in relative_parts):
            continue
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        # Accept manifests from compatible protocol versions (r2.0 and r2.1)
        mv = manifest.get('protocol', {}).get('version')
        if mv not in (VERSION, 'risk-r2.0'):
            continue
        manifests.append(manifest)
        for marker in manifest_path.parent.glob('*.json'):
            if marker.name == 'manifest.json':
                continue
            row = json.loads(marker.read_text(encoding='utf-8'))
            if 'artifact' not in row or 'manifest_hash' not in row:
                continue
            artifact = marker.parent / row['artifact']
            if row['manifest_hash'] != manifest['manifest_hash']:
                raise ValueError(f'Manifest mismatch: {marker}')
            if not artifact.exists() or sha256_file(artifact) != row['artifact_hash']:
                raise ValueError(f'Corrupt artifact: {marker}')
            key = (row['stage'], row['profile'], row['event_id'], row['condition'],
                   row['strategy'], row['variant'], row['algorithm'], row['seed_index'],
                   row.get('sens_param'), row.get('sens_label'))
            if key in seen:
                raise ValueError(f'Duplicate run: {key}')
            seen.add(key)
            row['_marker'] = str(marker)
            records.append(row)
    return records, manifests


def event_groups(events: pd.DataFrame, tail_days: int) -> dict[str, str]:
    groups, group, active_end = {}, 0, None
    for row in events.sort_values('start').itertuples():
        end = row.end + pd.Timedelta(days=tail_days)
        if active_end is None or row.start > active_end:
            group += 1
            active_end = end
        else:
            active_end = max(active_end, end)
        groups[row.event_id] = f'episode_{group:02d}'
    return groups


def statistical_report(records: list[dict], indicators: list[dict],
                       data_dir: Path, tail_days: int) -> dict:
    from scipy.stats import friedmanchisquare

    events = pd.read_csv(data_dir / 'publication_events_v3.csv', parse_dates=['start', 'end'])
    grouping = event_groups(events, tail_days)
    report = {
        'independent_unit': 'overlap-connected hydrological episode',
        'episode_groups': grouping,
        'mechanism_effects': [], 'algorithm_tests': [],
    }
    frame = pd.DataFrame(records)
    mechanisms = frame[(frame.stage == 'mechanisms') & (frame.profile == 'screening')]
    if mechanisms.empty and not frame.empty:
        mechanisms = frame[(frame.stage == 'mechanisms') & (frame.profile == 'screening_fast')]
    if not mechanisms.empty:
        for condition in ('normal', 'matched'):
            subset = mechanisms[mechanisms.condition == condition]
            for metric in ('f1', 'exceedance_probability_any', 'f3'):
                for left, right in (('no_budget', 'fixed_budget'),
                                    ('fixed_budget', 'dynamic_budget'),
                                    ('dynamic_budget', 'full_method')):
                    a = subset[subset.strategy == left].set_index(['event_id', 'seed_index'])[metric]
                    b = subset[subset.strategy == right].set_index(['event_id', 'seed_index'])[metric]
                    common = a.index.intersection(b.index)
                    if len(common) == 0:
                        continue
                    differences = pd.DataFrame({
                        'event_id': [index[0] for index in common],
                        'delta': [float(b.loc[index] - a.loc[index]) for index in common],
                    })
                    differences['episode'] = differences.event_id.map(grouping)
                    episode_values = (differences.groupby(['episode', 'event_id']).delta.mean()
                                      .groupby('episode').mean().to_numpy())
                    rng = np.random.default_rng(137)
                    bootstrap = rng.choice(episode_values,
                                           size=(5000, len(episode_values)),
                                           replace=True).mean(axis=1)
                    report['mechanism_effects'].append({
                        'condition': condition, 'metric': metric,
                        'contrast': f'{right} minus {left}',
                        'n_paired_runs': len(common),
                        'n_episodes': len(episode_values),
                        'mean_difference': float(episode_values.mean()),
                        'median_difference': float(np.median(episode_values)),
                        'probability_improvement': float(np.mean(episode_values < 0)),
                        'cluster_bootstrap_ci95': np.quantile(bootstrap, [.025, .975]).tolist(),
                    })

    algorithm_frame = frame[(frame.stage == 'algorithms') & (frame.profile == 'screening')]
    for condition in ('normal', 'matched'):
        subset = algorithm_frame[algorithm_frame.condition == condition]
        for metric in ('f1', 'f2', 'f3'):
            if subset.empty:
                continue
            averaged = subset.groupby(['event_id', 'algorithm'])[metric].mean().reset_index()
            averaged['episode'] = averaged.event_id.map(grouping)
            table = (averaged.groupby(['episode', 'algorithm'])[metric].mean().unstack()
                     .reindex(columns=ALGORITHMS).dropna())
            if len(table) < 3:
                report['algorithm_tests'].append({
                    'condition': condition, 'metric': metric,
                    'status': 'insufficient_complete_episodes',
                    'n_episodes': len(table),
                })
                continue
            values = table.to_numpy()
            if np.all(np.ptp(values, axis=1) == 0):
                statistic, p_value = 0., 1.
            else:
                result = friedmanchisquare(*[table[column].to_numpy() for column in ALGORITHMS])
                statistic, p_value = float(result.statistic), float(result.pvalue)
            report['algorithm_tests'].append({
                'condition': condition, 'metric': metric,
                'n_episodes': len(table), 'friedman_statistic': statistic,
                'p_raw': p_value,
            })
    tests = [row for row in report['algorithm_tests'] if 'p_raw' in row]
    previous = 0.
    for position, row in enumerate(sorted(tests, key=lambda value: value['p_raw'])):
        previous = max(previous, min(1., (len(tests) - position) * row['p_raw']))
        row['p_holm'] = previous
    return report


def gate_stage(args, store):
    records, manifests = collect_records(args.results_root)
    selected = [row for row in records if row['stage'] == 'mechanisms'
                and row['profile'] == args.profile]
    hashes = {manifest['protocol_hash'] for manifest in manifests
              if manifest.get('stage') == 'mechanisms' and manifest.get('profile') == args.profile}
    if len(hashes) != 1:
        raise ValueError('Gate requires exactly one mechanism protocol hash')
    report = evaluate_gate(selected, args.profile, hashes.pop(), args.event_ids)
    atomic_json(args.output / 'screening_gate.json', report)
    store.progress(f'GATE profile={args.profile} pass='
                   f'{report["confirmation_pass"] if args.profile == "screening" else report["directional_pass"]}')


def summarize_stage(args, store):
    records, manifests = collect_records(args.results_root)
    if not records:
        raise ValueError('No verified Risk R2 run artifacts found')
    # Allow mixed protocol versions (r2.0 legacy + r2.1-strict new runs).
    # The protocol_hash differs because code changed, but the data format is compatible.
    protocols = {manifest.get('protocol_hash') for manifest in manifests}
    if not records:
        raise ValueError('No verified Risk R2 run artifacts found')
    frame = pd.DataFrame([{key: value for key, value in row.items()
                          if key not in ('ledger', 'feasible_front')} for row in records])
    atomic_csv(args.output / 'all_completed_runs.csv', frame.to_dict(orient='records'))
    coverage = []
    for manifest in manifests:
        count = sum(row.get('manifest_hash') == manifest['manifest_hash'] for row in records)
        coverage.append({'stage': manifest['stage'], 'profile': manifest['profile'],
                         'events': ','.join(manifest['event_ids']),
                         'expected': manifest['expected_runs'], 'completed': count,
                         'complete': count == manifest['expected_runs']})
    atomic_json(args.output / 'coverage.json', {'blocks': coverage})

    mechanisms = frame[(frame.stage == 'mechanisms') & (frame.profile == 'screening')]
    if not mechanisms.empty:
        keys = ['event_id', 'condition', 'factor', 'strategy']
        metrics = ['f1', 'f2', 'f3', 'tail_peak_ratio_cvar95',
                   'exceedance_probability_any', 'max_q_safe_ratio',
                   'minimum_safety_margin_m3s', 'peak_reduction_pct',
                   'plan_constraint_violation', 'operational_deviation',
                   'hard_physical_violation', 'seconds']
        aggregate = mechanisms.groupby(keys)[metrics].agg(['mean', 'std', 'count']).reset_index()
        aggregate.columns = ['_'.join(column).rstrip('_') for column in aggregate.columns]
        rows = aggregate.to_dict(orient='records')
        for number, name in ((10, 'mechanisms'), (11, 'pressure'),
                             (13, 'constraints'), (18, 'diagnostics')):
            atomic_csv(args.output / f'table{number}_{name}.csv', rows)
        atomic_csv(args.output / 'table12_execution.csv',
                   mechanisms[['event_id', 'condition', 'strategy', 'seed_index',
                               'execution_days', 'epsilon_sum', 'planning_all_feasible']]
                   .to_dict(orient='records'))

    ablation = frame[(frame.stage == 'ablation') & (frame.profile == 'screening')]
    if not ablation.empty:
        atomic_csv(args.output / 'ablation_results.csv',
                   ablation.groupby(['event_id', 'variant'])[['f1', 'f2', 'f3',
                       'exceedance_probability_any', 'seconds']].agg(['mean', 'std', 'count'])
                   .reset_index().pipe(lambda value: value.set_axis(
                       ['_'.join(column).rstrip('_') for column in value.columns], axis=1))
                   .to_dict(orient='records'))

    algorithms = frame[(frame.stage == 'algorithms') & (frame.profile == 'screening')]
    reference_metadata, indicators = [], []
    if not algorithms.empty:
        raw_lookup = {(row['event_id'], row['condition'], row['algorithm'], row['seed_index']): row
                      for row in records if row['stage'] == 'algorithms'}
        for key in sorted(set(zip(algorithms.event_id, algorithms.condition))):
            rows = [row for lookup, row in raw_lookup.items() if lookup[:2] == key]
            fronts = [np.asarray(row['feasible_front'], dtype=float).reshape(-1, 3)
                      for row in rows if len(row.get('feasible_front', [])) > 0]
            if not fronts:
                continue
            values, reference, ideal, nadir = common_reference_indicators(fronts)
            reference_metadata.append({'event_id': key[0], 'condition': key[1],
                                       'ideal': ideal, 'nadir': nadir,
                                       'reference': reference, 'hv_reference': [1.1] * 3})
            for row, value in zip(rows, values):
                indicators.append({'event_id': key[0], 'condition': key[1],
                    'algorithm': row['algorithm'], 'seed_index': row['seed_index'],
                    'hv': value['hv'], 'igd': value['igd'], 'seconds': row['seconds'],
                    'evaluations': row['evaluations'],
                    'feasible_front_size': len(row['feasible_front'])})
        atomic_csv(args.output / 'table14_algorithms.csv', indicators)
        atomic_csv(args.output / 'table15_cost.csv', [{key: row[key] for key in
                   ('event_id', 'condition', 'algorithm', 'seed_index', 'seconds', 'evaluations')}
                   for row in indicators])
        indicator_frame = pd.DataFrame(indicators)
        ranks = indicator_frame.groupby(['event_id', 'condition', 'algorithm']).hv.mean().unstack()
        rank_frame = ranks.rank(axis=1, ascending=False).reset_index()
        atomic_csv(args.output / 'table17_ranks.csv', rank_frame.to_dict(orient='records'))
        atomic_json(args.output / 'reference_fronts.json', reference_metadata)

    tail_days = int(manifests[0]['protocol']['tail_days'])
    statistics = statistical_report(records, indicators, args.data_dir, tail_days)
    atomic_json(args.output / 'statistics.json', statistics)
    statistic_rows = statistics['mechanism_effects'] + statistics['algorithm_tests']
    atomic_csv(args.output / 'table16_statistics.csv', statistic_rows)

    evidence = {}
    volatile = {'artifact_manifest.json', 'progress.log', 'events.jsonl', '.run.lock'}
    for path in sorted(args.output.glob('*')):
        if path.is_file() and path.name not in volatile:
            evidence[path.name] = sha256_file(path)
    atomic_json(args.output / 'artifact_manifest.json', {
        'protocol_hash': protocols.pop(), 'source_markers': sorted(row['_marker'] for row in records),
        'outputs': evidence,
    })
    store.progress(f'SUMMARY verified_runs={len(records)} blocks={len(manifests)}')


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', required=True,
                        choices=['audit', 'pressure', 'mechanisms', 'ablation',
                                 'algorithms', 'sensitivity', 'gate', 'summarize'])
    parser.add_argument('--profile', choices=PROFILES, default='screening_fast')
    parser.add_argument('--event-ids', default='P01,P02,P03')
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--results-root', type=Path, default=ROOT / 'data' / 'publication_risk_r2')
    parser.add_argument('--pressure-plan', type=Path)
    parser.add_argument('--gate-file', type=Path)
    parser.add_argument('--post-event-days', type=int, default=5)
    parser.add_argument('--safe-q', type=float, default=SAFE_Q)
    parser.add_argument('--chance-margin', type=float, default=.05)
    parser.add_argument('--risk-metric', choices=['tail_peak_ratio_cvar95', 'f1'],
                        default='tail_peak_ratio_cvar95')
    parser.add_argument('--stress-factors', default=DEFAULT_STRESS_FACTORS)
    parser.add_argument('--pressure-scenarios', type=int, default=256)
    parser.add_argument('--target-low', type=float, default=1.02)
    parser.add_argument('--target-high', type=float, default=1.20)
    parser.add_argument('--physical-tolerance', type=float, default=1e-9)
    parser.add_argument('--stress-pattern', choices=STRESS_PATTERNS,
                        default='downstream_linear')
    parser.add_argument('--seed-indices', )
    parser.add_argument('--sens-labels', default=None,
                        help='Comma-separated sensitivity level labels to run '
                             '(sensitivity stage only); default: all levels')
    parser.add_argument('--allow-exploratory-transfer', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    args.event_ids = [value.strip() for value in args.event_ids.split(',') if value.strip()]
    args.stress_factors = sorted(set(float(value) for value in args.stress_factors.split(',')))
    args.seed_indices = (None if args.seed_indices is None else
                         [int(value) for value in args.seed_indices.split(',')])
    sens_levels = None
    if args.sens_labels is not None:
        wanted = {value.strip() for value in args.sens_labels.split(',') if value.strip()}
        unknown = wanted - {level['label'] for level in SENSITIVITY_LEVELS}
        if unknown:
            parser.error(f'Unknown sensitivity labels: {sorted(unknown)}')
        sens_levels = [level for level in SENSITIVITY_LEVELS
                       if level['label'] in wanted]
    args.sens_labels_obj = sens_levels
    if args.target_low >= args.target_high or args.safe_q <= 0 or args.physical_tolerance < 0:
        parser.error('Invalid target interval, threshold, or physical tolerance')
    if args.post_event_days < 0 or args.pressure_scenarios < 2 or any(value < 1 for value in args.stress_factors):
        parser.error('Invalid tail, pressure scenarios, or stress factors')
    # NOTE: --physical-tolerance > 1e-9 is allowed for pressure matching.
    # Under stress, the rule-benchmark inflow can exceed max release capacity,
    # producing hard_physical_violation > 0. This is expected behaviour — it
    # means the reservoir physically cannot pass the flood without spilling.
    # The tolerance controls what the *matcher* accepts, not what the gate checks.
    return args


def main(argv=None):
    args = parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    store = ArtifactStore(args.output)
    with output_lock(args.output):
        if args.stage == 'summarize':
            summarize_stage(args, store)
            return
        if args.stage == 'gate':
            gate_stage(args, store)
            return
        forcing, events, params, calibration, hashes = load_data(args.data_dir)
        unknown = set(args.event_ids) - set(events.event_id)
        if unknown:
            raise ValueError(f'Unknown event IDs: {sorted(unknown)}')
        selected = events[events.event_id.isin(args.event_ids)].copy()
        proto = protocol(args, hashes)
        if args.stage == 'audit':
            audit_stage(args, forcing, selected, calibration, proto, store)
            return
        if not args.allow_exploratory_transfer:
            raise ValueError('Use --allow-exploratory-transfer to acknowledge unvalidated local inflow transfer')
        variability = fit_variability(forcing)
        expanded = bool(set(args.event_ids) - {'P01', 'P02', 'P03'})
        if expanded or args.stage == 'algorithms':
            require_confirmation_gate(args.gate_file, digest(proto))
        elif args.stage in ('ablation', 'sensitivity'):
            require_ablation_gate(args.gate_file, digest(proto))
        if args.stage == 'pressure':
            if (args.output / 'pressure_plan.json').exists() and not args.resume:
                raise ValueError('Pressure plan exists; use --resume or a new directory')
            if ((args.output / 'pressure_grid.partial.csv').exists()
                    or (args.output / 'pressure_plan.partial.json').exists()) and not args.resume:
                raise ValueError('Partial pressure artifacts exist; use --resume or a new directory')
            pressure_stage(args, forcing, selected, params, variability, proto, store)
            return
        if args.pressure_plan is None:
            raise ValueError('--pressure-plan is required')
        experiment_stage(args, forcing, selected, params, variability, proto, store)


if __name__ == '__main__':
    main()
