"""Isolated repair protocol: audit -> pressure -> mechanisms -> algorithms -> summarize.

No invocation silently launches a later stage. Run --help for CMD-compatible options.
"""
from __future__ import annotations
import argparse
import contextlib
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from MOABC.experiments.legacy_v11 import *
from MOABC.core import Config, run, common_reference_indicators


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
    'no_budget': (None, False), 'fixed_budget': ('fixed', False),
    'dynamic_budget': ('dynamic', False), 'full_method': ('dynamic', True),
}
ALGORITHMS = ['MOABC', 'NSGA-II', 'NSGA-III', 'MOEA/D', 'MOPSO', 'SPEA2']


def jsonable(x):
    if isinstance(x, np.ndarray): return x.tolist()
    if isinstance(x, np.generic): return x.item()
    if isinstance(x, (pd.Timestamp, Path)): return str(x)
    raise TypeError(type(x).__name__)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=jsonable, allow_nan=False).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''): h.update(chunk)
    return h.hexdigest()


def save_json(path, value):
    tmp = path.with_name(path.name+'.partial')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=jsonable, allow_nan=False), encoding='utf-8')
    os.replace(tmp, path)


def save_csv(path, frame):
    tmp = path.with_name(path.name+'.partial')
    frame.to_csv(tmp, index=False, encoding='utf-8-sig')
    os.replace(tmp, path)


def log(output, text):
    line = f'[{pd.Timestamp.now().isoformat(timespec="seconds")}] {text}'
    print(line, flush=True)
    with (output/'progress.log').open('a', encoding='utf-8') as f:
        f.write(line+'\n')
        f.flush()


@contextlib.contextmanager
def output_lock(output):
    # OS lock releases on crash; separate event directories can run concurrently.
    path = output/'.run.lock'
    handle = path.open('a+b')
    handle.seek(0)
    try:
        if os.name == 'nt':
            import msvcrt
            if path.stat().st_size == 0:
                handle.write(b'0'); handle.flush(); handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        raise RuntimeError(f'Another process owns output directory: {output}')
    try: yield
    finally: handle.close()


def load_data(data):
    paths = [data/'gpm_train_daily_precip.csv', data/'gpm_daily_precipitation.csv',
             data/'publication_events_v3.csv', data/'calibrated_params_v2.json',
             data/'calibrated_parameters.json']
    hashes = {p.name: file_hash(p) for p in paths}
    training = pd.read_csv(paths[0], parse_dates=['date'])
    testing = pd.read_csv(paths[1], parse_dates=['date'])
    training['source_period'] = 'training'
    testing['source_period'] = 'test'
    forcing = pd.concat([training, testing], ignore_index=True, sort=False)
    forcing['time'] = forcing['date']
    if forcing.duplicated(['time', 'window']).any():
        raise ValueError('Training and test precipitation contain duplicate date-window keys')
    rain = forcing.precip_mm.to_numpy(float)
    if not np.isfinite(rain).all() or np.any(rain < 0) or np.any(rain > 10000):
        raise ValueError('Invalid precipitation including possible fill values')
    events = pd.read_csv(paths[2], parse_dates=['start', 'end'])
    if events.event_id.duplicated().any(): raise ValueError('Duplicate event IDs')
    params, sources = [json.loads(p.read_text(encoding='utf-8')) for p in paths[3:]]
    return forcing, events, params, audit_calibration(params, sources), hashes


def event_groups(events, tail):
    groups = {}
    end = None
    group = 0
    for row in events.sort_values('start').itertuples():
        if end is None or row.start > end:
            group += 1
            end = row.end+pd.Timedelta(days=tail)
        else: end = max(end, row.end+pd.Timedelta(days=tail))
        groups[row.event_id] = f'episode_{group:02d}'
    return groups


def protocol(args, hashes):
    # Hash all active solver/simulator code, not only the front-end file.
    code = {str(p.relative_to(ROOT)): file_hash(p) for p in sorted((ROOT/'MOABC').rglob('*.py'))
            if 'tests' not in p.parts and '__pycache__' not in p.parts}
    code['scripts/run_publication_v11.py'] = file_hash(Path(__file__))
    return dict(version=VERSION, data_hashes=hashes, code_hashes=code, tail_days=args.post_event_days,
        threshold=args.safe_q, chance_margin=args.chance_margin, epsilon_event=.05,
        training_cutoff='2015-12-31', perturbation_scale=.35,
        runoff_basis='exploratory_incremental_area_parameter_transfer',
        event_stress_only=True, evaluation='held_out_fixed_schedule_robustness_not_policy_probability',
        threshold_role='research_target_at_downstream_outlet_proxy', publication_ready=False)


def audit(args, forcing, events, calibration_audit, proto):
    groups = event_groups(events, args.post_event_days)
    rows = []
    for _, e in events.iterrows():
        n = event_steps(e, args.post_event_days)
        errors = []
        for start, length in [(e.start-pd.Timedelta(days=30), 30), (e.start, n)]:
            try: rainfall_matrix(forcing, start, length)
            except ValueError as ex: errors.append(str(ex))
        rows.append(dict(event_id=e.event_id, event_type=e.event_type, start=str(e.start.date()),
                         end=str(e.end.date()), forcing_window=e.window,
                         execution_days=n, episode_group=groups[e.event_id],
                         forcing_complete=not errors, errors='; '.join(errors)))
    save_json(args.output/'input_audit.json', dict(protocol=proto, calibration=calibration_audit, events=rows))
    save_csv(args.output/'event_execution_audit.csv', pd.DataFrame(rows))
    save_csv(args.output/'parameter_provenance.csv', pd.DataFrame(calibration_audit['parameters']))
    mapping = [
        (1,'工程参数、曲线、阈值','工程来源审核；不得以程序检查替代物理验证'),
        (2,'数据来源与实际用途','input_audit.json；未接入的数据不声称使用'),
        (3,'约束依据与研究假设','研究阈值、库容近似、有限样本约束；删除错引标准'),
        (4,'机制开关','4种策略；固定/动态预算仅预算规则不同'),
        (5,'入流参数来源','parameter_provenance.csv；转移参数非已验证区间参数'),
        (6,'GPM完整性','event_execution_audit.csv；另需全时段NC质量检查'),
        (7,'实验任务清单','各块manifest.json、汇总coverage.json'),
        (8,'8事件与压力条件','event_execution_audit.csv + pressure_plan.json'),
        (9,'独立水文验证','需新参数口径下的独立参考；旧结果不得移填'),
        (10,'机制CVaR、f2、f3','table10_mechanisms.csv'),
        (11,'正常与等风险压力对照','table11_pressure.csv'),
        (12,'完整事件执行与预算账本','table12_execution.csv'),
        (13,'约束与机制诊断','table13_constraints.csv'),
        (14,'算法共同参考指标','table14_algorithms.csv'),
        (15,'算法计算代价','table15_cost.csv'),
        (16,'统计检验与效应量','statistics.json；先按重叠episode合并，不以种子作独立水文样本'),
        (17,'事件内算法排名','table17_ranks.csv'),
        (18,'峰值、裕度、削峰率','table18_diagnostics.csv')]
    save_csv(args.output/'manuscript_table_map.csv', pd.DataFrame(mapping, columns=['table','content','source']))
    log(args.output, f'AUDIT {len(rows)}/{len(rows)} complete; publication_ready=False (hydrological evidence still required)')


def pressure(args, forcing, events, params, model, proto):
    initial = np.array([p.S_flood for p in build_default_network().reservoirs.values()])
    network = build_default_network()
    all_rows, plans = [], []
    for i, (_, event) in enumerate(events.iterrows()):
        samples = {}
        def assess(factor):
            factor = round(float(factor), 8)
            if factor not in samples:
                cube = event_cube(forcing, params, model, event, args.post_event_days, factor,
                                  args.pressure_scenarios+1, seed_for(event.event_id, 0, 'pressure_design'))
                result = simulate(network, initial, cube, benchmark(network, cube))
                m = metrics(network, result, args.safe_q)
                samples[factor] = m['exceedance_probability_any']
                all_rows.append(dict(event_id=event.event_id, factor=factor, **m))
                log(args.output, f'pressure event {i+1}/{len(events)} {event.event_id} factor={factor:.4f} p={samples[factor]:.4f}')
            return samples[factor]
        for f in args.stress_factors: assess(f)
        matched = select_factor(samples.items(), args.target_low, args.target_high)
        # Fixed bounded refinement; no factor > maximum, no guaranteed match claim.
        if matched is None:
            ordered = sorted(samples)
            brackets = [(a,b) for a,b in zip(ordered[:-1], ordered[1:])
                        if samples[a] < args.target_low and samples[b] > args.target_high]
            if brackets:
                left, right = brackets[0]
                for _ in range(12):
                    middle = (left+right)/2
                    p = assess(middle)
                    if args.target_low <= p <= args.target_high: break
                    if p < args.target_low: left = middle
                    else: right = middle
                matched = select_factor(samples.items(), args.target_low, args.target_high)
        plans.append(dict(event_id=event.event_id, matched_factor=matched,
                          matched_probability=samples.get(matched), status='matched' if matched else 'unmatched'))
        save_csv(args.output/'pressure_grid.csv', pd.DataFrame(all_rows))
        save_json(args.output/'pressure_plan.json', dict(protocol=proto, protocol_hash=digest(proto),
                  target_band=[args.target_low,args.target_high], pressure_scenarios=args.pressure_scenarios,
                  selection='fixed benchmark only; synthetic conditional comparison, not a return period', events=plans))
    log(args.output, f'pressure DONE {len(plans)}/{len(events)}; unmatched events retained, not silently excluded')


def run_one(args, event, factor, condition, strategy, algorithm, index, profile, cube, heldout, model_id, out):
    network = build_default_network()
    initial = np.array([p.S_flood for p in network.reservoirs.values()])
    mode, full = STRATEGIES[strategy]
    n = cube.shape[1]
    prefix = np.empty((5, 0))
    remaining = .05
    ledger = []
    warm_plan = None
    feasible_front = []
    evaluation_calls = 0
    clock_start = time.perf_counter()
    origins = range(n) if args.stage == 'mechanisms' else range(1)
    for origin in origins:
        horizon = min(profile.horizon, n-origin) if args.stage == 'mechanisms' else n
        eps = None
        if mode:
            reference = benchmark(network, cube[:, origin:])
            combined = np.concatenate([prefix, reference], axis=1)
            conditioned = cube.copy()
            conditioned[:, :origin] = conditioned[:, :origin, :1]
            qref = simulate(network, initial, conditioned, combined).q[origin:, 1:]
            allocation = allocate_budget(qref, remaining, mode, args.safe_q)
            eps = allocation[:horizon]
        problem = problem_for(network, cube[:, origin:origin+horizon], eps, event.event_id, search_guidance=full)
        config = Config(evaluations=profile.evaluations, population=profile.population,
                        archive_size=profile.population*2, guided=full, adaptive=full,
                        warm_start=full and args.stage == 'mechanisms', feasibility_first=True)
        count = 0
        def evaluate(p, x):
            nonlocal count
            values = evaluate_prefix(network, initial, cube, prefix, p.decode(x), eps, args.safe_q, args.chance_margin)
            count += 1
            if count % 10 == 0 or count == profile.evaluations:
                log(out, f'{model_id} origin {origin+1}/{len(origins)} eval {count}/{profile.evaluations}')
            return values
        warm = None if warm_plan is None else warm_plan[:, :horizon].ravel()
        solved = run(problem, algorithm, evaluate,
                     seed=seed_for(event.event_id, index, f'optimizer_origin_{origin}'), cfg=config, warm_x=warm)
        evaluation_calls += solved['evaluations']
        candidates = []
        for solution in solved['solutions']:
            plan = problem.decode(np.array(solution['x']))
            _, feasible, details = evaluate_prefix(network, initial, cube, prefix, plan, eps, args.safe_q, args.chance_margin)
            candidates.append((plan, feasible, details))
        if not candidates: raise RuntimeError('Empty optimizer archive')
        feasible = [c for c in candidates if c[1]]
        if feasible:
            # Common monotone bounded physical-objective scalarization, no per-front renormalization.
            chosen = min(feasible, key=lambda c: float(np.sum(c[2]['raw']/(1+c[2]['raw']))))
        else: chosen = min(candidates, key=lambda c: c[2]['violation'])
        plan, is_feasible, details = chosen
        if args.stage == 'algorithms':
            feasible_front = [c[2]['raw'].tolist() for c in feasible]
            prefix = plan
            if eps is not None:
                ledger.extend(dict(origin=t+1, epsilon=float(eps[t]), planning_feasible=is_feasible,
                                   planned_violation=float(details['violation'])) for t in range(n))
            break
        prefix = np.concatenate([prefix, plan[:, :1]], axis=1)
        warm_plan = np.concatenate([plan[:, 1:], plan[:, -1:]], axis=1)
        spent = 0. if eps is None else float(eps[0])
        remaining -= spent
        ledger.append(dict(origin=origin+1, epsilon=spent, remaining_budget=remaining,
                           planning_feasible=is_feasible, planned_violation=float(details['violation'])))
        log(out, f'{model_id} origin {origin+1}/{n} SAVED-IN-MEMORY feasible={is_feasible} epsilon_spent={spent:.6g}')
    result = simulate(network, initial, heldout, prefix)
    m = metrics(network, result, args.safe_q)
    reference = simulate(network, initial, heldout, benchmark(network, cube))
    reference_peak = float(reference.q[:, 1:].max())
    nominal = simulate(network, initial, np.repeat(cube[:, :, :1], 2, axis=2), prefix)
    return dict(event_id=event.event_id, event_type=event.event_type, condition=condition,
                stress_factor=factor, strategy=strategy, algorithm=algorithm, seed_index=index,
                optimizer_seed=seed_for(event.event_id, index, 'optimizer_origin_0'),
                scenario_seed=seed_for(event.event_id, index, 'optimization_scenarios'),
                evaluation_seed=seed_for(event.event_id, index, 'evaluation_scenarios'),
                profile=args.profile, stage=args.stage, execution_days=n, lookahead_days=profile.horizon,
                evaluations=evaluation_calls, seconds=time.perf_counter()-clock_start,
                planning_all_feasible=all(r['planning_feasible'] for r in ledger),
                epsilon_sum=sum(r['epsilon'] for r in ledger),
                peak_reduction_pct=(reference_peak-m['max_control_q_m3s'])/reference_peak*100 if reference_peak>0 else None,
                nominal_max_q_ratio=float(nominal.q.max()/args.safe_q),
                interpretation='held_out_replay_of_fixed_executed_schedule', publication_ready=False,
                **m, ledger=ledger, schedule=prefix, feasible_front=feasible_front)


def experiments(args, forcing, events, params, model, proto):
    profile = PROFILES[args.profile]
    if not args.allow_exploratory_transfer:
        raise ValueError('Local inflow parameters are unvalidated. Use --allow-exploratory-transfer ONLY for conditional mechanism studies.')
    plan = json.loads(args.pressure_plan.read_text(encoding='utf-8'))
    if plan['protocol_hash'] != digest(proto):
        raise ValueError('Pressure plan/data/code mismatch. Rebuild pressure plan in a NEW directory.')
    event_plans = {e['event_id']: e for e in plan['events']}
    strategies = list(STRATEGIES) if args.stage == 'mechanisms' else ['full_method']
    algorithms = ['MOABC'] if args.stage == 'mechanisms' else args.algorithms
    seed_count = profile.mechanism_seeds if args.stage == 'mechanisms' else profile.algorithm_seeds
    seeds = args.seed_indices if args.seed_indices is not None else list(range(seed_count))
    if any(i < 0 or i >= seed_count for i in seeds): raise ValueError(f'seed indices must be 0..{seed_count-1}')
    work = []
    for _, e in events.iterrows():
        if e.event_id not in event_plans: raise ValueError(f'{e.event_id} missing from pressure plan')
        matched = event_plans[e.event_id]['matched_factor']
        conditions = [('normal', 1.)]
        if matched is not None: conditions.append(('matched', float(matched)))
        else:
            log(args.output, f'{e.event_id} UNMATCHED; normal-only, cannot support equal-risk comparison')
        for condition, f in conditions:
            for strategy in strategies:
                for algorithm in algorithms:
                    for index in seeds: work.append((e, condition, f, strategy, algorithm, index))
    manifest = dict(protocol=proto, protocol_hash=digest(proto), profile=asdict(profile),
        stage=args.stage, event_ids=events.event_id.tolist(), seed_indices=seeds,
        pressure_plan_hash=file_hash(args.pressure_plan), algorithms=algorithms, strategies=strategies,
        expected_runs=len(work), status='planned', publication_ready=False)
    path = args.output/'manifest.json'
    if path.exists():
        old = json.loads(path.read_text(encoding='utf-8'))
        if old != manifest: raise ValueError('Output manifest differs. Use a new output directory.')
        if not args.resume and not args.dry_run: raise ValueError('Output exists. Use --resume or a new directory.')
    else: save_json(path, manifest)
    log(args.output, f'{args.stage} planned 0/{len(work)} runs; full event+{args.post_event_days} days; dry_run={args.dry_run}')
    if args.dry_run: return
    cache = {}
    for completed, (event, condition, factor, strategy, algorithm, index) in enumerate(work):
        model_id = f'{event.event_id}_{condition}_{strategy}_{algorithm.replace("/", "-")}_s{index:02d}'
        artifact = args.output/(model_id+'.json')
        if artifact.exists() and args.resume:
            row = json.loads(artifact.read_text(encoding='utf-8'))
            if row.get('manifest_hash') != digest(manifest) or row.get('artifact_hash') != file_hash(args.output/row['artifact']):
                raise ValueError(f'Invalid resume artifact: {artifact}')
            log(args.output, f'RESUME {completed+1}/{len(work)} {model_id}')
            continue
        key = (event.event_id, factor, index)
        if key not in cache:
            cache.clear()  # bound memory across runs; preserve common seeds, not cached identity.
            cache[key] = [event_cube(forcing, params, model, event, args.post_event_days, factor, count,
                          seed_for(event.event_id, index, purpose)) for count, purpose in
                          [(profile.scenarios, 'optimization_scenarios'), (profile.evaluation_scenarios, 'evaluation_scenarios')]]
        log(args.output, f'START {completed}/{len(work)} {model_id}')
        record = run_one(args, event, factor, condition, strategy, algorithm, index, profile,
                         *cache[key], model_id, args.output)
        array_path = artifact.with_suffix('.npz')
        tmp = array_path.with_name(array_path.name+'.partial')
        with tmp.open('wb') as f:
            np.savez_compressed(f, schedule=record.pop('schedule'))
        os.replace(tmp, array_path)
        record.update(manifest_hash=digest(manifest), artifact=array_path.name, artifact_hash=file_hash(array_path),
                      protocol_hash=digest(proto))
        save_json(artifact, record)  # JSON is the commit marker, written last.
        log(args.output, f'DONE {completed+1}/{len(work)} {model_id} CVaR={record["f1"]:.6g} p={record["exceedance_probability_any"]:.6g}')


def summarize(args):
    records, manifests, groups = [], [], {}
    for path in args.results_root.rglob('manifest.json'):
        m = json.loads(path.read_text(encoding='utf-8'))
        if m.get('protocol', {}).get('version') == VERSION: manifests.append((path, m))
    if not manifests: raise ValueError('No v11 result manifests found')
    protocols = {m['protocol_hash'] for _, m in manifests}
    if len(protocols) != 1: raise ValueError('Mixed code/data protocols; cannot pool results')
    seen = set()
    coverage = []
    for path, manifest in manifests:
        valid = 0
        for p in path.parent.glob('*.json'):
            if p.name == 'manifest.json': continue
            row = json.loads(p.read_text(encoding='utf-8'))
            if 'manifest_hash' not in row: continue
            if row['manifest_hash'] != digest(manifest): raise ValueError(f'Manifest mismatch: {p}')
            if file_hash(p.parent/row['artifact']) != row['artifact_hash']: raise ValueError(f'Corrupt artifact: {p}')
            key = tuple(row[k] for k in ('stage','profile','event_id','condition','strategy','algorithm','seed_index'))
            if key in seen: raise ValueError(f'Duplicate run: {key}')
            seen.add(key); records.append(row); valid += 1
        coverage.append(dict(directory=str(path.parent), expected=manifest['expected_runs'], completed=valid))
    save_json(args.output/'coverage.json', dict(blocks=coverage, publication_ready=False))
    if not records:
        log(args.output, 'No completed v11 results; no numeric manuscript cells generated.')
        return
    profiles = {r['profile'] for r in records}
    if len(profiles) != 1: raise ValueError('Do not pool screening and publication profiles')
    frame = pd.DataFrame([{k:v for k,v in r.items() if k not in ('ledger','feasible_front')} for r in records])
    save_csv(args.output/'all_completed_runs.csv', frame)
    mech = frame[frame.stage == 'mechanisms']
    if not mech.empty:
        keys = ['event_id','condition','stress_factor','strategy']
        columns = ['f1','f2','f3','exceedance_probability_any','planning_all_feasible','max_q_safe_ratio',
                   'minimum_safety_margin_m3s','peak_reduction_pct','physical_violation','seconds']
        aggregate = mech.groupby(keys)[columns].agg(['mean','std','count']).reset_index()
        aggregate.columns = ['_'.join(c).rstrip('_') for c in aggregate.columns]
        for num, title in [(10,'mechanisms'),(11,'pressure'),(13,'constraints'),(18,'diagnostics')]:
            save_csv(args.output/f'table{num}_{title}.csv', aggregate)
        save_csv(args.output/'table12_execution.csv', mech[['event_id','condition','strategy','seed_index','execution_days','epsilon_sum','planning_all_feasible']])
    algo_records = [r for r in records if r['stage']=='algorithms']
    indicator_rows = []
    reference_metadata = []
    for key in sorted({(r['event_id'], r['condition']) for r in algo_records}):
        rows = [r for r in algo_records if (r['event_id'],r['condition']) == key]
        fronts = [np.array(r['feasible_front'],float).reshape(-1,3) for r in rows]
        if any(len(f) for f in fronts):
            vals, reference, ideal, nadir = common_reference_indicators(fronts)
            reference_metadata.append(dict(event_id=key[0], condition=key[1], ideal=ideal,nadir=nadir,reference=reference,hv_reference=[1.1]*3))
        else: vals = [dict(hv=0., igd=None)]*len(rows)
        for r, v in zip(rows, vals):
            indicator_rows.append(dict(event_id=key[0], condition=key[1], algorithm=r['algorithm'],
                 seed_index=r['seed_index'], seconds=r['seconds'], evaluations=r['evaluations'],
                 feasible_front_size=len(r['feasible_front']), hv=v['hv'],
                 igd=v['igd'] if v['igd'] is not None and np.isfinite(v['igd']) else None))
    if indicator_rows:
        indicators = pd.DataFrame(indicator_rows)
        save_csv(args.output/'table14_algorithms.csv', indicators)
        save_csv(args.output/'table15_cost.csv', indicators[['event_id','condition','algorithm','seed_index','seconds','evaluations']])
        ranks = indicators.groupby(['event_id','condition','algorithm']).hv.mean().unstack()
        save_csv(args.output/'table17_ranks.csv', ranks.rank(axis=1, ascending=False).reset_index())
        save_json(args.output/'reference_fronts.json', reference_metadata)
    save_json(args.output/'statistics.json', statistical_report(records, args.data_dir, manifests[0][1]['protocol']['tail_days']))
    log(args.output, f'SUMMARY {len(records)} completed runs; only v11 verified artifacts included; no Word auto-fill of missing values')


def statistical_report(records, data_dir, tail):
    from scipy.stats import friedmanchisquare
    events = pd.read_csv(data_dir/'publication_events_v3.csv', parse_dates=['start','end'])
    grouping = event_groups(events, tail)
    out = dict(independent_unit='overlap-connected episode, not random seed', episode_groups=grouping,
               interpretation='exploratory; shared years/system and small episode count limit independence', mechanism_pairs=[])
    for condition in ['normal','matched']:
        subset = [r for r in records if r['stage']=='mechanisms' and r['condition']==condition]
        for metric in ['f1','exceedance_probability_any','f3']:
            for left,right in [('no_budget','fixed_budget'),('fixed_budget','dynamic_budget'),('dynamic_budget','full_method')]:
                a = {(r['event_id'],r['seed_index']):r[metric] for r in subset if r['strategy']==left}
                b = {(r['event_id'],r['seed_index']):r[metric] for r in subset if r['strategy']==right}
                keys = sorted(a.keys() & b.keys())
                if not keys: continue
                differences = pd.DataFrame([dict(group=grouping[e],event=e,delta=b[(e,s)]-a[(e,s)]) for e,s in keys])
                # Equal weight per event, then per hydrological episode.
                values = differences.groupby(['group','event']).delta.mean().groupby('group').mean().to_numpy()
                rng = np.random.default_rng(137)
                boots = rng.choice(values,(2000,len(values)),replace=True).mean(axis=1)
                out['mechanism_pairs'].append(dict(condition=condition, metric=metric, contrast=f'{right} minus {left}',
                    n_paired_runs=len(keys), n_episodes=len(values), mean_difference=float(values.mean()),
                    exploratory_cluster_bootstrap_ci=np.quantile(boots,[.025,.975]).tolist()))
    # Algorithm test only on complete paired episode blocks for one condition.
    out['algorithm_tests'] = []
    for condition in ['normal','matched']:
        rows = [r for r in records if r['stage']=='algorithms' and r['condition']==condition]
        # Objective-wise tests avoid inventing an aggregate rank weight.
        for metric in ['f1','f2','f3']:
            if not rows: continue
            frame = pd.DataFrame(rows)
            frame['episode'] = frame.event_id.map(grouping)
            table = frame.groupby(['episode','event_id','algorithm'])[metric].mean().groupby(['episode','algorithm']).mean().unstack().reindex(columns=ALGORITHMS).dropna()
            if len(table)<3:
                out['algorithm_tests'].append(dict(condition=condition,metric=metric,status='insufficient_complete_episodes',n_episodes=len(table)))
                continue
            if np.all(np.ptp(table.to_numpy(),axis=1)==0):
                stat,p=0.,1.
            else:
                test=friedmanchisquare(*[table[c].to_numpy() for c in ALGORITHMS]); stat,p=float(test.statistic),float(test.pvalue)
            out['algorithm_tests'].append(dict(condition=condition,metric=metric,n_episodes=len(table),friedman_statistic=stat,p_raw=p))
    tests = [x for x in out['algorithm_tests'] if 'p_raw' in x]
    ordered = sorted(tests,key=lambda x:x['p_raw'])
    previous=0.
    for i,item in enumerate(ordered):
        previous=max(previous,min(1.,(len(ordered)-i)*item['p_raw'])); item['p_holm_across_reported_tests']=previous
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', required=True, choices=['audit','pressure','mechanisms','algorithms','summarize'])
    parser.add_argument('--profile', choices=PROFILES, default='screening_fast')
    parser.add_argument('--event-ids', default='P01,P02,P03')
    parser.add_argument('--data-dir', type=Path, default=ROOT/'data')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--results-root', type=Path, default=ROOT/'data/publication_v11')
    parser.add_argument('--pressure-plan', type=Path)
    parser.add_argument('--post-event-days', type=int, default=5)
    parser.add_argument('--safe-q', type=float, default=SAFE_Q)
    parser.add_argument('--chance-margin', type=float, default=.05)
    parser.add_argument('--stress-factors', default='1,1.5,2,3,4,5,6')
    parser.add_argument('--pressure-scenarios', type=int, default=256)
    parser.add_argument('--target-low', type=float, default=.2)
    parser.add_argument('--target-high', type=float, default=.8)
    parser.add_argument('--seed-indices')
    parser.add_argument('--algorithms', default=','.join(ALGORITHMS))
    parser.add_argument('--allow-exploratory-transfer', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    args=parser.parse_args()
    args.event_ids=args.event_ids.split(',')
    args.stress_factors=sorted(set(float(x) for x in args.stress_factors.split(',')))
    args.algorithms=args.algorithms.split(',')
    args.seed_indices=None if args.seed_indices is None else [int(x) for x in args.seed_indices.split(',')]
    if not 0<args.target_low<args.target_high<1 or args.safe_q<=0 or not 0<args.chance_margin<1:
        parser.error('Invalid pressure/threshold/margin')
    if args.post_event_days<0 or args.pressure_scenarios<2 or any(x<1 or not np.isfinite(x) for x in args.stress_factors):
        parser.error('Invalid tail, samples or stress factors')
    if set(args.algorithms)-set(ALGORITHMS): parser.error('Unknown algorithm')
    args.output.mkdir(parents=True,exist_ok=True)
    with output_lock(args.output):
        if args.stage=='summarize': summarize(args); return
        forcing,events,params,calibration_audit,hashes=load_data(args.data_dir)
        if set(args.event_ids)-set(events.event_id): parser.error('Unknown event ID')
        selected=events[events.event_id.isin(args.event_ids)].copy()
        proto=protocol(args,hashes)
        if args.stage=='audit': audit(args,forcing,events,calibration_audit,proto); return
        model=fit_variability(forcing)
        if args.stage=='pressure':
            if not args.allow_exploratory_transfer: parser.error('Pressure design also requires --allow-exploratory-transfer')
            if (args.output/'pressure_plan.json').exists(): parser.error('Pressure plan exists. Use a new directory; never overwrite frozen factors.')
            pressure(args,forcing,selected,params,model,proto); return
        if args.pressure_plan is None: parser.error('--pressure-plan required')
        experiments(args,forcing,selected,params,model,proto)


if __name__=='__main__':
    main()
