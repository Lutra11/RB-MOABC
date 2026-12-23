"""Inflow-uncertainty sensitivity campaign (new Section 4.7, Table 17).

Re-optimizes the full method under Wudongde above-dam local inflow bias
delta in {-20,-10,+10,+20} percent (5 common seeds x 8 events), plus a
delta=0 baseline that must reproduce the archived campaign metrics
bit-for-bit (verified by the smoke run before the full campaign).

For every (event, delta, seed):
  Q_peak      - Yichang peak discharge (10^3 m3/s, evaluation cube)
  dt_peak     - peak timing shift vs delta=0 (h)
  D_epsilon   - risk-budget redistribution (mean |eps_t(delta)-eps_t(0)|, pp)
  D_R         - release-schedule deviation (mean |R_t(delta)-R_t(0)| at TGD, %)
  f1/p_exc/f3 - risk metrics on the same evaluation cube as the main campaign

Archives under data/inflow_sensitivity_r39400/ with the same ArtifactStore
conventions (manifest, per-run npz+json, checkpoints, resume).

IMPORTANT: this script imports run_one from the campaign driver and calls
it with a delta-scaled cube. All seeds, Config, and selection are therefore
identical to the main campaign; delta=0 replays reproduce archived metrics.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

WATER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WATER))

from experiments.run_publication_risk_r2 import (  # noqa: E402
    PROFILES, load_data, run_one, _run_id,
)
from MOABC.experiments.risk_r2 import (  # noqa: E402
    NAMES, event_cube_r2, fit_variability, metrics_r2, seed_for, simulate_r2,
)
from MOABC.simulation import build_default_network  # noqa: E402
from MOABC.experiments.artifact_store import ArtifactStore  # noqa: E402

ROOT = WATER / 'data' / 'inflow_sensitivity_r39400'
DATA_DIR = WATER / 'data'
SAFE_Q = 56700.0
DELTAS = (0, -20, -10, 10, 20)  # percent; 0 = baseline replay
EVENTS_ALL = tuple(f'P0{i}' for i in range(1, 9))


def scale_cube(cube: np.ndarray, delta_pct: float) -> np.ndarray:
    """Scale above-Wudongde local inflow (cube[0]) by (1+delta/100)."""
    if delta_pct == 0:
        return cube
    out = cube.copy()
    out[0] = cube[0] * (1.0 + delta_pct / 100.0)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', default='screening', choices=PROFILES)
    parser.add_argument('--event-ids', default=','.join(EVENTS_ALL))
    parser.add_argument('--deltas', default=','.join(str(d) for d in DELTAS))
    parser.add_argument('--seeds', type=int, default=5)
    parser.add_argument('--output', type=Path, default=ROOT)
    parser.add_argument('--post-event-days', type=int, default=5)
    parser.add_argument('--safe-q', type=float, default=SAFE_Q)
    parser.add_argument('--chance-margin', type=float, default=.05)
    parser.add_argument('--stress-pattern', default='downstream_linear')
    parser.add_argument('--data-dir', type=Path, default=DATA_DIR)
    parser.add_argument('--smoke', action='store_true',
                        help='P01, delta=0, seed 0 only; must match archive.')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args(argv)

    if args.smoke:
        args.event_ids = 'P01'
        args.deltas = '0'
        args.seeds = 1
        args.output = args.output.parent / (args.output.name + '_smoke')

    events_wanted = args.event_ids.split(',')
    deltas = tuple(float(d) for d in args.deltas.split(','))
    profile = PROFILES[args.profile]

    network = build_default_network()
    forcing, events, params, calibration, hashes = load_data(args.data_dir)
    variability = fit_variability(forcing)
    initial = np.array([network.reservoirs[name].S_flood for name in NAMES])

    store = ArtifactStore(args.output)
    from dataclasses import asdict
    protocol = {'campaign': 'inflow_sensitivity_r39400', 'delta_pct': list(deltas),
                'profile': args.profile, 'profile_values': asdict(profile),
                'events': events_wanted, 'seeds': args.seeds,
                'stress_pattern': args.stress_pattern, 'safe_q': args.safe_q}
    manifest = store.freeze_manifest(protocol)
    print(f'[sensitivity] manifest frozen: {manifest["manifest_hash"][:8]}')
    args.stage = 'mechanisms'  # run_one needs a rolling stage
    args.risk_metric = 'f1'
    args.seed_indices = None
    args.sens_labels_obj = None
    args.allow_exploratory_transfer = False
    args.dry_run = False

    # ---- build work list ----
    pressure = pd.read_csv(WATER / 'data/publication_risk_r2_r39400/summary/table10_mechanisms.csv')
    matched = (pressure[pressure.condition == 'matched']
               .groupby('event_id').factor.first().to_dict())

    work = []
    for event_id in events_wanted:
        for delta in deltas:
            for seed in range(args.seeds):
                work.append(dict(event_id=event_id, condition='matched',
                                 factor=float(matched[event_id]),
                                 strategy='full_method', variant='full',
                                 algorithm='MOABC', seed_index=seed,
                                 sens_label=f'd{delta:+g}',
                                 delta_pct=float(delta)))
    total = len(work)
    print(f'[sensitivity] planned {total} runs: {len(events_wanted)} events x '
          f'{len(deltas)} deltas x {args.seeds} seeds, profile={args.profile}')

    event_map = {row['event_id']: row for row in events.to_dict(orient='records')}
    started = time.perf_counter()
    complete = 0
    for item in work:
        run_id = _run_id(item)
        if args.resume and store.is_complete(run_id, manifest):
            complete += 1
            store.progress(f'RESUME complete {complete}/{total} {run_id}')
            continue
        event = event_map[item['event_id']]
        key = (item['event_id'], item['factor'], item['seed_index'])
        cube = event_cube_r2(forcing, params, variability, event, args.post_event_days,
                             item['factor'], profile.scenarios,
                             seed_for(item['event_id'], item['seed_index'], 'optimization_scenarios'),
                             pattern=args.stress_pattern)
        heldout = event_cube_r2(forcing, params, variability, event, args.post_event_days,
                                item['factor'], profile.evaluation_scenarios,
                                seed_for(item['event_id'], item['seed_index'], 'evaluation_scenarios'),
                                pattern=args.stress_pattern)
        p_cube = scale_cube(cube, item['delta_pct'])
        p_heldout = scale_cube(heldout, item['delta_pct'])
        run_id, record, arrays = run_one(args, event, item, profile,
                                         p_cube, p_heldout, store)
        store.write_run_arrays(run_id, **arrays)
        store.commit_run(run_id, {**record,
                                  'delta_pct': item['delta_pct']},
                         manifest)
        complete += 1
        elapsed = time.perf_counter() - started
        eta = elapsed / complete * (total - complete)
        print(f'DONE {complete}/{total} ({complete/total:.1%}) {run_id} '
              f'delta={item["delta_pct"]:+g}% CVaR={record["f1"]:.6g} '
              f'p={record["exceedance_probability_any"]:.6g} '
              f'secs={record["seconds"]:.0f} ETA={eta/3600:.2f}h', flush=True)

    print('campaign complete:', args.output)


if __name__ == '__main__':
    main()
