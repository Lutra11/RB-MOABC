"""Upstream inflow-error propagation experiment (R1#1 / R2#5 response).

Replays ARCHIVED dispatch schedules (full_method, seed 0) from the r39400
campaign under perturbed upstream local inflow: the above-Wudongde local
inflow cube[0] scaled by 0.8 / 1.0 / 1.2. Evaluation-only replay: the
question is how committed schedules' risk metrics move when the inflow
boundary is biased -- exactly how an upstream boundary error propagates.

Uses ONLY public functions of the campaign driver (same loaders, seeds,
cube builder), so the scale=1.0 baseline reproduces the archived metrics.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

WATER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WATER))

from MOABC.experiments.risk_r2 import (  # noqa: E402
    NAMES, event_cube_r2, fit_variability, metrics_r2, seed_for, simulate_r2,
)
from MOABC.simulation import build_default_network  # noqa: E402

ROOT = WATER / 'data' / 'publication_risk_r2_r39400'
SCREEN = ROOT / 'screening'
DATA_DIR = WATER / 'data'
SAFE_Q = 56700.0
SCALES = [0.8, 1.0, 1.2]


def main() -> None:
    network = build_default_network()

    class A:  # minimal args stand-in for loaders that need it
        pass
    args = A()
    from experiments.run_publication_risk_r2 import PROFILES, load_data
    forcing, events, params, calibration, hashes = load_data(DATA_DIR)
    variability = fit_variability(forcing)

    initial = np.array([network.reservoirs[name].S_flood for name in NAMES])

    rows = []
    for stage_dir in ('screening', 'mechanisms_all'):
        for sub in sorted((ROOT / stage_dir).glob('P0*_s00')):
            for npz_path in sorted(sub.glob('P0*_matched_*_MOABC_s00.npz')):
                meta = json.loads((sub / (npz_path.stem + '.json')).read_text(encoding='utf-8'))
                z = np.load(npz_path, allow_pickle=False)
                schedule = z['schedule']
                event_id = meta['event_id']
                event = events[events.event_id == event_id].iloc[0].to_dict()
                profile = PROFILES[meta.get('profile', 'screening')]

                cube = event_cube_r2(
                    forcing, params, variability, event, 5,
                    float(meta['factor']), profile.evaluation_scenarios,
                    seed_for(event_id, 0, 'evaluation_scenarios'),
                    pattern='downstream_linear')

                for scale in SCALES:
                    perturbed = cube.copy()
                    perturbed[0] = cube[0] * scale
                    result = simulate_r2(network, initial, perturbed, schedule)
                    m = metrics_r2(network, result, SAFE_Q)
                    rows.append({
                        'event_id': event_id, 'factor': float(meta['factor']),
                        'strategy': meta['strategy'], 'scale': scale,
                        **{k: float(v) for k, v in m.items()},
                    })
                    print(event_id, meta['strategy'], scale,
                          'f1=', f"{m['f1']:.4f}", 'p=', f"{m['exceedance_probability_any']:.4f}")

    df = pd.DataFrame(rows)
    out_csv = ROOT / 'upstream_error_propagation.csv'
    df.to_csv(out_csv, index=False)
    print('wrote', out_csv, len(df), 'rows')

    # summary: max |delta| of exceedance probability and CVaR vs scale=1
    base = df[df.scale == 1.0].set_index('event_id')
    summ = {}
    for scale in (0.8, 1.2):
        part = df[df.scale == scale].set_index('event_id')
        dp = (part['exceedance_probability_any'] - base['exceedance_probability_any']).abs()
        df1 = (part['f1'] - base['f1']).abs()
        summ[f'scale {scale}'] = {
            'max_abs_delta_P_ex': float(dp.max()),
            'max_abs_delta_f1': float(df1.max()),
            'mean_abs_delta_P_ex': float(dp.mean()),
        }
    (ROOT / 'upstream_error_propagation.json').write_text(
        json.dumps({'rows': rows, 'summary': summ}, indent=1), encoding='utf-8')
    print(json.dumps(summ, indent=1))


if __name__ == '__main__':
    main()
