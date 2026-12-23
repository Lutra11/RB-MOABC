"""Build Table 17 (inflow-uncertainty sensitivity) from the sensitivity campaign.

Per (event, delta) row, averaged over five common seeds (paired by seed):
  Q_peak   - Yichang peak discharge on the evaluation cube (10^3 m3/s)
  dt_peak  - shift of the scenario-mean hydrograph peak vs delta=0 (h)
  D_eps    - risk-budget redistribution: mean_t |eps_t(delta)-eps_t(0)| (pp)
  D_R      - release-schedule deviation: mean_{i,t} |R_{i,t}(delta)-R_{i,t}(0)|
             normalized per reservoir by the baseline mean release (%)
  f1, p_exc, f3 - risk metrics on the perturbed evaluation cube

delta=0 baselines are the archived main-campaign full-method runs
(screening for P01-P03, mechanisms_all for P04-P08) - no re-run needed
(the smoke replay verified bit-for-bit reproduction).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

WATER = Path(__file__).resolve().parents[1]
MAIN = WATER / 'data' / 'publication_risk_r2_r39400'
SENS = WATER / 'data' / 'inflow_sensitivity_r39400' / 'shards'
OUT = WATER / 'data' / 'inflow_sensitivity_r39400' / 'summary'
EVENTS = [f'P0{i}' for i in range(1, 9)]
SEEDS = (0, 1, 2, 3, 4)
NAMES = ('Wudongde', 'Baihetan', 'Xiluodu', 'Xiangjiaba', 'Three Gorges')


def baseline_dir(event: str) -> Path:
    return MAIN / ('screening' if event in ('P01', 'P02', 'P03') else 'mechanisms_all')


def load_run(folder: Path, run_id: str) -> tuple[dict, dict[str, np.ndarray]]:
    rec = json.loads((folder / f'{run_id}.json').read_text(encoding='utf-8'))
    z = np.load(folder / f'{run_id}.npz', allow_pickle=False)
    arrays = {k: np.asarray(z[k]) for k in z.files}
    z.close()
    return rec, arrays


def peak_time_h(q: np.ndarray, dt_h: float = 24.0) -> float:
    """Peak time (h) of the scenario-mean Yichang hydrograph.

    q: (time, scenarios) control-section flow; column 0 is the deterministic
    trace in these archives, so use columns 1: (random scenarios).
    """
    hydro = q.mean(axis=1)
    return float(np.argmax(hydro) * dt_h)


def main() -> None:
    rows = []
    for event in EVENTS:
        bdir = baseline_dir(event)
        # baselines per seed
        base = {}
        for s in SEEDS:
            rid = f'{event}_matched_full_method_full_MOABC_s{s:02d}'
            rec, arrays = load_run(bdir / f'{event}_s{s:02d}', rid)
            base[s] = (rec, arrays)
        for delta in (0, -20, -10, 10, 20):
            per_seed = []
            for s in SEEDS:
                if delta == 0:
                    rec, arrays = base[s]
                else:
                    rid = (f'{event}_matched_full_method_full_MOABC_s{s:02d}'
                           f'_d{delta:+g}')
                    rec, arrays = load_run(SENS / event, rid)
                b_rec, b_arr = base[s]
                q, b_q = arrays['outlet_flow'], b_arr['outlet_flow']
                # Yichang flow is the terminal row of the routing result; the
                # archived q cube stores (time, scen+1) with col 0 deterministic.
                qy, b_qy = q[:, 1:], b_q[:, 1:]
                dt_peak = peak_time_h(qy) - peak_time_h(b_qy)
                eps = arrays['risk_budget_executed']
                b_eps = b_arr['risk_budget_executed']
                n = min(len(eps), len(b_eps))
                d_eps = float(np.mean(np.abs(eps[:n] - b_eps[:n])) * 100.0)
                sched = arrays['schedule']
                b_sched = b_arr['schedule']
                nt = min(sched.shape[1], b_sched.shape[1])
                rel = []
                for i in range(5):
                    denom = float(np.mean(b_sched[i, :nt])) or 1.0
                    rel.append(np.mean(np.abs(sched[i, :nt] - b_sched[i, :nt])) / denom)
                d_r = float(np.mean(rel) * 100.0)
                per_seed.append(dict(
                    q_peak=rec['max_control_q_m3s'] / 1000.0,
                    dt_peak_h=dt_peak,
                    d_eps_pp=d_eps,
                    d_r_pct=d_r,
                    f1=rec['f1'],
                    p_exc=rec['exceedance_probability_any'] * 100.0,
                    f3=rec['f3'],
                ))
            agg = pd.DataFrame(per_seed).mean()
            rows.append(dict(
                event=event, delta=delta,
                Q_peak=round(agg['q_peak'], 2),
                dt_peak_h=round(agg['dt_peak_h'], 0),
                D_eps_pp=round(agg['d_eps_pp'], 3),
                D_R_pct=round(agg['d_r_pct'], 2),
                f1=round(agg['f1'], 4),
                p_exc=round(agg['p_exc'], 2),
                f3=round(agg['f3'], 4),
                f1_std=round(pd.DataFrame(per_seed)['f1'].std(), 4),
                p_exc_std=round(pd.DataFrame(per_seed)['p_exc'].std(), 2),
            ))
            print(f"{event} delta={delta:+3d}%  Q_peak={agg['q_peak']:.2f}  "
                  f"dt={agg['dt_peak_h']:+.0f}h  D_eps={agg['d_eps_pp']:.3f}pp  "
                  f"D_R={agg['d_r_pct']:.2f}%  f1={agg['f1']:.4f}  "
                  f"p={agg['p_exc']:.2f}%  f3={agg['f3']:.4f}")

    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / 'table17_inflow_sensitivity.csv', index=False)
    print('wrote', OUT / 'table17_inflow_sensitivity.csv', len(df), 'rows')

    # LaTeX body (table* full width, grouped header)
    name = {'P01': 'P01', 'P02': 'P02', 'P03': 'P03', 'P04': 'P04',
            'P05': 'P05', 'P06': 'P06', 'P07': 'P07', 'P08': 'P08'}
    lines = []
    for r in rows:
        if r['delta'] == 0:
            lines.append(
                f" \\textcolor{{red}}{{{r['event']}}} & \\textcolor{{red}}{{0}} & "
                f"\\textcolor{{red}}{{{r['Q_peak']:.2f}}} & \\textcolor{{red}}{{0}} & "
                f"\\textcolor{{red}}{{0}} & \\textcolor{{red}}{{0}} & "
                f"\\textcolor{{red}}{{{r['f1']:.4f}}} & \\textcolor{{red}}{{{r['p_exc']:.2f}}} & "
                f"\\textcolor{{red}}{{{r['f3']:.4f}}} \\\\")
        else:
            lines.append(
                f"  & \\textcolor{{red}}{{{r['delta']:+d}}} & "
                f"\\textcolor{{red}}{{{r['Q_peak']:.2f}}} & "
                f"\\textcolor{{red}}{{{r['dt_peak_h']:+.0f}}} & "
                f"\\textcolor{{red}}{{{r['D_eps_pp']:.3f}}} & "
                f"\\textcolor{{red}}{{{r['D_R_pct']:.2f}}} & "
                f"\\textcolor{{red}}{{{r['f1']:.4f}}} & "
                f"\\textcolor{{red}}{{{r['p_exc']:.2f}}} & "
                f"\\textcolor{{red}}{{{r['f3']:.4f}}} \\\\")
    (OUT / 'table17_rows.tex').write_text('\n'.join(lines), encoding='utf-8')
    print('wrote', OUT / 'table17_rows.tex')


if __name__ == '__main__':
    sys.exit(main())
