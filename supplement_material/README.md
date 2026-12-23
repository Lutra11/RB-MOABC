# Supplementary Table Data — HSJ-2026-1071 First Revision

Data files behind the supplementary tables and the revision's new analyses. Each `SP-*.csv` file is numbered in the order of the tables in *Supplementary Materials*; `SP-9`/`SP-10` back the new Section 4.7 sensitivity analyses added in this revision. All numbers in the tables can be reproduced from these files. CSV encoding: UTF-8 (BOM), comma-separated.

| File | Corresponds to | Contents | Data rows | Source |
|---|---|---|---|---|
| SP-1.csv | Table S1 | Methodological features of related reservoir studies vs. this study (qualitative comparison matrix) | 5 | Manuscript literature review |
| SP-2.csv | Table S2 | Engineering standards and reservoir documents used to specify flood-control constraints | 5 | GB/SL standards; reservoir operation documents |
| SP-3.csv | Table S3 | Full event-by-strategy objective matrix, per-seed records: 8 events × 2 forcing conditions (normal / matched stress) × 4 strategies × 5 seeds; f1, f2, f3, P_ex, CVaR95, peak attenuation, violation metrics | 320 | r39400 screening (P01–P03) + mechanisms (P04–P08) campaigns |
| SP-4.csv | Table S4 | Matched-stress subset of SP-3 (per-seed records of the risk-diagnostics table) | 160 | r39400, matched condition only |
| SP-5.csv | Table S5 | Continuous-risk pressure-matching grid: 8 events × stress factors with objectives and diagnostics at each factor; column `is_matched_factor` marks the adopted factor per event | 1,256 | r39400 pressure_wide grid (narrow grid is a subset) |
| SP-6.csv | Tables S6/S7 | Six-optimizer comparison, per-seed records: 6 algorithms × 8 events × 2 conditions × 10 seeds, full-method configuration | 960 | r39400 algorithms campaign |
| SP-7.csv | Tables S6/S7 | Aggregated algorithm comparison: mean rank (by per-event f1), f1/f2/f3 means (matched), common hypervolume (both conditions), per-event rank trace | 6 | Aggregated from SP-6 + table14 HV |
| SP-8.csv | Table S8 | Upstream inflow-error propagation: replay of archived dispatch schedules under above-Wudongde local inflow ×0.8/1.0/1.2, all events and strategies | 96 | r39400 upstream_error_propagation |
| SP-9.csv | Manuscript Table (Sec. 4.7) | Upstream inflow sensitivity δ = −20/−10/0/+10/+20%: Q_peak at Yichang, peak-timing shift, budget redistribution D_ε, schedule deviation D_R, f1, p_exc, f3; means over 5 seeds paired to the δ=0 baseline | 40 | inflow_sensitivity campaign (8 events × 5 δ) |
| SP-10.csv | New operator-parameter sensitivity (R2 response) | One-factor-at-a-time operator-parameter sensitivity: 14 levels × 3 events × 5 seeds. Parameters: transfer band U(lo,hi), lead-transfer window, scheduler floor pmin, Q-learning rate rho, scout threshold limit. Includes per-run objectives and diagnostics; `base` level reproduces the submitted defaults bit-for-bit (regression-locked against the frozen ablation records) | 210 | sensitivity_r2 campaign (this revision) |

## Column notes (shared by SP-3/SP-4/SP-6/SP-10)

- `f1` — CVaR (95%) of the scenario-mean exceedance ratio q/Q_safe − 1 (minimize)
- `f2` — forced spill + deficit volume (10⁸ m³, minimize)
- `f3` — release ramp deviation (minimize)
- `exceedance_probability_any` (P_ex) — fraction of evaluation scenarios with any exceedance
- `tail_peak_ratio_cvar95` — tail-peak CVaR at the 95% level
- `peak_reduction_pct` — peak attenuation vs. unregulated routing (negative = peak increase)
- `max_q_safe_ratio` — maximum release / safety-threshold ratio
- `plan_constraint_violation`, `hard_physical_violation` — plan-level and physical violations
- `condition` — `normal` (historical forcing) / `matched` (synthetic stress at the event's matched factor)
- `strategy` — `no_budget` / `fixed_budget` / `dynamic_budget` / `full_method`

