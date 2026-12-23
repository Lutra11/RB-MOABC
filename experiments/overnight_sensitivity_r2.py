#!/usr/bin/env python
"""Overnight orchestrator for the Risk-R2 operator-parameter sensitivity campaign.

Design (see response letter R2#2 / R2#3):
  - Events P01-P03, matched stress, screening profile, seeds 0-4 (identical
    pairing to the frozen ablation campaign so results are comparable).
  - 14 one-factor-at-a-time levels (base + 13 perturbed): temporal-transfer
    band U(lo,hi), lead window, adaptive-scheduler floor pmin, Q-learning
    rate rho, scout threshold limit.
  - Sens-base regression lock: the 'base' level must reproduce the frozen
    ablation-'full' records bit-for-bit (same seeds, same matched factors),
    proving the parameterization did not alter the submitted default path.

Sharding: one runner invocation per (event, seed) -> 15 shards x 14 levels.
Slowest event first (P02). 4 workers, RAM guard downgrade to 2, retry x4.
Idempotent: logs/<task>.done markers skip completed shards on relaunch.
"""
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = ROOT / ".venv" / "Scripts" / "python.exe"
RUNNER = ROOT / "experiments" / "run_publication_risk_r2.py"
R39400 = ROOT / "data" / "publication_risk_r2_r39400"
NARROW = R39400 / "pressure_narrow" / "pressure_plan.json"
GATE_FILE = R39400 / "gates" / "confirmation" / "screening_gate.json"
ABLATION = R39400 / "ablation"
OUT = ROOT / "data" / "sensitivity_r2"
LOGDIR = OUT / "logs"
LOG = OUT / "orchestrator.log"

WORKERS = 4
MAX_RETRY = 4
EVENTS = ("P02", "P01", "P03")   # slowest first
SEEDS = tuple(range(5))
SENS_LABELS = ("base", "narrow", "wide", "upper_only", "inner",
               "L1", "L2", "L8", "p01", "p10", "r10", "r35", "lim15", "lim60")

ENV = dict(os.environ)
ENV.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
           MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")


def available_ram_gb() -> float:
    import ctypes

    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

    stat = MEMORYSTATUSEX()
    stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
    return stat.ullAvailPhys / 1e9


def log(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def task_done(name: str) -> bool:
    return (LOGDIR / f"{name}.done").exists()


def mark_done(name: str) -> None:
    (LOGDIR / f"{name}.done").write_text(
        time.strftime("%Y-%m-%dT%H:%M:%S") + "\n", encoding="utf-8")


def run_task(name: str, args: list[str]) -> bool:
    if task_done(name):
        log(f"SKIP {name} (done marker)")
        return True
    output_dir = Path(args[args.index("--output") + 1])
    has_manifest = (output_dir / "manifest.json").exists()
    attempt, ok = 0, False
    while attempt < MAX_RETRY and not ok:
        attempt += 1
        resume = attempt > 1 or has_manifest
        cmd = [str(PY), str(RUNNER), *args, "--allow-exploratory-transfer"]
        if resume:
            cmd.append("--resume")
        started = time.time()
        log(f"START {name} attempt {attempt} resume={resume}")
        task_log = LOGDIR / f"{name}.log"
        try:
            with task_log.open("a", encoding="utf-8") as handle:
                proc = subprocess.run(cmd, cwd=str(ROOT), stdout=handle,
                                      stderr=subprocess.STDOUT, env=ENV)
            ok = proc.returncode == 0
        except Exception as exc:  # noqa: BLE001
            log(f"EXCEPTION {name}: {exc}")
            ok = False
        elapsed = time.time() - started
        if ok:
            log(f"OK {name} in {elapsed/60:.1f} min")
        else:
            log(f"FAIL {name} rc={getattr(proc, 'returncode', '?')} "
                f"after {elapsed/60:.1f} min (log: {task_log})")
            if attempt < MAX_RETRY:
                time.sleep(60)
    if ok:
        mark_done(name)
    return ok


def sens_task(event: str, seed: int) -> tuple[str, list[str]]:
    name = f"sens_{event}_s{seed:02d}"
    args = ["--stage", "sensitivity", "--profile", "screening",
            "--event-ids", event, "--pressure-plan", str(NARROW),
            "--gate-file", str(GATE_FILE),
            "--seed-indices", str(seed),
            "--output", str(OUT / f"{event}_s{seed:02d}")]
    return name, args


def regression_lock() -> bool:
    """The 'base' level must reproduce frozen ablation-'full' bit-for-bit.

    Compares f1 / exceedance probability / tail-peak CVaR95 for all
    (event, seed) pairs. Any mismatch aborts the campaign: it would mean the
    parameterization changed the submitted default path.
    """
    sys.path.insert(0, str(ROOT))
    mismatch = 0
    checked = 0
    for event in EVENTS:
        for seed in SEEDS:
            sens_file = OUT / f"{event}_s{seed:02d}" / \
                f"{event}_matched_full_method_full_MOABC_s{seed:02d}_base.json"
            abl_file = ABLATION / f"{event}_s{seed:02d}" / \
                f"{event}_matched_full_method_full_MOABC_s{seed:02d}.json"
            if not sens_file.exists() or not abl_file.exists():
                log(f"REGRESSION missing {sens_file.name} or {abl_file.name}")
                mismatch += 1
                continue
            sens = json.loads(sens_file.read_text(encoding="utf-8"))
            abl = json.loads(abl_file.read_text(encoding="utf-8"))
            checked += 1
            for key in ("f1", "exceedance_probability_any", "tail_peak_ratio_cvar95"):
                a, b = sens.get(key), abl.get(key)
                if a is None or b is None or abs(float(a) - float(b)) > 1e-12 * max(1.0, abs(float(b))):
                    log(f"REGRESSION MISMATCH {event} s{seed} {key}: "
                        f"base={a} ablation_full={b}")
                    mismatch += 1
    log(f"REGRESSION LOCK checked={checked} mismatches={mismatch}")
    return mismatch == 0


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    LOGDIR.mkdir(parents=True, exist_ok=True)
    global WORKERS
    ram = available_ram_gb()
    if ram < 4.0 and WORKERS > 2:
        log(f"Low RAM ({ram:.1f} GB avail) - reducing workers 4 -> 2")
        WORKERS = 2
    log(f"=== SENSITIVITY CAMPAIGN START workers={WORKERS} max_retry={MAX_RETRY} "
        f"ram_avail={ram:.1f}GB levels={len(SENS_LABELS)} ===")

    tasks = [sens_task(e, s) for e in EVENTS for s in SEEDS]
    todo = [(n, a) for n, a in tasks if not task_done(n)]
    log(f"PHASE sens: {len(todo)}/{len(tasks)} shards, {WORKERS} workers")
    if todo:
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            results = list(pool.map(lambda t: run_task(t[0], t[1]), todo))
        if not all(results):
            failed = [n for n, r in zip((n for n, _ in todo), results) if not r]
            log(f"PHASE sens FAILED tasks: {failed}")
            return 1
    log("PHASE sens COMPLETE")

    if not regression_lock():
        log("ABORT: sens-base regression lock failed - results invalid")
        return 2

    # Coverage check: 15 shards x 14 levels = 210 records
    count = 0
    for shard in OUT.glob("P0*_s*"):
        count += len([f for f in shard.glob("*.json")
                      if f.name != "manifest.json" and "checkpoint" not in f.parts[-1]])
    log(f"COVERAGE records={count}/210")
    if count != 210:
        log(f"ABORT: expected 210 records, found {count}")
        return 3

    log("=== SENSITIVITY CAMPAIGN COMPLETE ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
