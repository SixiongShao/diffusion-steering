"""Coverage and worst rollout error on archived cluster test root 000 (five high combined shocks)."""

import argparse
import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(key, "1")
os.environ.setdefault("POT_BACKEND_DISABLE_PYTORCH", "1")

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr

from cluster_nn_libraries import build_libraries
from cluster_nn_rollout import prepare_context, run_library


BUDGETS = (0, 1, 8, 16, 32, 64)
ROOT = Path(__file__).resolve().parent


def initialize_worker(project, archive):
    global context
    context = prepare_context(project, archive)


def evaluate_draw(job):
    repeat, features, actions = job
    distances, errors = [], []
    for budget in BUDGETS[1:]:
        d, e = run_library(context, features[:budget], actions[:budget])
        distances.append(d)
        errors.append(e)
    return repeat, np.stack(distances), np.stack(errors)


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def coverage_summary(r, budgets, gaps, calibration_distances, ordinary):
    # One draw in p_k corresponds to a whole episode, including its 16 correlated labels.
    p = (calibration_distances <= r).mean(axis=0)
    missing = ordinary > r
    rows = []
    for b in budgets:
        h = gaps[b]
        total = np.sum((1 - p[missing]) ** b)
        rows.append(
            dict(
                budget=b,
                r=r,
                n=len(h),
                failure=np.mean(h > r),
                union_bound=min(1.0, total),
                raw_union_sum=total,
                ordinary_gap_steps=int(missing.sum()),
            )
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project", type=Path, default=ROOT, help="Run directory containing ordinary data"
    )
    parser.add_argument(
        "--archive", type=Path, help="Directory with the archived cluster-five-shocks run"
    )
    parser.add_argument("--out", type=Path, default=ROOT / "results/cluster-nn-scope")
    parser.add_argument("--draws", type=int, default=100)
    parser.add_argument("--calibration", type=int, default=1024)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if min(args.draws, args.calibration, args.workers) < 1:
        parser.error("Draws, calibration episodes and workers must be positive")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    project = args.project.resolve()
    archive = (args.archive or project / "results/cluster-five-shocks").resolve()
    ctx = prepare_context(project, archive)
    d0, e0 = run_library(ctx, np.empty((0, 3)), np.empty((0, 2)))
    np.testing.assert_allclose(d0, ctx.ordinary_distances)
    r = 0.5 * d0.max()
    print(f"Ordinary worst gap {d0.max():.6g}; primary radius {r:.6g}", flush=True)
    x, y, cal = build_libraries(
        out / "libraries", args.draws, max(BUDGETS), args.calibration, args.workers
    )
    z = ctx.expert_features / ctx.scale
    cal_dist = np.stack([cdist(z, obs / ctx.scale).min(axis=1) for obs in cal])
    jobs = [(i, x[i], y[i]) for i in range(args.draws)]
    ds, es = [], []
    with ProcessPoolExecutor(
        max_workers=args.workers, initializer=initialize_worker, initargs=(project, archive)
    ) as pool:
        for i, d, e in pool.map(evaluate_draw, jobs):
            ds.append(d)
            es.append(e)
            if (i + 1) % 10 == 0:
                print(f"Scored {i + 1}/{args.draws} nested library draws", flush=True)
    distances = np.stack(ds)
    errors = np.stack(es)
    if (
        not np.isfinite(errors).all()
        or np.any(errors < 0)
        or np.any(errors[..., 0] != 0)
        or not np.isfinite(distances).all()
        or np.any(distances < 0)
        or np.any(np.diff(distances, axis=1) > 1e-10)
        or np.any(distances[:, 0] > d0 + 1e-10)
    ):
        raise ValueError("Invalid rollout errors or inconsistent nested library distances")
    np.savez_compressed(
        out / "scope_traces.npz",
        budgets=BUDGETS[1:],
        distances=distances,
        errors=errors,
        ordinary_distances=d0,
        ordinary_errors=e0,
        calibration_distances=cal_dist,
        expert_features=ctx.expert_features,
        feature_scale=ctx.scale,
    )
    trials = [dict(repeat=-1, budget=0, h=d0.max(), e=e0.max())]
    gaps = {0: np.array([d0.max()])}
    summary = []
    for j, b in enumerate(BUDGETS):
        if b:
            h = distances[:, j - 1].max(axis=-1)
            e = errors[:, j - 1].max(axis=-1)
            gaps[b] = h
            trials.extend(
                dict(repeat=i, budget=b, h=hi, e=ei) for i, (hi, ei) in enumerate(zip(h, e))
            )
        else:
            h, e = gaps[0], np.array([e0.max()])
        rho = (
            float(spearmanr(h, e).statistic)
            if np.unique(h).size > 1 and np.unique(e).size > 1
            else ""
        )
        summary.append(
            dict(
                budget=b,
                n=len(h),
                mean_h=h.mean(),
                median_h=np.median(h),
                mean_e=e.mean(),
                median_e=np.median(e),
                within_budget_spearman=rho,
            )
        )
    save_csv(out / "scope_trials.csv", trials)
    save_csv(out / "scope_summary.csv", summary)
    save_csv(out / "scope_coverage.csv", coverage_summary(r, BUDGETS, gaps, cal_dist, d0))
    (out / "design.json").write_text(
        json.dumps(
            dict(
                test_root=0,
                family="combined",
                severity="high",
                shocks=5,
                draws=args.draws,
                calibration=args.calibration,
                budgets=BUDGETS,
                r=r,
                radius_rule="half the worst ordinary-only distance",
                scale=ctx.scale.tolist(),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
