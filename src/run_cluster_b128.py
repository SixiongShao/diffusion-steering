"""Fit the cluster B=128 correction and score it alongside the archived students."""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "1")
os.environ.setdefault("POT_BACKEND_DISABLE_PYTORCH", "1")

import numpy as np
from extend_cluster_unannounced import CASE, EXTENDED_BUDGETS, EXTENDED_SCENARIOS, step
from run_unannounced import SCENARIOS, schedule
from unannounced_events import (
    Correction,
    Default,
    REPEATS,
    ROOTS,
    STEPS,
    apply_event,
    distance,
    draw_event,
    rng_for,
    root_for,
)


def evaluate(job):
    project, source, out, index = job
    filename = f"test-{index:03}.npz"
    destination = out / CASE / filename
    if destination.is_file():
        return
    root = root_for(CASE, "test", 0, index)
    rep = index % REPEATS
    base = Default(project, CASE)
    head = Correction.load(out / CASE / f"repeat-{rep:02}" / "B128.npz")
    n, p = len(SCENARIOS), len(EXTENDED_BUDGETS) + 1
    errors = np.full((n, p, STEPS + 1), np.nan)
    before = np.full((n, p, 2), np.nan)
    jumps = np.full((n, p + 1, 2), np.nan)
    with np.load(source / CASE / filename, allow_pickle=False) as prior:
        if str(root.root_id) != str(prior["root_id"].item()) or rep != int(
            prior["training_repeat"].item()
        ):
            raise ValueError(f"Archived population or training repeat differs for {filename}")
        errors[:, :-1] = prior["error"][:n]
        before[:, :-1] = prior["pre_event_error"][:n, :, :2]
        jumps[:, :-1] = prior["actual_delta"][:n, :, :2]
        times = prior["event_steps"][:n, :2].copy()

    # Reuse the ordinary trajectory up to the first event for each scenario.
    ordinary = [(root.source, [root.source])]
    errors[0, -1, 0] = 0.0
    for k, noise in enumerate(root.noise):
        expert, students = step(k / STEPS, noise, *ordinary[-1], base, [head])
        ordinary.append((expert, students))
        errors[0, -1, k + 1] = distance(expert, students[0])

    for s, (family, level, count) in enumerate(SCENARIOS[1:], 1):
        events = schedule(rng_for(CASE, 20, index, count), count)
        np.testing.assert_array_equal(events, times[s, :count])
        rng = rng_for(CASE, 21, index, s)
        start = events[0]
        expert, students = ordinary[start]
        errors[s, -1, :start] = errors[0, -1, :start]
        for k in range(start, STEPS + 1):
            if k in events:
                j = events.index(k)
                before[s, -1, j] = distance(expert, students[0])
                expert, parameters, shock_size = draw_event(expert, family, level, rng)
                np.testing.assert_allclose(shock_size, jumps[s, 0, j], rtol=1e-9, atol=1e-10)
                changed = apply_event(students[0], family, parameters)
                jumps[s, -1, j] = distance(students[0], changed)
                students = [changed]
            errors[s, -1, k] = distance(expert, students[0])
            if k < STEPS:
                expert, students = step(k / STEPS, root.noise[k], expert, students, base, [head])
    if not np.isfinite(errors).all():
        raise ValueError(f"Nonfinite spatial error in {filename}")
    pending = destination.with_suffix(".pending.npz")
    np.savez_compressed(
        pending,
        error=errors,
        actual_delta=jumps,
        pre_event_error=before,
        event_steps=times,
        root_id=str(root.root_id),
        training_repeat=rep,
    )
    os.replace(pending, destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--source", type=Path, help="Archived cluster-five-shocks directory")
    parser.add_argument("--out", type=Path, help="Output directory, default results/cluster-b128")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    project = args.project.resolve()
    source = (args.source or project / "results/cluster-five-shocks").resolve()
    out = (args.out or project / "results/cluster-b128").resolve()
    if source == out or args.workers < 1:
        parser.error("Supply a separate output directory and positive worker count.")
    catalog = json.loads((source / "scenarios.json").read_text())
    if (
        catalog["scenarios"] != [list(s) for s in EXTENDED_SCENARIOS]
        or catalog["budgets"] != EXTENDED_BUDGETS
        or catalog["roots"] != ROOTS
        or catalog["steps"] != STEPS
        or catalog["repeats"] != REPEATS
    ):
        raise ValueError("The input archive does not match the paired cluster B=64 benchmark.")
    if not args.summarize_only:
        from cluster_b128_training import train

        (out / CASE).mkdir(parents=True, exist_ok=True)
        catalog.update(scenarios=[list(s) for s in SCENARIOS], budgets=[*EXTENDED_BUDGETS, 128])
        catalog_file = out / "scenarios.json"
        if catalog_file.exists() and json.loads(catalog_file.read_text()) != catalog:
            raise ValueError("Output directory already contains a different experiment.")
        catalog_file.write_text(json.dumps(catalog), encoding="utf-8")
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for task, size in ((train, REPEATS), (evaluate, ROOTS)):
                jobs = [(project, source, out, i) for i in range(size)]
                for i, _ in enumerate(pool.map(task, jobs), 1):
                    print(f"{task.__name__}: {i}/{size}", flush=True)
    from summarize_cluster_b128 import summarize

    summarize(source, out)


if __name__ == "__main__":
    main()
