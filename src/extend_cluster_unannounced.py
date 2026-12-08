"""Extend the archived cluster benchmark to 64 demonstrations and five shocks."""

import argparse
import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")
os.environ.setdefault("POT_BACKEND_DISABLE_PYTORCH", "1")

import numpy as np
from run_unannounced import (
    SCENARIOS,
    ordinary_anchors,
    ordinary_validation,
    retention,
    schedule,
    select_blend,
    write_csv,
)
from unannounced_events import (
    BANDS,
    BUDGETS,
    FAMILIES,
    REPEATS,
    ROOTS,
    STEPS,
    Correction,
    Default,
    advance,
    apply_event,
    distance,
    draw_event,
    expert_action,
    fit_head,
    observe,
    rng_for,
    root_for,
)


CASE = "clusters"
EXTENDED_SCENARIOS = list(SCENARIOS) + [
    (family, level, 5) for family in FAMILIES for level in range(len(BANDS))
]
EXTENDED_BUDGETS = [0, *BUDGETS, 64]
SITE_COLUMNS = ("root", "family", "level_index", "step", "teacher_delta")


def five_steps(rng):
    """Uniform over all five-tuples in [16,144] with adjacent gaps >= 16.

    Removing 15*i from entry i is a bijection onto ordinary five-subsets.
    """
    compressed = rng.choice(np.arange(16, 145 - 15 * 4), 5, replace=False)
    return (np.sort(compressed) + 15 * np.arange(5)).tolist()


def extended_demos(source, repeat):
    """Use the saved first 32 episodes exactly; complete the partial nine-cell block."""
    with (source / "sites.csv").open() as stream:
        sites = list(csv.DictReader(stream))
    with np.load(source / "demonstrations.npz") as data:
        features, actions = list(data["features"]), list(data["actions"])
    if len(sites) != 32 or len(features) != 32 * 16 or len(actions) != len(features):
        raise ValueError(f"Unexpected base demonstration counts in {source}")
    cells = [(f, l) for f in FAMILIES for l in range(len(BANDS))]
    partial = [(row["family"], int(row["level_index"])) for row in sites[27:]]
    if len(set(partial)) != len(partial):
        raise ValueError("Expected a balanced partial nine-cell block")
    rng = rng_for(CASE, 64, repeat)
    order = list(rng.permutation([i for i, cell in enumerate(cells) if cell not in partial]))
    while len(order) < 32:
        order.extend(rng.permutation(len(cells)))
    for index, cell in enumerate(order[:32], 32):
        family, level = cells[cell]
        start = int(rng.integers(16, 145))
        root = root_for(CASE, "train", repeat, index, start)
        state, _, delta = draw_event(root.source, family, level, rng)
        sites.append(dict(zip(SITE_COLUMNS, (str(root.root_id), family, level, start, delta))))
        picks = set(np.rint(np.linspace(start, STEPS - 1, 16)).astype(int))
        for k in range(start, STEPS):
            time = k / STEPS
            x = observe(CASE, time, state)
            a = expert_action(CASE, x)
            if k in picks:
                features.append(x)
                actions.append(a)
            state = advance(CASE, time, state, a, root.noise[k - start], 1 / STEPS)
    if len(features) != 64 * 16 or len({s["root"] for s in sites}) != 64:
        raise ValueError("Expected 64 distinct demonstrations with 16 labels each")
    return np.asarray(features), np.asarray(actions), sites


def train(job):
    project, source, out, rep = job
    folder = out / CASE / f"repeat-{rep:02}"
    folder.mkdir(exist_ok=True, parents=True)
    if (folder / "B64.npz").exists():
        return
    base = Default(project, CASE)
    ordinary = ordinary_anchors(project, CASE, rep, len(base.mean))
    x, y, sites = extended_demos(source / CASE / folder.name, rep)
    head = fit_head(x, y, ordinary, base)
    refs = ordinary_validation(CASE)
    baseline = retention(CASE, refs, base)
    score = select_blend(CASE, refs, base, head, baseline)
    np.savez_compressed(folder / "demonstrations.npz", features=x, actions=y)
    write_csv(folder / "sites.csv", SITE_COLUMNS, ([r[k] for k in SITE_COLUMNS] for r in sites))
    write_csv(
        folder / "fit.csv",
        (
            "budget",
            "blend",
            "default_path",
            "default_terminal",
            "validation_path",
            "validation_terminal",
        ),
        [(64, head.blend, *baseline, *score)],
    )
    pending = folder / "B64.pending.npz"
    head.save(pending)
    os.replace(pending, folder / "B64.npz")


def step(time, noise, expert, students, base, heads):
    x = observe(CASE, time, expert)
    expert = advance(CASE, time, expert, expert_action(CASE, x), noise, 1 / STEPS)
    obs = np.stack([observe(CASE, time, state) for state in students])
    actions = base(obs).astype(np.float64)
    for i, head in enumerate(heads):
        if head is not None:
            actions[i] += head(obs[i])
    students = [
        advance(CASE, time, state, a, noise, 1 / STEPS) for state, a in zip(students, actions)
    ]
    return expert, students


def evaluate(job):
    project, source, out, index = job
    dest = out / CASE / f"test-{index:03}.npz"
    if dest.exists():
        return
    root = root_for(CASE, "test", 0, index)
    rep = index % REPEATS
    base = Default(project, CASE)
    repeat = f"repeat-{rep:02}"
    heads = [
        None,
        *[Correction.load(source / CASE / repeat / f"B{b}.npz") for b in BUDGETS],
        Correction.load(out / CASE / repeat / "B64.npz"),
    ]
    n, p = len(EXTENDED_SCENARIOS), len(heads)
    error = np.full((n, p, STEPS + 1), np.nan)
    before = np.full((n, p, 5), np.nan)
    delta = np.full((n, 1 + p, 5), np.nan)
    times = np.full((n, 5), -1, dtype=int)
    n_old = len(SCENARIOS)
    with np.load(source / CASE / dest.name) as old:
        if str(root.root_id) != str(old["root_id"].item()) or rep != old["training_repeat"].item():
            raise ValueError("Mismatched root or training replicate")
        error[:n_old, :-1] = old["error"]
        before[:n_old, :-1, :2] = old["pre_event_error"]
        delta[:n_old, :-1, :2] = old["actual_delta"]
        times[:n_old, :2] = old["event_steps"]

    # Reuse the common ordinary prefix, including all policy states at each possible first event.
    states = [(root.source, [root.source] * p)]
    error[0, -1, 0] = 0.0
    for k, noise in enumerate(root.noise):
        expert, students = step(k / STEPS, noise, *states[-1], base, heads)
        states.append((expert, students))
        error[0, -1, k + 1] = distance(expert, students[-1])
    for s, (family, level, count) in enumerate(EXTENDED_SCENARIOS[1:], 1):
        legacy = s < n_old
        generator = rng_for(CASE, 20, index, count)
        events = schedule(generator, count) if legacy else five_steps(generator)
        if legacy and list(times[s, :count]) != events:
            raise ValueError("Previously recorded shock steps have changed")
        times[s, :count] = events
        active = np.array([p - 1]) if legacy else np.arange(p)
        active_heads = [heads[i] for i in active]
        start = events[0]
        error[s, active, :start] = error[0, active, :start]
        expert, ordinary_students = states[start]
        students = [ordinary_students[i] for i in active]
        rng = rng_for(CASE, 21, index, s)
        for k in range(start, STEPS + 1):
            if k in events:
                j = events.index(k)
                before[s, active, j] = [distance(expert, state) for state in students]
                expert, pars, jump = draw_event(expert, family, level, rng)
                if legacy and not np.isclose(delta[s, 0, j], jump, rtol=1e-9, atol=1e-10):
                    raise ValueError("Previously recorded expert event could not be reproduced")
                delta[s, 0, j] = jump
                after = [apply_event(state, family, pars) for state in students]
                delta[s, active + 1, j] = [distance(a, b) for a, b in zip(students, after)]
                students = after
            error[s, active, k] = [distance(expert, state) for state in students]
            if k < STEPS:
                expert, students = step(
                    k / STEPS, root.noise[k], expert, students, base, active_heads
                )
    if not np.isfinite(error).all():
        raise ValueError("Incomplete rollout traces")
    pending = dest.with_suffix(".pending.npz")
    np.savez_compressed(
        pending,
        error=error,
        pre_event_error=before,
        actual_delta=delta,
        event_steps=times,
        root_id=str(root.root_id),
        training_repeat=rep,
    )
    os.replace(pending, dest)


def verify_training(source, out):
    training_ids = set()
    for rep in range(REPEATS):
        name = f"repeat-{rep:02}"
        original, extended = source / CASE / name, out / CASE / name
        with (
            np.load(original / "demonstrations.npz") as old,
            np.load(extended / "demonstrations.npz") as new,
        ):
            for key in ("features", "actions"):
                values = new[key]
                np.testing.assert_array_equal(values[: 32 * 16], old[key])
                if len(values) != 64 * 16 or not np.isfinite(values).all():
                    raise ValueError(f"Invalid {key} in {name}")
        with (extended / "sites.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        with (original / "sites.csv").open() as stream:
            if rows[:32] != list(csv.DictReader(stream)):
                raise ValueError(f"Original demonstration sites have changed in {name}")
        ids = {row["root"] for row in rows}
        if len(rows) != 64 or len(ids) != 64 or training_ids.intersection(ids):
            raise ValueError(f"Unexpected demonstration IDs in {name}")
        training_ids.update(ids)
        for row in rows:
            lo, hi = BANDS[int(row["level_index"])]
            if not lo <= float(row["teacher_delta"]) <= hi:
                raise ValueError(f"Training shock outside its severity band in {name}")
    return training_ids


def summarize(source, out):
    """Audit paired traces, then report cell means and equally weighted scenario means."""
    training_ids = verify_training(source, out)
    test_ids, scores = set(), []
    repeats = np.zeros(REPEATS, dtype=int)
    n_old, n = len(SCENARIOS), len(EXTENDED_SCENARIOS)
    for index in range(ROOTS):
        filename = f"test-{index:03}.npz"
        with np.load(out / CASE / filename) as new, np.load(source / CASE / filename) as old:
            error = new["error"]
            if (
                error.shape != (n, len(EXTENDED_BUDGETS), STEPS + 1)
                or not np.isfinite(error).all()
                or np.any(error < 0)
                or np.any(error[..., 0])
            ):
                raise ValueError(f"Invalid error trace in {filename}")
            root, repeat = str(new["root_id"].item()), int(new["training_repeat"].item())
            if (
                root in training_ids
                or root in test_ids
                or root != str(old["root_id"].item())
                or repeat != index % REPEATS
                or repeat != int(old["training_repeat"].item())
            ):
                raise ValueError(f"Test population or training draw mismatch in {filename}")
            test_ids.add(root)
            repeats[repeat] += 1
            before, delta, times = new["pre_event_error"], new["actual_delta"], new["event_steps"]
            np.testing.assert_array_equal(error[:n_old, :-1], old["error"])
            np.testing.assert_array_equal(before[:n_old, :-1, :2], old["pre_event_error"])
            np.testing.assert_array_equal(times[:n_old, :2], old["event_steps"])
            np.testing.assert_allclose(
                delta[:n_old, :-1, :2], old["actual_delta"], rtol=1e-9, atol=1e-10, equal_nan=True
            )
            for s, (_, level, count) in enumerate(EXTENDED_SCENARIOS):
                generator = rng_for(CASE, 20, index, count)
                expected = five_steps(generator) if count == 5 else schedule(generator, count)
                if list(times[s, :count]) != expected or np.any(times[s, count:] != -1):
                    raise ValueError(f"Shock schedule mismatch in {filename}, scenario {s}")
                if not (
                    np.isnan(delta[s, :, count:]).all() and np.isnan(before[s, :, count:]).all()
                ):
                    raise ValueError(
                        f"Unexpected jump outside the schedule in {filename}, scenario {s}"
                    )
                if count:
                    lo, hi = BANDS[level]
                    jumps, pre = delta[s, :, :count], before[s, :, :count]
                    if (
                        not np.isfinite(jumps).all()
                        or not np.isfinite(pre).all()
                        or np.any(pre < 0)
                        or np.any(jumps < 0)
                        or np.any(jumps[0] < lo)
                        or np.any(jumps[0] > hi)
                    ):
                        raise ValueError(f"Invalid event distances in {filename}, scenario {s}")
            scores.append(error[..., -1])
    if len(test_ids) != ROOTS or np.any(repeats != ROOTS // REPEATS):
        raise ValueError("Unbalanced or incomplete held-out test population")
    means = np.mean(scores, axis=0)
    policy_columns = ["default", *[f"B{b}" for b in EXTENDED_BUDGETS[1:]]]
    levels = ("Low", "Medium", "High")
    rows = [
        (CASE, fam, levels[level] if count else "None", count, *values)
        for (fam, level, count), values in zip(EXTENDED_SCENARIOS, means)
    ]
    counts = np.array([s[2] for s in EXTENDED_SCENARIOS])
    overview = [
        (CASE, int(count), *means[counts == count].mean(axis=0)) for count in np.unique(counts)
    ]
    with (source / "summary_by_count.csv").open() as stream:
        old_rows = {int(r["events"]): r for r in csv.DictReader(stream) if r["case"] == CASE}
    for _, count, *values in overview:
        if count in (0, 1, 2):
            np.testing.assert_allclose(
                values[:-1],
                [float(old_rows[count][k]) for k in policy_columns[:-1]],
                rtol=1e-12,
                atol=1e-14,
            )
    write_csv(out / "terminal.csv", ["case", "family", "severity", "events", *policy_columns], rows)
    write_csv(out / "summary_by_count.csv", ["case", "events", *policy_columns], overview)
    print(
        f"Verified {ROOTS} paired clusters roots, {len(training_ids)} nested demonstration roots,"
        f" and {n} scenarios; wrote terminal.csv and summary_by_count.csv",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--source", type=Path, help="Original unannounced results")
    parser.add_argument("--out", type=Path, help="Separate extended cluster results")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument(
        "--summarize-only", action="store_true", help="Audit saved results and regenerate CSVs"
    )
    args = parser.parse_args()
    args.project = args.project.resolve()
    source = args.source or args.project / "results/unannounced"
    out = args.out or args.project / "results/cluster-five-shocks"
    if out.resolve() == source.resolve():
        parser.error("--out must differ from --source")
    catalog = json.loads((source / "scenarios.json").read_text())
    if catalog["scenarios"] != [list(s) for s in SCENARIOS] or catalog["budgets"] != [0, *BUDGETS]:
        parser.error("Source catalog differs from the original benchmark")
    if args.summarize_only:
        summarize(source, out)
        return
    out.mkdir(parents=True, exist_ok=True)
    catalog.update(scenarios=EXTENDED_SCENARIOS, budgets=EXTENDED_BUDGETS)
    (out / "scenarios.json").write_text(json.dumps(catalog))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for func, size in ((train, REPEATS), (evaluate, ROOTS)):
            jobs = [(args.project, source, out, i) for i in range(size)]
            for i, _ in enumerate(pool.map(func, jobs), 1):
                print(f"{func.__name__}: {i}/{size}", flush=True)
    summarize(source, out)


if __name__ == "__main__":
    main()
