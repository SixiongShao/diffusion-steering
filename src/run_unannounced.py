"""Train, score and summarize unannounced-event students on paired roots."""

import argparse
import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from unannounced_events import (
    CASES,
    BANDS,
    BUDGETS,
    FAMILIES,
    ROOTS,
    REPEATS,
    Default,
    Correction,
    collect_demos,
    fit_head,
    root_for,
    rng_for,
    apply_event,
    draw_event,
    distance,
    observe,
    expert_action,
    advance,
)
from train_student import ordinary_archives, read_split


def write_csv(path, columns, rows):
    pending = path.with_suffix(".pending.csv")
    with pending.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)
    pending.replace(path)


def ordinary_validation(case):
    refs = []
    for i in range(8):
        root = root_for(case, "validation", 0, i)
        state = root.source
        reference = []
        for k, noise in enumerate(root.noise):
            x = observe(case, k / 160, state)
            state = advance(case, k / 160, state, expert_action(case, x), noise, 1 / 160)
            if (k + 1) % 16 == 0:
                reference.append(state)
        refs.append((root, reference))
    return refs


def retention(case, refs, base, head=None):
    scores = []
    for root, reference in refs:
        state = root.source
        curve = []
        for k, noise in enumerate(root.noise):
            x = observe(case, k / 160, state)
            action = base(x)
            if head is not None:
                action = action + head(x)
            state = advance(case, k / 160, state, action, noise, 1 / 160)
            if (k + 1) % 16 == 0:
                curve.append(distance(reference[k // 16], state))
        scores.append((np.mean(curve), curve[-1]))
    return np.mean(scores, axis=0)


def ordinary_anchors(project, case, repeat, input_dim):
    data = (project / "data").resolve()
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    entry, _ = ordinary_archives(manifest, case)
    features = read_split(data, entry, input_dim, 2).features
    indices = rng_for(case, 12, repeat).choice(len(features), 2048, replace=False)
    return features[indices]


def select_blend(case, refs, base, head, baseline):
    """Retain the largest correction meeting both ordinary-path validation limits."""
    for blend in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.0):
        head.blend = blend
        scores = retention(case, refs, base, head) if blend else baseline
        if np.all(scores <= 1.10 * baseline):
            return scores
    raise ValueError("Nonfinite base validation scores.")


def train(job):
    project, out, case, rep = job
    folder = out / case / f"repeat-{rep:02}"
    folder.mkdir(exist_ok=True, parents=True)
    if (folder / "fit.csv").exists():
        return
    base = Default(project, case)
    ordinary = ordinary_anchors(project, case, rep, len(base.mean))
    x, y, meta = collect_demos(case, rep)
    np.savez_compressed(folder / "demonstrations.npz", features=x, actions=y)
    write_csv(
        folder / "sites.csv", ("root", "family", "level_index", "step", "teacher_delta"), meta
    )
    refs = ordinary_validation(case)
    ref = retention(case, refs, base)
    fitted = []
    for budget in BUDGETS:
        head = fit_head(x[: budget * 16], y[: budget * 16], ordinary, base)
        score = select_blend(case, refs, base, head, ref)
        head.save(folder / f"B{budget}.npz")
        fitted.append((budget, head.blend, *ref, *score))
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
        fitted,
    )


def schedule(rng, count):
    if count == 0:
        return []
    if count == 1:
        return [int(rng.integers(16, 145))]
    while True:
        steps = sorted(rng.choice(np.arange(16, 145), 2, replace=False))
        if steps[1] - steps[0] >= 16:
            return steps


SCENARIOS = [("ordinary", -1, 0)] + [(f, s, n) for f in FAMILIES for s in range(3) for n in (1, 2)]


def evaluate(job):
    project, out, case, index = job
    folder = out / case
    dest = folder / f"test-{index:03}.npz"
    if dest.exists():
        return
    root = root_for(case, "test", 0, index)
    rep = index % REPEATS
    base = Default(project, case)
    heads = [Correction.load(folder / f"repeat-{rep:02}" / f"B{b}.npz") for b in BUDGETS]
    curves = np.zeros((19, 5, 161))
    before = np.full((19, 5, 2), np.nan)
    delta = np.full((19, 6, 2), np.nan)
    onsets = np.full((19, 2), -1)
    for s, (family, level, count) in enumerate(SCENARIOS):
        # Common event times across families and severity within a given root/count.
        times = schedule(rng_for(case, 20, index, count), count)
        rng = rng_for(case, 21, index, s)
        onsets[s, :count] = times
        teacher = root.source
        students = [root.source] * 5
        for k in range(161):
            if k in times:
                j = times.index(k)
                before[s, :, j] = [distance(teacher, v) for v in students]
                teacher, pars, delta[s, 0, j] = draw_event(teacher, family, level, rng)
                after = [apply_event(v, family, pars) for v in students]
                delta[s, 1:, j] = [distance(a, b) for a, b in zip(students, after)]
                students = after
            if k:
                curves[s, :, k] = [distance(teacher, v) for v in students]
            if k == 160:
                break
            time = k / 160
            noise = root.noise[k]
            x = observe(case, time, teacher)
            teacher = advance(case, time, teacher, expert_action(case, x), noise, 1 / 160)
            x = np.stack([observe(case, time, v) for v in students])
            actions = base(x).astype(np.float64)
            for m, head in enumerate(heads, 1):
                actions[m] += head(x[m])
            students = [
                advance(case, time, v, a, noise, 1 / 160) for v, a in zip(students, actions)
            ]
    assert np.isfinite(curves).all()
    pending = dest.with_suffix(".pending.npz")
    np.savez_compressed(
        pending,
        error=curves,
        pre_event_error=before,
        actual_delta=delta,
        event_steps=onsets,
        root_id=str(root.root_id),
        training_repeat=rep,
    )
    os.replace(pending, dest)


def summarize(out):
    overview = []
    for case in CASES:
        scores = []
        ids = set()
        demo_ids = set()
        for rep in range(REPEATS):
            with (out / case / f"repeat-{rep:02}" / "sites.csv").open() as stream:
                for row in csv.DictReader(stream):
                    lo, hi = BANDS[int(row["level_index"])]
                    assert lo <= float(row["teacher_delta"]) <= hi
                    demo_ids.add(row["root"])
        assert len(demo_ids) == 32 * REPEATS
        for i in range(ROOTS):
            with np.load(out / case / f"test-{i:03}.npz") as ar:
                ids.add(str(ar["root_id"].item()))
                curves = ar["error"]
                assert curves.shape == (19, 5, 161) and np.isfinite(curves).all()
                assert not curves[:, :, 0].any()
                scores.append(curves[:, :, -1])
                for s, (_, l, n) in enumerate(SCENARIOS[1:], 1):
                    d = ar["actual_delta"][s, 0, :n]
                    assert ((d >= BANDS[l][0]) & (d <= BANDS[l][1])).all()
                    assert np.isfinite(ar["pre_event_error"][s, :, :n]).all()
        assert len(ids) == ROOTS and ids.isdisjoint(demo_ids)
        a = np.asarray(scores)
        for count in (0, 1, 2):
            mask = [row[2] == count for row in SCENARIOS]
            result = a[:, mask].mean(axis=1)
            overview.append((case, count, *result.mean(0)))
    write_csv(
        out / "summary_by_count.csv",
        ("case", "events", "default", "B1", "B8", "B16", "B32"),
        overview,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project", type=Path, default=Path(__file__).resolve().parent)
    p.add_argument("--out", type=Path, default=Path("results/unannounced"))
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--summarize-only", action="store_true")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.summarize_only:
        summarize(args.out)
        raise SystemExit
    (args.out / "scenarios.json").write_text(
        json.dumps(
            dict(
                scenarios=SCENARIOS,
                bands=BANDS,
                budgets=[0, *BUDGETS],
                steps=160,
                particles=256,
                roots=ROOTS,
                repeats=REPEATS,
            )
        )
    )
    with ProcessPoolExecutor(args.workers) as pool:
        for func, number in ((train, REPEATS), (evaluate, ROOTS)):
            jobs = [(args.project, args.out, case, i) for i in range(number) for case in CASES]
            for i, _ in enumerate(pool.map(func, jobs), 1):
                print(f"{func.__name__}: {i}/{len(jobs)}", flush=True)
    summarize(args.out)
