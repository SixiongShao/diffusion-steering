"""Fit B=128 cluster corrections on nested extensions of the archived B=64 libraries."""

import csv
import os

import numpy as np

from extend_cluster_unannounced import CASE, SITE_COLUMNS
from run_unannounced import (
    ordinary_anchors,
    ordinary_validation,
    retention,
    select_blend,
    write_csv,
)
from unannounced_events import (
    BANDS,
    FAMILIES,
    STEPS,
    Default,
    advance,
    draw_event,
    expert_action,
    fit_head,
    observe,
    rng_for,
    root_for,
)


def extend_library(source, rep):
    with (source / "sites.csv").open() as stream:
        sites = list(csv.DictReader(stream))
    with np.load(source / "demonstrations.npz", allow_pickle=False) as archive:
        old_x, old_y = archive["features"], archive["actions"]
    if len(sites) != 64 or old_x.shape != (64 * 16, 3) or old_y.shape != (64 * 16, 2):
        raise ValueError(f"Expected 64 single-shock cluster demonstrations in {source}")
    features = np.empty((128 * 16, 3), dtype=old_x.dtype)
    actions = np.empty((128 * 16, 2), dtype=old_y.dtype)
    features[: len(old_x)], actions[: len(old_y)] = old_x, old_y

    cells = [(f, l) for f in FAMILIES for l in range(len(BANDS))]
    prior_cells = [(r["family"], int(r["level_index"])) for r in sites]
    for start in range(0, len(sites), len(cells)):
        block = prior_cells[start : start + len(cells)]
        if len(set(block)) != len(block) or not set(block).issubset(cells):
            raise ValueError("Invalid stratification in the saved prefix")
    # The 64th episode opens a new nine-cell block. Finish that block first.
    rng = rng_for(CASE, 128, rep)
    partial = prior_cells[len(sites) // len(cells) * len(cells) :]
    order = list(rng.permutation([i for i, cell in enumerate(cells) if cell not in partial]))
    while len(order) < 64:
        order.extend(rng.permutation(len(cells)))
    for index, cell in enumerate(order[:64], start=64):
        family, level = cells[cell]
        start = int(rng.integers(16, 145))
        root = root_for(CASE, "train", rep, index, start)
        state, _, delta = draw_event(root.source, family, level, rng)
        sites.append(dict(zip(SITE_COLUMNS, (str(root.root_id), family, level, start, delta))))
        samples = set(np.rint(np.linspace(start, STEPS - 1, 16)).astype(int))
        row = 16 * index
        for k in range(start, STEPS):
            time = k / STEPS
            obs = observe(CASE, time, state)
            action = expert_action(CASE, obs)
            if k in samples:
                features[row], actions[row] = obs, action
                row += 1
            state = advance(CASE, time, state, action, root.noise[k - start], 1 / STEPS)
        if row != 16 * (index + 1):
            raise ValueError("Expected 16 labeled decisions from each new episode")
    if len({r["root"] for r in sites}) != 128:
        raise ValueError("The 128 demonstration roots must be distinct")
    return features, actions, sites


def train(job):
    """Fit one replicate with the first 64 episodes fixed to the preceding run."""
    project, source64, out, rep = job
    folder = out / CASE / f"repeat-{rep:02}"
    folder.mkdir(exist_ok=True, parents=True)
    checkpoint = folder / "B128.npz"
    if checkpoint.exists():
        return
    base = Default(project, CASE)
    anchors = ordinary_anchors(project, CASE, rep, len(base.mean))
    x, y, sites = extend_library(source64 / CASE / folder.name, rep)
    head = fit_head(x, y, anchors, base)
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
        [(128, head.blend, *baseline, *score)],
    )
    pending = folder / "B128.pending.npz"
    head.save(pending)
    os.replace(pending, checkpoint)
