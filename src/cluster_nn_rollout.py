"""Replay one fixed five-shock cluster path with a nearest-demonstration policy."""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from extend_cluster_unannounced import five_steps
from steering import State, advance, expert_action, observe
from train_student import ordinary_archives
from unannounced_events import STEPS, apply_event, distance, draw_event, rng_for, root_for


CASE = "clusters"
FAMILY = "combined"
LEVEL = 2
SHOCK_COUNT = 5


@dataclass
class Context:
    source: State
    noise: np.ndarray
    expert_states: list
    expert_features: np.ndarray
    shocks: dict
    scale: np.ndarray
    ordinary_tree: cKDTree
    ordinary_actions: np.ndarray
    ordinary_distances: np.ndarray


def prepare_context(project: Path, archived: Path, root_index=0):
    """Load training observations only; reconstruct and verify the archived expert."""
    data = Path(project) / "data"
    manifest = json.loads((data / "manifest.json").read_text())
    training, _ = ordinary_archives(manifest, CASE)
    with np.load(data / training["path"], allow_pickle=False) as archive:
        ordinary = archive["features"].reshape(-1, 3)
        actions = archive["actions"].reshape(-1, 2)
        ordinary_roots = archive["root_id"]
    if len(ordinary) != len(actions) or not np.isfinite(actions).all():
        raise ValueError("Invalid ordinary cluster training archive")
    scale = ordinary.std(axis=0, dtype=np.float64)
    if not np.all(scale > 0):
        raise ValueError("Cannot standardize a constant ordinary feature")
    ordinary_tree = cKDTree(ordinary / scale)

    archived = Path(archived)
    catalog = json.loads((archived / "scenarios.json").read_text())
    scenario = catalog["scenarios"].index([FAMILY, LEVEL, SHOCK_COUNT])
    root = root_for(CASE, "test", 0, root_index)
    times = five_steps(rng_for(CASE, 20, root_index, SHOCK_COUNT))
    with np.load(archived / CASE / f"test-{root_index:03}.npz") as old:
        if str(root.root_id) != str(old["root_id"].item()) or root.root_id in ordinary_roots:
            raise ValueError("Mismatched or overlapping held-out root")
        np.testing.assert_array_equal(times, old["event_steps"][scenario])
        archived_delta = old["actual_delta"][scenario, 0].copy()
    rng = rng_for(CASE, 21, root_index, scenario)
    expert, states, features, shocks, delta = root.source, [], [], {}, []
    for k in range(STEPS + 1):
        if k in times:
            expert, shocks[k], jump = draw_event(expert, FAMILY, LEVEL, rng)
            delta.append(jump)
        states.append(expert)
        if k < STEPS:
            x = observe(CASE, k / STEPS, expert)
            features.append(x)
            expert = advance(
                CASE, k / STEPS, expert, expert_action(CASE, x), root.noise[k], 1 / STEPS
            )
    np.testing.assert_allclose(delta, archived_delta, rtol=1e-9, atol=1e-10)
    features = np.array(features)
    ordinary_distances = ordinary_tree.query(features / scale)[0]
    return Context(
        root.source,
        root.noise,
        states,
        features,
        shocks,
        scale,
        ordinary_tree,
        actions,
        ordinary_distances,
    )


def run_library(ctx, episode_features, episode_actions):
    """Return per-decision expert coverage and all 161 post-update spatial W2 errors."""
    features = np.asarray(episode_features).reshape(-1, 3)
    actions = np.asarray(episode_actions).reshape(-1, 2)
    if len(features) != len(actions) or not np.isfinite(actions).all():
        raise ValueError("Each demonstration observation needs one finite action")
    tree = cKDTree(features / ctx.scale) if len(features) else None
    coverage = ctx.ordinary_distances.copy()
    if tree is not None:
        coverage = np.minimum(coverage, tree.query(ctx.expert_features / ctx.scale)[0])
    state = ctx.source
    errors = np.zeros(STEPS + 1)
    for k in range(STEPS + 1):
        if k in ctx.shocks:
            state = apply_event(state, FAMILY, ctx.shocks[k])
        if k:
            errors[k] = distance(ctx.expert_states[k], state)
        if k == STEPS:
            break
        time = k / STEPS
        query = observe(CASE, time, state) / ctx.scale
        d0, i0 = ctx.ordinary_tree.query(query)
        action = ctx.ordinary_actions[i0]
        if tree is not None:
            d, i = tree.query(query)
            if d < d0:
                action = actions[i]
        state = advance(CASE, time, state, action, ctx.noise[k], 1 / STEPS)
    return coverage, errors
