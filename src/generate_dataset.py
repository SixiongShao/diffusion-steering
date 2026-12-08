"""Generate expert demonstrations and paired evaluation clouds for steering experiments."""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from steering import (
    ACTION_NAMES,
    FEATURE_NAMES,
    INITIAL_MASS,
    State,
    advance,
    expert_action,
    initialize,
    joint_tilt,
    normalized_weights,
    observe,
)


CASES = tuple(FEATURE_NAMES)
EXPERIMENTS = ("ordinary", "sensitivity")
SPLITS = ("train", "validation", "test")


@dataclass(frozen=True)
class Root:
    root_id: np.uint64
    initial_seed: np.uint64
    prefix_noise_seed: np.uint64
    noise_seed: np.uint64
    source: State
    features: np.ndarray
    action: np.ndarray
    noise: np.ndarray


def standard_noise(seed, steps, points):
    return np.random.default_rng(int(seed)).standard_normal((steps, *points.shape))


def make_root(config, case, experiment, split, repeat, index, first_step):
    entropy = [
        config.seed,
        CASES.index(case),
        EXPERIMENTS.index(experiment),
        SPLITS.index(split),
        repeat,
        index,
    ]
    root_id, initial_seed, prefix_seed, noise_seed = np.random.SeedSequence(entropy).generate_state(
        4, dtype=np.uint64
    )
    rng = np.random.default_rng(int(initial_seed))
    masses = None
    if case == "clusters":
        # Exact positive masses with continuous between-root variation, even with balanced label counts.
        nominal_z = np.log(INITIAL_MASS[:2] / INITIAL_MASS[2])
        masses = normalized_weights(np.r_[nominal_z + rng.uniform(-0.15, 0.15, 2), 0.0])
    state = initialize(case, config.particles, rng, cluster_masses=masses)
    for step, noise in enumerate(standard_noise(prefix_seed, first_step, state.points)):
        time = step / config.steps
        action = expert_action(case, observe(case, time, state))
        state = advance(case, time, state, action, noise, 1 / config.steps)
    inputs = observe(case, first_step / config.steps, state)
    action = expert_action(case, inputs)
    noise = standard_noise(noise_seed, config.steps - first_step, state.points)
    return Root(root_id, initial_seed, prefix_seed, noise_seed, state, inputs, action, noise)


def continuation(config, case, times, root, start, branch, strength=0.0):
    inputs = np.empty((len(times), len(FEATURE_NAMES[case])))
    actions = np.empty((len(times), len(ACTION_NAMES[case])))
    state = start
    for i, (time, noise) in enumerate(zip(times, root.noise)):
        if i == 0 and start is root.source:
            inputs[i], actions[i] = root.features, root.action
        else:
            inputs[i] = observe(case, time, state)
            actions[i] = expert_action(case, inputs[i])
        state = advance(case, time, state, actions[i], noise, 1 / config.steps)
    terminal_features = observe(case, 1.0, state)
    w = normalized_weights(start.log_weights)
    return {
        "features": inputs,
        "actions": actions,
        "terminal_features": terminal_features,
        "terminal_actions": expert_action(case, terminal_features),
        "start_points": start.points,
        "start_log_weights": start.log_weights,
        "labels": start.labels,
        "terminal_points": state.points,
        "terminal_log_weights": state.log_weights,
        "source_points": root.source.points,
        "source_log_weights": root.source.log_weights,
        "source_features": root.features,
        "source_actions": root.action,
        "root_id": root.root_id,
        "initial_seed": root.initial_seed,
        "prefix_noise_seed": root.prefix_noise_seed,
        "noise_seed": root.noise_seed,
        "branch": branch,
        "strength": strength,
        "requested_target": np.full(inputs.shape[1] - 1, np.nan),
        "start_ess_fraction": 1 / (len(w) * (w @ w)),
        "start_max_weight": w.max(),
    }


def save(config, manifest, case, experiment, split, design, repeat, times, rows, **metadata):
    filename = f"repeat-{repeat:02d}-{design}.npz" if split == "train" else f"{design}.npz"
    relative_path = Path(case, experiment, split, filename)
    destination = config.out / relative_path
    destination.parent.mkdir(parents=True, exist_ok=True)
    arrays = {key: np.stack([row[key] for row in rows]) for key in rows[0]}
    np.savez_compressed(destination, times=times, **arrays)
    roots = len(np.unique(arrays["root_id"]))
    paired_reuse = sum(row["branch"] == "ordinary" for row in rows)
    manifest["archives"].append(
        {
            "path": relative_path.as_posix(),
            "case": case,
            "experiment": experiment,
            "split": split,
            "design": design,
            "repeat": repeat if split == "train" else None,
            "roots": roots,
            "rollouts": len(rows),
            "labels_per_rollout": len(times),
            "pre_update_labels": len(rows) * len(times),
            "terminal_labels": len(rows) if "terminal_actions" in arrays else 0,
            "additional_source_labels": roots - paired_reuse,
            "prefix_labels": roots * (config.steps - len(times)),
            **metadata,
        }
    )
    print(f"{relative_path.as_posix()} ({len(rows)} rollouts)", flush=True)


@dataclass(frozen=True)
class DatasetConfig:
    out: Path
    seed: int = 1701
    particles: int = 256
    steps: int = 160
    train_roots: int = 144
    val_roots: int = 16
    test_roots: int = 32


def generate(out, smoke=False):
    """Generate ordinary train/validation labels and the held-out cluster intervention."""
    config = (
        DatasetConfig(out, particles=24, steps=16, train_roots=4, val_roots=2, test_roots=2)
        if smoke
        else DatasetConfig(out)
    )
    manifest = {
        "format_version": 1,
        "seed": config.seed,
        "particles": config.particles,
        "steps": config.steps,
        "dt": 1 / config.steps,
        "restart_time": 0.5,
        "terminal_time": 1.0,
        "repeats": 1,
        "train_roots": config.train_roots,
        "validation_roots": config.val_roots,
        "test_roots": config.test_roots,
        "numpy_version": np.__version__,
        "feature_names": FEATURE_NAMES,
        "action_names": ACTION_NAMES,
        "archives": [],
    }
    times = np.arange(config.steps) / config.steps
    for case in CASES:
        for split, count in (("train", config.train_roots), ("validation", config.val_roots)):
            rows = []
            for i in range(count):
                root = make_root(config, case, "ordinary", split, 0, i, 0)
                state = root.source
                features, actions = [], []
                for t, noise in zip(times, root.noise, strict=True):
                    observation = observe(case, t, state)
                    action = expert_action(case, observation)
                    features.append(observation)
                    actions.append(action)
                    state = advance(case, t, state, action, noise, 1 / config.steps)
                rows.append(
                    dict(
                        root_id=root.root_id, branch="ordinary", features=features, actions=actions
                    )
                )
            save(config, manifest, case, "ordinary", split, "nominal", 0, times, rows)

    # Use the original sensitivity split and root IDs. Each branch shares positions and innovations.
    case, mid = "clusters", config.steps // 2
    rows = []
    for i in range(config.test_roots):
        root = make_root(config, case, "sensitivity", "test", 0, i, mid)
        rows.append(continuation(config, case, times[mid:], root, root.source, "ordinary"))
        for axis in range(2):
            for strength in (-1.4, -0.7, -0.35, 0.35, 0.7, 1.4):
                shift = np.zeros(2)
                shift[axis] = strength
                # Mirror the original target-minus-source construction, including rounding.
                z = root.features[1:]
                rates = np.r_[(z + shift) - z, 0.0][root.source.labels]
                tilted = State(
                    root.source.points, root.source.log_weights + rates, root.source.labels
                )
                rows.append(
                    continuation(
                        config, case, times[mid:], root, tilted, f"z{axis + 1}_only", strength
                    )
                )
        for strength in (0.35, 0.7, 1.0):
            rows.append(
                continuation(
                    config,
                    case,
                    times[mid:],
                    root,
                    joint_tilt(root.source, strength),
                    "joint",
                    strength,
                )
            )
    save(config, manifest, case, "sensitivity", "test", "paired", 0, times[mid:], rows)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
