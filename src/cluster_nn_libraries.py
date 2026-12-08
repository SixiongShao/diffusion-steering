"""Independent single-shock expert episodes for the cluster coverage experiment."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace

import numpy as np

from generate_dataset import make_root
from steering import cluster_action, observe
from unannounced_events import BANDS, FAMILIES, STEPS, draw_event


N_LABELS = 16
CHUNK = 32
# Independent seed namespaces for library populations, calibration populations and event maps.
ROOT_SEED = 26012072
EVENT_SEED = 26012073


def episode(partition, repeat, episode_id):
    event_seed = [EVENT_SEED, partition, repeat, episode_id]
    rng = np.random.default_rng(event_seed)
    family = int(rng.integers(len(FAMILIES)))
    severity = int(rng.integers(len(BANDS)))
    start = int(rng.integers(16, 145))
    config = SimpleNamespace(seed=ROOT_SEED + 2 * partition, particles=256, steps=STEPS)
    root = make_root(config, "clusters", "ordinary", "train", repeat, episode_id, start)
    state, _, delta = draw_event(root.source, FAMILIES[family], severity, rng)
    z = observe("clusters", start / STEPS, state)[1:].copy()
    # Every member of group j has the same log-weight rate. Normalization cancels
    # in the group log mass ratio, giving z[k+1] = z[k] + action[k] / STEPS.
    # This exact recurrence yields all expert observations after the single shock.
    picks = np.rint(np.linspace(start, STEPS - 1, N_LABELS)).astype(int)
    x = np.empty((N_LABELS, 3))
    y = np.empty((N_LABELS, 2))
    label = 0
    for k in range(start, STEPS):
        action = cluster_action(z)
        if k == picks[label]:
            x[label] = (k / STEPS, *z)
            y[label] = action
            label += 1
        z += action / STEPS
    return x, y, (root.root_id, family, severity, start, delta)


def make_chunk(job):
    cache, partition, repeat, start, stop = job
    name = "calibration" if partition else f"library-{repeat:04d}"
    path = cache / f"{name}-{start:04d}-{stop:04d}.npz"
    if not path.exists():
        items = [episode(partition, repeat, index) for index in range(start, stop)]
        x, y, metadata = zip(*items)
        ids, families, levels, starts, deltas = zip(*metadata)
        with tempfile.NamedTemporaryFile(dir=cache, suffix=".npz", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            np.savez_compressed(
                tmp_path,
                x=x,
                y=y,
                root_id=np.asarray(ids, dtype=np.uint64),
                family=families,
                severity=levels,
                step=starts,
                delta=deltas,
            )
            os.replace(tmp_path, path)
        finally:
            tmp_path.unlink(missing_ok=True)
    return path


def build_libraries(cache, repeats, max_budget=64, calibration=512, workers=6):
    """Return library observations/actions and independent calibration observations.

    Use [:, :B] for nested B-episode draws. Within each library, complete episodes
    are IID, including family and severity; observations within an episode are correlated.
    """
    if min(repeats, max_budget, calibration, workers) < 1:
        raise ValueError("Repeats, maximum budget, calibration size and workers must be positive")
    cache = Path(cache) / "iid-cluster-v1"
    cache.mkdir(parents=True, exist_ok=True)
    jobs = [
        (cache, 0, rep, k, min(k + CHUNK, max_budget))
        for rep in range(repeats)
        for k in range(0, max_budget, CHUNK)
    ]
    jobs.extend((cache, 1, 0, k, min(k + CHUNK, calibration)) for k in range(0, calibration, CHUNK))
    if workers == 1:
        paths = list(map(make_chunk, jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            paths = list(pool.map(make_chunk, jobs))
    x = np.empty((repeats, max_budget, N_LABELS, 3))
    y = np.empty((repeats, max_budget, N_LABELS, 2))
    cal = np.empty((calibration, N_LABELS, 3))
    roots = []
    for (_, partition, rep, start, stop), path in zip(jobs, paths):
        with np.load(path, allow_pickle=False) as data:
            roots.extend(data["root_id"].tolist())
            if partition:
                cal[start:stop] = data["x"]
            else:
                x[rep, start:stop] = data["x"]
                y[rep, start:stop] = data["y"]
    if len(set(roots)) != repeats * max_budget + calibration:
        raise ValueError("Duplicate roots in independent episodes")
    return x, y, cal


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--repeats", required=True, type=int)
    parser.add_argument("--max-budget", type=int, default=64)
    parser.add_argument("--calibration", type=int, default=512)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    x, _, cal = build_libraries(
        args.cache, args.repeats, args.max_budget, args.calibration, args.workers
    )
    print(
        f"Cached {x.shape[0]} x {x.shape[1]} library episodes and {len(cal)} calibration episodes."
    )
