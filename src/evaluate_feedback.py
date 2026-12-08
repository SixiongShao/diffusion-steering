"""Measure the fixed-clock action response to the two cluster reweightings in Section 5."""

import csv
from pathlib import Path

import numpy as np
import torch

from steering import State, expert_action, observe
from train_student import load_student


def evaluate(run: Path, out: Path):
    model, _ = load_student(run / "checkpoints/clusters/ordinary/nominal/repeat-00/best.pt")
    with np.load(run / "data/clusters/sensitivity/test/paired.npz", allow_pickle=False) as data:
        roots, branch, strength = (data[key] for key in ("root_id", "branch", "strength"))
        positions, labels = data["start_points"], data["labels"]
        before, after = data["source_log_weights"], data["start_log_weights"]

    rows = []
    with torch.inference_mode():
        for value in (0.35, 1.0):
            indices = np.flatnonzero((branch == "joint") & (strength == value))
            if not len(indices) or not np.array_equal(np.unique(roots[indices]), np.unique(roots)):
                raise ValueError(f"Incomplete joint intervention at strength {value}.")
            if len(np.unique(roots[indices])) != len(indices):
                raise ValueError("Expected one intervention of each strength per held-out root.")
            changes = []
            for i in indices[np.argsort(roots[indices])]:
                observations = [
                    observe("clusters", 0.5, State(positions[i], logw[i], labels[i]))
                    for logw in (before, after)
                ]
                reference = [expert_action("clusters", x) for x in observations]
                predicted = [
                    model(torch.as_tensor(x, dtype=torch.float32)).numpy().astype(np.float64)
                    for x in observations
                ]
                changes.append(np.r_[reference[1] - reference[0], predicted[1] - predicted[0]])
            means = np.mean(changes, axis=0)
            rows.append(
                dict(
                    case="clusters",
                    branch="joint",
                    strength=value,
                    roots=len(indices),
                    mean_expert_jump_u1=means[0],
                    mean_expert_jump_u2=means[1],
                    mean_student_jump_u1=means[2],
                    mean_student_jump_u2=means[3],
                )
            )
    out.mkdir(parents=True, exist_ok=True)
    with (out / "paired_summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
