"""Fit one steering student and save the checkpoint with the lowest validation MSE."""

import csv
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Split:
    path: Path
    features: np.ndarray
    actions: np.ndarray
    roots: np.ndarray


def ordinary_archives(manifest, case):
    """Return the repeat-zero training archive and the separate validation archive."""
    entries = [
        row
        for row in manifest["archives"]
        if row["case"] == case and row["experiment"] == "ordinary" and row["design"] == "nominal"
    ]
    train = [row for row in entries if row["split"] == "train" and row["repeat"] == 0]
    validation = [row for row in entries if row["split"] == "validation"]
    if len(train) != 1 or len(validation) != 1:
        raise ValueError(f"Expected one ordinary training and validation archive for {case}.")
    return train[0], validation[0]


def read_split(data, entry, input_dim, output_dim):
    path = (data / entry["path"]).resolve()
    if not path.is_relative_to(data):
        raise ValueError(f"Archive path must be inside the dataset directory: {path}")
    with np.load(path, allow_pickle=False) as archive:
        x = archive["features"]
        y = archive["actions"]
        roots = archive["root_id"]
    expected = (entry["rollouts"], entry["labels_per_rollout"])
    if (
        x.shape != (*expected, input_dim)
        or y.shape != (*expected, output_dim)
        or roots.shape != (expected[0],)
        or not all(expected)
    ):
        raise ValueError(f"Unexpected feature, action, or root shape in {path}.")
    features = np.ascontiguousarray(x.reshape(-1, x.shape[-1]), dtype=np.float32)
    actions = np.ascontiguousarray(y.reshape(-1, output_dim), dtype=np.float32)
    if not np.isfinite(features).all() or not np.isfinite(actions).all():
        raise ValueError(f"Found nonfinite training values in {path}.")
    return Split(path, features, actions, np.unique(roots))


def build_student(torch, input_dim, output_dim, hidden_width):
    nn = torch.nn

    class Student(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("feature_mean", torch.zeros(input_dim))
            self.register_buffer("feature_scale", torch.ones(input_dim))
            self.network = nn.Sequential(
                nn.Linear(input_dim, hidden_width),
                nn.SiLU(),
                nn.Linear(hidden_width, hidden_width),
                nn.SiLU(),
                nn.Linear(hidden_width, output_dim),
            )

        def forward(self, features):
            return self.network((features - self.feature_mean) / self.feature_scale)

    return Student()


def load_student(checkpoint_path, device="cpu"):
    """Return a frozen model accepting raw features, plus checkpoint metadata."""
    import torch

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint["format_version"] != 1:
        raise ValueError("Unsupported student checkpoint version.")
    model = build_student(torch, **checkpoint["architecture"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval().requires_grad_(False)
    return model, checkpoint


def validation_errors(torch, model, features, labels):
    model.eval()
    squared_error = torch.zeros(labels.shape[1], device=labels.device, dtype=torch.float64)
    with torch.inference_mode():
        for start in range(0, len(features), 4096):
            stop = start + 4096
            residual = model(features[start:stop]) - labels[start:stop]
            squared_error += residual.square().sum(dim=0, dtype=torch.float64)
    mse = squared_error / len(features)
    return mse.mean().item(), mse.sqrt().tolist()


def save_checkpoint(torch, path, metadata, model, update, mse, rmse):
    payload = dict(
        metadata,
        update=update,
        validation_mse=mse,
        validation_rmse=rmse,
        model_state_dict={key: value.detach().cpu() for key, value in model.state_dict().items()},
    )
    temporary = path.with_suffix(".tmp")
    try:
        torch.save(payload, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def train_student(torch, args, train, validation, metadata, destination):
    device = torch.device("cpu")

    torch.manual_seed(metadata["seed"])
    rng = np.random.default_rng(metadata["seed"])
    model = build_student(torch, **metadata["architecture"]).to(device)
    mean = np.mean(train.features, axis=0, dtype=np.float64)
    scale = np.std(train.features, axis=0, dtype=np.float64)
    # Keep normalization finite if a training feature has zero variance.
    scale[scale < 1e-8] = 1.0
    model.feature_mean.copy_(torch.as_tensor(mean, device=device, dtype=torch.float32))
    model.feature_scale.copy_(torch.as_tensor(scale, device=device, dtype=torch.float32))
    training_x, training_y = (
        torch.as_tensor(array, device=device) for array in (train.features, train.actions)
    )
    validation_x, validation_y = (
        torch.as_tensor(array, device=device) for array in (validation.features, validation.actions)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    batch_size = min(args.batch_size, len(training_x))
    metadata.update(
        actual_batch_size=batch_size, device=str(device), torch_version=str(torch.__version__)
    )

    destination.mkdir(parents=True, exist_ok=False)
    checkpoint_path = destination / "best.pt"
    best = float("inf")
    best_update = 0
    print(f"Training on {device}", flush=True)
    with (destination / "validation.csv").open("w", encoding="utf-8", newline="") as history:
        writer = csv.writer(history)
        writer.writerow(
            [
                "update",
                "validation_mse",
                *[f"rmse_{name}" for name in metadata["action_names"]],
                "is_best",
            ]
        )
        for update in range(1, args.updates + 1):
            model.train()
            batch = torch.as_tensor(
                rng.choice(len(training_x), batch_size, replace=False), device=device
            )
            optimizer.zero_grad(set_to_none=True)
            loss = (model(training_x[batch]) - training_y[batch]).square().mean()
            loss.backward()
            optimizer.step()

            if update % args.val_every and update != args.updates:
                continue
            mse, rmse = validation_errors(torch, model, validation_x, validation_y)
            if not np.isfinite(mse):
                raise ValueError(f"Validation MSE became nonfinite at update {update}.")
            improved = mse < best
            if improved:
                save_checkpoint(torch, checkpoint_path, metadata, model, update, mse, rmse)
                best, best_update = mse, update
            writer.writerow([update, mse, *rmse, int(improved)])
            history.flush()
            print(
                f"Update {update:>5}  validation MSE {mse:.7g}{'  best' if improved else ''}",
                flush=True,
            )
    print(f"Saved {checkpoint_path} from update {best_update} with validation MSE {best:.7g}.")


@dataclass(frozen=True)
class FitSettings:
    updates: int = 5000
    val_every: int = 100
    batch_size: int = 512
    hidden_width: int = 64
    lr: float = 0.001
    weight_decay: float = 0.0001


def fit_ordinary(data, destination, case, smoke=False):
    """Fit repeat zero using the ordinary training and validation trajectories."""
    import torch

    data = data.resolve()
    threads = 1 if smoke else 12
    torch.set_num_threads(threads)
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    fit = FitSettings(updates=3, val_every=1) if smoke else FitSettings()
    training_entry, validation_entry = ordinary_archives(manifest, case)
    features = manifest["feature_names"][case]
    actions = manifest["action_names"][case]
    training, validation = (
        read_split(data, entry, len(features), len(actions))
        for entry in (training_entry, validation_entry)
    )
    if np.intersect1d(training.roots, validation.roots).size:
        raise ValueError("Training and validation share root IDs.")
    metadata = {
        "format_version": 1,
        "case": case,
        "experiment": "ordinary",
        "design": "nominal",
        "repeat": 0,
        "seed": manifest["seed"],
        "time_only": False,
        "feature_names": features,
        "action_names": actions,
        "architecture": {
            "input_dim": len(features),
            "output_dim": len(actions),
            "hidden_width": fit.hidden_width,
        },
        "manifest": "data/manifest.json",
        "train_archive": training_entry["path"],
        "validation_archive": validation_entry["path"],
        "training_labels": len(training.features),
        "validation_labels": len(validation.features),
        "training_roots": len(training.roots),
        "validation_roots": len(validation.roots),
        "updates": fit.updates,
        "val_every": fit.val_every,
        "learning_rate": fit.lr,
        "weight_decay": fit.weight_decay,
        "batch_size": fit.batch_size,
        "torch_cpu_threads": threads,
    }
    train_student(torch, fit, training, validation, metadata, destination)
