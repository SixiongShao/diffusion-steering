"""Train and evaluate imitation controllers for weighted particle dynamics under shocks."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from contextlib import contextmanager


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "src"
STAGES = ("data", "train", "feedback", "shocks", "extend", "budget", "coverage")
CASES = ("affine", "ridge", "clusters")
CHECKPOINT = Path("ordinary/nominal/repeat-00/best.pt")


@contextmanager
def run_lock(run):
    """Release the OS lock even when an interrupted experiment is resumed later."""
    if run.exists():
        marker = run / "run.json"
        if marker.is_file():
            value = json.loads(marker.read_text(encoding="utf-8"))
            if not isinstance(value, dict) or value.get("protocol") != "diffusion-steering-v1":
                raise ValueError(
                    f"Unrecognized run.json. Choose a different run directory than {run}."
                )
        elif any(path.name != ".run.lock" for path in run.iterdir()):
            raise ValueError(f"Choose an empty run directory. Found unrelated files in {run}.")
    run.mkdir(parents=True, exist_ok=True)
    with (run / ".run.lock").open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt

                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise ValueError(f"Another process is using {run}.") from error
        yield


def write_json(path, value):
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


def prepare_run(run, smoke, checkpoint_dir):
    marker = run / "run.json"
    if marker.is_file():
        state = json.loads(marker.read_text(encoding="utf-8"))
        if state.get("protocol") != "diffusion-steering-v1" or state["smoke"] != smoke:
            raise ValueError("Choose a separate directory for each full or smoke run.")
    else:
        state = dict(protocol="diffusion-steering-v1", smoke=smoke, completed=[], checkpoints=None)
        write_json(marker, state)
    if checkpoint_dir is not None:
        hashes = {
            case: hashlib.sha256((checkpoint_dir / case / CHECKPOINT).read_bytes()).hexdigest()
            for case in CASES
        }
        if state["checkpoints"] is not None and state["checkpoints"] != hashes:
            raise ValueError(
                "This run already uses different base checkpoints. Choose a new --out."
            )
        if state["checkpoints"] is None:
            state["checkpoints"] = hashes
            write_json(marker, state)
    return state


def prepare_training(run, smoke, state, checkpoint_dir):
    from train_student import fit_ordinary, load_student
    from steering import ACTION_NAMES, FEATURE_NAMES

    expected = state["checkpoints"]
    for case in CASES:
        target = run / "checkpoints" / case / CHECKPOINT
        target.parent.parent.mkdir(parents=True, exist_ok=True)
        if target.is_file():
            if (
                isinstance(expected, dict)
                and hashlib.sha256(target.read_bytes()).hexdigest() != expected[case]
            ):
                raise ValueError(f"Unexpected checkpoint at {target}.")
            continue
        with TemporaryDirectory(dir=target.parent.parent) as tmp:
            staged = Path(tmp) / target.parent.name
            if isinstance(expected, dict):
                if checkpoint_dir is None:
                    raise ValueError(
                        "Use --base-checkpoints again to finish importing the selected weights."
                    )
                source = checkpoint_dir / case / CHECKPOINT
                _, info = load_student(source)
                metadata = (
                    info["case"],
                    info["experiment"],
                    info["design"],
                    info["repeat"],
                    info["time_only"],
                    tuple(info["feature_names"]),
                    tuple(info["action_names"]),
                )
                if metadata != (
                    case,
                    "ordinary",
                    "nominal",
                    0,
                    False,
                    FEATURE_NAMES[case],
                    ACTION_NAMES[case],
                ):
                    raise ValueError(
                        f"Expected the ordinary repeat-zero, full-feature checkpoint for {case}."
                    )
                staged.mkdir()
                shutil.copyfile(source, staged / "best.pt")
            else:
                fit_ordinary(run / "data", staged, case, smoke)
            staged.rename(target.parent)


def compute(stage, run, workers, smoke, state, checkpoint_dir):
    if stage == "data":
        from generate_dataset import generate

        if not (run / "data/manifest.json").is_file():
            with TemporaryDirectory(dir=run) as tmp:
                staged = Path(tmp) / "data"
                generate(staged, smoke=smoke)
                staged.rename(run / "data")
        return
    if stage == "train":
        prepare_training(run, smoke, state, checkpoint_dir)
        return
    if stage == "feedback":
        from evaluate_feedback import evaluate

        evaluate(run, run / "results/student-evaluation-repeat-00-test")
        return

    script, destination = {
        "shocks": ("run_unannounced.py", "unannounced"),
        "extend": ("extend_cluster_unannounced.py", "cluster-five-shocks"),
        "budget": ("run_cluster_b128.py", "cluster-b128"),
        "coverage": ("run_cluster_nn_scope.py", "cluster-nn-scope"),
    }[stage]
    args = [
        sys.executable,
        str(SOURCE / script),
        "--project",
        str(run),
        "--out",
        str(run / "results" / destination),
        "--workers",
        str(workers),
    ]
    subprocess.run(args, check=True)


def smoke_transport(run):
    """Exercise the calibrated shock map and the same balanced OT solver used in the full run."""
    import numpy as np
    from steering import State
    from unannounced_events import BANDS, draw_event

    with np.load(run / "data/clusters/sensitivity/test/paired.npz") as data:
        state = State(data["start_points"][0], data["start_log_weights"][0], data["labels"][0])
    _, _, jump = draw_event(state, "combined", 0, np.random.default_rng(805194))
    low, high = BANDS[0]
    if not low <= jump <= high:
        raise ValueError(f"Calibrated jump {jump} lies outside [{low}, {high}].")
    print(f"Checked a calibrated combined shock (W2 = {jump:.6f}).")


def check_completed(stage, run, state):
    if stage == "data":
        data = run / "data"
        manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
        expected = [data / entry["path"] for entry in manifest["archives"]]
    elif stage == "train":
        expected = [run / "checkpoints" / case / CHECKPOINT for case in CASES]
        if isinstance(state["checkpoints"], dict):
            for case, path in zip(CASES, expected):
                if hashlib.sha256(path.read_bytes()).hexdigest() != state["checkpoints"][case]:
                    raise ValueError(f"The previously imported checkpoint has changed: {path}")
    else:
        expected = [
            run / "results" / path
            for path in {
                "feedback": ["student-evaluation-repeat-00-test/paired_summary.csv"],
                "shocks": ["unannounced/summary_by_count.csv"],
                "extend": [
                    "cluster-five-shocks/summary_by_count.csv",
                    "cluster-five-shocks/clusters/test-000.npz",
                ],
                "budget": ["cluster-b128/summary_by_count.csv"],
                "coverage": ["cluster-nn-scope/scope_traces.npz"],
            }[stage]
        ]
    for path in expected:
        if not path.is_file():
            raise ValueError(
                f"Missing completed-stage output {path}. Restore it or choose a new --out."
            )


def run_stages(run, args, smoke):
    state = prepare_run(run, smoke, args.base_checkpoints)
    if smoke:
        stages = STAGES[:3]
    elif args.stage == "all":
        stages = STAGES
    else:
        stages = (args.stage,)
    prerequisites = {
        "data": (),
        "train": ("data",),
        "feedback": ("train",),
        "shocks": ("train",),
        "extend": ("shocks",),
        "budget": ("extend",),
        "coverage": ("extend",),
    }
    for stage in stages:
        if stage in state["completed"]:
            check_completed(stage, run, state)
            print(f"Already completed: {stage}", flush=True)
            continue
        for prerequisite in prerequisites[stage]:
            if prerequisite not in state["completed"]:
                raise ValueError(f"Run the prerequisite stage first: {prerequisite}")
            check_completed(prerequisite, run, state)
        if stage == "train" and state["checkpoints"] is None:
            state["checkpoints"] = "fit-on-cpu"
            write_json(run / "run.json", state)
        print(f"Running {stage} in {run}", flush=True)
        compute(stage, run, args.workers, smoke, state, args.base_checkpoints)
        state["completed"].append(stage)
        write_json(run / "run.json", state)
    if smoke:
        smoke_transport(run)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "smoke", *STAGES), default="all")
    parser.add_argument(
        "--out", type=Path, help="Run directory (default: runs/full or runs/smoke)."
    )
    parser.add_argument(
        "--workers", type=int, default=6, help="Processes for the shock and coverage runs."
    )
    parser.add_argument(
        "--base-checkpoints",
        type=Path,
        help="Reuse ordinary weights from this checkpoints directory.",
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.base_checkpoints and args.stage not in ("train", "all"):
        parser.error("--base-checkpoints applies to the train and all stages.")
    smoke = args.stage == "smoke"
    run = (args.out or ROOT / "runs" / ("smoke" if smoke else "full")).resolve()
    sys.path.insert(0, str(SOURCE))
    # Bound numerical libraries per process. The published base fits used PyTorch on CPU.
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    os.environ.setdefault("POT_BACKEND_DISABLE_PYTORCH", "1")
    try:
        with run_lock(run):
            run_stages(run, args, smoke)
    except (ValueError, OSError, ImportError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
