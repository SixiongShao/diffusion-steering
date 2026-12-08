"""Verify B=128 and B=64 paired cluster evaluations and summarize terminal W2."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import t

from run_unannounced import schedule
from unannounced_events import rng_for


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def check_training(source, out, catalog):
    ids = set()
    for rep in range(catalog["repeats"]):
        name = Path("clusters") / f"repeat-{rep:02}"
        old, new = source / name, out / name
        with (
            np.load(old / "demonstrations.npz") as first,
            np.load(new / "demonstrations.npz") as full,
        ):
            for field, width in (("features", 3), ("actions", 2)):
                values = full[field]
                if values.shape != (128 * 16, width) or not np.isfinite(values).all():
                    raise ValueError(f"Invalid {field} in {name}")
                np.testing.assert_array_equal(values[: 64 * 16], first[field])
        sites = read_csv(new / "sites.csv")
        new_ids = {row["root"] for row in sites}
        if (
            len(new_ids) != 128
            or len(sites) != 128
            or ids.intersection(new_ids)
            or sites[:64] != read_csv(old / "sites.csv")
        ):
            raise ValueError(f"Unexpected training roots or prefix in {name}")
        ids.update(new_ids)
        for row in sites:
            lo, hi = catalog["bands"][int(row["level_index"])]
            if not lo <= float(row["teacher_delta"]) <= hi:
                raise ValueError(f"Training jump out of range in {name}")
        old_fit = read_csv(old / "fit.csv")[-1]
        fit = read_csv(new / "fit.csv")[-1]
        if int(fit["budget"]) != 128:
            raise ValueError(f"Missing fit for 128 in {name}")
        for metric in ("path", "terminal"):
            ref = float(fit[f"default_{metric}"])
            np.testing.assert_allclose(
                ref, float(old_fit[f"default_{metric}"]), rtol=1e-8, atol=1e-10
            )
            if not 0 <= float(fit[f"validation_{metric}"]) <= 1.10 * ref + 1e-12:
                raise ValueError(f"Ordinary retention check failed in {name}")
        with np.load(new / "B128.npz") as head:
            np.testing.assert_equal(head["blend"].item(), float(fit["blend"]))
    return ids


def audit_traces(source, out, old_catalog, catalog, training_ids):
    scores, repeats, test_ids = [], [], set()
    selected = [old_catalog["scenarios"].index(s) for s in catalog["scenarios"]]
    steps, policies = catalog["steps"], len(catalog["budgets"])
    n = len(selected)
    for index in range(catalog["roots"]):
        name = Path("clusters") / f"test-{index:03}.npz"
        with np.load(source / name) as old, np.load(out / name) as new:
            root, repeat = str(new["root_id"].item()), int(new["training_repeat"].item())
            if (
                root != str(old["root_id"].item())
                or root in test_ids
                or root in training_ids
                or repeat != old["training_repeat"].item()
                or repeat != index % catalog["repeats"]
            ):
                raise ValueError(f"Root or training draw mismatch in {name}")
            test_ids.add(root)
            repeats.append(repeat)
            err, sched = new["error"], new["event_steps"]
            before, delta = new["pre_event_error"], new["actual_delta"]
            if (
                err.shape != (n, policies, steps + 1)
                or not np.isfinite(err).all()
                or (err < 0).any()
                or err[..., 0].any()
            ):
                raise ValueError(f"Incomplete error traces in {name}")
            slots = sched.shape[1]
            if (
                slots < 2
                or sched.shape != (n, slots)
                or before.shape != (n, policies, slots)
                or delta.shape != (n, policies + 1, slots)
            ):
                raise ValueError(f"Unexpected event array layout in {name}")
            np.testing.assert_array_equal(err[:, :-1], old["error"][selected])
            np.testing.assert_array_equal(sched, old["event_steps"][selected, :slots])
            np.testing.assert_array_equal(
                before[:, :-1], old["pre_event_error"][selected, :, :slots]
            )
            np.testing.assert_allclose(
                delta[:, :-1],
                old["actual_delta"][selected, :, :slots],
                rtol=1e-9,
                atol=1e-10,
                equal_nan=True,
            )
            for s, (_, level, count) in enumerate(catalog["scenarios"]):
                times = schedule(rng_for("clusters", 20, index, count), count)
                np.testing.assert_array_equal(sched[s, :count], times)
                if (
                    (sched[s, count:] != -1).any()
                    or not np.isnan(before[s, :, count:]).all()
                    or not np.isnan(delta[s, :, count:]).all()
                ):
                    raise ValueError(f"Invalid unused shock slots in {name}")
                for values in (before[s, :, :count], delta[s, :, :count]):
                    if not np.isfinite(values).all() or (values < 0).any():
                        raise ValueError(f"Invalid shock measurement in {name}")
                if count:
                    lo, hi = catalog["bands"][level]
                    if (delta[s, 0, :count] < lo).any() or (delta[s, 0, :count] > hi).any():
                        raise ValueError(f"Expert jump out of range in {name}")
            scores.append(err[..., -1])
    if (
        np.unique(repeats, return_counts=True)[1].tolist()
        != [catalog["roots"] // catalog["repeats"]] * catalog["repeats"]
    ):
        raise ValueError("Expected equally sized independent training draws")
    return np.stack(scores), np.array(repeats)


def paired_summary(root_scores, budgets, repeats):
    means = np.mean(root_scores, axis=0)
    fields = ["default" if b == 0 else f"B{b}" for b in budgets]
    paired = root_scores[:, budgets.index(64)] - root_scores[:, budgets.index(128)]
    blocks = np.array([paired[repeats == r].mean() for r in np.unique(repeats)])
    se = blocks.std(ddof=1) / np.sqrt(len(blocks))
    half = t.ppf(0.975, df=len(blocks) - 1) * se
    gain = paired.mean()
    return dict(
        zip(fields, means),
        gain_64_to_128=gain,
        percent_reduction_vs_64=100 * gain / means[budgets.index(64)],
        paired_se=se,
        paired_ci95_low=gain - half,
        paired_ci95_high=gain + half,
        draws_with_lower_error=int(np.sum(blocks > 0)),
    )


def summarize(source, out):
    source, out = Path(source), Path(out)
    old = json.loads((source / "scenarios.json").read_text())
    catalog = json.loads((out / "scenarios.json").read_text())
    scenarios = [s for s in old["scenarios"] if s[2] in (0, 1, 2)]
    if (
        catalog["scenarios"] != scenarios
        or catalog["budgets"] != [*old["budgets"], 128]
        or any(old[k] != catalog[k] for k in ("bands", "particles", "steps", "roots", "repeats"))
    ):
        raise ValueError("Extended experiment differs from the benchmark design")
    training_ids = check_training(source, out, catalog)
    scores, repeats = audit_traces(source, out, old, catalog, training_ids)
    by_cell, by_count = [], []
    budgets = catalog["budgets"]
    for i, (family, level, count) in enumerate(scenarios):
        by_cell.append(
            dict(
                case="clusters",
                family=family,
                severity=("Low", "Medium", "High")[level] if count else "None",
                events=count,
                **paired_summary(scores[:, i], budgets, repeats),
            )
        )
    for count in (0, 1, 2):
        keep = [i for i, s in enumerate(scenarios) if s[2] == count]
        by_count.append(
            dict(
                case="clusters",
                events=count,
                **paired_summary(scores[:, keep].mean(axis=1), budgets, repeats),
            )
        )
    write_csv(out / "terminal.csv", by_cell)
    write_csv(out / "summary_by_count.csv", by_count)
    print(
        f"Verified {len(training_ids)} nested demonstration roots, {len(scores)} paired test roots, "
        f"and {len(scenarios)} scenarios.",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    base = Path(__file__).resolve().parent / "results"
    parser.add_argument("--source", type=Path, default=base / "cluster-five-shocks")
    parser.add_argument("--out", type=Path, default=base / "cluster-b128")
    args = parser.parse_args()
    summarize(args.source, args.out)
