"""Analyze population feedback, tracking under shocks, and demonstration coverage."""

import argparse
import csv
import json
from pathlib import Path
from statistics import NormalDist

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np


ROOT = Path(__file__).resolve().parent
GROUP_COLORS = ("#007E75", "#D57047", "#416AA3")
POLICY_STYLES = (
    ("Ordinary fit", "#253648", "-"),
    ("$B=32$", "#B25520", "--"),
    ("$B=128$", "#00776C", ":"),
)
SCHEDULES = ("No shocks", "One shock", "Two shocks")


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_table(path, headers, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(headers)
        writer.writerows(rows)


def save_figure(fig, stem):
    for extension in ("pdf", "png"):
        fig.savefig(stem.with_suffix(f".{extension}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def population_figure(data, figure):
    # Compare the same held-out population before and after a full joint tilt.
    with np.load(data / "clusters/sensitivity/test/paired.npz", allow_pickle=False) as archive:
        root_id = 11124165680494942804
        indices = np.flatnonzero(
            (archive["root_id"] == root_id)
            & (archive["branch"] == "joint")
            & (archive["strength"] == 1)
        )
        if len(indices) != 1:
            raise ValueError(f"Expected one full joint tilt for held-out root {root_id}")
        i = indices.item()
        points = archive["source_points"][i]
        np.testing.assert_array_equal(points, archive["start_points"][i])
        labels = archive["labels"][i]
        first_actions = [float(archive["source_actions"][i, 0]), float(archive["actions"][i, 0, 0])]
        logs = np.stack([archive[key][i] for key in ("source_log_weights", "start_log_weights")])
    weights = np.exp(logs - logs.max(axis=1, keepdims=True))
    weights /= weights.sum(axis=1, keepdims=True)
    masses = np.array([np.bincount(labels, weights=w, minlength=3) for w in weights])

    fig, axes = plt.subplots(1, 3, figsize=(8.4, 2.65), layout="constrained")
    limit = max(1.35, np.abs(points).max() * 1.04)
    for ax, w, title in zip(axes[:2], weights, ("Before reweighting", "After reweighting")):
        for group, color in enumerate(GROUP_COLORS):
            selected = labels == group
            ax.scatter(*points[selected].T, s=3300 * w[selected], c=color, linewidths=0)
        ax.set(
            title=title,
            xlim=(-limit, limit),
            ylim=(-limit, limit),
            aspect="equal",
            xticks=[-1, 0, 1],
            yticks=[-1, 0, 1],
        )
        ax.grid(alpha=0.25)
        ax.set_axisbelow(True)
    panel = axes[2]
    panel.set_title("Group mass")
    panel.set_axis_off()
    rows = [[label, *(f"{v:.1%}" for v in masses[:, group])] for group, label in enumerate("ABC")]
    table = panel.table(
        cellText=rows,
        colLabels=["Group", "Before", "After"],
        cellLoc="center",
        bbox=(0, 0.24, 1, 0.62),
        edges="open",
    )
    for row, color in enumerate(GROUP_COLORS, start=1):
        table[row, 0].get_text().set(color=color, weight="bold")
    panel.text(
        0.5,
        0.09,
        "Dot area indicates particle weight.",
        ha="center",
        transform=panel.transAxes,
        fontsize=8,
    )
    save_figure(fig, figure)
    return {
        "root_id": str(root_id),
        "before_after_group_mass": masses.tolist(),
        "before_after_expert_action_1": first_actions,
    }


def neural_results(results, figure, table_path, check):
    run = results / "cluster-b128"
    catalog = json.loads((run / "scenarios.json").read_text(encoding="utf-8"))
    scenarios, budgets = catalog["scenarios"], catalog["budgets"]
    traces, repeats, root_ids = [], [], set()
    for path in sorted((run / "clusters").glob("test-*.npz")):
        with np.load(path, allow_pickle=False) as archive:
            traces.append(archive["error"])
            repeats.append(archive["training_repeat"].item())
            root_ids.add(str(archive["root_id"].item()))
    if len(traces) != catalog["roots"] or len(root_ids) != len(traces):
        raise ValueError("Cluster evaluation must contain one trace per distinct test root")
    traces, repeats = np.stack(traces), np.asarray(repeats)
    draws, sizes = np.unique(repeats, return_counts=True)
    if len(draws) != catalog["repeats"] or len(draws) != 10 or np.ptp(sizes):
        raise ValueError("The paired interval requires ten equally sized blocks of test roots")
    selected = [budgets.index(b) for b in (0, 32, 64, 128)]
    counts = np.array([scenario[2] for scenario in scenarios])
    time = np.linspace(0, 1, catalog["steps"] + 1)
    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(8.4, 2.95))
    table = []
    for count, (ax, title) in enumerate(zip(axes, SCHEDULES)):
        cell = ["combined", 2, count] if count else ["ordinary", -1, 0]
        curves = traces[:, scenarios.index(cell)].mean(axis=0)
        for idx, (label, color, style) in zip(
            [selected[0], selected[1], selected[3]], POLICY_STYLES
        ):
            ax.plot(time, curves[idx] * 1000, label=label, color=color, ls=style, lw=2)
        ax.set(title=title, xlim=(0, 1), xticks=[0, 0.5, 1], yticks=[0, 4, 8, 12])
        ax.grid(axis="y", alpha=0.25)
        # Average equally over the family/severity cells, pair within root, then
        # estimate uncertainty across independent library draws (three roots per draw).
        terminal = traces[..., -1][:, counts == count].mean(axis=1)[:, selected]
        gains = terminal[:, 2] - terminal[:, 3]
        paired = np.array([gains[repeats == draw].mean() for draw in draws])
        t_975_df9 = 2.2621571628540993  # Two-sided 95% interval across ten draws.
        half_width = t_975_df9 * paired.std(ddof=1) / np.sqrt(len(draws))
        gain = paired.mean()
        table.append(
            1000 * np.r_[terminal.mean(axis=0), gain, gain - half_width, gain + half_width]
        )
    highest = max(line.get_ydata().max() for ax in axes for line in ax.lines)
    axes[0].set_ylim(0, max(14, highest * 1.03))
    axes[0].set_ylabel(r"Mean spatial $W_2$ ($\times 10^{-3}$)")
    fig.supxlabel("Simulation time $t$", y=0.03, fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
    fig.subplots_adjust(top=0.75, bottom=0.21, left=0.095, right=0.99, wspace=0.18)
    save_figure(fig, figure)
    table = np.array(table)
    if check:
        fields = [
            "default",
            "B32",
            "B64",
            "B128",
            "gain_64_to_128",
            "paired_ci95_low",
            "paired_ci95_high",
        ]
        summary = sorted(
            read_rows(run / "summary_by_count.csv"), key=lambda row: int(row["events"])
        )
        archived = np.array([[float(row[field]) for field in fields] for row in summary])
        np.testing.assert_allclose(table, 1000 * archived, rtol=1e-7, atol=1e-8)
    table_headers = [
        "Test schedule",
        "Ordinary",
        "B=32",
        "B=64",
        "B=128",
        "Gain 64 to 128",
        "95% lower",
        "95% upper",
    ]
    write_table(
        table_path,
        table_headers,
        [[title, *[f"{x:.3f}" for x in row]] for title, row in zip(SCHEDULES, table)],
    )

    def two_shock_endpoint(family, budget):
        return float(traces[:, scenarios.index([family, 2, 2]), budgets.index(budget), -1].mean())

    extra = {
        "B64_percent_reduction_one_two": (100 * (1 - table[1:, 2] / table[1:, 0])).tolist(),
        "B128_percent_further_reduction_two": float(100 * table[2, 4] / table[2, 2]),
        "high_combined_two_ordinary_B128": [two_shock_endpoint("combined", b) for b in (0, 128)],
        "high_displacement_resource_two_ordinary": [
            two_shock_endpoint(f, 0) for f in ("displacement", "resource")
        ],
    }
    return table, extra


def coverage_figure(results, figure, check):
    folder = results / "cluster-five-shocks"
    scenarios = json.loads((folder / "scenarios.json").read_text(encoding="utf-8"))["scenarios"]
    with np.load(folder / "clusters/test-000.npz", allow_pickle=False) as archive:
        steps = archive["event_steps"][scenarios.index(["combined", 2, 5])][:5]
    with np.load(results / "cluster-nn-scope/scope_traces.npz", allow_pickle=False) as archive:
        ordinary, budgets = archive["ordinary_distances"], archive["budgets"]
        radius = float(ordinary.max() / 2)
        gap = ordinary > radius
        worst_dist = archive["distances"].max(axis=-1)
        failures = worst_dist > radius
        peak = archive["errors"].max(axis=-1)
        hits = archive["calibration_distances"][:, gap] <= radius
    n = len(failures)
    rate = failures.mean(axis=0)
    if check:
        scope_dir = results / "cluster-nn-scope"
        design = json.loads((scope_dir / "design.json").read_text(encoding="utf-8"))
        np.testing.assert_allclose(radius, design["r"])
        np.testing.assert_array_equal([n, len(hits)], [design["draws"], design["calibration"]])
        np.testing.assert_array_equal(budgets, design["budgets"][1:])
        summaries = {int(row["budget"]): row for row in read_rows(scope_dir / "scope_coverage.csv")}
        trials = {
            (int(row["budget"]), int(row["repeat"])): (float(row["h"]), float(row["e"]))
            for row in read_rows(scope_dir / "scope_trials.csv")
        }
        for i, budget in enumerate(budgets):
            np.testing.assert_allclose(rate[i], float(summaries[budget]["failure"]))
            saved = [trials[(budget, draw)] for draw in range(n)]
            np.testing.assert_allclose(saved, np.column_stack((worst_dist[:, i], peak[:, i])))
    z = NormalDist().inv_cdf(0.975)
    denom = 1 + z**2 / n
    center = (rate + z**2 / (2 * n)) / denom
    half = z * np.sqrt(rate * (1 - rate) / n + z**2 / (4 * n**2)) / denom
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.8, 3.35))
    left.plot(
        np.arange(len(ordinary)) / len(ordinary), ordinary, color="#006A68", label="Expert path"
    )
    left.axhline(radius, color="#9D5125", ls="--", label=f"$r={radius:.3f}$")
    for i, step in enumerate(steps):
        left.axvline(
            step / len(ordinary),
            color="#87979C",
            ls=":",
            lw=1.15,
            zorder=0,
            label="Shock" if i == 0 else None,
        )
    left.set(
        title="A   Distance to ordinary demonstrations",
        xlabel="Simulation time $t$",
        xlim=(0, 1),
        ylim=(0, None),
        xticks=[0, 0.25, 0.5, 0.75, 1],
        yticks=[0, 0.5, 1, 1.5],
    )
    left.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), frameon=False, ncol=3, fontsize=8)
    # Clip floating-point roundoff when all draws fail at a budget.
    bars = np.maximum(0, np.vstack((rate - (center - half), center + half - rate)))
    right.errorbar(budgets, rate, yerr=bars, fmt="s", capsize=4, color="#214159", lw=1.7)
    right.set(
        title="B   Libraries with a coverage gap",
        xlabel="Single-shock demonstrations ($B$)",
        xticks=budgets,
        ylim=(0, 1.055),
        yticks=np.linspace(0, 1, 5),
    )
    right.yaxis.set_major_formatter(PercentFormatter(1))
    right.text(
        0.5,
        -0.405,
        f"{n} draws per budget, 95% Wilson intervals",
        ha="center",
        transform=right.transAxes,
        fontsize=8,
    )
    for ax in (left, right):
        ax.grid(axis="y", alpha=0.25)
    fig.subplots_adjust(top=0.86, bottom=0.34, left=0.06, right=0.98, wspace=0.31)
    save_figure(fig, figure)
    j, k = (budgets.tolist().index(b) for b in (32, 64))
    fail = failures[:, k]
    diff = peak[:, k] - peak[:, j]
    any_hits, all_hits = int(hits.any(axis=1).sum()), int(hits.all(axis=1).sum())
    covered, uncovered = float(peak[~fail, k].mean()), float(peak[fail, k].mean())
    return {
        "event_steps": steps.tolist(),
        "radius": radius,
        "gap_steps": np.flatnonzero(gap).tolist(),
        "budgets": budgets.tolist(),
        "draws": n,
        "failed_draws": failures.sum(axis=0).tolist(),
        "B64_covered_and_uncovered_peak": [covered, uncovered],
        "B64_percent_lower_peak_if_covered": 100 * (1 - covered / uncovered),
        "B32_to_B64_lower_higher_same": [
            int((diff < -1e-12).sum()),
            int((diff > 1e-12).sum()),
            int((np.abs(diff) <= 1e-12).sum()),
        ],
        "calibration_episodes": len(hits),
        "hit_any_and_all": [any_hits, all_hits],
        "B64_plugin_bounds": [(1 - count / len(hits)) ** 64 for count in (any_hits, all_hits)],
    }


def benchmark_table(results, table_path):
    # The saved study summary already gives equal weight to each family/severity cell.
    rows = read_rows(results / "unannounced/summary_by_count.csv")
    by_case_count = {(r["case"], int(r["events"])): r for r in rows}
    table, numeric = [], []
    for case in ("affine", "ridge"):
        for key, policy in (("default", "ordinary"), ("B32", "B=32")):
            values = [1000 * float(by_case_count[case, count][key]) for count in range(3)]
            table.append([case, policy, *[f"{v:.3f}" for v in values]])
            numeric.append(values)
    write_table(table_path, ["Benchmark", "Policy", *SCHEDULES], table)
    return np.array(numeric)


def feedback_results(results):
    rows = read_rows(results / "student-evaluation-repeat-00-test/paired_summary.csv")
    joint = {
        float(row["strength"]): row
        for row in rows
        if row["case"] == "clusters" and row["branch"] == "joint"
    }
    return {
        str(s): {
            "roots": int(joint[s]["roots"]),
            "expert_student_delta_a1": [
                float(joint[s][key]) for key in ("mean_expert_jump_u1", "mean_student_jump_u1")
            ],
        }
        for s in (0.35, 1.0)
    }


def ordinary_validation(experiment):
    """Read saved model-selection histories when available with the experiment."""
    chosen = {}
    for case in ("affine", "ridge", "clusters"):
        path = experiment / "checkpoints" / case / "ordinary/nominal/repeat-00/validation.csv"
        if path.is_file():
            row = min(read_rows(path), key=lambda r: float(r["validation_mse"]))
            chosen[case] = {
                "update": int(row["update"]),
                "validation_mse": float(row["validation_mse"]),
            }
    return chosen


def check_reference(metrics, cluster_table, benchmark_values):
    """Compare study results to the reference values at their recorded precision."""

    def printed(value, expected, decimals):
        np.testing.assert_allclose(value, expected, atol=0.5 * 10**-decimals, rtol=0)

    population, neural, scope = (metrics[k] for k in ("population", "neural", "coverage"))
    if "clusters" in metrics["ordinary_validation"]:
        checkpoint = metrics["ordinary_validation"]["clusters"]
        np.testing.assert_equal(checkpoint["update"], 5000)
        printed(checkpoint["validation_mse"] * 1e8, 7.19, 2)
    printed(
        np.array(population["before_after_group_mass"]) * 100,
        [[17.8, 38.4, 43.8], [49.4, 20.4, 30.1]],
        1,
    )
    printed(population["before_after_expert_action_1"], [0.586, -0.973], 3)
    for strength, jumps in (("0.35", [-0.573, -0.598]), ("1.0", [-1.546, -2.012])):
        row = metrics["paired_feedback"][strength]
        np.testing.assert_equal(row["roots"], 32)
        printed(row["expert_student_delta_a1"], jumps, 3)
    printed(
        cluster_table,
        [
            [3.683, 3.219, 2.855, 3.028, -0.173, -0.712, 0.365],
            [6.992, 6.213, 5.902, 5.905, -0.003, -0.501, 0.495],
            [9.759, 8.730, 8.435, 8.230, 0.205, -0.289, 0.698],
        ],
        3,
    )
    printed(
        benchmark_values,
        [
            [3.166, 5.150, 7.214],
            [3.107, 4.034, 5.815],
            [0.847, 1.076, 1.431],
            [0.766, 0.850, 1.077],
        ],
        3,
    )
    printed(neural["B64_percent_reduction_one_two"], [15.6, 13.6], 1)
    printed(neural["B128_percent_further_reduction_two"], 2.4, 1)
    printed(neural["high_combined_two_ordinary_B128"], [0.01299, 0.01044], 5)
    printed(neural["high_displacement_resource_two_ordinary"], [0.00365, 0.04066], 5)
    np.testing.assert_equal(scope["event_steps"], [24, 43, 62, 121, 139])
    np.testing.assert_equal(scope["gap_steps"], list(range(139, 160)))
    np.testing.assert_equal(scope["draws"], 100)
    np.testing.assert_equal(scope["failed_draws"], [100, 95, 90, 78, 54])
    np.testing.assert_equal(scope["calibration_episodes"], 1024)
    np.testing.assert_equal(scope["hit_any_and_all"], [12, 9])
    np.testing.assert_equal(scope["B32_to_B64_lower_higher_same"], [57, 34, 9])
    printed(scope["radius"], 0.89056, 5)
    printed(scope["B64_covered_and_uncovered_peak"], [0.054, 0.070], 3)
    printed(scope["B64_percent_lower_peak_if_covered"], 23, 0)
    printed(scope["B64_plugin_bounds"], [0.47, 0.57], 2)


def main(*, default_out=ROOT / "results", filenames=None, description=__doc__):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--input",
        type=Path,
        default=ROOT / "reference",
        help="Experiment directory containing data/ and results/ (default: reference/)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=default_out,
        help="Output directory for plots, tables and metrics (default: %(default)s)",
    )
    parser.add_argument(
        "--check", action="store_true", help="Check saved summaries and reference values"
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    def output(name):
        return args.out / (filenames.get(name, name) if filenames else name)

    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
        }
    )
    results = args.input / "results"
    population = population_figure(args.input / "data", output("cluster_reweighting"))
    cluster_table, neural = neural_results(
        results, output("shock_tracking"), output("cluster_tracking_by_budget.csv"), args.check
    )
    benchmark_values = benchmark_table(results, output("affine_ridge_tracking.csv"))
    metrics = {
        "population": population,
        "ordinary_validation": ordinary_validation(args.input),
        "paired_feedback": feedback_results(results),
        "neural": neural,
        "coverage": coverage_figure(results, output("demonstration_coverage"), args.check),
    }
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    if args.check:
        check_reference(metrics, cluster_table, benchmark_values)
        print("Measurements match the reference results.")
    print(f"Wrote experiment plots, tables and metrics to {args.out.resolve()}")


if __name__ == "__main__":
    main()
