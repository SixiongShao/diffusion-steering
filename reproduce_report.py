"""Generate the numbered figures and tables for the project report."""

from analyze_results import ROOT, main as analyze


def main():
    analyze(
        default_out=ROOT / "build/report",
        filenames={
            "cluster_reweighting": "figure_1",
            "shock_tracking": "figure_2",
            "demonstration_coverage": "figure_3",
            "cluster_tracking_by_budget.csv": "table_1.csv",
            "affine_ridge_tracking.csv": "table_2.csv",
        },
        description=__doc__,
    )


if __name__ == "__main__":
    main()
