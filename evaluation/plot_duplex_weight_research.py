"""Plot the fixed-window language validation loss at completed growth stages."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    report = json.loads((args.run / "report.json").read_bytes())
    evaluations = json.loads((args.run / "evaluations.json").read_bytes())
    if report["phase"] != "complete":
        raise ValueError("use a completed growth run")
    final_points = {row["stage"]: row for row in evaluations}
    points = [final_points[stage["stage"]] for stage in report["phases"]]
    hours = [0.0, *(point["elapsed_seconds"] / 3600 for point in points)]
    figure, axes = plt.subplots(1, 2, figsize=(10.2, 4.1), layout="constrained", sharex=True)
    colors = {"same_width": "#22577a", "grown": "#b75123"}
    names = {"same_width": "Fixed width", "grown": "Grown width"}
    for language, title, axis in zip(("en", "zh"), ("English", "Chinese"), axes, strict=True):
        baseline = report["initial"]["prose_token_loss"][language]
        for arm, color in colors.items():
            losses = [baseline, *(point["results"][arm]["prose_token_loss"][language] for point in points)]
            axis.plot(hours, losses, marker="o" if arm == "same_width" else "s", markersize=4,
                      linewidth=1.65, color=color, label=names[arm])
        axis.set(title=title, xlabel="Elapsed training (hours)", xlim=(-0.13, max(hours) + 0.13))
        axis.grid(axis="y", alpha=0.2)
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(frameon=False)
    axes[0].set_ylabel("Validation next-token loss (nats)")
    figure.suptitle("PBSLM language loss at completed write stages", fontweight="bold")
    figure.savefig(args.output, dpi=160)


if __name__ == "__main__":
    main()
