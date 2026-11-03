"""Plot the frozen human discourse reconstruction evaluation and export tabular values."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


DATASETS = {"eder-iraq-commons": "UK Commons · Iraq", "german-nuclear-phaseout": "Germany · nuclear phase-out"}
COLORS = {"raw_statement": "#777777", "equal_actor": "#1B6C66", "matched_actor": "#B34E34",
          "smoothed_actor": "#3D629C", "minimum_evidence": "#79668C"}
LABELS = {"raw_statement": "Raw statements", "equal_actor": "Equal actors", "matched_actor": "Matched actors",
          "smoothed_actor": "25% carry-forward", "minimum_evidence": "Minimum evidence"}


def finish(fig, target, name):
    for ext in ("pdf", "svg", "png"):
        fig.savefig(target / f"{name}.{ext}", facecolor="white", dpi=300)
    plt.close(fig)


def figures(folder, target):
    target.mkdir(parents=True, exist_ok=True)
    data = {k: json.loads((folder / f"{k}.json").read_bytes())["scenarios"]["all_perturbed"] for k in DATASETS}
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "svg.fonttype": "none", "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.25), sharey=True, layout="constrained")
    with (target / "reconstruction_errors.csv").open("w", newline="", encoding="utf-8") as stream:
        table = csv.writer(stream)
        table.writerow(("dataset", "reference", "method", "change_mae", "change_n", "level_mae_tv", "level_n"))
        for index, (key, result) in enumerate(data.items()):
            ax = axes[index]
            for j, (target_name, title) in enumerate((("full_roster", "Observed roster"),
                                                     ("continuing", "Continuing actors"))):
                for method, score in result["errors"][target_name].items():
                    table.writerow((key, target_name, method, score["change_mae"], score["change_n"],
                                    score["level_mae_total_variation"], score["level_n"]))
                for i, method in enumerate(("raw_statement", "equal_actor", "matched_actor", "smoothed_actor")):
                    amount = result["errors"][target_name][method]["change_mae"]
                    ax.bar(j + (i-1.5)*.18, 100*amount, width=.17, color=COLORS[method],
                           label=LABELS[method] if j == 0 else None)
            ax.set_xticks([0, 1], ["Observed roster", "Continuing actors"])
            ax.set_title(DATASETS[key], loc="left", fontweight="bold")
            ax.spines["bottom"].set_visible(False)
            ax.grid(axis="y", alpha=.22)
            ax.set_axisbelow(True)
    axes[0].set_ylabel("Change MAE (percentage points)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=4, frameon=False)
    finish(fig, target, "change_reconstruction_mae")

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.2), sharey=True, layout="constrained")
    with (target / "matched_coverage.csv").open("w", newline="", encoding="utf-8") as stream:
        table = csv.writer(stream)
        table.writerow(("dataset", "reference", "method", "total", "requested_n", "accepted", "risk", "fp", "missed"))
        for ax, (key, result) in zip(axes, data.items()):
            for name, outcomes in result["transitions"].items():
                for method, ranking in outcomes["ranked"].items():
                    for row in ranking:
                        table.writerow((key, name, method, row["n"], row["requested_n"], row["accepted"],
                                        row["risk_accepted"], row["fp"], row["missed_including_abstention"]))
                    if name != "continuing" or method not in ("raw_statement", "equal_actor", "matched_actor",
                                                                "minimum_evidence"):
                        continue
                    evaluated = {r["accepted"]: r for r in ranking if r["risk_accepted"] is not None}
                    ax.plot([100*r["coverage"] for r in evaluated.values()],
                            [100*r["risk_accepted"] for r in evaluated.values()], marker="o", markersize=3,
                            color=COLORS[method], label=LABELS[method])
            ax.set_title(DATASETS[key], loc="left", fontweight="bold")
            ax.set_xlabel("Coverage (% of all perturbed trials)")
            ax.set_xlim(0, 100)
            ax.set_ylim(bottom=0)
            ax.grid(alpha=.22)
            ax.set_axisbelow(True)
    axes[0].set_ylabel("Error (% of answered trials)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=4, frameon=False)
    finish(fig, target, "continuing_actor_risk_coverage")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    opts = parser.parse_args()
    figures(opts.results, opts.output)
