"""Vector figures and tidy tables from the final research artifacts."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


METHODS = ("statement_cc", "statement_acc", "equal_actor_cc", "joint_acc", "actor_then_acc", "smoothed_actor_cc")
NAMES = ("Statement CC", "Statement ACC", "Equal actor CC", "Joint ACC", "Correct within actor", "25% carry-forward")
COLORS = ("#616B74", "#85939B", "#156D65", "#AE4B32", "#87589D", "#305E91")


def load(folder, name):
    return json.loads((folder / name).read_bytes())


def save(fig, output, name):
    for ext in ("pdf", "svg", "png"):
        fig.savefig(output / f"{name}.{ext}", facecolor="white", dpi=300)
    plt.close(fig)


def table(output, name, fields, rows):
    with (output / name).open("w", encoding="utf-8", newline="") as handle:
        sink = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        sink.writeheader()
        sink.writerows(rows)


def generate(folder, output):
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42,
                         "svg.fonttype": "none", "axes.spines.top": False, "axes.spines.right": False})
    angst = load(folder, "angst_quantification.json")
    tfidf = load(folder, "eder_tfidf_quantification.json")
    nli = load(folder, "eder_deberta_quantification.json")
    studies = [
        ("Zurich · paired", angst["actual_paired"]["summary"]),
        ("Zurich · full frame", angst["actual_full"]["summary"]),
        ("Eder · TF-IDF", tfidf["actual_paired"]["summary"]),
        ("Eder · DeBERTa", nli["actual_paired"]["summary"]),
    ]
    rows = [
        {"study": name, "target": target, "method": method, **values}
        for name, stats in studies for target, methods in stats["errors"].items()
        for method, values in methods.items()
    ]
    table(output, "actual_prevalence_and_change.csv",
          ("study", "target", "method", "level_mae", "level_n", "change_mae", "change_n",
           "boundary_level_estimates"), rows)
    fig, ax = plt.subplots(figsize=(9.3, 3.8), layout="constrained")
    for i, (method, label, color) in enumerate(zip(METHODS, NAMES, COLORS)):
        values = [100*result["errors"]["fixed_clean_roster"][method]["change_mae"] for _, result in studies]
        ax.bar([index + (i-2.5)*.115 for index in range(len(studies))], values, width=.106, color=color,
               label=label)
    ax.set_xticks(range(len(studies)), [name for name, _ in studies])
    ax.set_ylabel("Change MAE (percentage points)")
    ax.set_title("Accounting for classification error had mixed effects", loc="left", fontweight="bold")
    ax.grid(axis="y", alpha=.25)
    ax.set_axisbelow(True)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", frameon=False, ncols=3)
    save(fig, output, "quantification_change")

    stats = angst["actual_full"]["summary"]
    fig, axes = plt.subplots(1, 2, figsize=(9.3, 3.3), layout="constrained")
    routing = []
    for method, label, color in zip(METHODS, NAMES, COLORS):
        values = stats["errors"]["fixed_clean_roster"][method]["risk_coverage"]
        routing.extend({"method": method, **point} for point in values)
        observed = [p for p in values if p["error_among_accepted"] is not None]
        axes[0].plot([100*p["coverage"] for p in observed], [100*p["error_among_accepted"] for p in observed],
                     marker="o", markersize=3, color=color, label=label)
    table(output, "zurich_risk_coverage.csv", ("method", "requested_fraction", "total", "accepted",
          "reference_positive", "reference_negative", "coverage", "error_among_accepted", "fp", "tp",
          "missed_including_abstention"), routing)
    axes[0].set_title("Zurich · 14 full-frame comparisons", loc="left", fontweight="bold")
    axes[0].set_xlabel("Coverage (% of comparisons)")
    axes[0].set_ylabel("Error (% of answered comparisons)")
    axes[0].set_xlim(0, 102)
    axes[0].set_ylim(0, 103)
    axes[0].legend(frameon=False, fontsize=7.1)
    time = angst["temporal"]["summary"]
    labels = {"fixed_calendar": "Annual", "rolling_730": "Two-year", "evidence_count_15": "15 codes",
              "adaptive_730": "Adaptive"}
    table(output, "zurich_temporal_resolution.csv", ("policy", "points", "mean_days", "mean_codes",
          "evidence_sufficient_points", "own_clean_mae", "annual_mae", "attenuated_below_margin"), [
              {"policy": policy, **values, "own_clean_mae": values["joint"]["own_reference"]["mae"],
               "annual_mae": values["joint"]["calendar_reference"]["mae"]} for policy, values in time.items()])
    for index, (policy, value) in enumerate(time.items()):
        point = value["mean_days"], 100*value["joint"]["calendar_reference"]["mae"]
        axes[1].scatter(*point, s=28, color=COLORS[index+2])
        axes[1].annotate(labels[policy], point, xytext=(4 if index != 1 else -33, 5),
                         textcoords="offset points", fontsize=8)
    axes[1].set_title("Zurich · accuracy and resolution", loc="left", fontweight="bold")
    axes[1].set_xlabel("Mean lookback (days)")
    axes[1].set_ylabel("Joint ACC MAE vs. annual reference (pp)")
    axes[1].set_xlim(290, 760)
    axes[1].set_ylim(22.5, 28.5)
    for ax in axes:
        ax.grid(alpha=.22)
        ax.set_axisbelow(True)
    save(fig, output, "zurich_decisions_and_resolution")

    bounds = []
    for scenario, result in angst["controlled"]["scenarios"].items():
        for name, values in result["bounds"].items():
            decisions = values["transition"]
            bounds.append({"scenario": scenario, "bound": name, **values, "answered": decisions["accepted"],
                           "false_confident": decisions["fp"] + decisions["fn_among_accepted"]})
    table(output, "zurich_sensitivity_bounds.csv",
          ("scenario", "bound", "n", "contains_reference", "mean_width", "answered", "false_confident",
           "support_budget_exceedances"), bounds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    generate(args.results, args.output)
