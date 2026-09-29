"""Render reproducible vector figures and compact result tables."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np


INK = "#192d39"
TEAL = "#007f78"
RUST = "#ba5339"
LIGHT = "#92a6ac"
SCENARIOS = {
    "duplicate_injection": "Duplicate injection",
    "entry_exit": "Actor entry / exit",
    "contribution_weights": "Contribution weights",
    "issue_attention": "Issue attention",
    "random_removal": "Random removal",
    "source_mix": "Source selection",
    "known_within_change": "Known within-actor shift",
    "known_small_change": "Small within-actor shift",
    "label_noise": "Rating noise",
    "window_shift": "Window movement",
}


def save_figure(fig, stem):
    for extension in ("pdf", "svg", "png"):
        fig.savefig(stem.with_suffix(f".{extension}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def table(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def benchmark_figure(benchmark, output):
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 7.4), layout="constrained",
                             gridspec_kw={"height_ratios": [1.2, 1]})
    results = []
    for i, (name, report) in enumerate(benchmark["datasets"].items()):
        model = report["models"]["target_tfidf_logistic"]["test"]
        labels = report["native_label_order"]
        raw = np.array(model["confusion"])
        data = raw / raw.sum(axis=1, keepdims=True)
        ax = axes[0][i]
        ax.imshow(data, cmap="GnBu", vmin=0, vmax=1)
        for (row, col), value in np.ndenumerate(data):
            ax.text(col, row, f"{raw[row, col]}\n{value:.0%}", ha="center", va="center",
                    color="white" if value > .62 else INK, fontsize=9)
        ax.set(xticks=range(len(labels)), yticks=range(len(labels)), xticklabels=labels,
               yticklabels=labels, xlabel="Predicted", ylabel="Human gold",
               title=f"{'VAST' if name == 'vast' else 'SemEval 2016 Task A'}, n={model['n']:,}")
        ax = axes[1][i]
        for method, color, legend in (("text_tfidf_logistic", LIGHT, "Text only"),
                                      ("target_tfidf_logistic", TEAL, "Text and target")):
            points = [row for row in report["models"][method]["test"]["risk_coverage"] if row["n"] >= 20]
            ax.plot([row["coverage"] for row in points], [row["error"] for row in points],
                    "o-", color=color, label=legend, markersize=3.8)
        ax.set(xlim=(0, 1.02), ylim=(0, .81), ylabel="Error among retained", xlabel="Coverage")
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.legend(loc="lower right", frameon=False)
        ax.grid(axis="y", alpha=.23)
        for method, evaluations in report["models"].items():
            for split, values in evaluations.items():
                results.append({"dataset": name, "method": method, "split": split, "n": values["n"],
                                "accuracy": values["accuracy"], "macro_f1": values["macro_f1"],
                                "favor_against_f1": values.get("official_favor_against_f1")})
    fig.suptitle("Native stance classification on human-annotated datasets", x=.03, ha="left", color=INK)
    save_figure(fig, output / "stance_benchmark")
    table(output / "stance_benchmark_metrics.csv", results)


def controlled_figure(controlled, output):
    names = list(SCENARIOS)
    methods = [("raw_pooled_issues", "Pooled statements", LIGHT), ("equal_actor", "Equal actor", RUST),
               ("uncertainty_gate", "Evidence gate", TEAL)]
    fig, (ax, abstain) = plt.subplots(1, 2, figsize=(10.8, 6.1), layout="constrained", sharey=True)
    indices = np.arange(len(names))
    for index, (key, label, color) in enumerate(methods):
        values = [controlled["results"][name]["methods"][key] for name in names]
        rates = [item["alert_rate"] for item in values]
        intervals = [item["alert_rate_wilson_95"] for item in values]
        errors = [[max(0., rate - lo) for rate, (lo, _) in zip(rates, intervals)],
                  [max(0., hi - rate) for rate, (_, hi) in zip(rates, intervals)]]
        ax.errorbar(rates, indices + (index - 1) * .21, xerr=errors, fmt="o", capsize=2,
                    color=color, markersize=4, label=label)
    abstain.barh(indices, [controlled["results"][name]["methods"]["uncertainty_gate"]["abstention_rate"]
                          for name in names], height=.44, color=TEAL)
    ax.set_yticks(indices, [SCENARIOS[name] for name in names])
    ax.invert_yaxis()
    ax.set_title("Within-actor change alerts", loc="left")
    abstain.set_title("Evidence gate abstentions", loc="left")
    for axis in (ax, abstain):
        axis.set(xlim=(-.03, 1.05), xlabel="Share of 200 trials" if controlled["settings"]["trials_per_scenario"] == 200
                 else "Share of trials")
        axis.xaxis.set_major_formatter(PercentFormatter(1))
        axis.grid(axis="x", alpha=.23)
    ax.legend(frameon=False, ncol=3, bbox_to_anchor=(0., 1.02), loc="lower left", fontsize=8)
    fig.suptitle("Controlled perturbations of CJP-derived rating profiles", x=.02, ha="left", color=INK)
    save_figure(fig, output / "controlled_robustness")
    table(output / "controlled_metrics.csv", [
        {"scenario": scenario, "method": method, "true_shift": result["true_within_actor_change"],
         "abs_error_among_answered": metrics["absolute_error_mean_among_answered"],
         "alert_rate": metrics["alert_rate"], "alert_ci_low": metrics["alert_rate_wilson_95"][0],
         "alert_ci_high": metrics["alert_rate_wilson_95"][1],
         "abstention_rate": metrics["abstention_rate"], "max_residual": result["max_reconstruction_residual"]}
        for scenario, result in controlled["results"].items()
        for method, metrics in result["methods"].items()
    ])


def cjp_figure(attention, output):
    counts = {}
    for row in attention:
        if row["month"] is not None:
            key = (row["issue_id"], row["month"])
            counts.setdefault(key, set()).update(row["statement_ids"])
    months = sorted({month for _, month in counts})
    issues = sorted({issue for issue, _ in counts})
    matrix = np.array([[len(counts.get((issue, month), ())) for month in months] for issue in issues])
    fig, axis = plt.subplots(figsize=(8, 5.2), layout="constrained")
    heat = axis.imshow(matrix, cmap="GnBu", aspect="auto", vmin=0)
    for (row, col), n in np.ndenumerate(matrix):
        if n:
            axis.text(col, row, str(n), ha="center", va="center",
                      color="white" if n > matrix.max() * .65 else INK)
    axis.set(yticks=range(len(issues)), yticklabels=issues, xticks=range(len(months)), xticklabels=months,
             xlabel="Observed month", ylabel="Issue", title="CJP issue attention in the observed corpus")
    axis.tick_params(axis="x", rotation=30)
    fig.colorbar(heat, ax=axis, label="Unique canonical statements")
    save_figure(fig, output / "cjp_issue_attention")
    table(output / "cjp_issue_attention.csv", [
        {"issue_id": issue, "month": month, "statements": len(counts.get((issue, month), ()))}
        for issue in issues for month in months
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    output = args.results / "figures"
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42, "svg.fonttype": "none"})
    def get(relative):
        return json.loads((args.results / relative).read_text(encoding="utf-8"))
    benchmark_figure(get("stance_benchmarks.json"), output)
    controlled_figure(get("cjp/controlled_robustness.json"), output)
    cjp_figure(get("cjp/issue_attention.json")["content"], output)


if __name__ == "__main__":
    main()
