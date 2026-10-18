"""Publication figures and numerical tables for Phase A."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np


COLORS = {"statement": "#607680", "equal_actor": "#aa543c", "composition_no_abstention": "#614d83",
          "minimum_evidence": "#477998", "interval_rank_diagnostic": "#007c70"}
NAMES = {"statement": "Statement", "equal_actor": "Equal actor",
         "composition_no_abstention": "Matched actor", "minimum_evidence": "Minimum evidence",
         "interval_rank_diagnostic": "Interval rank", "uncertainty_gate": "Strict gate"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(fig, output, name):
    for suffix in (".pdf", ".svg", ".png"):
        fig.savefig((output / name).with_suffix(suffix), dpi=300, bbox_inches="tight")
    plt.close(fig)


def table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def selective(result, output):
    point = next(item for item in result["evaluation"] if item["decision_margin"] == .15)
    fig, (a, b) = plt.subplots(1, 2, layout="constrained", figsize=(10, 4.8))
    for name, color in COLORS.items():
        valid = [row for row in point["curves"][name] if row["accepted"]]
        a.plot([x["coverage"] for x in valid], [x["accepted_error_rate"] for x in valid],
               marker="o", ms=3, linewidth=1.4, color=color, label=NAMES[name])
    strict = point["matched_coverage"]["uncertainty_gate"]
    a.scatter(strict["coverage"], strict["accepted_error_rate"], color="#007c70", s=80, marker="D",
              edgecolor="white", linewidth=.8, zorder=6, label="Strict gate")
    a.set(xlim=(0, 1.025), ylim=(0, .62), xlabel="Coverage", ylabel="Error among accepted trials",
          title="Selective error by coverage")
    a.yaxis.set_major_formatter(PercentFormatter(1))
    a.legend(frameon=False, fontsize=8, loc="upper left")
    shared = point["matched_coverage"]
    methods = ("statement", "equal_actor", "composition_no_abstention", "minimum_evidence", "uncertainty_gate")
    n = range(len(methods))
    b.barh([i - .15 for i in n], [shared[key]["recall_all_positives"] for key in methods], .27,
           color="#207c73", label="Recall among all positives")
    b.barh([i + .15 for i in n], [shared[key]["false_alert_rate_all_negatives"] for key in methods], .27,
           color="#ba633c", label="False alerts among all negatives")
    b.set(yticks=list(n), yticklabels=[NAMES[k] for k in methods], xlim=(0,.20),
          xlabel="Share of reference class", title=f"Methods at {strict['coverage']:.1%} coverage")
    b.invert_yaxis()
    b.legend(frameon=False, fontsize=8, loc="lower right")
    for axis in (a,b):
        axis.xaxis.set_major_formatter(PercentFormatter(1))
        axis.grid(axis="x", alpha=.16)
    fig.suptitle(f"Controlled latent-change benchmark  |  {strict['total']:,} evaluation trials", x=.03, ha="left")
    save(fig, output, "selective_coverage")
    rows = [{"margin": case["decision_margin"], "method": name, **{
        key: value for key, value in row.items() if not key.endswith("wilson_95")
    }} for case in result["evaluation"] for name, row in case["matched_coverage"].items()]
    table(output / "matched_coverage.csv", rows)


def nli_fig(results, semclean, base, mixed, output):
    figures = [
        ("VAST", "vast", results["models"]),
        ("SemEval 2016 Task 6A", "semeval", semclean["models"]),
        ("English–Hindi code-mixed", "mixed", {}),
    ]
    data = []
    for title, split, models in figures:
        if split == "mixed":
            for name in ("word_tfidf", "multilingual_minilm"):
                data.append({"dataset": title, "model": name, **mixed["models"][name]})
            continue
        data.append({"dataset": title, "model": "target_tfidf", **base["datasets"][split]["models"]["target_tfidf_logistic"]["test"]})
        for name, run in models.items():
            data.append({"dataset": title, "model": name,
                         **run["datasets"][split]["development_fitted_native_head"]})
    fig, ax = plt.subplots(figsize=(8.4, 4.4), layout="constrained")
    modelnames = ["target_tfidf", "deberta-xsmall", "multilingual-minilm"]
    labels = ["TF-IDF", "DeBERTa XS", "Multilingual MiniLM"]
    for i, (key, label, color) in enumerate(zip(modelnames, labels, ("#697d84", "#a55338", "#007c70"))):
        for j, (title, _, _) in enumerate(figures):
            lookup = {"target_tfidf": "word_tfidf", "multilingual-minilm": "multilingual_minilm"} if j == 2 else {}
            value = next((row["macro_f1"] for row in data if row["dataset"] == title
                          and row["model"] == lookup.get(key, key)), None)
            if value is not None:
                ax.bar(j + (i-1)*.21, value, width=.18, color=color,
                       label=label if j == 0 else None)
    ax.set(xticks=range(3), xticklabels=[group[0] for group in figures], ylim=(0,.70),
           ylabel="Macro-F1", title="Native-label stance classification on human-annotated data")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y", alpha=.18)
    save(fig, output, "stance_comparison")
    table(output / "stance_comparison.csv", [
        {**{key: row.get(key) for key in ("dataset", "model", "n", "macro_f1", "accuracy", "ece_10", "multiclass_brier")},
         **f1_uncertainty(row["confusion"])}
        for row in data
    ])
    table(output / "per_class_results.csv", [value for row in data for value in class_rows(row)])


def class_rows(row):
    labels = ("CON", "PRO", "NEUTRAL") if row["dataset"] == "VAST" else ("AGAINST", "FAVOR", "NONE")
    for index, label in enumerate(labels):
        true = sum(row["confusion"][index])
        correct = row["confusion"][index][index]
        predicted = sum(values[index] for values in row["confusion"])
        yield {
            "dataset": row["dataset"], "model": row["model"], "label": label, "support": true,
            "precision": correct / predicted if predicted else 0.,
            "recall": correct / true if true else 0.,
            "f1": 2 * correct / (true + predicted) if true + predicted else 0.,
        }


def f1_uncertainty(confusion):
    """Class-stratified row bootstrap conditional on the released gold class counts."""
    rng = np.random.default_rng(78109)
    array = np.array(confusion)
    resampled = np.stack([
        rng.multinomial(int(row.sum()), row / row.sum(), size=2000) if row.sum()
        else np.zeros((2000, len(row)), dtype=int) for row in array
    ], axis=1)
    denominator = resampled.sum(axis=1) + resampled.sum(axis=2)
    f1 = np.divide(2 * np.diagonal(resampled, axis1=1, axis2=2), denominator,
                   out=np.zeros_like(denominator, dtype=float), where=denominator > 0)
    low, high = np.quantile(f1.mean(axis=1), (.025, .975))
    return {"macro_f1_bootstrap_low": low, "macro_f1_bootstrap_high": high}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("baseline", type=Path)
    args = parser.parse_args()
    p = args.results
    figure = p / "figures"
    figure.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42,
                         "svg.fonttype": "none", "axes.spines.top": False, "axes.spines.right": False})
    selective(read(p / "selective.json"), figure)
    nli_fig(read(p / "nli_benchmarks.json"), read(p / "nli_semeval_clean.json"),
            read(args.baseline), read(p / "codemix.json"), figure)
