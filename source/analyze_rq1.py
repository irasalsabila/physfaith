"""RQ1 statistical analysis for the completed summary evaluation outputs."""

import csv
import glob
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats


OUTPUT_DIR = Path("data/evaluation")
LEVELS = ["expert", "undergraduate", "layperson"]
METRICS = [
    ("fkgl", "FKGL"),
    ("ttr", "TTR"),
    ("bert_score_f1", "BERTScore F1"),
    ("entity_recall", "Entity recall"),
    ("word_count", "Word count"),
    ("qaeval_score", "QAEval"),
    ("geval_score", "GEval"),
]


def load_csv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def mean_ci(values):
    if not values:
        return None, None, None
    mean = float(np.mean(values))
    if len(values) < 2:
        return mean, None, None
    half = float(stats.t.ppf(0.975, len(values) - 1) * stats.sem(values))
    return mean, mean - half, mean + half


def paired_stats(x, y):
    pairs = [(a, b) for a, b in zip(x, y) if a is not None and b is not None]
    if len(pairs) < 2:
        return len(pairs), None, None
    a = [p[0] for p in pairs]
    b = [p[1] for p in pairs]
    try:
        p = float(stats.wilcoxon(a, b).pvalue)
    except ValueError:
        p = None
    differences = np.asarray(a) - np.asarray(b)
    sd = float(np.std(differences, ddof=1))
    d = float(np.mean(differences) / sd) if sd else 0.0
    return len(pairs), p, d


def main():
    metric_rows = []
    paired_rows = []
    subcategory_rows = []
    all_rows = []

    evaluation_files = sorted(OUTPUT_DIR.glob("aggregate_*.csv"))
    qaeval_files = sorted(OUTPUT_DIR.glob("qaeval_aggregate_*.csv"))
    qaeval_by_key = {}
    for path in qaeval_files:
        for row in load_csv(path):
            qaeval_by_key[(row.get("generator_model"), row.get("arxiv_id"), row.get("level"))] = row

    for path in evaluation_files:
        for row in load_csv(path):
            row = dict(row)
            row["qaeval_score"] = qaeval_by_key.get(
                (row.get("model"), row.get("arxiv_id"), row.get("level")), {}
            ).get("qaeval_score")
            row["geval_score"] = qaeval_by_key.get(
                (row.get("model"), row.get("arxiv_id"), row.get("level")), {}
            ).get("geval_score")
            all_rows.append(row)

    models = sorted({row.get("model", "") for row in all_rows})
    for model in models:
        model_rows = [r for r in all_rows if r.get("model") == model]
        for level in LEVELS:
            level_rows = [r for r in model_rows if r.get("level") == level]
            for key, label in METRICS:
                values = [number(r.get(key)) for r in level_rows]
                values = [v for v in values if v is not None]
                mean, low, high = mean_ci(values)
                metric_rows.append({
                    "model": model, "level": level, "metric": label,
                    "n": len(values), "mean": mean,
                    "ci95_low": low, "ci95_high": high,
                })

        for key, label in METRICS:
            by_id = defaultdict(dict)
            for row in model_rows:
                value = number(row.get(key))
                if value is not None:
                    by_id[row.get("arxiv_id")][row.get("level")] = value
            n, p, d = paired_stats(
                [v.get("expert") for v in by_id.values()],
                [v.get("layperson") for v in by_id.values()],
            )
            paired_rows.append({
                "model": model, "metric": label,
                "comparison": "expert_vs_layperson", "n": n,
                "wilcoxon_p": p, "cohens_d_expert_minus_layperson": d,
            })

        for sub_cat in sorted({r.get("sub_cat") for r in model_rows}):
            sub_rows = [r for r in model_rows if r.get("sub_cat") == sub_cat]
            for level in LEVELS:
                level_rows = [r for r in sub_rows if r.get("level") == level]
                values = [number(r.get("bert_score_f1")) for r in level_rows]
                values = [v for v in values if v is not None]
                mean, low, high = mean_ci(values)
                subcategory_rows.append({
                    "model": model, "sub_cat": sub_cat, "level": level,
                    "metric": "BERTScore F1", "n": len(values),
                    "mean": mean, "ci95_low": low, "ci95_high": high,
                })

    with open(OUTPUT_DIR / "rq1_analysis.csv", "w", encoding="utf-8", newline="") as f:
        fields = ["section", "model", "level", "metric", "comparison", "sub_cat",
                  "n", "mean", "ci95_low", "ci95_high", "wilcoxon_p",
                  "cohens_d_expert_minus_layperson"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for section, rows in (("metrics", metric_rows), ("paired", paired_rows),
                              ("subcategory", subcategory_rows)):
            for row in rows:
                writer.writerow({"section": section, **row})

    with open(OUTPUT_DIR / "rq1_analysis_summary.md", "w", encoding="utf-8") as f:
        f.write("# RQ1 Analysis Summary\n\n")
        f.write("Means include 95% t-based confidence intervals. Paired tests compare the same paper's expert and layperson summaries.\n\n")
        f.write("## Means by model and audience level\n\n")
        f.write("| model | level | metric | n | mean | 95% CI |\n|---|---|---|---:|---:|---|\n")
        for row in metric_rows:
            ci = "-" if row["ci95_low"] is None else f"[{row['ci95_low']:.4f}, {row['ci95_high']:.4f}]"
            f.write(f"| {row['model']} | {row['level']} | {row['metric']} | {row['n']} | {row['mean']:.4f} | {ci} |\n")
        f.write("\n## Expert vs layperson paired tests\n\n")
        f.write("| model | metric | n | Wilcoxon p | Cohen's d |\n|---|---|---:|---:|---:|\n")
        for row in paired_rows:
            p = "-" if row["wilcoxon_p"] is None else f"{row['wilcoxon_p']:.6g}"
            f.write(f"| {row['model']} | {row['metric']} | {row['n']} | {p} | {row['cohens_d_expert_minus_layperson']:.4f} |\n")
        f.write("\n## Subcategory BERTScore results\n\n")
        f.write("See `rq1_analysis.csv` for subcategory means and confidence intervals.\n")

    print(f"Wrote {OUTPUT_DIR / 'rq1_analysis.csv'}")
    print(f"Wrote {OUTPUT_DIR / 'rq1_analysis_summary.md'}")


if __name__ == "__main__":
    main()
