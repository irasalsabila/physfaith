"""
08_rq2_analysis.py — RQ2 statistical analysis (Sub-Agent C)

Consumes the CSVs produced by 06 (nli_aggregate_*.csv) and 07
(claims_aggregate_*.csv), plus optional RQ1 evaluation outputs
(aggregate_*.csv for word counts, results_*.json for SciBERT perplexity).

Produces:
  * hallucination gradient table (mean rates by model x level)
  * unified hallucination index
  * paired per-paper tests (expert vs layperson): Wilcoxon + Cohen's d
  * cross-model comparison
  * correlations (word-count overshoot vs unsupported rate; SciBERT perplexity
    vs contradiction rate)

Usage:
  python source/analyze_rq2.py
  python source/analyze_rq2.py --nli-csv data/evaluation/nli_aggregate_command_a_03_2025.csv \
      --claims-csv data/evaluation/claims_aggregate_command_a_03_2025.csv

Output:
  data/evaluation/rq2_analysis.csv
  data/evaluation/rq2_analysis_summary.md
"""

import argparse
import csv
import glob
import json
import os
from pathlib import Path

import numpy as np
from scipy import stats

OUTPUT_DIR = "data/evaluation"

LEVELS = ["expert", "undergraduate", "layperson"]

# weights for the unified hallucination index (PRD-RQ2 §4.4)
W_CONTRA = 0.4
W_UNSUPPORTED = 0.4
W_INCONSISTENCY = 0.2


def _load_csv(path: str) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _glob_or_args(arg_paths, pattern: str) -> list[str]:
    if arg_paths:
        return arg_paths
    return sorted(glob.glob(os.path.join(OUTPUT_DIR, pattern)))


def _as_float(row: dict, key: str) -> float | None:
    v = row.get(key)
    if v is None or v == "":
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _cohen_d(x: list[float], y: list[float]) -> float:
    if len(x) < 2 or len(y) < 2:
        return 0.0
    diff = [a - b for a, b in zip(x, y)]
    mean_diff = float(np.mean(diff))
    std = float(np.std(diff, ddof=1))
    return round(mean_diff / std, 4) if std > 0 else 0.0


def _pearson(x: list[float], y: list[float]) -> dict:
    if len(x) < 3 or len(y) < 3:
        return {"r": None, "p": None, "n": len(x)}
    r, p = stats.pearsonr(x, y)
    return {"r": round(float(r), 4), "p": round(float(p), 4), "n": len(x)}


def _hallucination_index(contra: float, unsup: float, consistency: float | None) -> float | None:
    if contra is None or unsup is None:
        return None
    if consistency is None:
        consistency = 5.0  # neutral if holistic score missing
    return round(W_CONTRA * contra + W_UNSUPPORTED * unsup
                 + W_INCONSISTENCY * (1 - consistency / 5), 4)


def _mean_std(values: list[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    mean = round(float(np.mean(values)), 4)
    if len(values) < 2:
        return mean, None
    with np.errstate(invalid="ignore", divide="ignore"):
        std = round(float(np.std(values, ddof=1)), 4)
    return mean, std


def _paired_test(x: list[float], y: list[float]) -> dict:
    """Wilcoxon signed-rank on paired (expert, layperson) values."""
    n = len(x)
    if n < 2:
        return {"n": n, "wilcoxon_p": None, "cohens_d": 0.0}
    try:
        stat, p = stats.wilcoxon(x, y)
        p = float(p)
    except Exception:
        stat, p = None, None
    return {"n": n, "wilcoxon_p": p, "cohens_d": _cohen_d(x, y)}


def _load_rq1_word_counts(eval_csvs: list[str]) -> dict:
    """word_count per (arxiv_id, model, level)."""
    out = {}
    for path in eval_csvs:
        for row in _load_csv(path):
            key = (row.get("arxiv_id", ""), row.get("model", ""), row.get("level", ""))
            wc = _as_float(row, "word_count")
            if wc is not None:
                out[key] = wc
    return out


def _load_rq1_perplexity(eval_jsons: list[str]) -> dict:
    """scibert_perplexity per arxiv_id (from results_*.json metadata)."""
    out = {}
    for path in eval_jsons:
        try:
            data = json.load(open(path))
        except Exception:
            continue
        if not isinstance(data, list):
            continue
        for rec in data:
            meta = rec.get("metadata", {})
            dc = meta.get("domain_complexity", {}) or {}
            ppl = dc.get("scibert_perplexity")
            if ppl is not None:
                out[meta.get("arxiv_id", "")] = ppl
    return out


def _build_rows(nli_csvs, claims_csvs) -> list[dict]:
    """Merge NLI + claims + RQ1 word counts into per (paper, model, level) rows."""
    nli = {}
    for path in nli_csvs:
        for row in _load_csv(path):
            key = (row.get("arxiv_id", ""), row.get("model", ""), row.get("level", ""))
            nli[key] = row

    claims = {}
    for path in claims_csvs:
        for row in _load_csv(path):
            key = (row.get("arxiv_id", ""), row.get("generator_model", ""), row.get("level", ""))
            claims[key] = row

    rows = []
    for (arxiv, model, level), n in sorted(nli.items()):
        c = claims.get((arxiv, model, level), {})
        rows.append({
            "arxiv_id": arxiv,
            "model": model,
            "level": level,
            "nli_contradiction_rate": _as_float(n, "contradiction_rate"),
            "nli_neutral_rate": _as_float(n, "neutral_rate"),
            "nli_entailment_rate": _as_float(n, "entailment_rate"),
            "unsupported_rate": _as_float(c, "unsupported_rate"),
            "claim_contradiction_rate": _as_float(c, "contradiction_rate"),
            "support_rate": _as_float(c, "support_rate"),
            "hallucination_score": _as_float(c, "hallucination_score"),
            "consistency_score": _as_float(c, "factual_consistency_score"),
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description="RQ2 statistical analysis.")
    parser.add_argument("--nli-csv", nargs="+", default=None,
                        help="NLI aggregate CSVs (default: data/evaluation/nli_aggregate_*.csv)")
    parser.add_argument("--claims-csv", nargs="+", default=None,
                        help="Claims aggregate CSVs (default: data/evaluation/claims_aggregate_*.csv)")
    parser.add_argument("--eval-csv", nargs="+", default=None,
                        help="RQ1 evaluation aggregate CSVs for word counts (default: glob)")
    parser.add_argument("--eval-json", nargs="+", default=None,
                        help="RQ1 results JSONs for SciBERT perplexity (default: glob)")
    args = parser.parse_args()

    nli_csvs = _glob_or_args(args.nli_csv, "nli_aggregate_*.csv")
    claims_csvs = _glob_or_args(args.claims_csv, "claims_aggregate_*.csv")
    eval_csvs = _glob_or_args(args.eval_csv, "aggregate_*.csv")
    eval_jsons = _glob_or_args(args.eval_json, "results_*.json")

    if not nli_csvs and not claims_csvs:
        print("No NLI or claims CSVs found in data/evaluation/. Run 06/07 first.")
        return

    print(f"Inputs: nli={nli_csvs or '-'}  claims={claims_csvs or '-'}")
    print(f"        eval_csv={eval_csvs or '-'}  eval_json={eval_jsons or '-'}")

    rows = _build_rows(nli_csvs, claims_csvs)
    if not rows:
        print("No merged rows (need matching arxiv_id/model/level across NLI and claims).")
        return

    word_counts = _load_rq1_word_counts(eval_csvs)
    perplexity = _load_rq1_perplexity(eval_jsons)

    # unified hallucination index
    for r in rows:
        r["hallucination_index"] = _hallucination_index(
            r["nli_contradiction_rate"], r["unsupported_rate"], r["consistency_score"])

    # ── gradient table ────────────────────────────────────────────────────
    lines = ["# RQ2 Analysis Summary", "", "## Hallucination gradient (mean by model × level)", ""]
    lines.append("| model | level | n | NLI contradiction | NLI neutral | unsupported rate | hallucination_index |")
    lines.append("|---|---|---|---|---|---|---|")
    for model in sorted({r["model"] for r in rows}):
        for level in LEVELS:
            sub = [r for r in rows if r["model"] == model and r["level"] == level]
            if not sub:
                continue
            c_mean, _ = _mean_std([r["nli_contradiction_rate"] for r in sub if r["nli_contradiction_rate"] is not None])
            n_mean, _ = _mean_std([r["nli_neutral_rate"] for r in sub if r["nli_neutral_rate"] is not None])
            u_mean, _ = _mean_std([r["unsupported_rate"] for r in sub if r["unsupported_rate"] is not None])
            h_mean, _ = _mean_std([r["hallucination_index"] for r in sub if r["hallucination_index"] is not None])
            lines.append(f"| {model} | {level} | {len(sub)} | {c_mean} | {n_mean} | {u_mean} | {h_mean} |")
    lines.append("")

    # ── paired tests (expert vs layperson) ────────────────────────────────
    lines.append("## Paired per-paper tests: expert vs layperson (Wilcoxon + Cohen's d)")
    lines.append("")
    lines.append("| model | metric | n | wilcoxon p | cohens d |")
    lines.append("|---|---|---|---|---|")
    for model in sorted({r["model"] for r in rows}):
        for metric, key in (("NLI contradiction", "nli_contradiction_rate"),
                            ("unsupported claims", "unsupported_rate"),
                            ("hallucination index", "hallucination_index")):
            xp = {}
            yp = {}
            for r in rows:
                if r["model"] != model or r[key] is None:
                    continue
                if r["level"] == "expert":
                    xp[r["arxiv_id"]] = r[key]
                elif r["level"] == "layperson":
                    yp[r["arxiv_id"]] = r[key]
            shared = sorted(set(xp) & set(yp))
            if len(shared) < 2:
                continue
            x = [xp[a] for a in shared]
            y = [yp[a] for a in shared]
            res = _paired_test(x, y)
            lines.append(f"| {model} | {metric} | {res['n']} | {res['wilcoxon_p']} | {res['cohens_d']} |")
    lines.append("")

    # ── correlations ──────────────────────────────────────────────────────
    lines.append("## Correlations")
    lines.append("")
    overshoot_unsup = []
    for r in rows:
        wc = word_counts.get((r["arxiv_id"], r["model"], r["level"]))
        if wc and r["unsupported_rate"] is not None:
            # word-count overshoot: deviation above target (crude proxy: raw word count)
            overshoot_unsup.append((wc, r["unsupported_rate"]))
    if len(overshoot_unsup) >= 3:
        r = _pearson([a for a, _ in overshoot_unsup], [b for _, b in overshoot_unsup])
        lines.append(f"- word_count vs unsupported_rate: r={r['r']}, p={r['p']}, n={r['n']}")
    else:
        lines.append("- word_count vs unsupported_rate: insufficient data")

    ppl_contra = []
    for r in rows:
        ppl = perplexity.get(r["arxiv_id"])
        if ppl is not None and r["nli_contradiction_rate"] is not None:
            ppl_contra.append((ppl, r["nli_contradiction_rate"]))
    if len(ppl_contra) >= 3:
        r = _pearson([a for a, _ in ppl_contra], [b for _, b in ppl_contra])
        lines.append(f"- scibert_perplexity vs contradiction_rate: r={r['r']}, p={r['p']}, n={r['n']}")
    else:
        lines.append("- scibert_perplexity vs contradiction_rate: insufficient data")
    lines.append("")

    summary_md = "\n".join(lines)

    # ── write CSV ─────────────────────────────────────────────────────────
    fieldnames = ["arxiv_id", "model", "level", "nli_contradiction_rate", "nli_neutral_rate",
                  "nli_entailment_rate", "unsupported_rate", "claim_contradiction_rate",
                  "support_rate", "hallucination_score", "consistency_score", "hallucination_index"]
    csv_path = os.path.join(OUTPUT_DIR, "rq2_analysis.csv")
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in fieldnames})

    md_path = os.path.join(OUTPUT_DIR, "rq2_analysis_summary.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(summary_md)

    print(summary_md)
    print(f"\nWrote {csv_path}")
    print(f"Wrote {md_path}")


if __name__ == "__main__":
    main()
