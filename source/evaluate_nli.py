"""
06_nli_faithfulness.py — NLI entailment/contradiction scoring (Sub-Agent C, RQ2)

Scores every summary sentence against its source with a cross-encoder NLI model:

  ENTAILMENT | NEUTRAL | CONTRADICTION

Hallucination proxy: contradiction rate (+ unentailed rate). Because sources are
long, each sentence is matched to the most relevant source sentence/window
(unless --no-context-window, which scores against the truncated whole source).

Local + free (transformers). Prefers safetensors weights so it works on
torch < 2.6 (CVE-2025-32434 blocks .bin via torch.load).

Usage:
  python source/evaluate_nli.py \
    --manifest data/summaries/manifest_hf_Qwen_Qwen3.5-9B.json --limit 2
  python source/evaluate_nli.py --manifest ... --model facebook/bart-large-mnli

Output:
  data/evaluation/nli_{run_tag}.json
  data/evaluation/nli_aggregate_{run_tag}.csv
"""

# Patch broken sqlite3 BEFORE any import that triggers nltk
import sys as _sys
import types as _types

if "_sqlite3" not in _sys.modules:
    try:
        import _sqlite3  # noqa: F401
    except ImportError:
        _fake = _types.ModuleType("_sqlite3")
        _sys.modules["_sqlite3"] = _fake
        _fake2 = _types.ModuleType("sqlite3")
        _fake2.dbapi2 = _types.ModuleType("sqlite3.dbapi2")
        _sys.modules["sqlite3"] = _fake2
        _sys.modules["sqlite3.dbapi2"] = _fake2.dbapi2

import argparse
import csv
import json
import os
import sys
import warnings
from pathlib import Path

import torch
import nltk
from transformers import logging as hf_logging

try:
    from tqdm import tqdm
except Exception:  # tqdm is optional; retain plain progress output if absent
    tqdm = None

warnings.filterwarnings("ignore")
hf_logging.set_verbosity_error()

OUTPUT_DIR = "data/evaluation"
DEFAULT_MANIFEST = "data/summaries/manifest.json"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# bart-large-mnli ships safetensors; fallback models also safetensors (torch < 2.6 safe)
NLI_MODELS = [
    "facebook/bart-large-mnli",
    "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling_wan",
]
SOURCE_WINDOW_CHARS = 1500

LEVELS = ["expert", "undergraduate", "layperson"]

# bart-large-mnli label order
_LABELS = ["CONTRADICTION", "NEUTRAL", "ENTAILMENT"]

_nli = None
_nli_model_used = None
_scorer = None


def _get_nli():
    """Load the first NLI model that loads cleanly (safetensors preferred)."""
    global _nli, _nli_model_used
    if _nli is not None:
        return _nli, _nli_model_used
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    for name in NLI_MODELS:
        try:
            print(f"  Loading NLI ({name})...", flush=True)
            tok = AutoTokenizer.from_pretrained(name)
            model = AutoModelForSequenceClassification.from_pretrained(name)
            model.eval()
            model.to(DEVICE)
            _nli = (tok, model)
            _nli_model_used = name
            return _nli, _nli_model_used
        except Exception as e:
            print(f"  [{name}] load failed: {e}")
    sys.exit("No NLI model could be loaded. Install a compatible model or upgrade torch to >= 2.6.")


def _get_rouge():
    global _scorer
    if _scorer is None:
        from rouge_score import rouge_scorer
        _scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    return _scorer


def _window_similarity(scorer, sentence: str, window: str) -> float:
    """ROUGE-L F between a summary sentence and a source window."""
    scores = scorer.score(sentence, window)
    return scores["rougeL"].fmeasure


def _best_source_window(scorer, sentence: str, source: str) -> str:
    """Pick the most relevant source sentence/window for the sentence."""
    sentences = nltk.sent_tokenize(source)
    if not sentences:
        return source[:SOURCE_WINDOW_CHARS]
    best_s, best_f = sentences[0], -1.0
    for s in sentences[:200]:  # cap cost on very long sources
        f = _window_similarity(scorer, sentence, s)
        if f > best_f:
            best_f, best_s = f, s
    return best_s[:SOURCE_WINDOW_CHARS]


def _classify(tok, model, premise: str, hypothesis: str) -> tuple[str, float]:
    """Return (LABEL, confidence) for the hypothesis given the premise."""
    inputs = tok(premise, hypothesis, truncation=True, max_length=512,
                 return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        logits = model(**inputs).logits
    probs = torch.softmax(logits, dim=-1)[0]
    label_idx = int(torch.argmax(probs))
    return _LABELS[label_idx], round(float(probs[label_idx]), 4)


def _score_sentence(tok, model, scorer, sentence: str, source: str,
                    use_context_window: bool) -> dict:
    premise = _best_source_window(scorer, sentence, source) if use_context_window else source[:SOURCE_WINDOW_CHARS]
    label, conf = _classify(tok, model, premise, sentence)
    return {"sentence": sentence, "label": label, "confidence": conf,
            "matched_source": premise[:200]}


def _score_summary(tok, model, scorer, source: str, summary: str,
                   use_context_window: bool) -> dict | None:
    sentences = nltk.sent_tokenize(summary)
    if not sentences:
        return None
    scored = [_score_sentence(tok, model, scorer, s, source, use_context_window)
              for s in sentences]
    n = len(scored)
    counts = {"ENTAILMENT": 0, "NEUTRAL": 0, "CONTRADICTION": 0}
    for s in scored:
        counts[s["label"]] += 1
    return {
        "sentence_count": n,
        "entailment_rate": round(counts["ENTAILMENT"] / n, 4),
        "neutral_rate": round(counts["NEUTRAL"] / n, 4),
        "contradiction_rate": round(counts["CONTRADICTION"] / n, 4),
        "sentences": scored,
    }


def main():
    parser = argparse.ArgumentParser(description="NLI faithfulness scoring (Sub-Agent C, RQ2).")
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST, help="Summary manifest JSON")
    parser.add_argument("--model", default=None, help="NLI model (default: facebook/bart-large-mnli)")
    parser.add_argument("--no-context-window", action="store_true",
                        help="Score against truncated whole source instead of matched window")
    parser.add_argument("--limit", type=int, default=None,
                        help="Number of papers to process (default: all)")
    parser.add_argument("--workers", type=int, default=1,
                        help="Worker hint; CUDA runs force 1 shared-model worker")
    args = parser.parse_args()

    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.workers > 1 and DEVICE == "cuda":
        print("CUDA NLI uses one shared model worker; forcing --workers=1")
        args.workers = 1

    if args.model:
        NLI_MODELS.insert(0, args.model)

    if not os.path.exists(args.manifest):
        print(f"Manifest not found: {args.manifest}")
        sys.exit(1)

    manifest = json.load(open(args.manifest))
    cfg = manifest.get("config", {})
    papers = manifest.get("papers", [])
    if not papers:
        print("No papers in manifest.")
        sys.exit(1)

    generator_model = cfg.get("model", "unknown")
    run_tag = f"{generator_model}".replace("/", "_").replace("-", "_")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if args.limit:
        papers = papers[:args.limit]

    tok, model, model_used = None, None, None
    scorer = None
    use_context = not args.no_context_window
    print(f"NLI faithfulness  generator={generator_model}  context_window={'ON' if use_context else 'OFF'}")

    out_path = Path(OUTPUT_DIR) / f"nli_{run_tag}.json"
    results = []
    if out_path.exists():
        try:
            results = json.load(open(out_path))
        except Exception:
            results = []
    done_ids = {r.get("arxiv_id") for r in results}

    pending = [paper for paper in papers if paper["arxiv_id"] not in done_ids]
    paper_iter = (
        tqdm(
            pending,
            total=len(pending),
            desc="⌛ NLI",
            unit="paper",
            bar_format="{desc} {bar} {n_fmt}/{total_fmt} "
                       "[{elapsed}<{remaining}] {postfix}",
        )
        if tqdm else pending
    )

    for idx, paper in enumerate(paper_iter, 1):
        arxiv_id = paper["arxiv_id"]
        sub_cat = paper["sub_cat"]

        src_path = paper.get("source_path", "")
        if not src_path or not os.path.exists(src_path):
            if tqdm:
                paper_iter.set_postfix_str(f"skip {arxiv_id}: source missing")
            else:
                print(f"  [{idx}/{len(pending)}] SKIP {arxiv_id}: source missing")
            continue
        source = Path(src_path).read_text(encoding="utf-8")

        if tok is None:
            (tok, model), model_used = _get_nli()
            scorer = _get_rouge()

        record = {
            "document_id": f"arxiv_{arxiv_id}",
            "metadata": {
                "arxiv_id": arxiv_id,
                "sub_cat": sub_cat,
                "provider": cfg.get("provider", "unknown"),
                "model": generator_model,
                "nli_model": model_used,
            },
            "summaries": {},
        }
        if tqdm:
            paper_iter.set_postfix_str(f"scoring {arxiv_id} ({sub_cat})")
            paper_iter.refresh()
        else:
            print(f"  [{idx}/{len(pending)}] {arxiv_id}", end="", flush=True)

        contradiction_rates = {}
        for level in LEVELS:
            level_data = paper.get(level, {})
            summary_path = level_data.get("path", "")
            if "error" in level_data or not summary_path or not os.path.exists(summary_path):
                record["summaries"][level] = {"error": "no_summary"}
                if not tqdm:
                    print(f"  {level[:4]}:no", end="", flush=True)
                continue
            summary = Path(summary_path).read_text(encoding="utf-8")
            scored = _score_summary(tok, model, scorer, source, summary, use_context)
            record["summaries"][level] = scored or {"error": "no_sentences"}
            if scored:
                contradiction_rates[level[:4]] = scored["contradiction_rate"]
                if not tqdm:
                    print(f"  {level[:4]}(C:{scored['contradiction_rate']:.2f})", end="", flush=True)

        results.append(record)
        done_ids.add(arxiv_id)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        if tqdm:
            postfix = " ".join(
                f"{level}:C={rate:.2f}" for level, rate in contradiction_rates.items()
            )
            paper_iter.set_postfix_str(f"ok {arxiv_id} {postfix}")
        else:
            print()

    if tqdm:
        paper_iter.close()

    csv_path = Path(OUTPUT_DIR) / f"nli_aggregate_{run_tag}.csv"
    fieldnames = ["arxiv_id", "sub_cat", "provider", "model", "level",
                  "sentence_count", "entailment_rate", "neutral_rate", "contradiction_rate"]
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            meta = r["metadata"]
            for level, s in r["summaries"].items():
                if "error" in s:
                    continue
                writer.writerow({
                    "arxiv_id": meta["arxiv_id"], "sub_cat": meta["sub_cat"],
                    "provider": meta["provider"], "model": meta["model"], "level": level,
                    "sentence_count": s.get("sentence_count", ""),
                    "entailment_rate": s.get("entailment_rate", ""),
                    "neutral_rate": s.get("neutral_rate", ""),
                    "contradiction_rate": s.get("contradiction_rate", ""),
                })

    print(f"\nDone.")
    print(f"  JSON: {out_path}")
    print(f"  CSV:  {csv_path}")


if __name__ == "__main__":
    main()
