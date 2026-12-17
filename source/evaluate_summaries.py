"""
04_evaluator.py — Headline metrics computation (Sub-Agent C)

Headline metric set (trimmed — see plans/TODO-RQ1.md):
  Readability:      FKGL
  Lexical:          TTR
  Semantic:         BERTScore F1 (optional --no-bertscore)
  Concept retention: NER entity recall/precision/F1 (expert-focused; --no-ner)
  Domain complexity: SciBERT perplexity (--no-scibert)
  Compliance:       word count vs target range per level

Dropped (appendix): ROUGE, SummEval, compression ratio, ARI, Flesch, entity density.

Usage:
  python source/evaluate_summaries.py --manifest data/summaries/manifest_hf_Qwen_Qwen3.5-9B.json
  python source/evaluate_summaries.py --manifest ... --no-bertscore --no-ner   # fast, CPU-safe
"""

# Patch broken sqlite3 BEFORE any other import that triggers nltk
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
import re
import sys
import warnings
from pathlib import Path

import textstat
import torch
from nltk.tokenize import word_tokenize
from transformers import logging as hf_logging

try:
    from tqdm import tqdm
except Exception:  # tqdm optional; fall back to plain iteration
    tqdm = None

warnings.filterwarnings("ignore")
hf_logging.set_verbosity_error()

OUTPUT_DIR = "data/evaluation"
DEFAULT_MANIFEST = "data/summaries/manifest.json"

NER_MODEL = "dslim/bert-base-NER"
BERTSCORE_MODEL = "distilbert-base-uncased"
SCI_BERT_MODEL = "allenai/scibert_scivocab_uncased"
# Fallback: SciBERT ships only .bin weights, which torch < 2.6 cannot load
# (CVE-2025-32434). bert-base-uncased has safetensors and works on older torch.
SCI_BERT_FALLBACK = "google-bert/bert-base-uncased"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

LEVELS = ["expert", "undergraduate", "layperson"]

# Word count target ranges per level (from PRD §4)
LEVEL_TARGETS = {
    "expert":       (300, 450),
    "undergraduate": (250, 350),
    "layperson":    (150, 250),
}

_ner_model = None
_scorer = None
_scibert = None
_scibert_model_used = None


def _get_ner():
    global _ner_model
    if _ner_model is None:
        from transformers import pipeline
        print(f"  Loading NER ({NER_MODEL})...", flush=True)
        _ner_model = pipeline("ner", model=NER_MODEL, device=0 if DEVICE == "cuda" else -1)
    return _ner_model


def _get_bertscore():
    global _scorer
    if _scorer is None:
        from bert_score import BERTScorer
        print(f"  Loading BERTScorer ({BERTSCORE_MODEL})...", flush=True)
        _scorer = BERTScorer(
            model_type=BERTSCORE_MODEL,
            device=DEVICE,
            lang="en",
            rescale_with_baseline=True,
        )
    return _scorer


def _get_scibert():
    global _scibert, _scibert_model_used
    if _scibert is not None:
        return _scibert, _scibert_model_used
    from transformers import AutoModelForMaskedLM, AutoTokenizer
    for name in (SCI_BERT_MODEL, SCI_BERT_FALLBACK):
        try:
            print(f"  Loading MLM ({name})...", flush=True)
            tok = AutoTokenizer.from_pretrained(name)
            model = AutoModelForMaskedLM.from_pretrained(name)
            model.eval()
            _scibert = (tok, model)
            _scibert_model_used = name
            return _scibert, _scibert_model_used
        except Exception as e:
            print(f"  [{name}] load failed: {e}")
    return None, None


# ── headline metrics ──────────────────────────────────────────────────────


def _readability(text: str) -> dict:
    return {"fkgl": round(textstat.flesch_kincaid_grade(text), 2)}


def _word_count(text: str) -> int:
    return len(word_tokenize(text))


def _ttr(text: str) -> float:
    tokens = word_tokenize(text.lower())
    return round(len(set(tokens)) / len(tokens), 4) if tokens else 0.0


def _length_compliance(level: str, word_count: int) -> dict:
    lo, hi = LEVEL_TARGETS.get(level, (0, 9999))
    return {
        "target_min": lo,
        "target_max": hi,
        "compliant": lo <= word_count <= hi,
    }


def _bert_f1(source: str, summary: str) -> float | None:
    try:
        _, _, F1 = _get_bertscore().score([summary], [source])
        return round(F1.item(), 4)
    except Exception as e:
        print(f"    BERTScore error: {e}")
        return None


def _extract_entities(text: str) -> set[str]:
    text = re.sub(r"\$+", "", text)
    text = re.sub(r"\b\d+(?:\.\d+)?\b", " ", text)
    results = _get_ner()(text[:5120])
    return {
        r.get("word", "").strip().lower()
        for r in results
        if r.get("word", "").strip() and len(r.get("word", "").strip()) > 2
    }


def _entity_retention(source_text: str, summary_text: str) -> dict:
    src = _extract_entities(source_text)
    summ = _extract_entities(summary_text)
    if not src:
        return {"recall": 0.0, "precision": 0.0, "f1": 0.0,
                "source_entity_count": 0, "summary_entity_count": len(summ)}
    overlap = src & summ
    recall = len(overlap) / len(src)
    precision = len(overlap) / len(summ) if summ else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {
        "recall": round(recall, 4),
        "precision": round(precision, 4),
        "f1": round(f1, 4),
        "source_entity_count": len(src),
        "summary_entity_count": len(summ),
    }


def _scibert_perplexity(text: str, sample_chars: int = 4000) -> tuple[float | None, str | None]:
    """Domain complexity via masked-LM perplexity (SciBERT preferred, general
    BERT fallback). Higher = the LM is more surprised = more specialized text."""
    (tok, model), _model_name = _get_scibert()
    if model is None:
        return None, None
    try:
        inputs = tok(text[:sample_chars], return_tensors="pt", truncation=True, max_length=512)
        ids = inputs["input_ids"].clone()
        labels = ids.clone()
        mask = torch.rand(ids.shape) < 0.15
        ids[mask] = tok.mask_token_id
        with torch.no_grad():
            out = model(input_ids=ids, labels=labels)
        return round(float(torch.exp(out.loss).item()), 2), _scibert_model_used
    except Exception as e:
        print(f"    MLM perplexity error: {e}")
        return None, None


# ── main ─────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description="Compute headline evaluation metrics (Sub-Agent C).")
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST,
                        help="Path to summary manifest JSON")
    parser.add_argument("--no-bertscore", action="store_true",
                        help="Skip BERTScore (saves time on CPU)")
    parser.add_argument("--no-ner", action="store_true",
                        help="Skip NER entity retention (saves time on CPU)")
    parser.add_argument("--no-scibert", action="store_true",
                        help="Skip SciBERT perplexity (saves time on CPU)")
    args = parser.parse_args()

    if not os.path.exists(args.manifest):
        print(f"Manifest not found: {args.manifest}")
        sys.exit(1)

    manifest = json.load(open(args.manifest))
    cfg = manifest.get("config", {})
    papers = manifest.get("papers", [])
    if not papers:
        print("No papers in manifest.")
        sys.exit(1)

    provider = cfg.get("provider", "unknown")
    model = cfg.get("model", "unknown")
    run_tag = f"{provider}_{model}".replace("/", "_").replace("-", "_")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"Evaluating {len(papers)} papers  provider={provider}  model={model}")
    print(f"BERTScore: {'OFF' if args.no_bertscore else 'ON'}  "
          f"NER: {'OFF' if args.no_ner else 'ON'}  "
          f"SciBERT: {'OFF' if args.no_scibert else 'ON'}")

    results = []
    paper_iter = (
        tqdm(papers, desc="⌛ Evaluating", unit="paper",
             bar_format="{desc} {bar} {n_fmt}/{total_fmt} "
                        "[{elapsed}<{remaining}] {postfix}")
        if tqdm else papers
    )
    for paper in paper_iter:
        arxiv_id = paper["arxiv_id"]
        sub_cat = paper["sub_cat"]
        src_path = paper.get("source_path", "")

        if not src_path or not os.path.exists(src_path):
            if tqdm:
                paper_iter.set_postfix_str("SKIP source")
                paper_iter.refresh()
            else:
                print(f"  SKIP {arxiv_id}: source missing")
            continue

        source_text = Path(src_path).read_text(encoding="utf-8")
        source_wc = _word_count(source_text)

        scibert_ppl = None
        scibert_model_used = None
        if not args.no_scibert:
            if tqdm:
                paper_iter.set_postfix_str("scibert…")
                paper_iter.refresh()
            scibert_ppl, scibert_model_used = _scibert_perplexity(source_text)

        entry = {
            "document_id": f"arxiv_{arxiv_id}",
            "metadata": {
                "arxiv_id": arxiv_id,
                "sub_cat": sub_cat,
                "provider": provider,
                "model": model,
                "cleaned_word_count": source_wc,
                "source_fkgl": _readability(source_text)["fkgl"],
                "domain_complexity": {
                    "scibert_perplexity": scibert_ppl,
                    "scibert_model": scibert_model_used,
                },
            },
            "summaries": {},
        }

        # Per-level work: word_count, length, fkgl, ttr, bertscore, ner.
        level_iter = (
            tqdm(total=len(LEVELS), desc=f"  {arxiv_id}", unit="lvl", leave=False,
                 bar_format="{desc} {bar} {n_fmt}/{total_fmt} "
                            "[{elapsed}<{remaining}] {postfix}")
            if tqdm else None
        )
        for level in LEVELS:
            if level_iter is not None:
                level_iter.set_description(f"  {arxiv_id}/{level[:4]}")
                level_iter.update(0)
            level_data = paper.get(level, {})
            if "error" in level_data or "path" not in level_data:
                entry["summaries"][level] = {"error": "no_summary"}
                if level_iter is not None:
                    level_iter.update(1)
                continue

            summary_path = level_data["path"]
            if not os.path.exists(summary_path):
                entry["summaries"][level] = {"error": "file_missing"}
                if level_iter is not None:
                    level_iter.update(1)
                continue

            if level_iter is not None:
                level_iter.set_postfix_str("read")
                level_iter.refresh()
            summary_text = Path(summary_path).read_text(encoding="utf-8")
            summary_wc = _word_count(summary_text)

            if level_iter is not None:
                level_iter.set_postfix_str("fkgl/ttr/len")
                level_iter.refresh()
            bert_f1 = _bert_f1(source_text, summary_text) if not args.no_bertscore else None
            metrics = {
                "text": summary_text,
                "word_count": summary_wc,
                "length_compliance": _length_compliance(level, summary_wc),
                "fkgl": _readability(summary_text)["fkgl"],
                "ttr": _ttr(summary_text),
                "bert_score_f1": bert_f1,
                "entity_retention": _entity_retention(source_text, summary_text) if not args.no_ner else None,
            }
            entry["summaries"][level] = metrics
            compliant = "✓" if metrics["length_compliance"]["compliant"] else "✗"
            if level_iter is not None:
                level_iter.set_postfix_str(f"{level[:4]}({compliant})")
                level_iter.update(1)
                level_iter.refresh()

        if level_iter is not None:
            level_iter.close()

        results.append(entry)
        if tqdm:
            paper_iter.set_postfix_str("ok")
            paper_iter.refresh()

    # Save JSON per PRD schema
    json_path = os.path.join(OUTPUT_DIR, f"results_{run_tag}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # Save flat CSV
    csv_path = os.path.join(OUTPUT_DIR, f"aggregate_{run_tag}.csv")
    fieldnames = [
        "arxiv_id", "sub_cat", "provider", "model", "level",
        "word_count", "length_compliant", "fkgl", "ttr", "bert_score_f1",
        "entity_recall", "entity_precision", "entity_f1",
        "scibert_perplexity",
    ]
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            meta = r["metadata"]
            for level in LEVELS:
                s = r["summaries"].get(level, {})
                if "error" in s:
                    continue
                writer.writerow({
                    "arxiv_id": meta["arxiv_id"],
                    "sub_cat": meta["sub_cat"],
                    "provider": meta["provider"],
                    "model": meta["model"],
                    "level": level,
                    "word_count": s.get("word_count", ""),
                    "length_compliant": s.get("length_compliance", {}).get("compliant", ""),
                    "fkgl": s.get("fkgl", ""),
                    "ttr": s.get("ttr", ""),
                    "bert_score_f1": s.get("bert_score_f1", ""),
                    "entity_recall": (s.get("entity_retention") or {}).get("recall", ""),
                    "entity_precision": (s.get("entity_retention") or {}).get("precision", ""),
                    "entity_f1": (s.get("entity_retention") or {}).get("f1", ""),
                    "scibert_perplexity": (r.get("metadata", {}).get("domain_complexity", {}) or {}).get("scibert_perplexity", ""),
                })

    if tqdm:
        paper_iter.close()

    print(f"\nDone.")
    print(f"  JSON: {json_path}")
    print(f"  CSV:  {csv_path}")


if __name__ == "__main__":
    main()
