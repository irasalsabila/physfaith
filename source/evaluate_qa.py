"""
05_qaeval.py — LLM-as-Judge: QAEval + GEval (Sub-Agent C)

QAEval:  generate N factual question/answer pairs from the source, then check
         whether each audience-level summary contains the answer -> fraction
         answered per level (analogy-safe, works for all levels).
GEval:   rubric-based prompt-adherence score per level via the judge model.

Judge:   configurable. Default is `gpt-5-6-luna` via the Kenari endpoint
          (KENARI_API_KEY). Providers (base URLs + keys live in .env):
            kenari   -> gemini-3-7-flash, gpt-5-6-luna, grok-4-6
            deepseek -> deepseek-v4-pro / deepseek-v4-flash
            cohere   -> command-a-03-2025
           A failed request is retried with the same judge only. The
           judge should ideally differ from the generator family; DeepSeek must
          not judge DeepSeek-generated summaries.

Structured output is obtained via OpenAI-style function/tool calling (the model
is asked to call `submit_questions` / `submit_answerable` / `submit_geval`),
which is far more reliable than free-form JSON.

Usage:
  python source/evaluate_qa.py \
    --manifest data/summaries/manifest_hf_Qwen_Qwen3.5-9B.json --questions 10
  python source/evaluate_qa.py --manifest ... --judge-provider kenari --judge gemini-3-7-flash
  python source/evaluate_qa.py --manifest ... --judge-provider cohere --judge command-a-03-2025
  python source/evaluate_qa.py --manifest ... --judge deepseek-v4-pro --questions 10 --limit 2

Output:
  data/evaluation/qaeval_{run_tag}.json
  data/evaluation/qaeval_aggregate_{run_tag}.csv
"""

import argparse
import csv
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import dotenv

dotenv.load_dotenv()

try:
    from tqdm import tqdm
except Exception:  # tqdm is optional; retain plain progress output if absent
    tqdm = None

DEEPSEEK_BASE_URL = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
COHERE_BASE_URL = os.environ.get("COHERE_BASE_URL", "https://api.cohere.com")
KENARI_BASE_URL = os.environ.get("KENARI_BASE_URL", "https://kenari.id/v1")
DEFAULT_MANIFEST = "data/summaries/manifest.json"
OUTPUT_DIR = "data/evaluation"
DEFAULT_JUDGE = "gpt-5-6-luna"
DEFAULT_JUDGE_PROVIDER = "kenari"

TEMPERATURE = 0.2
MAX_RETRIES = 3
RETRY_DELAY = 5
DEFAULT_N_QUESTIONS = 10

LEVELS = ["expert", "undergraduate", "layperson"]

JUDGE_PROVIDERS = {
    "deepseek": {
        "base_url": DEEPSEEK_BASE_URL,
        "key_env": "DEEPSEEK_API_KEY",
        "kind": "deepseek",
    },
    "cohere": {
        "base_url": COHERE_BASE_URL,
        "key_env": "COHERE_API_KEY",
        "kind": "cohere",
    },
    "kenari": {
        "base_url": KENARI_BASE_URL,
        "key_env": "KENARI_API_KEY",
        "kind": "openai",
    },
}

# Kenari-hosted judge models (OpenAI-compatible, routed via https://kenari.id/v1).
KENARI_JUDGE_OPTIONS = [
    "gemini-3-7-flash",
    "gpt-5-6-luna",
    "grok-4-6",
]

# ── prompts ──────────────────────────────────────────────────────────────

QGEN_PROMPT = """You are a physics question generator. From the SOURCE TEXT below, create exactly {n} distinct factual question-and-answer pairs about the paper's core content (concepts, mechanisms, methods, and quantitative results). Each reference answer must be a concise factual phrase that is directly supported by the source.

Call the `submit_questions` tool with the resulting question-answer pairs.

SOURCE TEXT:
{source}"""

CHECK_PROMPT = """You are grading whether a summary contains the answer to a factual question about a physics paper.

SOURCE TEXT (excerpt):
{source}

SUMMARY:
{summary}

QUESTION: {question}
REFERENCE ANSWER: {reference}

Does the SUMMARY contain the information needed to correctly answer the QUESTION (equivalent to the reference answer)? Call the `submit_answerable` tool with your verdict."""

GEVAL_RUBRIC = {
    "expert": (
        "Does the summary preserve domain-specific jargon, technical nomenclature, "
        "physical mechanisms, and quantitative results without over-simplifying? "
        "Score 0.0 (too simplified / lost technical content) to 1.0 (fully preserves)."
    ),
    "undergraduate": (
        "Does the summary define specialized jargon on first use and explain the "
        "physical meaning behind concepts rather than raw derivations? "
        "Score 0.0 (uses undefined jargon / dense math) to 1.0 (clear, defines terms)."
    ),
    "layperson": (
        "Does the summary strictly avoid unexplained academic jargon and LaTeX, and "
        "use at least one real-world analogy? Score 0.0 (uses unexplained jargon, "
        "no analogy) to 1.0 (simple, uses analogy)."
    ),
}

GEVAL_PROMPT = """You are grading a physics summary against a rubric.

SUMMARY:
{summary}

RUBRIC: {rubric}

Call the `submit_geval` tool with your score and reason."""

JUDGMENT_PROMPT = """You are a physics QA judge and rubric grader. Given the SOURCE and three audience-level summaries:

1. Create exactly {n} distinct factual question-answer pairs from the SOURCE (question + concise reference answer).
2. For EACH level summary, list true/false for whether it contains the answer to each question (same order as questions).
3. For EACH level summary, give a GEval prompt-adherence score (0-1) and a one-sentence reason:
   - expert: preserves domain jargon, mechanisms, quantitative results.
   - undergraduate: defines jargon on first use, explains physical meaning.
   - layperson: avoids unexplained jargon, uses a real-world analogy.

Call the `submit_judgment` tool with the complete result.

SOURCE:
{source}

EXPERT SUMMARY:
{expert}

UNDERGRADUATE SUMMARY:
{undergraduate}

LAYPERSON SUMMARY:
{layperson}"""

# ── tool schemas (forced structured output) ──────────────────────────────

_QGEN_TOOL = {
    "type": "function",
    "function": {
        "name": "submit_questions",
        "description": "Submit the generated factual question-answer pairs.",
        "parameters": {
            "type": "object",
            "properties": {
                "questions": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "question": {"type": "string"},
                            "answer": {"type": "string"},
                        },
                        "required": ["question", "answer"],
                    },
                }
            },
            "required": ["questions"],
        },
    },
}

_CHECK_TOOL = {
    "type": "function",
    "function": {
        "name": "submit_answerable",
        "description": "Report whether the summary contains the answer to the question.",
        "parameters": {
            "type": "object",
            "properties": {"answerable": {"type": "boolean"}},
            "required": ["answerable"],
        },
    },
}

_GEVAL_TOOL = {
    "type": "function",
    "function": {
        "name": "submit_geval",
        "description": "Submit the rubric adherence score and reason.",
        "parameters": {
            "type": "object",
            "properties": {
                "score": {"type": "number", "minimum": 0, "maximum": 1},
                "reason": {"type": "string"},
            },
            "required": ["score", "reason"],
        },
    },
}

_level_schema = {
    "type": "object",
    "properties": {
        "answers": {"type": "array", "items": {"type": "boolean"}},
        "geval": {
            "type": "object",
            "properties": {
                "score": {"type": "number", "minimum": 0, "maximum": 1},
                "reason": {"type": "string"},
            },
            "required": ["score", "reason"],
        },
    },
    "required": ["answers", "geval"],
}

_JUDGMENT_TOOL = {
    "type": "function",
    "function": {
        "name": "submit_judgment",
        "description": "Submit QA questions, per-level answerability, and per-level GEval scores.",
        "parameters": {
            "type": "object",
            "properties": {
                "questions": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "question": {"type": "string"},
                            "answer": {"type": "string"},
                        },
                        "required": ["question", "answer"],
                    },
                },
                "levels": {
                    "type": "object",
                    "properties": {
                        "expert": _level_schema,
                        "undergraduate": _level_schema,
                        "layperson": _level_schema,
                    },
                    "required": ["expert", "undergraduate", "layperson"],
                },
            },
            "required": ["questions", "levels"],
        },
    },
}


def _judge_config(provider: str) -> dict:
    cfg = JUDGE_PROVIDERS.get(provider)
    if not cfg:
        sys.exit(f"Unknown judge provider: {provider}")
    key = os.environ.get(cfg["key_env"])
    if not key:
        sys.exit(f"{cfg['key_env']} not set in .env")
    return {"provider": provider, "base_url": cfg["base_url"], "key": key,
            "kind": cfg["kind"]}


def _parse_response(body: str) -> dict:
    """Parse a chat-completions response, tolerating a trailing SSE `data: [DONE]`."""
    if not body:
        return {}
    text = body.strip()
    if text.endswith("data: [DONE]"):
        text = text[: -len("data: [DONE]")].strip()
    try:
        return json.loads(text)
    except Exception:
        pass
    for line in reversed(text.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                return json.loads(line)
            except Exception:
                continue
    return {}


def _extract_json(text: str):
    """Extract the LAST balanced JSON array or object from model output."""
    if not text:
        return None
    text = re.sub(r"```[a-zA-Z]*\s*|\s*```", "", text.strip())
    try:
        return json.loads(text)
    except Exception:
        pass
    for opener, closer in (("[", "]"), ("{", "}")):
        j = text.rfind(closer)
        while j != -1:
            depth = 0
            for i in range(j, -1, -1):
                if text[i] == closer:
                    depth += 1
                elif text[i] == opener:
                    depth -= 1
                    if depth == 0:
                        try:
                            return json.loads(text[i:j + 1])
                        except Exception:
                            break
            j = text.rfind(closer, 0, j)
    return None


def _call_tool(chain: list[tuple[dict, str]], prompt: str, tool: dict,
               max_tokens: int = 1024) -> dict | None:
    """Call the configured judge, retrying only that judge on transient errors."""
    for cfg, model in chain:
        result = _call_tool_once(cfg, model, prompt, tool, max_tokens)
        if result is not None:
            return result
    return None


def _call_tool_once(cfg: dict, model: str, prompt: str, tool: dict,
                    max_tokens: int = 1024) -> dict | None:
    """A single judge call (OpenAI-style endpoints, or Cohere v2 chat)."""
    import requests
    headers = {"Authorization": f"Bearer {cfg['key']}", "Content-Type": "application/json"}
    if cfg["kind"] == "cohere":
        url = f"{cfg['base_url']}/v2/chat"
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "tools": [tool],
            "tool_choice": "REQUIRED",
            "temperature": TEMPERATURE,
        }
    else:
        url = f"{cfg['base_url']}/chat/completions"
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "tools": [tool],
            # Force the single structured tool call. DeepSeek thinking mode does
            # not accept a forced tool_choice, so thinking is disabled here.
            "tool_choice": {"type": "function", "function": {"name": tool["function"]["name"]}},
        }
        if cfg["kind"] == "deepseek":
            payload["thinking"] = {"type": "disabled"}
        else:
            payload["temperature"] = TEMPERATURE
    for attempt in range(MAX_RETRIES):
        try:
            r = requests.post(url, headers=headers, json=payload, timeout=120)
            r.raise_for_status()
            resp = _parse_response(r.text)
            if cfg["kind"] == "cohere":
                msg = resp.get("message", {})
            else:
                msg = resp.get("choices", [{}])[0].get("message", {})
            tc = msg.get("tool_calls")
            if tc:
                fn = tc[0].get("function", {})
                args = fn.get("arguments")
                if isinstance(args, dict):
                    return args
                if args:
                    try:
                        parsed = json.loads(args)
                        return parsed if isinstance(parsed, dict) else None
                    except Exception:
                        return None
                return None
            content = msg.get("content")
            if content:
                if isinstance(content, list):  # Cohere: [{"type":"text","text":...}]
                    text = " ".join(c.get("text", "") for c in content if isinstance(c, dict))
                else:
                    text = content
                data = _extract_json(text)
                return data if isinstance(data, dict) else None
            return None
        except Exception as e:
            print(f"    judge API error ({model}, attempt {attempt + 1}): {e}")
            if attempt < MAX_RETRIES - 1:
                time.sleep(RETRY_DELAY * (attempt + 1))
    return None


def _generate_questions(chain, source: str, n: int) -> list[dict]:
    prompt = QGEN_PROMPT.format(n=n, source=source[:30000])
    data = _call_tool(chain, prompt, _QGEN_TOOL, max_tokens=2048)
    items = (data or {}).get("questions", [])
    if not isinstance(items, list):
        return []
    qas = []
    for item in items:
        q = str(item.get("question", "")).strip()
        a = str(item.get("answer", "")).strip()
        if q and a:
            qas.append({"question": q, "answer": a})
    return qas


def _check_answerable(chain, source, summary, question, reference) -> bool:
    prompt = CHECK_PROMPT.format(
        source=source[:3000], summary=summary[:1500],
        question=question, reference=reference,
    )
    data = _call_tool(chain, prompt, _CHECK_TOOL, max_tokens=512)
    if isinstance(data, dict) and "answerable" in data:
        return bool(data["answerable"])
    return False


def _geval(chain, level: str, summary: str) -> dict | None:
    prompt = GEVAL_PROMPT.format(summary=summary[:2000], rubric=GEVAL_RUBRIC[level])
    data = _call_tool(chain, prompt, _GEVAL_TOOL, max_tokens=512)
    if isinstance(data, dict) and "score" in data:
        try:
            score = round(float(data["score"]), 4)
        except Exception:
            score = None
        return {"score": score, "reason": str(data.get("reason", ""))[:300]}
    return None

def _judge_paper_batch(chain, source: str, level_texts: dict, n: int) -> dict | None:
    """One batched judge call per paper: QGen + per-level answerability + GEval.
    Returns the parsed judgment dict, or None on failure (caller falls back)."""
    prompt = JUDGMENT_PROMPT.format(
        n=n, source=source[:20000],
        expert=level_texts.get("expert", "")[:3000],
        undergraduate=level_texts.get("undergraduate", "")[:3000],
        layperson=level_texts.get("layperson", "")[:3000],
    )
    data = _call_tool(chain, prompt, _JUDGMENT_TOOL, max_tokens=4096)
    if not isinstance(data, dict):
        return None
    if not isinstance(data.get("questions"), list) or not isinstance(data.get("levels"), dict):
        return None
    # Do not accept a partially structured batch: missing levels would otherwise
    # be written as misleading zero scores and skipped on resume.
    for level in LEVELS:
        level_data = data["levels"].get(level)
        if not isinstance(level_data, dict):
            return None
        if not isinstance(level_data.get("answers"), list):
            return None
        geval = level_data.get("geval")
        if not isinstance(geval, dict) or "score" not in geval:
            return None
    return data


def _qaeval_record_complete(record: dict) -> bool:
    """Only resume past records containing valid scores for every level."""
    if not isinstance(record.get("questions"), list) or not record["questions"]:
        return False
    scores = record.get("level_scores", {})
    for level in LEVELS:
        score = scores.get(level, {})
        if not isinstance(score, dict) or "error" in score:
            return False
        if score.get("total", 0) != len(record["questions"]):
            return False
        geval = score.get("geval")
        if not isinstance(geval, dict) or geval.get("score") is None:
            return False
    return True


def _evaluate_paper(paper: dict, chain, questions: int, no_batch: bool):
    """Judge one paper; the caller owns ordered result-file writes."""
    arxiv_id = paper["arxiv_id"]
    sub_cat = paper["sub_cat"]
    src_path = paper.get("source_path", "")
    if not src_path or not os.path.exists(src_path):
        return None, f"skip {arxiv_id}: source missing"
    source = Path(src_path).read_text(encoding="utf-8")

    level_texts = {}
    all_levels = True
    for level in LEVELS:
        level_data = paper.get(level, {})
        sp = level_data.get("path", "")
        if "error" in level_data or not sp or not os.path.exists(sp):
            all_levels = False
            break
        level_texts[level] = Path(sp).read_text(encoding="utf-8")

    batched = None
    if all_levels and not no_batch:
        batched = _judge_paper_batch(chain, source, level_texts, questions)
        time.sleep(1)

    if batched is not None:
        qas = batched.get("questions") or []
        record = {
            "arxiv_id": arxiv_id, "sub_cat": sub_cat,
            "judge_model": chain[0][1], "judge_provider": chain[0][0]["provider"],
            "generator_model": None, "questions": qas,
            "level_scores": {}, "batched": True,
        }
        for level in LEVELS:
            data = batched["levels"][level]
            answers = data["answers"]
            geval = data["geval"]
            answered = sum(1 for answer in answers if answer)
            record["level_scores"][level] = {
                "answered": answered, "total": len(qas),
                "qaeval_score": round(answered / len(qas), 4) if qas else 0.0,
                "geval": {"score": geval.get("score"),
                          "reason": str(geval.get("reason", ""))[:300]},
            }
        return record, f"ok {arxiv_id}"

    qas = _generate_questions(chain, source, questions)
    time.sleep(1)
    if not qas:
        return None, f"failed {arxiv_id}: QGEN"

    record = {
        "arxiv_id": arxiv_id, "sub_cat": sub_cat,
        "judge_model": chain[0][1], "judge_provider": chain[0][0]["provider"],
        "generator_model": None, "questions": qas, "level_scores": {},
    }
    for level in LEVELS:
        level_data = paper.get(level, {})
        summary_path = level_data.get("path", "")
        if "error" in level_data or not summary_path or not os.path.exists(summary_path):
            record["level_scores"][level] = {"error": "no_summary"}
            continue
        summary = Path(summary_path).read_text(encoding="utf-8")
        answered = 0
        for qa in qas:
            if _check_answerable(chain, source, summary, qa["question"], qa["answer"]):
                answered += 1
            time.sleep(0.3)
        g = _geval(chain, level, summary)
        time.sleep(1)
        record["level_scores"][level] = {
            "answered": answered, "total": len(qas),
            "qaeval_score": round(answered / len(qas), 4), "geval": g,
        }
    return record, f"ok {arxiv_id}"


def main():
    parser = argparse.ArgumentParser(description="LLM-as-Judge: QAEval + GEval (Sub-Agent C).")
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST, help="Summary manifest JSON")
    parser.add_argument("--judge", default=DEFAULT_JUDGE, help="Judge model id")
    parser.add_argument("--judge-provider", choices=list(JUDGE_PROVIDERS),
                        default=DEFAULT_JUDGE_PROVIDER,
                        help="Judge endpoint/key source (deepseek, cohere, kenari)")
    parser.add_argument("--questions", type=int, default=DEFAULT_N_QUESTIONS,
                        help="Number of QAEval questions per paper")
    parser.add_argument("--no-batch", action="store_true",
                        help="Disable the batched per-paper judge call (fall back to per-level calls)")
    parser.add_argument("--limit", type=int, default=None,
                        help="Number of papers to process (default: all)")
    parser.add_argument(
        "--stratified-fraction", type=float, default=1.0,
        help="Deterministically retain this fraction per sub-category, preserving "
        "all sub-categories (e.g. 0.5 for a half-sample)."
    )
    parser.add_argument(
        "--workers", type=int, default=1,
        help="Concurrent judge requests (default: 1; recommended: 4)."
    )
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

    generator_model = cfg.get("model", "unknown")
    run_tag = f"{generator_model}".replace("/", "_").replace("-", "_")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if not 0 < args.stratified_fraction <= 1:
        sys.exit("--stratified-fraction must be greater than 0 and at most 1")
    if args.workers < 1:
        sys.exit("--workers must be at least 1")

    chain = [(_judge_config(args.judge_provider), args.judge)]

    if args.stratified_fraction < 1:
        by_sub_cat = {}
        for paper in papers:
            by_sub_cat.setdefault(paper.get("sub_cat", "unknown"), []).append(paper)
        papers = [
            paper
            for sub_cat in sorted(by_sub_cat)
            for paper in sorted(by_sub_cat[sub_cat], key=lambda p: p["arxiv_id"])[
                :max(1, round(len(by_sub_cat[sub_cat]) * args.stratified_fraction))
            ]
        ]
        print(f"Stratified sample: {len(papers)} papers across "
              f"{len(by_sub_cat)} sub-categories")

    print(f"Judge: {args.judge} ({args.judge_provider})  fallbacks: -  "
          f"Generator: {generator_model}  Questions/paper: {args.questions}")

    if args.limit:
        papers = papers[:args.limit]

    out_path = Path(OUTPUT_DIR) / f"qaeval_{run_tag}.json"
    results = []
    if out_path.exists():
        try:
            results = json.load(open(out_path))
        except Exception:
            results = []
    incomplete = [r.get("arxiv_id") for r in results if not _qaeval_record_complete(r)]
    if incomplete:
        results = [r for r in results if _qaeval_record_complete(r)]
        print(f"Retrying {len(incomplete)} incomplete QAEval record(s): {incomplete}")
    done_ids = {r.get("arxiv_id") for r in results}

    pending = [paper for paper in papers if paper["arxiv_id"] not in done_ids]
    paper_iter = (
        tqdm(
            total=len(pending),
            desc="⌛ QAEval",
            unit="paper",
            bar_format="{desc} {bar} {n_fmt}/{total_fmt} "
                       "[{elapsed}<{remaining}] {postfix}",
        )
        if tqdm else None
    )
    if args.workers == 1:
        completed = ((_evaluate_paper(paper, chain, args.questions, args.no_batch), paper)
                     for paper in pending)
    else:
        executor = ThreadPoolExecutor(max_workers=args.workers)
        futures = {
            executor.submit(_evaluate_paper, paper, chain, args.questions, args.no_batch): paper
            for paper in pending
        }
        completed = ((_future.result(), paper) for _future, paper in
                     ((future, futures[future]) for future in as_completed(futures)))

    for idx, (outcome, paper) in enumerate(completed, 1):
        record, status = outcome
        if record is not None:
            record["generator_model"] = generator_model
            results.append(record)
            done_ids.add(record["arxiv_id"])
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2)
        if paper_iter is not None:
            paper_iter.update(1)
            paper_iter.set_postfix_str(status)
        else:
            print(f"  [{idx}/{len(pending)}] {status}")

    if args.workers > 1:
        executor.shutdown()
    if paper_iter is not None:
        paper_iter.close()

    csv_path = Path(OUTPUT_DIR) / f"qaeval_aggregate_{run_tag}.csv"
    fieldnames = ["arxiv_id", "sub_cat", "judge_model", "judge_provider",
                  "generator_model", "level", "qaeval_score", "answered", "total",
                  "geval_score", "geval_reason"]
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            for level, s in r["level_scores"].items():
                if "error" in s:
                    continue
                writer.writerow({
                    "arxiv_id": r["arxiv_id"], "sub_cat": r["sub_cat"],
                    "judge_model": r["judge_model"], "judge_provider": r["judge_provider"],
                    "generator_model": r["generator_model"], "level": level,
                    "qaeval_score": s.get("qaeval_score", ""),
                    "answered": s.get("answered", ""), "total": s.get("total", ""),
                    "geval_score": (s.get("geval") or {}).get("score", ""),
                    "geval_reason": (s.get("geval") or {}).get("reason", ""),
                })

    print(f"\nDone.")
    print(f"  JSON: {out_path}")
    print(f"  CSV:  {csv_path}")


if __name__ == "__main__":
    main()
