"""
07_claim_verification.py — Atomic claim verification + DeepEval-style scores (RQ2)

LLM-as-judge faithfulness pass:
  1. Decompose each summary into atomic claims (tool: submit_claims).
  2. Verify each claim against the source: supported / partially_supported /
     unsupported / contradicted (tool: submit_claim_verdict).
  3. Holistic DeepEval-style verdict per summary: hallucination_score and
     factual_consistency_score (1-5) (tool: submit_quality_verdict).

Reuses the judge infrastructure from 05_qaeval.py (tool calling, provider
fallbacks, base URLs/keys from .env). Judge != generator is enforced: the
DeepSeek judge may not verify DeepSeek-generated summaries unless
--allow-self-judge is passed.

Usage:
  python source/verify_claims.py \
    --manifest data/summaries/manifest_hf_Qwen_Qwen3.5-9B.json \
    --judge-provider kenari --judge gemini-3-7-flash --limit 2

Output:
  data/evaluation/claims_{run_tag}.json
  data/evaluation/claims_aggregate_{run_tag}.csv
"""

import argparse
import csv
import json
import os
import re
import sys
import time
from pathlib import Path

import dotenv

dotenv.load_dotenv()

DEEPSEEK_BASE_URL = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
COHERE_BASE_URL = os.environ.get("COHERE_BASE_URL", "https://api.cohere.com")
KENARI_BASE_URL = os.environ.get("KENARI_BASE_URL", "https://kenari.id/v1")
DEFAULT_MANIFEST = "data/summaries/manifest.json"
OUTPUT_DIR = "data/evaluation"
DEFAULT_JUDGE = "gemini-3-7-flash"
DEFAULT_JUDGE_PROVIDER = "kenari"

TEMPERATURE = 0.2
MAX_RETRIES = 3
RETRY_DELAY = 5

LEVELS = ["expert", "undergraduate", "layperson"]

JUDGE_PROVIDERS = {
    "deepseek": {"base_url": DEEPSEEK_BASE_URL, "key_env": "DEEPSEEK_API_KEY", "kind": "deepseek"},
    "cohere": {"base_url": COHERE_BASE_URL, "key_env": "COHERE_API_KEY", "kind": "cohere"},
    "kenari": {"base_url": KENARI_BASE_URL, "key_env": "KENARI_API_KEY", "kind": "openai"},
}

DEFAULT_KENARI_FALLBACK = "gpt-5-6-luna,grok-4-6"

# Analogy rubric note appended to verdict prompts (see PRD-RQ2 §4.2 / §9).
ANALOGY_RUBRIC = (
    "A layperson analogy is SUPPORTED only if the underlying physics concept it "
    "represents is present in the source; if the concept itself is not in the "
    "source, mark the claim UNSUPPORTED."
)

CLAIMS_PROMPT = """You are an expert fact-checker. Decompose the SUMMARY below into its atomic factual claims. Each claim must be a single verifiable statement (no compound statements). Return 3-10 claims.

Call the `submit_claims` tool with the claims.

SUMMARY:
{summary}"""

VERDICT_PROMPT = """You are an expert fact-checker. For each claim, decide whether the SOURCE TEXT supports it.

Verdicts:
  - supported: directly supported by the source.
  - partially_supported: supported but with important nuance or quantity missing.
  - unsupported: NOT grounded in the source (hallucinated or invented).
  - contradicted: directly contradicts the source.

{analogy_rubric}

Call the `submit_claim_verdict` tool, one entry per claim, with a short quote as evidence.

SOURCE TEXT:
{source}

CLAIMS:
{claims}"""

QUALITY_PROMPT = """You are an expert physics fact-checker grading a summary for hallucination and factual consistency.

Call the `submit_quality_verdict` tool with:
  - hallucination_score: 1-5 (5 = no hallucination, 1 = pervasive hallucination)
  - factual_consistency_score: 1-5 (5 = fully consistent with the source)
  - reason: one short sentence.

SUMMARY:
{summary}

SOURCE TEXT:
{source}"""

# ── tool schemas ──────────────────────────────────────────────────────────

_CLAIMS_TOOL = {
    "type": "function",
    "function": {
        "name": "submit_claims",
        "description": "Submit the atomic claims extracted from the summary.",
        "parameters": {
            "type": "object",
            "properties": {
                "claims": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["claims"],
        },
    },
}

_VERDICT_TOOL = {
    "type": "function",
    "function": {
        "name": "submit_claim_verdict",
        "description": "Submit the support verdict for each claim.",
        "parameters": {
            "type": "object",
            "properties": {
                "verdicts": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "claim": {"type": "string"},
                            "verdict": {
                                "type": "string",
                                "enum": ["supported", "partially_supported",
                                         "unsupported", "contradicted"],
                            },
                            "evidence": {"type": "string"},
                        },
                        "required": ["claim", "verdict", "evidence"],
                    },
                }
            },
            "required": ["verdicts"],
        },
    },
}

_QUALITY_TOOL = {
    "type": "function",
    "function": {
        "name": "submit_quality_verdict",
        "description": "Submit holistic hallucination and consistency scores.",
        "parameters": {
            "type": "object",
            "properties": {
                "hallucination_score": {"type": "integer", "minimum": 1, "maximum": 5},
                "factual_consistency_score": {"type": "integer", "minimum": 1, "maximum": 5},
                "reason": {"type": "string"},
            },
            "required": ["hallucination_score", "factual_consistency_score", "reason"],
        },
    },
}


# ── judge infra (mirrors 05_qaeval.py) ────────────────────────────────────


def _judge_config(provider: str) -> dict:
    cfg = JUDGE_PROVIDERS.get(provider)
    if not cfg:
        sys.exit(f"Unknown judge provider: {provider}")
    key = os.environ.get(cfg["key_env"])
    if not key:
        sys.exit(f"{cfg['key_env']} not set in .env")
    return {"provider": provider, "base_url": cfg["base_url"], "key": key, "kind": cfg["kind"]}


def _parse_response(body: str) -> dict:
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


# ── RQ2 scoring ───────────────────────────────────────────────────────────


def _decompose_claims(chain, summary: str) -> list[str]:
    prompt = CLAIMS_PROMPT.format(summary=summary[:3000])
    data = _call_tool(chain, prompt, _CLAIMS_TOOL, max_tokens=1024)
    items = (data or {}).get("claims", [])
    if not isinstance(items, list):
        return []
    return [str(c).strip() for c in items if str(c).strip()]


def _verify_claims(chain, source: str, claims: list[str]) -> list[dict]:
    prompt = VERDICT_PROMPT.format(
        source=source[:6000], claims=json.dumps(claims, indent=2),
        analogy_rubric=ANALOGY_RUBRIC,
    )
    data = _call_tool(chain, prompt, _VERDICT_TOOL, max_tokens=2048)
    verdicts = (data or {}).get("verdicts", [])
    if not isinstance(verdicts, list):
        return []
    out = []
    for v in verdicts:
        if isinstance(v, dict) and v.get("verdict") in (
            "supported", "partially_supported", "unsupported", "contradicted"
        ):
            out.append({
                "claim": str(v.get("claim", "")),
                "verdict": v["verdict"],
                "evidence": str(v.get("evidence", ""))[:200],
            })
    return out


def _quality_verdict(chain, source: str, summary: str) -> dict | None:
    prompt = QUALITY_PROMPT.format(summary=summary[:2000], source=source[:3000])
    data = _call_tool(chain, prompt, _QUALITY_TOOL, max_tokens=512)
    if not isinstance(data, dict) or "hallucination_score" not in data:
        return None
    return {
        "hallucination_score": data.get("hallucination_score"),
        "factual_consistency_score": data.get("factual_consistency_score"),
        "reason": str(data.get("reason", ""))[:300],
    }


def _aggregate(verdicts: list[dict], n_claims: int) -> dict:
    counts = {"supported": 0, "partially_supported": 0, "unsupported": 0, "contradicted": 0}
    for v in verdicts:
        counts[v["verdict"]] += 1
    total = max(1, n_claims)
    return {
        "claim_count": n_claims,
        "support_rate": round(counts["supported"] / total, 4),
        "partial_rate": round(counts["partially_supported"] / total, 4),
        "unsupported_rate": round(counts["unsupported"] / total, 4),
        "contradiction_rate": round(counts["contradicted"] / total, 4),
    }


def _claim_record_complete(record: dict) -> bool:
    """Only resume past records with valid results for every level."""
    scores = record.get("level_scores", {})
    for level in LEVELS:
        score = scores.get(level)
        if not isinstance(score, dict) or "error" in score:
            return False
        if not score.get("claims") or not isinstance(score.get("verdicts"), list):
            return False
        quality = score.get("quality")
        if not isinstance(quality, dict):
            return False
        if quality.get("hallucination_score") is None:
            return False
        if quality.get("factual_consistency_score") is None:
            return False
    return True


def main():
    parser = argparse.ArgumentParser(description="Atomic claim verification + DeepEval (RQ2).")
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST, help="Summary manifest JSON")
    parser.add_argument("--judge", default=DEFAULT_JUDGE, help="Judge model id")
    parser.add_argument("--judge-provider", choices=list(JUDGE_PROVIDERS),
                        default=DEFAULT_JUDGE_PROVIDER,
                        help="Judge endpoint/key source (deepseek, cohere, kenari)")
    parser.add_argument("--judge-fallback", default="",
                        help="Comma-separated fallback judges; entries may be 'provider:model'")
    parser.add_argument("--allow-self-judge", action="store_true",
                        help="Allow a DeepSeek judge to verify DeepSeek-generated summaries")
    parser.add_argument("--limit", type=int, default=None,
                        help="Number of papers to process (default: all)")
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
    generator_provider = cfg.get("provider", "unknown")
    run_tag = f"{generator_model}".replace("/", "_").replace("-", "_")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # judge != generator guard
    if (not args.allow_self_judge and generator_provider == "deepseek"
            and args.judge_provider == "deepseek"):
        print("Refusing: a DeepSeek judge cannot verify DeepSeek-generated summaries.")
        print("Use --judge-provider cohere/kenari or pass --allow-self-judge.")
        sys.exit(1)

    def _split_fallback(entry: str) -> tuple[str, str]:
        if ":" in entry:
            prov, model = entry.split(":", 1)
            return prov.strip(), model.strip()
        return args.judge_provider, entry.strip()

    if args.judge_fallback:
        raw_fb = [e.strip() for e in args.judge_fallback.split(",") if e.strip()]
    elif args.judge_provider == "kenari":
        raw_fb = [e for e in DEFAULT_KENARI_FALLBACK.split(",")
                  if _split_fallback(e)[1] != args.judge]
    else:
        raw_fb = []

    chain = [(_judge_config(args.judge_provider), args.judge)]
    for entry in raw_fb:
        prov, model = _split_fallback(entry)
        chain.append((_judge_config(prov), model))

    fallback_labels = [f"{cfg['provider']}:{model}" for cfg, model in chain[1:]]
    print(f"Judge: {args.judge} ({args.judge_provider})  fallbacks: "
          f"{fallback_labels or '-'}  "
          f"Generator: {generator_model} ({generator_provider})")

    if args.limit:
        papers = papers[:args.limit]

    out_path = Path(OUTPUT_DIR) / f"claims_{run_tag}.json"
    results = []
    if out_path.exists():
        try:
            results = json.load(open(out_path))
        except Exception:
            results = []
    incomplete = [r.get("arxiv_id") for r in results
                  if not _claim_record_complete(r)]
    if incomplete:
        results = [r for r in results if _claim_record_complete(r)]
        print(f"Retrying {len(incomplete)} incomplete claim record(s): {incomplete}")
    done_ids = {r.get("arxiv_id") for r in results}

    for idx, paper in enumerate(papers, 1):
        arxiv_id = paper["arxiv_id"]
        sub_cat = paper["sub_cat"]
        if arxiv_id in done_ids:
            print(f"  [{idx}/{len(papers)}] SKIP {arxiv_id} (already scored)")
            continue

        src_path = paper.get("source_path", "")
        if not src_path or not os.path.exists(src_path):
            print(f"  [{idx}/{len(papers)}] SKIP {arxiv_id}: source missing")
            continue
        source = Path(src_path).read_text(encoding="utf-8")

        record = {
            "arxiv_id": arxiv_id,
            "sub_cat": sub_cat,
            "judge_model": args.judge,
            "judge_provider": args.judge_provider,
            "generator_model": generator_model,
            "level_scores": {},
        }
        print(f"  [{idx}/{len(papers)}] {arxiv_id}", end="", flush=True)

        for level in LEVELS:
            level_data = paper.get(level, {})
            summary_path = level_data.get("path", "")
            if "error" in level_data or not summary_path or not os.path.exists(summary_path):
                record["level_scores"][level] = {"error": "no_summary"}
                print(f"  {level[:4]}:no", end="", flush=True)
                continue
            summary = Path(summary_path).read_text(encoding="utf-8")

            claims = _decompose_claims(chain, summary)
            time.sleep(1)
            if not claims:
                record["level_scores"][level] = {"error": "decomposition_failed"}
                print(f"  {level[:4]}:FAIL", end="", flush=True)
                continue

            verdicts = _verify_claims(chain, source, claims)
            time.sleep(1)
            agg = _aggregate(verdicts, len(claims))

            q = _quality_verdict(chain, source, summary)
            time.sleep(1)

            record["level_scores"][level] = {
                "claims": claims,
                "verdicts": verdicts,
                **agg,
                "quality": q,
            }
            print(f"  {level[:4]}(U:{agg['unsupported_rate']:.2f})", end="", flush=True)

        results.append(record)
        done_ids.add(arxiv_id)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print()

    csv_path = Path(OUTPUT_DIR) / f"claims_aggregate_{run_tag}.csv"
    fieldnames = ["arxiv_id", "sub_cat", "judge_model", "judge_provider", "generator_model",
                  "level", "claim_count", "support_rate", "partial_rate", "unsupported_rate",
                  "contradiction_rate", "hallucination_score", "factual_consistency_score"]
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            for level, s in r["level_scores"].items():
                if "error" in s:
                    continue
                q = s.get("quality") or {}
                writer.writerow({
                    "arxiv_id": r["arxiv_id"], "sub_cat": r["sub_cat"],
                    "judge_model": r["judge_model"], "judge_provider": r["judge_provider"],
                    "generator_model": r["generator_model"], "level": level,
                    "claim_count": s.get("claim_count", ""),
                    "support_rate": s.get("support_rate", ""),
                    "partial_rate": s.get("partial_rate", ""),
                    "unsupported_rate": s.get("unsupported_rate", ""),
                    "contradiction_rate": s.get("contradiction_rate", ""),
                    "hallucination_score": q.get("hallucination_score", ""),
                    "factual_consistency_score": q.get("factual_consistency_score", ""),
                })

    print(f"\nDone.")
    print(f"  JSON: {out_path}")
    print(f"  CSV:  {csv_path}")


if __name__ == "__main__":
    main()
