"""
03_summarizer.py — Generate 3-level summaries (Sub-Agent B)

Providers:
  unsloth (DEFAULT)  Local GPU, 4-bit via unsloth (FastLanguageModel). Weights
                     are cached in ~/.cache/huggingface (never in the repo).
  hf                 Load a HuggingFace model via transformers directly
                     (device_map="auto"); optionally --quantize.
  kenari             OpenAI-compatible API (remote). Needs KENARI_API_KEY.
                     NOTE: not reachable from the HPC compute nodes (no egress);
                     run it on a host that can reach https://kenari.id.

Models (short aliases -> HF repo id, see ALIASES):
  qwen    Qwen/Qwen2.5-7B-Instruct             (default)
  mistral mistralai/Mistral-7B-Instruct-v0.3
  llama   meta-llama/Llama-3.1-8B-Instruct

Any HF repo id also works, e.g. unsloth/qwen2.5-7b-instruct-unsloth-bnb-4bit
(a pre-quantized 4-bit copy that loads faster / uses less GPU memory). Default
--provider unsloth --model qwen loads Qwen/Qwen2.5-7B-Instruct in 4-bit via
unsloth.

Generation:
  Per paper, 3 calls (expert / undergraduate / layperson) that share an identical
  source-text prefix so an API can reuse cached prompt KV. Use --batch to emit
  all 3 in a single call instead. Long papers are trimmed (abstract, references,
  appendices dropped) and chunk-compressed (map-reduce) to fit the context window.

Prompts live in scripts/prompts.py (standalone, importable). Output goes to
data/summaries/{provider}/{model}/... with a per-provider+model manifest.

Usage:
  python source/generate_summaries.py                                   # unsloth qwen
  python source/generate_summaries.py --model llama
  python source/generate_summaries.py --model unsloth/qwen2.5-7b-instruct-unsloth-bnb-4bit
  python source/generate_summaries.py --batch                           # 1 call per paper
  python source/generate_summaries.py --provider kenari --model qwen3-7-plus
"""

import argparse
import json
import os
import sys
import re
import time
from pathlib import Path

import dotenv

dotenv.load_dotenv()

# Allow running as `python scripts/03_summarizer.py` from repo root while
# still importing the sibling prompts.py.
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from prompts import COMBINED_PROMPT, LEVELS  # noqa: E402

try:
    from tqdm import tqdm
except Exception:  # tqdm optional; fall back to plain iteration
    tqdm = None

CLEANED_DIR = "data/cleaned"
SUMMARY_DIR = "data/summaries"
MANIFEST_PATH = "data/cleaned/manifest.json"

TEMPERATURE = 0.2
DEFAULT_PROVIDER = "unsloth"
DEFAULT_MODEL = "qwen"

# Kenari API resilience: retry transient failures (empty content, 5xx, rate
# limits). Backoff doubles each attempt.
MAX_RETRIES = 4
RETRY_BACKOFF = 5
# Reasoning-capable hosted models may spend completion tokens on hidden
# reasoning before returning the visible summary. 2048 was too small for some
# long-paper prompts and caused finish_reason="length" with message.content=None.
KENARI_MAX_TOKENS = 4096
# Bound a stalled/unhealthy upstream request. Override for unusually slow
# providers with KENARI_TIMEOUT_SECONDS=180, for example.
KENARI_TIMEOUT_SECONDS = int(os.environ.get("KENARI_TIMEOUT_SECONDS", "120"))

# Native context windows (tokens) per model. Used to size the source-text budget
# so we don't over-truncate models with long context (e.g. kenari qwen3-7-plus has
# ~1M, gemma ~262k, local llama ~128k).
CONTEXT_TOKENS = {
    "Qwen/Qwen2.5-7B-Instruct": 32768,
    "unsloth/qwen2.5-7b-instruct-unsloth-bnb-4bit": 32768,
    "mistralai/Mistral-7B-Instruct-v0.3": 32768,
    "meta-llama/Llama-3.1-8B-Instruct": 131072,
    "qwen3-7-plus": 1_000_000,
    "gemma-4-31b-it": 262144,
    "deepseek-v4-flash": 1_000_000,
    "minimax-m3": 1_000_000,
    "kimi-k3": 1_000_000,
}
DEFAULT_CTX = 32768
# Unsloth loads in 4-bit and we EXTEND the context window past the model's
# native length (long-context / RoPE scaling, which unsloth handles) so long
# papers fit without the 32768 overflow. Must stay in sync with the
# `max_seq_length` passed to FastLanguageModel.from_pretrained. Override per-run
# with the UNSLOTH_MAX_SEQ env var if your GPU has room (e.g. 98304 on an 80GB
# A100) or needs to be smaller (e.g. 32768 to disable extension on a 24GB card).
UNSLOTH_MAX_SEQ = int(os.environ.get("UNSLOTH_MAX_SEQ", "65536"))
# Safe on-device cap for the hf provider (no auto context extension): keep the
# 4-bit KV-cache affordable.
LOCAL_CTX_CAP = 32768
# Hard cap on how much source text we EVER send, regardless of the model's
# native context window. Summarizing a paper never needs the whole document,
# and for long-context remote models (e.g. qwen3-7-plus @1M) sending the full
# paper makes every call extremely slow/expensive. Kept generous on purpose:
# the latency lever is --workers (concurrency), not truncation — we don't want
# to sacrifice paper context for speed. Only the very largest papers hit this.
MAX_SOURCE_CTX = 60000
# Conservative chars/token estimate. Technical / LaTeX text packs MORE tokens
# per char than the naive 3.3, so the old value UNDER-budgeted and overflowed
# the context window. Using the lower bound keeps the char→token budget safely
# under the cap; the generate() call also hard-truncates as a final safety net.
CHARS_PER_TOKEN = 2.8


def _budget_chars(context_tokens: int) -> int:
    """Char budget for the source text: leaves room for the generation output."""
    return int((context_tokens - 2048) * CHARS_PER_TOKEN)

KENARI_BASE_URL = os.environ.get("KENARI_BASE_URL", "https://kenari.id/v1")
KENARI_MODELS = {
    "qwen3-7-plus": "qwen3-7-plus",
    "gemma-4-31b-it": "gemma-4-31b-it",
    "deepseek-v4-flash": "deepseek-v4-flash",
    "minimax-m3": "minimax-m3",
    "kimi-k3": "kimi-k3",
}

# Short aliases → HF repo ids. Shared by the hf and unsloth providers.
ALIASES = {
    "qwen": "Qwen/Qwen2.5-7B-Instruct",
    "mistral": "mistralai/Mistral-7B-Instruct-v0.3",
    "llama": "meta-llama/Llama-3.1-8B-Instruct",
}


def _hf_pipeline(model: str, quantize: bool):
    """Load a HuggingFace model via transformers for local generation. Weights are
    cached in ~/.cache/huggingface (never stored inside the repo). Tries CausalLM
    first, then the multimodal class (Qwen3.5-9B / Gemma-3 are multimodal)."""
    from transformers import AutoTokenizer
    try:
        import torch
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        kwargs = dict(trust_remote_code=True, device_map="auto", dtype=dtype)

        if quantize:
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True)
            print(f"  Loading {model} in 4-bit quantized mode...")
        else:
            print(f"  Loading {model} in fp16...")

        tokenizer = AutoTokenizer.from_pretrained(model, **kwargs)
        if getattr(tokenizer, "pad_token_id", None) is not None:
            tokenizer.padding_side = "left"
        from transformers import AutoModelForCausalLM, AutoModelForImageTextToText
        hf_model = None
        for cls in (AutoModelForCausalLM, AutoModelForImageTextToText):
            try:
                hf_model = cls.from_pretrained(model, **kwargs)
                break
            except Exception:
                continue
        if hf_model is None:
            sys.exit(f"Failed to load HF model {model}")
        return hf_model, tokenizer
    except Exception as e:
        sys.exit(f"Failed to load HF model {model}: {e}")


def _summarize_hf(model, tokenizer, model_name: str, prompt: str) -> str | None:
    """Generate one summary. Called once per level (no batching) to keep GPU
    memory low and avoid OOM."""
    import re as _re
    import torch
    try:
        use_chat = (
            hasattr(tokenizer, "apply_chat_template")
            and getattr(tokenizer, "chat_template", None) is not None
        )
        final_prompt = (
            tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False, add_generation_prompt=True,
            )
            if use_chat else prompt
        )
        inputs = tokenizer(final_prompt, return_tensors="pt")
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        # Safety net: hard-truncate by tokens so we never exceed the window.
        max_in = LOCAL_CTX_CAP - 2048
        if inputs["input_ids"].shape[1] > max_in:
            inputs["input_ids"] = inputs["input_ids"][:, :max_in]
            if "attention_mask" in inputs:
                inputs["attention_mask"] = inputs["attention_mask"][:, :max_in]
        with torch.no_grad():
            out = model.generate(
                **inputs, max_new_tokens=2048, do_sample=False,
                temperature=None, pad_token_id=tokenizer.eos_token_id,
            )
        new_tokens = out[0][inputs["input_ids"].shape[0]:]
        text = tokenizer.decode(new_tokens, skip_special_tokens=True)
        text = _re.sub(r"<think>.*?</think>", "", text, flags=_re.S).strip()
        return text or None
    except Exception as e:
        print(f"    HF inference error: {e}")
        return None


def _unsloth_pipeline(model: str):
    """Load a model with unsloth (4-bit, GPU) — cached in ~/.cache/huggingface.
    Context is extended to UNSLOTH_MAX_SEQ (long-context / RoPE scaling) so long
    papers fit without overflowing the 32768 native window."""
    from unsloth import FastLanguageModel
    import torch

    print(f"  Loading {model} via unsloth (4-bit, GPU, max_seq_length={UNSLOTH_MAX_SEQ})...")
    llm, tokenizer = FastLanguageModel.from_pretrained(
        model,
        max_seq_length=UNSLOTH_MAX_SEQ,
        load_in_4bit=True,
        dtype=torch.float16,
        gpu_memory_utilization=0.8,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    FastLanguageModel.for_inference(llm)
    return llm, tokenizer


def _summarize_unsloth(llm, tokenizer, model_name: str, prompt: str) -> str | None:
    from unsloth import FastLanguageModel
    import torch

    try:
        messages = [{"role": "user", "content": prompt}]
        inputs = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt"
        ).to(llm.device)
        # Safety net: if the prompt (source + template) still exceeds the window
        # minus the generation budget, hard-truncate by tokens so we never hit
        # the "input length + max_new_tokens exceeds max_seq_length" error.
        max_in = UNSLOTH_MAX_SEQ - 2048
        if inputs.shape[1] > max_in:
            inputs = inputs[:, :max_in]
        attn = (inputs != tokenizer.pad_token_id).long()
        with torch.no_grad():
            out = llm.generate(
                input_ids=inputs,
                attention_mask=attn,
                max_new_tokens=2048,
                use_cache=True,
                temperature=None,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        text = tokenizer.decode(out[0][inputs.shape[1]:], skip_special_tokens=True)
        return text.strip() or None
    except Exception as e:
        print(f"    unsloth inference error: {e}")
        return None


def _kenari_reachable(base_url: str, timeout: int = 10) -> bool:
    """Quick TCP/HTTP check that the Kenari API host is reachable."""
    import socket
    from urllib.parse import urlparse

    host = urlparse(base_url).hostname
    port = urlparse(base_url).port or 443
    try:
        socket.create_connection((host, port), timeout=timeout).close()
        return True
    except Exception:
        return False


def _summarize_kenari(model: str, prompt: str) -> str | None:
    """Generate a summary via the Kenari OpenAI-compatible endpoint.

    Qwen3 enables "thinking" by default, which some OpenAI-compatible servers
    surface as `content=None` (the answer lands in `reasoning_content`). We
    disable thinking via extra_body so a real answer is returned. Failures are
    retried with backoff since an empty/throttled response is usually transient.
    """
    from openai import OpenAI

    api_key = os.environ.get("KENARI_API_KEY")
    if not api_key:
        sys.exit("KENARI_API_KEY not set in .env")
    client = OpenAI(
        base_url=KENARI_BASE_URL,
        api_key=api_key,
        timeout=KENARI_TIMEOUT_SECONDS,
    )

    kwargs = dict(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=TEMPERATURE,
        max_tokens=KENARI_MAX_TOKENS,
    )
    # Qwen3: turn off chain-of-thought so `content` holds the answer, not None.
    if "qwen3" in model.lower():
        kwargs["extra_body"] = {"enable_thinking": False}

    last_err = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = client.chat.completions.create(**kwargs)
            if not resp.choices:
                last_err = "empty choices in response"
                if attempt < MAX_RETRIES:
                    time.sleep(RETRY_BACKOFF * attempt)
                    continue
                break
            message = resp.choices[0].message
            if message is None:
                last_err = "empty message in response"
                if attempt < MAX_RETRIES:
                    time.sleep(RETRY_BACKOFF * attempt)
                    continue
                break
            content = message.content
            if content is None:
                finish_reason = resp.choices[0].finish_reason
                last_err = f"empty content (None), finish_reason={finish_reason}"
                if attempt < MAX_RETRIES:
                    time.sleep(RETRY_BACKOFF * attempt)
                    continue
                break
            return content.strip() or None
        except Exception as e:
            last_err = e
            # 503 all_providers_failed is a model-routing outage, not a
            # prompt-level transient. Retrying every paper only multiplies
            # the wait while the upstream remains unavailable.
            if getattr(e, "status_code", None) == 503:
                break
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_BACKOFF * attempt)
    print(f"    Kenari inference error: {last_err}")
    return None


def _keep_substantive(text: str) -> str:
    """Drop title/abstract, appendices, acknowledgment, and references, keeping
    only the numbered main body (introduction → conclusion). Header heuristic
    on markdown section headings; reference-free papers fall back gracefully."""
    lines = text.splitlines()
    start = next(
        (i for i, l in enumerate(lines) if re.match(r"^#+\s*\*{0,2}\s*\d+\.", l)), 0
    )
    ref = next(
        (i for i, l in enumerate(lines)
         if re.match(r"^#+\s*\*{0,2}\s*(References|Acknowledgment|Appendix)\b", l)),
        len(lines),
    )
    return "\n".join(lines[start:ref]).strip()


def _fit_to_context(text: str, budget: int) -> str:
    """Trim to `budget` chars while preserving the most informative parts.

    A blind `text[:budget]` keeps the head and silently drops the tail — which
    is exactly the methods/results/conclusion a faithful summary needs. Instead
    we keep the head AND the tail (abstract/intro + conclusion), marking where
    the middle was omitted, so context loss is far less damaging.

    For a fully faithful (but slower) pass, see the map-reduce compression note
    in the module docstring — this keeps each paper to a single generation."""
    if len(text) <= budget:
        return text
    head = int(budget * 0.55)
    tail = budget - head
    return text[:head] + "\n\n[… middle of paper omitted …]\n\n" + text[-tail:]


def _parse_batched(text: str) -> dict[str, str]:
    """Split a batched COMBINED_PROMPT response into {level: summary}.

    Detects section headings line-by-line, tolerant of how models actually write
    them: `[expert]`, `**Expert**`, `## expert`, `Expert:`, or a bare `expert`.
    """
    out = {}
    cur = None
    buf = []
    for line in text.splitlines():
        norm = re.sub(r"[*_\[\]#>]", "", line).strip().rstrip(":").strip().lower()
        if norm in ("expert", "undergraduate", "layperson"):
            if cur and buf:
                out[cur] = "\n".join(buf).strip(" \n*_#\t")
            cur = norm
            buf = []
        else:
            buf.append(line)
    if cur and buf:
        out[cur] = "\n".join(buf).strip(" \n*_#\t")
    return out


def process_paper(paper, infer_fn, budget, args, outer, bar_lock):
    """Run inference for one paper (all pending levels) and write the outputs.
    Returns the manifest entry. Safe to call concurrently — file writes are
    per-paper/per-level so they don't collide across workers."""
    src_path = paper["path"]
    arxiv_id = paper["arxiv_id"]
    sub_cat = paper["sub_cat"]

    with bar_lock:
        if outer:
            outer.set_description(f"⌛ {arxiv_id}")
            outer.set_postfix_str("reading…")
            outer.refresh()

    try:
        source_text = Path(src_path).read_text(encoding="utf-8")
    except FileNotFoundError:
        print(f"  SKIP  {arxiv_id}: file not found")
        if outer:
            with bar_lock:
                outer.update(1)
        return None

    source_text = _fit_to_context(_keep_substantive(source_text), budget)

    out_dir = Path(SUMMARY_DIR) / args.provider_dir_name / args.model_dir_name / sub_cat / arxiv_id
    out_dir.mkdir(parents=True, exist_ok=True)

    entry = {"arxiv_id": arxiv_id, "sub_cat": sub_cat, "source_path": src_path}
    done_levels = []
    for level_name, _ in LEVELS:
        out_path = out_dir / f"{level_name}.txt"
        if out_path.exists():
            done_levels.append(level_name)
            entry[level_name] = {
                "path": str(out_path),
                "word_count": len(out_path.read_text(encoding="utf-8").split()),
                "char_count": len(out_path.read_text(encoding="utf-8")),
            }

    pending = [
        level_name
        for level_name, _ in LEVELS
        if not (out_dir / f"{level_name}.txt").exists()
    ]
    if args.level:
        pending = (
            [args.level]
            if not (out_dir / f"{args.level}.txt").exists()
            else []
        )
    level_prompts = dict(LEVELS)
    if not args.levels and not args.level and pending:
        # One combined call for all 3 levels; the source is sent and
        # processed once (fastest on the local GPU).
        with bar_lock:
            if outer:
                outer.set_postfix_str("batch…")
                outer.refresh()
        result = infer_fn(COMBINED_PROMPT.format(source_text=source_text))
        parsed = _parse_batched(result) if result else {}
        for level_name in pending:
            out_path = out_dir / f"{level_name}.txt"
            text = parsed.get(level_name)
            if text:
                out_path.write_text(text, encoding="utf-8")
                entry[level_name] = {
                    "path": str(out_path),
                    "word_count": len(text.split()),
                    "char_count": len(text),
                }
                done_levels.append(level_name)
            else:
                entry[level_name] = {"error": "generation_failed"}
    elif pending:
        # Per-level calls. With --levels this is 3 calls; with --level it is 1.
        for level_name in pending:
            out_path = out_dir / f"{level_name}.txt"
            with bar_lock:
                if outer:
                    outer.set_postfix_str(f"{level_name}…")
                    outer.refresh()
            result = infer_fn(level_prompts[level_name].format(source_text=source_text))
            if result:
                out_path.write_text(result, encoding="utf-8")
                entry[level_name] = {
                    "path": str(out_path),
                    "word_count": len(result.split()),
                    "char_count": len(result),
                }
                done_levels.append(level_name)
            else:
                entry[level_name] = {"error": "generation_failed"}
            time.sleep(0.1)

    with bar_lock:
        if outer:
            outer.set_postfix_str("ok" if len(done_levels) == 3 else f"{len(done_levels)}/3")
            outer.update(1)
    return entry


def main():
    parser = argparse.ArgumentParser(
        description="Generate 3-level summaries (Sub-Agent B)."
    )
    parser.add_argument(
        "--provider", type=str, default=DEFAULT_PROVIDER,
        choices=["kenari", "unsloth", "hf"],
        help="Model provider: unsloth (local GPU), hf (transformers, local GPU), "
             "or kenari (OpenAI-compatible API)."
    )
    parser.add_argument(
        "--model", type=str, default=DEFAULT_MODEL,
        help=(
            "HF id/alias (qwen|mistral|llama) for --provider hf/unsloth, "
            "or Kenari model for --provider kenari. Default: " + DEFAULT_MODEL
        )
    )
    parser.add_argument(
        "--quantize", action="store_true",
        help="(hf only) Load model in 4-bit (requires bitsandbytes; faster, smaller GPU footprint)"
    )
    parser.add_argument(
        "--levels", action="store_true",
        help="Generate 3 separate calls per paper (expert → undergraduate → "
             "layperson) instead of one combined call. Best for APIs that cache "
             "the shared source-text prefix (e.g. kenari). Default is one "
             "combined call per paper (faster on local GPU)."
    )
    parser.add_argument(
        "--level", type=str, default=None,
        choices=[name for name, _ in LEVELS],
        help="Generate only this single level (expert|undergraduate|layperson) "
             "instead of all three. Overrides --levels and runs one call per paper."
    )
    parser.add_argument(
        "--workers", type=int, default=1,
        help="(remote providers only) Number of parallel API calls. Calls are "
             "I/O-bound so a small pool (e.g. 4-8) cuts wall-clock time. Default: 1."
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Number of papers to process (default: all)"
    )
    args = parser.parse_args()

    provider = args.provider
    if provider == "kenari":
        model = KENARI_MODELS.get(args.model.strip().lower(), args.model.strip())
        print(f"Provider: kenari  Model: {model}  Base URL: {KENARI_BASE_URL}")
        if not _kenari_reachable(KENARI_BASE_URL):
            sys.exit(
                f"Kenari API at {KENARI_BASE_URL} is unreachable from this host. "
                "The compute node appears to have no route to kenari.id (DNS "
                "resolution or egress is blocked). Run on a host that can reach "
                "the API, or use a local provider (hf/unsloth)."
            )
        infer_fn = lambda p: _summarize_kenari(model, p)
    elif provider == "hf":
        model = ALIASES.get(args.model.strip().lower(), args.model.strip())
        print(f"Provider: hf  Model: {model}  Quantize: {args.quantize}")
        hf_model, hf_tok = _hf_pipeline(model, args.quantize)
        infer_fn = lambda p: _summarize_hf(hf_model, hf_tok, model, p)
    else:
        model = ALIASES.get(args.model.strip().lower(), args.model.strip())
        print(f"Provider: unsloth  Model: {model}")
        us_llm, us_tok = _unsloth_pipeline(model)
        infer_fn = lambda p: _summarize_unsloth(us_llm, us_tok, model, p)

    # Size the source-text budget to the model's context window.
    ctx = CONTEXT_TOKENS.get(model, DEFAULT_CTX)
    if provider == "unsloth":
        # We extend the context via FastLanguageModel, so use the extended
        # window rather than the model's native (often 32768) length.
        ctx = UNSLOTH_MAX_SEQ
    elif provider == "hf":
        ctx = min(ctx, LOCAL_CTX_CAP)
    # Never send more than MAX_SOURCE_CTX tokens of source. This is the main
    # lever for latency on long-context remote models.
    ctx = min(ctx, MAX_SOURCE_CTX)
    budget = _budget_chars(ctx)
    print(f"  Context budget: ~{budget/1000:.0f}k chars (~{(ctx-2048)/1000:.0f}k tokens)")

    manifest = (
        json.load(open(MANIFEST_PATH))
        if os.path.exists(MANIFEST_PATH)
        else {"papers": []}
    )
    success_papers = [p for p in manifest["papers"] if p["status"] == "success"]

    if not success_papers:
        print("No successfully extracted papers found. Run extract_pdfs.py first.")
        sys.exit(1)

    if args.limit:
        success_papers = success_papers[:args.limit]

    os.makedirs(SUMMARY_DIR, exist_ok=True)
    summary_manifest = {
        "config": {"provider": provider, "model": model, "temperature": TEMPERATURE},
        "papers": [],
    }
    total = len(success_papers)
    errors = 0

    # Stash dir names for process_paper (which builds the per-paper output path).
    args.provider_dir_name = provider
    args.model_dir_name = model.replace("/", "_")

    outer = (tqdm(total=total, desc="⌛ Summarizing", unit="paper",
                  bar_format="{desc} {bar} {n_fmt}/{total_fmt} "
                             "[{elapsed}<{remaining}] {postfix}")
             if tqdm else None)
    bar_lock = __import__("threading").Lock()

    def _run(paper):
        return process_paper(paper, infer_fn, budget, args, outer, bar_lock)

    if args.workers > 1 and provider in ("kenari",):
        from concurrent.futures import ThreadPoolExecutor, as_completed
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futures = [ex.submit(_run, p) for p in success_papers]
            for fut in (tqdm(as_completed(futures), total=total, desc="⌛ done",
                             bar_format="{desc} {bar} {n_fmt}/{total_fmt}")
                        if tqdm else as_completed(futures)):
                entry = fut.result()
                if entry is not None:
                    summary_manifest["papers"].append(entry)
    else:
        for paper in success_papers:
            entry = _run(paper)
            if entry is not None:
                summary_manifest["papers"].append(entry)

    # Recount errors from the manifest entries written this run.
    for entry in summary_manifest["papers"]:
        for lvl in ("expert", "undergraduate", "layperson"):
            if entry.get(lvl, {}).get("error"):
                errors += 1

    if outer:
        outer.close()

    manifest_path = os.path.join(SUMMARY_DIR, f"manifest_{provider}_{model.replace('/', '_')}.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(summary_manifest, f, indent=2)

    print(f"\nDone. Papers: {total}, errors: {errors}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main() 
 
# UNSLOTH_MAX_SEQ=49152 python scripts/03_summarizer.py --model unsloth/qwen2.5-7b-instruct-unsloth-bnb-4bit --level expert
# UNSLOTH_MAX_SEQ=49152 python scripts/03_summarizer.py --model unsloth/llama-3.1-8b-instruct-unsloth-bnb-4bit --level expert
# python scripts/03_summarizer.py --provider kenari --model kimi-k3 --level expert --workers 8
# python scripts/03_summarizer.py --provider kenari --model gemma-4-31b-it --level expert --workers 8
