# PhysFaith

PhysFaith downloads physics papers, extracts their text and figures, generates summaries at three reading levels, and evaluates summary quality and faithfulness.

This repository contains the minimum reproducible package:

- `source/`: pipeline scripts
- `data/arxiv_physics.csv`: paper metadata and arXiv links
- `results/evaluation/`: consolidated result snapshots from a completed run

Generated PDFs, extracted Markdown, images, and summaries are intentionally not included. They are recreated by the pipeline.

## 1. Requirements

- Linux, macOS, or WSL
- Python 3.10 or newer
- Internet access for arXiv downloads and hosted model APIs
- At least 10 GB free disk space for a small run; the full metadata file can produce several GB of PDFs and extracted images
- NVIDIA GPU with CUDA recommended for local `unsloth`, NLI, and transformer evaluation
- A hosted-model API key for summary generation with `kenari`, or a suitable local GPU for `hf`/`unsloth`

Create and activate a virtual environment from the `physfaith` directory:

```bash
cd physfaith
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Install the pipeline dependencies:

```bash
python -m pip install \
  requests tqdm python-dotenv \
  pymupdf4llm pillow \
  numpy scipy pandas scikit-learn \
  nltk textstat \
  torch transformers accelerate datasets \
  bert-score sentence-transformers \
  spacy unsloth openai cohere
```

For CUDA, install the PyTorch build matching the machine before installing the remaining packages. Use the command from the official PyTorch selector for the installed CUDA version.

Some optional evaluation features download additional Hugging Face models on their first run. The first execution can therefore take longer and require additional disk space.

## 2. Configure `.env`

Copy the example below to `.env` in the repository root:

```dotenv
# Required only when using the Kenari hosted provider.
KENARI_API_KEY=replace_with_your_kenari_key

# Optional hosted judge providers.
DEEPSEEK_API_KEY=replace_with_your_deepseek_key
COHERE_API_KEY=replace_with_your_cohere_key

# Optional endpoint overrides. Defaults are used when these are omitted.
KENARI_BASE_URL=https://kenari.id/v1
DEEPSEEK_BASE_URL=https://api.deepseek.com
COHERE_BASE_URL=https://api.cohere.com

# Optional runtime tuning.
# KENARI_TIMEOUT_SECONDS=120
# UNSLOTH_MAX_SEQ=65536
# PHYS_SUPPRESS_ORT=1
```

Never commit `.env`, API keys, tokens, or downloaded credentials. The `.env` file is loaded automatically by the scripts that call hosted providers.

Only the key for the selected provider is required:

- `--provider kenari` or `--judge-provider kenari`: `KENARI_API_KEY`
- `--judge-provider deepseek`: `DEEPSEEK_API_KEY`
- `--judge-provider cohere`: `COHERE_API_KEY`
- `--provider hf` or `--provider unsloth`: no API key is required, but model downloads and a suitable local GPU are required

## 3. Download Papers

Run commands from the repository root so the relative `data/...` paths resolve correctly:

```bash
python source/download_arxiv.py
```

This reads `data/arxiv_physics.csv` and writes PDFs to `data/papers/<sub_category>/`.

The downloader is restartable. Existing PDFs are skipped. To test the pipeline without downloading the complete collection, temporarily use a small copy of `data/arxiv_physics.csv` containing only the desired rows.

## 4. Extract Text and Figures

Extract cleaned Markdown and figures from all downloaded PDFs:

```bash
python source/extract_pdfs.py --workers 8
```

Outputs:

- `data/cleaned/<sub_category>/<arxiv_id>.md`
- `data/cleaned/manifest.json`
- `data/images/<sub_category>/<arxiv_id>/...`

For a smaller or faster run:

```bash
python source/extract_pdfs.py data/papers/acc-ph --workers 4 --no-images
```

The `--no-images` option keeps text extraction but does not write extracted figures.

## 5. Generate Summaries

### Hosted Kenari model

This is the simplest option when `KENARI_API_KEY` is available:

```bash
python source/generate_summaries.py \
  --provider kenari \
  --model qwen3-7-plus \
  --levels \
  --workers 4
```

Other supported Kenari model names include `gemma-4-31b-it`, `deepseek-v4-flash`, `minimax-m3`, and `kimi-k3`.

Run only one level when testing:

```bash
python source/generate_summaries.py \
  --provider kenari \
  --model qwen3-7-plus \
  --level expert \
  --limit 2
```

### Local Hugging Face model

```bash
python source/generate_summaries.py \
  --provider hf \
  --model qwen \
  --levels \
  --workers 1
```

### Local Unsloth model

```bash
python source/generate_summaries.py \
  --provider unsloth \
  --model qwen \
  --levels \
  --workers 1
```

For a limited smoke test, add `--limit 2`. Summary files and a provider/model manifest are written under `data/summaries/`.

The three summary levels are `expert`, `undergraduate`, and `layperson`. The `--levels` option generates all three; `--level <name>` generates only one.

## 6. Run Evaluations

Set `MANIFEST` to the manifest created in the previous step. The exact filename includes the provider and model:

```bash
find data/summaries -name 'manifest_*.json' -print
export MANIFEST=data/summaries/manifest_kenari_qwen3-7-plus.json
```

Use the actual path printed by `find` if a different provider or model was selected.

### Summary metrics

```bash
python source/evaluate_summaries.py \
  --manifest "$MANIFEST"
```

For a CPU-friendly run that skips expensive metrics:

```bash
python source/evaluate_summaries.py \
  --manifest "$MANIFEST" \
  --no-bertscore \
  --no-ner \
  --no-scibert
```

### Question-answer evaluation

This uses a hosted judge. The default is Kenari with `gpt-5-6-luna`:

```bash
python source/evaluate_qa.py \
  --manifest "$MANIFEST" \
  --judge-provider kenari \
  --judge gpt-5-6-luna \
  --questions 10 \
  --workers 4
```

For a smoke test:

```bash
python source/evaluate_qa.py \
  --manifest "$MANIFEST" \
  --judge-provider kenari \
  --judge gpt-5-6-luna \
  --questions 2 \
  --limit 2
```

### NLI faithfulness evaluation

```bash
python source/evaluate_nli.py \
  --manifest "$MANIFEST" \
  --model facebook/bart-large-mnli
```

The NLI model is downloaded from Hugging Face if it is not already cached.

### Atomic claim verification

```bash
python source/verify_claims.py \
  --manifest "$MANIFEST" \
  --judge-provider kenari \
  --judge gemini-3-7-flash \
  --limit 2
```

Remove `--limit 2` for the complete run. Claim verification prevents self-judging DeepSeek-generated summaries with a DeepSeek judge unless `--allow-self-judge` is explicitly supplied.

All evaluation outputs are written to `data/evaluation/` as run-specific JSON and aggregate CSV files.

## 7. Run RQ Analyses

The analysis scripts expect the run-specific evaluation filenames generated by the previous steps:

```bash
python source/analyze_rq1.py
python source/analyze_rq2.py
```

Outputs:

- `data/evaluation/rq1_analysis.csv`
- `data/evaluation/rq1_analysis_summary.md`
- `data/evaluation/rq2_analysis.csv`
- `data/evaluation/rq2_analysis_summary.md`

For RQ2, explicit input files can be supplied when multiple runs exist:

```bash
python source/analyze_rq2.py \
  --nli-csv data/evaluation/nli_aggregate_<run>.csv \
  --claims-csv data/evaluation/claims_aggregate_<run>.csv \
  --eval-csv data/evaluation/aggregate_<run>.csv \
  --eval-json data/evaluation/results_<run>.json
```

## 8. Existing Results

`results/evaluation/` contains consolidated snapshots from the completed experiment:

- `metrics.csv`: summary metric rows
- `qaeval.csv`: question-answer and GEval rows
- `nli.csv`: entailment, neutral, and contradiction rows
- `claims.csv`: claim verification rows
- `rq1_analysis.csv` and `rq2_analysis.csv`: statistical analysis outputs
- `rq1_analysis_summary.md` and `rq2_analysis_summary.md`: human-readable summaries

These files are for inspection and reporting. A fresh run writes its own raw and aggregate files under `data/evaluation/`; it does not require the checked-in result snapshots.

## 9. Troubleshooting

- `FileNotFoundError: data/...`: run the command from the repository root, not from `source/`.
- `KENARI_API_KEY not set`: add the key to `.env` or select a local `hf`/`unsloth` provider.
- CUDA out-of-memory: lower `UNSLOTH_MAX_SEQ`, use `--workers 1`, use a smaller model, or use `--no-bertscore --no-ner --no-scibert` for metric evaluation.
- Empty or rate-limited hosted responses: reduce `--workers`, increase `KENARI_TIMEOUT_SECONDS`, or use a provider fallback where supported.
- Missing NLTK data: install the required tokenizer data in the active environment, for example `python -c "import nltk; nltk.download('punkt')"`.
- Hugging Face authentication errors: run `huggingface-cli login` only if the selected model is gated; do not place the token in this repository.
- Failed downloads: rerun `source/download_arxiv.py`; existing PDFs are skipped and failed papers are retried.

## 10. Security

Do not commit `.env`, API keys, Hugging Face tokens, model caches, or downloaded private data. Review `git status` before pushing.
