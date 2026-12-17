"""
02_pdf_extractor.py — PDF to cleaned Markdown (Sub-Agent A)

Figure/label strategy:
  1. Extract captions from surrounding text (zero-cost)
  2. Size-based heuristics for uncaptioned images ([Figure] / [Equation])

No OCR/vision model is used. arXiv PDFs are born-digital with a native text
layer, so text is extracted directly by pymupdf4llm (Tesseract is not installed
on this host). Pages without a text layer fall back to plain PyMuPDF text
extraction so a scanned page never kills the whole paper.

Extraction is CPU-bound: use --workers N to parallelize across cores.

Usage:
  python source/extract_pdfs.py                               # all PDFs
  python source/extract_pdfs.py data/papers/acc-ph            # a sub_cat dir
  python source/extract_pdfs.py data/papers/acc-ph/2511.14832v1.pdf  # one
  python source/extract_pdfs.py --workers 8                   # parallel
"""

import json
import os
import re
import sys
import threading
from pathlib import Path

try:
    from tqdm import tqdm
except Exception:  # tqdm optional; fall back to plain iteration
    tqdm = None

# Silence the harmless onnxruntime "pthread_setaffinity_np failed" threading
# warnings (pymupdf4llm pulls in onnxruntime, which spams them to stderr at the
# C/fd level). A Python sys.stderr wrapper can't catch them, so we redirect the
# real file descriptor (fd 2) through a thread that drops matching lines.
os.environ.setdefault("KMP_AFFINITY", "disabled")
# The stderr-drain thread (below) deadlocks multiprocessing.fork, so disable it
# whenever we run with --workers > 1.
_parallel_workers = False
if "--workers" in sys.argv:
    try:
        _parallel_workers = int(sys.argv[sys.argv.index("--workers") + 1]) > 1
    except Exception:
        _parallel_workers = False
if not _parallel_workers and os.environ.get("PHYS_SUPPRESS_ORT") != "0":
    try:
        _orig_fd = 2
        _save_fd = os.dup(_orig_fd)          # keep a handle to the real stderr
        _pipe_r, _pipe_w = os.pipe()
        os.dup2(_pipe_w, _orig_fd)          # redirect fd 2 to the pipe

        _SKIP = (
            "pthread_setaffinity_np failed",
            "onnxruntime:Default",
            "torchao/_C_",
            "Failed to load /",
            "KernelPreference",
            "ScaleCalculationMode",
            "deepseek_vl_v2 to instantiate",
            "is an Enum subclass",
            "Document parser messages",
            "Using Tesseract for OCR processing",
            "OCR on page.number",
        )

        def _drain_stderr():
            with os.fdopen(_pipe_r, "r", errors="replace") as r:
                with os.fdopen(_save_fd, "w", errors="replace") as w:
                    line = r.readline()
                    while line:
                        if not any(k in line for k in _SKIP):
                            w.write(line)
                            w.flush()
                        line = r.readline()

        threading.Thread(target=_drain_stderr, daemon=True).start()
    except Exception:
        # If redirection fails for any reason, run noisily rather than break.
        pass

import dotenv
import pymupdf4llm
from PIL import Image

dotenv.load_dotenv()

# Ensure Tesseract can find its English data file. If TESSDATA_PREFIX is unset,
# default to a user-writable location that holds eng.traineddata so the OCR
# fallback works even when the system tessdata dir is empty/unreadable.
_DEFAULT_TESSDATA = os.path.join(os.path.expanduser("~"), ".local", "share", "tessdata")
if not os.environ.get("TESSDATA_PREFIX") and os.path.exists(_DEFAULT_TESSDATA):
    os.environ["TESSDATA_PREFIX"] = _DEFAULT_TESSDATA

PDF_DIR = "data/papers"
CLEANED_DIR = "data/cleaned"
IMAGE_DIR = "data/images"
MANIFEST_PATH = "data/cleaned/manifest.json"

# Always keep the PDF's raster images (user preference). Set False via --no-images
# to skip extraction for speed on image-heavy papers. Either way caption text is
# still extracted.
WRITE_IMAGES = True

_REF_HEADERS = re.compile(
    r"^\s*(References|Bibliography|Works Cited)\s*$", re.IGNORECASE
)
_CAPTION_RE = re.compile(
    r"(?:Fig(?:ure)?|Table|Figure/Table)[\s.:;,-]*\d+[\s.:;,-]*(.*)",
    re.IGNORECASE,
)
_IMAGE_REF_RE = re.compile(r"!\[([^\]]*)\]\(([^)]+\.png)\)")
_PICTURE_TEXT_BLOCK = re.compile(
    r"<!--\s*(Start|End)\s+of\s+picture\s+text\s*-->",
    re.IGNORECASE,
)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_NEWLINE_RE = re.compile(r"\s+")

MAX_CAPTION_LENGTH = 300


def _clean_caption(text: str) -> str:
    text = _HTML_TAG_RE.sub(" ", text)
    text = _NEWLINE_RE.sub(" ", text)
    text = text.strip()
    if len(text) > MAX_CAPTION_LENGTH:
        text = text[:MAX_CAPTION_LENGTH].rsplit(" ", 1)[0] + "..."
    return text

# ── cleaning ─────────────────────────────────────────────────────────────


def _strip_bibliography(md: str) -> str:
    lines = md.split("\n")
    ref_idx = None
    for i, line in enumerate(lines):
        if _REF_HEADERS.match(line.strip()):
            ref_idx = i
            break
    if ref_idx is not None:
        lines = lines[:ref_idx]
    return "\n".join(lines)


def _clean_markdown(md: str) -> str:
    md = _strip_bibliography(md)
    md = re.sub(r"(\w)-\n(\w)", r"\1\2", md)
    md = re.sub(r"\n{3,}", "\n\n", md)
    md = re.sub(r" +\n", "\n", md)
    return md.strip()


# ── language detection (non-English papers) ──────────────────────────────

# Unicode block ranges for scripts that indicate a non-English paper body.
_SCRIPT_RANGES = {
    "CJK": re.compile(r"[\u3400-\u4DBF\u4E00-\u9FFF\u3040-\u30FF\uAC00-\uD7AF]"),
    "Cyrillic": re.compile(r"[\u0400-\u04FF\u0500-\u052F]"),
    "Arabic": re.compile(r"[\u0600-\u06FF\u0750-\u077F]"),
    "Greek": re.compile(r"[\u0370-\u03FF\u1F00-\u1FFF]"),
    "Devanagari": re.compile(r"[\u0900-\u097F]"),
    "Hebrew": re.compile(r"[\u0590-\u05FF]"),
}

_ENGLISH_STOPWORDS = frozenset(
    "the and of to in a is for on that with as by this from are at be or an we "
    "was were but not have has their its it s our your between about which where "
    "when can using use used show shown fig table results".split()
)


def detect_language(text: str) -> str:
    """Heuristic language/script detection. Returns 'en' for English, a script
    name for non-Latin bodies, or 'unknown'. Standard-library only (no deps)."""
    if not text:
        return "unknown"
    sample = text[:12000]
    non_ws = len(re.sub(r"\s", "", sample))

    for script, pat in _SCRIPT_RANGES.items():
        if len(pat.findall(sample)) / max(1, non_ws) > 0.01:
            return script

    words = re.findall(r"[A-Za-z]+", sample.lower())
    if not words:
        return "unknown"
    stop = sum(1 for w in words if w in _ENGLISH_STOPWORDS)
    if stop / len(words) < 0.05:
        return "non-English (low stopword density)"
    return "en"


# ── tier 1: caption extraction ───────────────────────────────────────────


def _find_caption(md: str, img_filename: str, window: int = 5) -> str | None:
    """Look up to `window` lines before/after the image reference for a caption."""
    lines = md.split("\n")
    img_idx = None
    for i, line in enumerate(lines):
        if img_filename in line:
            img_idx = i
            break
    if img_idx is None:
        return None

    # search before (common: "Figure 1: ..." on line above the image)
    for i in range(max(0, img_idx - window), img_idx):
        stripped = lines[i].strip()
        if _PICTURE_TEXT_BLOCK.search(stripped):
            continue
        m = _CAPTION_RE.search(stripped)
        if m:
            return _clean_caption(m.group(1))
        if re.match(r"^(?:Fig(?:ure)?|Table)[\s.:;,-]*\d+", stripped, re.IGNORECASE):
            return _clean_caption(stripped)

    # search after
    for i in range(img_idx + 1, min(len(lines), img_idx + window + 1)):
        stripped = lines[i].strip()
        if _PICTURE_TEXT_BLOCK.search(stripped):
            continue
        m = _CAPTION_RE.search(stripped)
        if m:
            return _clean_caption(m.group(1))
        if re.match(r"^(?:Fig(?:ure)?|Table)[\s.:;,-]*\d+", stripped, re.IGNORECASE):
            return _clean_caption(stripped)

    return None


# ── tier 2: size-based heuristics ────────────────────────────────────────


_EQUATION_KEYWORDS = ["eq", "equation", "formula", "relation", "ident"]


def _image_label_by_size(image_path: str) -> str | None:
    """Use image dimensions to classify as equation or figure."""
    try:
        with Image.open(image_path) as img:
            w, h = img.size
    except Exception:
        return None

    name = Path(image_path).stem.lower()

    # small height → likely equation / inline math
    is_equation = h < 100 or (w < 300 and h < 150)
    is_equation = is_equation or any(kw in name for kw in _EQUATION_KEYWORDS)

    return "[Equation]" if is_equation else "[Figure]"


# ── image description orchestration ──────────────────────────────────────


def _find_img_ref(md: str, img_file: str):
    """Match an image markdown ref by basename, tolerating a leading relative path
    (e.g. `![alt](../../images/.../file.png)`). group(0)=full ref, group(1)=alt,
    group(2)=image path."""
    return re.search(r"!\[([^\]]*)\]\(([^)]*" + re.escape(img_file) + r")\)", md)


def _describe_images(md: str, image_dir: str, progress=None, vision_fn=None) -> str:
    """Apply tiered strategy: caption → size heuristics → vision model.

    `vision_fn` is an optional callable(image_path) -> str|None used as the tier-3
    vision provider. `progress` is an optional callback(current, total, img_file).
    """
    has_ocr = vision_fn is not None
    image_files = sorted(Path(image_dir).glob("*.png")) if Path(image_dir).exists() else []

    # First pass: gather which images need OCR (placeholder alt-text only).
    ocr_targets = []
    for img_path in image_files:
        img_file = img_path.name
        m = _find_img_ref(md, img_file)
        if not m:
            continue
        current_alt = m.group(1)
        is_placeholder = (
            not current_alt
            or current_alt.startswith("[")
            or current_alt.startswith("image_")
            or img_file in current_alt
        )
        if is_placeholder and has_ocr:
            ocr_targets.append(img_path)

    ocr_total = len(ocr_targets)
    ocr_done = 0

    for img_path in image_files:
        img_file = img_path.name

        # find the image reference (alt text may already be populated)
        m = _find_img_ref(md, img_file)
        if not m:
            continue
        current_alt = m.group(1)
        # Skip images that already carry a real caption (don't overwrite good text).
        if (current_alt and not current_alt.startswith("[")
                and not current_alt.startswith("image_") and img_file not in current_alt):
            continue

        desc = None

        # tier 1: caption from surrounding text
        desc = _find_caption(md, img_file)

        # tier 2: size-based heuristic
        if not desc:
            desc = _image_label_by_size(str(img_path))

        # tier 3: vision model (only for placeholder alt-text)
        if not desc and has_ocr:
            desc = vision_fn(str(img_path))
            ocr_done += 1
            if progress is not None:
                progress(ocr_done, ocr_total, img_file)

        if desc:
            new_ref = f"![{desc}]({m.group(2)})"
            md = md.replace(m.group(0), new_ref, 1)

    return md


# ── pipeline ─────────────────────────────────────────────────────────────


def _extract_fallback(pdf_path: str, image_out_dir: str) -> str | None:
    """Plain PyMuPDF text extraction (native text layer only, NO OCR).

    Used when pymupdf4llm fails — e.g. when a page has no text layer and
    Tesseract is unavailable. Recovers all born-digital text so a single
    scanned page never crashes the whole paper. Images are still exported.
    """
    try:
        import pymupdf as fitz  # PyMuPDF; same engine pymupdf4llm wraps
    except Exception:
        import fitz  # deprecated alias
    doc = fitz.open(str(pdf_path))
    try:
        if WRITE_IMAGES:
            os.makedirs(image_out_dir, exist_ok=True)
        pages = []
        for page in doc:
            pages.append(page.get_text("text"))
            # export images so the (optional) figure-description tier can use them
            if WRITE_IMAGES:
                for img in page.get_images(full=True):
                    try:
                        base = doc.extract_image(img[0])
                        ext = base.get("ext", "png")
                        name = f"page{page.number}_{img[0]}.{ext}"
                        with open(os.path.join(image_out_dir, name), "wb") as fh:
                            fh.write(base["image"])
                    except Exception:
                        continue
        return _clean_markdown("\n\n".join(pages))
    finally:
        doc.close()


def extract_paper(pdf_path: str, image_out_dir: str) -> tuple[str | None, str | None]:
    # Primary: pymupdf4llm (multi-column aware, image-aware). OCR is disabled:
    # Tesseract is not installed on this host, and arXiv PDFs are born-digital
    # with a native text layer. If a page has no text layer, we catch the failure
    # and fall back to plain PyMuPDF text extraction (native layer only) so a
    # scanned page never kills the whole paper. Figures get captions + labels.
    try:
        md_chunks = pymupdf4llm.to_markdown(
            str(pdf_path),
            page_chunks=True,
            write_images=WRITE_IMAGES,
            image_path=image_out_dir,
            use_ocr=False,
            force_ocr=False,
        )
        full_md = "\n\n".join(chunk["text"] for chunk in md_chunks)
    except Exception as e:
        try:
            full_md = _extract_fallback(str(pdf_path), image_out_dir)
        except Exception as e2:
            return None, f"pymupdf4llm failed: {e}; fallback failed: {e2}"
        if not full_md or len(full_md) < 50:
            return None, f"no native text layer (likely scanned); Tesseract OCR unavailable: {e}"

    # Rewrite image links to the path RELATIVE to this cleaned .md file, so the
    # markdown viewer can actually locate the PNGs. .md is at
    #   data/cleaned/{sub_cat}/{arxiv_id}.md
    # images are at
    #   data/images/{sub_cat}/{arxiv_id}/{basename}
    # so the relative link is ../../images/{sub_cat}/{arxiv_id}/{basename}.
    _p = Path(pdf_path)
    _sub = _p.parent.name
    _aid = _p.stem
    _rel = f"../../images/{_sub}/{_aid}"

    def _relink(m):
        alt, base = m.group(1), m.group(2)
        return f"![{alt}]({_rel}/{base})"

    full_md = re.sub(
        r"!\[([^\]]*)\]\([^)]*?([^/)]+\.png)\)",
        _relink,
        full_md,
    )

    cleaned = _clean_markdown(full_md)

    # apply image descriptions
    cleaned = _describe_images(cleaned, image_out_dir)

    if not cleaned or len(cleaned) < 50:
        return None, f"Output too short ({len(cleaned)} chars)"
    return cleaned, None


def _worker(pdf_image: tuple):
    """Top-level function for multiprocessing: parse one PDF (CPU-only, no vision)."""
    pdf_path, image_out_dir = pdf_image
    md, error = extract_paper(pdf_path, image_out_dir)
    p = Path(pdf_path)
    return p.stem, p.parent.name, md, error


def _resolve_targets(args: list[str]) -> list[Path]:
    if not args:
        return sorted(Path(PDF_DIR).rglob("*.pdf"))
    targets = []
    for a in args:
        p = Path(a)
        if p.is_file():
            targets.append(p)
        elif p.is_dir():
            targets.extend(sorted(p.rglob("*.pdf")))
        else:
            print(f"  WARNING: {a} not found, skipping")
    return targets


def main():
    import argparse
    ap = argparse.ArgumentParser(description="PDF to cleaned Markdown (Sub-Agent A)")
    ap.add_argument("paths", nargs="*", help="PDF files or dirs (default: all data/papers)")
    ap.add_argument("--workers", type=int, default=1,
                    help="CPU workers for parallel PDF parsing (default 1)")
    ap.add_argument("--no-images", action="store_true",
                    help="Skip extracting the PDF's embedded images (faster on "
                         "image-heavy papers; images are kept by default)")
    args = ap.parse_args()

    global WRITE_IMAGES
    WRITE_IMAGES = not args.no_images

    print("Image strategy: caption extraction → size heuristics ([Figure]/[Equation])"
          + ("  [images skipped]" if not WRITE_IMAGES else "  [images extracted]"))

    targets = _resolve_targets(args.paths)
    if not targets:
        print("No PDFs found")
        sys.exit(1)

    print(f"Targets: {len(targets)} PDFs")
    os.makedirs(CLEANED_DIR, exist_ok=True)

    # Load any prior manifest so re-runs MERGE instead of overwriting history
    # (previously skipped/failed papers were lost on each new run).
    if os.path.exists(MANIFEST_PATH):
        try:
            manifest = json.load(open(MANIFEST_PATH))
            if not isinstance(manifest, dict):
                manifest = {}
        except Exception:
            manifest = {}
    else:
        manifest = {}
    if not isinstance(manifest.get("papers"), list):
        manifest["papers"] = []
    if not isinstance(manifest.get("config"), dict):
        manifest["config"] = {}
    manifest["config"].update({"method": "pymupdf4llm"})
    existing = {(p.get("arxiv_id"), p.get("sub_cat")): p for p in manifest["papers"]}
    success = failed = skipped = 0

    def _fmt_clock(seconds: float) -> str:
        seconds = int(seconds)
        h, rem = divmod(seconds, 3600)
        m, s = divmod(rem, 60)
        if h:
            return f"{h:d}:{m:02d}:{s:02d}"
        return f"{m:02d}:{s:02d}"

    total = len(targets)
    outer = tqdm(total=total, desc="⌛ Extracting", unit="pdf",
                 bar_format="{desc} {bar} {n_fmt}/{total_fmt} [{elapsed}<{remaining}] {postfix}") if tqdm else None

    todo = []
    for pdf_path in targets:
        arxiv_id = pdf_path.stem
        sub_cat = pdf_path.parent.name
        key = (arxiv_id, sub_cat)
        out_path = Path(CLEANED_DIR) / sub_cat / f"{arxiv_id}.md"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if out_path.exists():
            skipped += 1
            if key not in existing:
                existing[key] = {
                    "arxiv_id": arxiv_id, "sub_cat": sub_cat, "status": "success",
                    "path": str(out_path),
                }
            if outer:
                outer.set_postfix_str("skipped")
                outer.update(1)
            continue
        todo.append((str(pdf_path), key, out_path,
                     str(Path(IMAGE_DIR) / sub_cat / arxiv_id)))

    def _finalize(arxiv_id, sub_cat, md, error, out_path, image_out_dir):
        nonlocal success, failed
        if error:
            entry = {"arxiv_id": arxiv_id, "sub_cat": sub_cat,
                     "status": "failed", "error": error}
            failed += 1
            print(f"  FAIL {arxiv_id}: {error}")
            return entry
        lang = detect_language(md)
        out_path.write_text(md, encoding="utf-8")
        entry = {
            "arxiv_id": arxiv_id, "sub_cat": sub_cat, "status": "success",
            "path": str(out_path), "char_count": len(md),
            "language": lang, "non_english": lang != "en",
        }
        success += 1
        lang_note = f"  lang={lang}" if lang != "en" else ""
        print(f"  OK   {arxiv_id} ({sub_cat}) — {len(md):>6} chars{lang_note}")
        return entry

    if args.workers > 1:
        # Plain fork Pool is fine here because the stderr-drain thread is disabled
        # for parallel runs (see top of module), avoiding fork-after-threads deadlock.
        from multiprocessing import Pool
        work = [(pdf_path, img_dir) for pdf_path, _k, _o, img_dir in todo]
        with Pool(args.workers) as pool:
            it = pool.imap_unordered(_worker, work)
            for _i, (arxiv_id, sub_cat, md, error) in enumerate(it):
                # find the matching todo entry by key
                key = (arxiv_id, sub_cat)
                rec = next(t for t in todo if t[1] == key)
                _, _k, out_path, img_dir = rec
                existing[key] = _finalize(arxiv_id, sub_cat, md, error, out_path, img_dir)
                if outer:
                    outer.set_postfix_str("done")
                    outer.update(1)
    else:
        for pdf_path, key, out_path, img_dir in todo:
            arxiv_id, sub_cat = key
            if outer:
                outer.set_description(f"⌛ {arxiv_id}")
                outer.set_postfix_str("parsing…")
                outer.refresh()
            md, error = extract_paper(pdf_path, img_dir)
            existing[key] = _finalize(arxiv_id, sub_cat, md, error, out_path, img_dir)
            if outer:
                outer.set_postfix_str("done")
                outer.update(1)

    if outer:
        outer.close()

    manifest["papers"] = list(existing.values())
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, default=str)

    print(f"\nDone: {success} OK, {failed} failed, {skipped} skipped")
    print(f"Manifest: {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
