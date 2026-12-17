import csv
import os
import re
import time

import requests
from tqdm import tqdm

CSV_PATH = "data/arxiv_physics.csv"
PDF_DIR = "data/papers"
REQUEST_DELAY = 3  # seconds between requests to be polite to arXiv

def extract_arxiv_id(link: str) -> str | None:
    match = re.search(r"arxiv\.org/abs/(\d+\.\d+v\d+)", link)
    return match.group(1) if match else None

def download_pdf(arxiv_id: str, save_path: str) -> bool:
    pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
    try:
        resp = requests.get(pdf_url, timeout=60, headers={
            "User-Agent": "nlp-phys-research/1.0 (educational; contact@example.com)"
        })
        if resp.status_code == 200:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            with open(save_path, "wb") as f:
                f.write(resp.content)
            return True
        else:
            print(f"  HTTP {resp.status_code} for {arxiv_id}")
            return False
    except Exception as e:
        print(f"  Error downloading {arxiv_id}: {e}")
        return False

def main():
    os.makedirs(PDF_DIR, exist_ok=True)

    with open(CSV_PATH, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    print(f"Total papers in CSV: {len(rows)}")

    sub_cat_counts: dict[str, int] = {}
    for row in rows:
        sub_cat_counts[row["sub_cat"]] = sub_cat_counts.get(row["sub_cat"], 0) + 1

    print("Papers per sub_cat:")
    for sub, count in sorted(sub_cat_counts.items()):
        print(f"  {sub}: {count}")

    print("\nStarting downloads...")
    success = 0
    failed = 0
    skipped = 0

    for row in tqdm(rows, desc="Downloading PDFs"):
        sub_cat = row["sub_cat"]
        link = row["link"]
        arxiv_id = extract_arxiv_id(link)

        if not arxiv_id:
            print(f"  Could not parse arxiv ID from: {link}")
            failed += 1
            continue

        save_path = os.path.join(PDF_DIR, sub_cat, f"{arxiv_id}.pdf")
        if os.path.exists(save_path):
            skipped += 1
            continue

        ok = download_pdf(arxiv_id, save_path)
        if ok:
            success += 1
        else:
            failed += 1

        time.sleep(REQUEST_DELAY)

    print("\nDone!")
    print(f"  Downloaded: {success}")
    print(f"  Skipped (already exist): {skipped}")
    print(f"  Failed: {failed}")


if __name__ == "__main__":
    main()
