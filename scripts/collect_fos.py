"""
Collect a sample of real, adjudicated card-dispute cases from the UK Financial
Ombudsman Service (FOS) published decisions, as a real-world test set.

Each FOS final decision has four sections:

  The complaint                -> kept
  What happened                -> kept, up to the investigator's view
  What I've decided - and why  -> dropped: the ombudsman's reasoning
  My final decision            -> dropped: the outcome itself

Two kinds of label leakage are removed so the model cannot read the answer:
the decision and its reasoning, and the investigator's earlier view (which
the final decision usually follows), including any provisional decision.

Only cases that mention a chargeback on a card and are about goods or
services not received or not as described are kept; those are the dispute
types whose evidence (delivery, receipt, item, refund offer) the decisions
actually discuss.

Labels: "Upheld" means the customer's complaint succeeded, which for the
merchant side Abstain models is a LOSS; "Not upheld" is a merchant WIN.

Outputs:
  data/real_fos/manifest.jsonl   committed: id, url, date, business, outcome, category, amount
  .cache/fos/<id>.txt            not committed: the kept text, re-downloadable from the url

Polite by design: one request at a time with a delay, a descriptive User-Agent,
and every downloaded decision cached so nothing is fetched twice.

Usage: python scripts/collect_fos.py [--target 150] [--max-pages 80] [--delay 1.5]
"""
from __future__ import annotations

import argparse
import io
import json
import re
import sys
import time
from pathlib import Path

import httpx
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "data" / "real_fos"
TEXT_DIR = ROOT / ".cache" / "fos"
BASE = "https://www.financial-ombudsman.org.uk/"
SEARCH = BASE + "businesses/resolving-complaint/ombudsman-decisions/search"
UA = "Mozilla/5.0 (compatible; abstain-research-eval; non-commercial evaluation)"

_RESULT = re.compile(
    r'href="(decision/(DRN-\d+)\.pdf)".*?<em>([^<]+)</em>.*?separator"></span>\s*([^<]+?)\s*'
    r'<span class="search-result__separator"></span>\s*(Upheld|Not upheld)', re.S)
_DECIDED = re.compile(r"What I(?:'|’)ve decided|My provisional decision|What I said in my provisional", re.I)
# \s+ rather than a space: PDF text often breaks "An / investigator" across lines.
_INVESTIGATOR = re.compile(r"(?:One\s+of\s+our|Our|An|The)\s+investigators?\b|passed\s+to\s+(?:me|an\s+ombudsman)|"
                           r"provisional\s+decision", re.I)
_LEAK_GUARD = re.compile(r"investigator|ombudsman\s+(?:decided|upheld)|I\s+uphold|my\s+final\s+decision", re.I)
_NOT_RECEIVED = re.compile(r"not received|never received|didn'?t receive|did not receive|non[- ]receipt|"
                           r"never arrived|didn'?t arrive|did not arrive|wasn'?t delivered|not delivered|"
                           r"never (?:delivered|turned up)", re.I)
_NOT_AS_DESCRIBED = re.compile(r"not as described|faulty|defective|damaged|counterfeit|fake|"
                               r"not what (?:was|they|he|she) ordered|misrepresent|poor quality", re.I)
_AMOUNT = re.compile(r"£\s?([\d,]+(?:\.\d{2})?)")


def clean(text: str) -> str:
    """pypdf renders the PDF's curly quotes and dashes as U+FFFD; restore plain ASCII."""
    text = text.replace("�", "'").replace("’", "'").replace("‘", "'")
    text = re.sub(r"[ \t]+\n", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def facts_section(full: str) -> str | None:
    """'The complaint' + 'What happened', stopping before any decision or investigator view."""
    start = full.find("The complaint")
    end_match = _DECIDED.search(full)
    if start < 0 or not end_match:
        return None
    kept = full[start:end_match.start()]
    inv = _INVESTIGATOR.search(kept)
    if inv:  # cut at the start of the paragraph that introduces the investigator's view
        cut = kept.rfind("\n", 0, inv.start())
        kept = kept[: cut if cut > 0 else inv.start()]
    kept = kept.strip()
    return None if _LEAK_GUARD.search(kept) else kept   # fail safe: never keep a text that may leak


def categorise(text: str) -> str | None:
    lower = text.lower()
    if "chargeback" not in lower or "card" not in lower:
        return None
    nr, nad = bool(_NOT_RECEIVED.search(text)), bool(_NOT_AS_DESCRIBED.search(text))
    if nr and not nad:
        return "not_received"
    if nad and not nr:
        return "not_as_described"
    return None  # both or neither: ambiguous, skip rather than guess


def first_amount(text: str) -> float | None:
    m = _AMOUNT.search(text)
    return float(m.group(1).replace(",", "")) if m else None


def search_page(client: httpx.Client, start: int) -> list[dict]:
    r = client.get(SEARCH, params={"Keyword": "chargeback", "Sort": "date", "Start": start})
    r.raise_for_status()
    return [{"id": m.group(2), "url": BASE + m.group(1), "date": m.group(3).strip(),
             "business": " ".join(m.group(4).split()), "outcome": m.group(5)}
            for m in _RESULT.finditer(r.text)]


def fetch_text(client: httpx.Client, item: dict) -> str:
    path = TEXT_DIR / f"{item['id']}.full.txt"
    if path.exists():
        return path.read_text(encoding="utf-8")
    r = client.get(item["url"])
    r.raise_for_status()
    text = clean("\n".join(page.extract_text() or "" for page in PdfReader(io.BytesIO(r.content)).pages))
    path.write_text(text, encoding="utf-8")
    return text


def save(path: Path, kept: dict) -> list[dict]:
    rows = sorted(kept.values(), key=lambda r: r["id"])
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8", newline="\n")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=150)
    ap.add_argument("--max-pages", type=int, default=80)
    ap.add_argument("--delay", type=float, default=1.5)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TEXT_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = OUT_DIR / "manifest.jsonl"
    kept = {json.loads(line)["id"]: json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines()} \
        if manifest_path.exists() else {}
    seen = skipped = 0

    with httpx.Client(headers={"User-Agent": UA}, timeout=60, follow_redirects=True) as client:
        for page in range(args.max_pages):
            if len(kept) >= args.target:
                break
            items = search_page(client, page * 10)
            time.sleep(args.delay)
            if not items:
                break
            for item in items:
                if item["id"] in kept or len(kept) >= args.target:
                    continue
                seen += 1
                cached = (TEXT_DIR / f"{item['id']}.full.txt").exists()
                try:
                    full = fetch_text(client, item)
                except (httpx.HTTPError, ValueError) as exc:
                    print(f"skip {item['id']}: {exc}", file=sys.stderr)
                    continue
                finally:
                    if not cached:
                        time.sleep(args.delay)   # pause only after a real request, not a cache read
                section = facts_section(full)
                category = categorise(section) if section else None
                if not section or not category or len(section) < 300:
                    skipped += 1
                    continue
                (TEXT_DIR / f"{item['id']}.txt").write_text(section[:7900], encoding="utf-8")
                kept[item["id"]] = {**item, "category": category, "amount_gbp": first_amount(section),
                                    "merchant_won": item["outcome"] == "Not upheld", "chars": len(section)}
            save(manifest_path, kept)   # checkpoint every page: a stopped run resumes without losing work
            print(f"page {page + 1}: kept {len(kept)}/{args.target} (seen {seen}, skipped {skipped})", flush=True)

    rows = save(manifest_path, kept)
    won = sum(r["merchant_won"] for r in rows)
    print(f"wrote {manifest_path.relative_to(ROOT)}: {len(rows)} cases, merchant won {won}, lost {len(rows) - won}")


if __name__ == "__main__":
    main()
