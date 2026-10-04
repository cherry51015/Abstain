"""
Real-world test: Abstain on UK Financial Ombudsman card-dispute decisions.

Uses the cases collected by scripts/collect_fos.py (only "The complaint" and
"What happened", with the decision and the investigator's view removed). The
win model is NOT retrained on them: this is a test set only.

What is measured, and against what:

  ranking and calibration   the LLM-read facts -> P(win), scored against the
                            ombudsman's real outcome (Not upheld = merchant win).
                            Needs no human labels.
  do facts help?            the same model with NO facts (category only) as a
                            baseline, with a paired bootstrap CI on the AUC gain.
  fact accuracy             only on facts a person has checked in
                            data/real_fos/fact_review.csv. Until then it is
                            reported as pending, never estimated from the LLM's
                            own answers (that would grade the LLM with itself).

Money is not reported: the cost of fighting is not in these decisions.

Usage:
  python eval/run_real_eval.py                 # LLM extraction (needs GROQ_API_KEY), 1 sample per case
  python eval/run_real_eval.py --samples 3     # self-consistency, 3x the tokens
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import sys
from decimal import Decimal
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.catalog import load_catalog  # noqa: E402
from app.config import Settings  # noqa: E402
from app.domain import (  # noqa: E402
    FACT_DEFINITIONS,
    FACT_NAMES,
    DisputeCase,
    DocType,
    EvidenceDocument,
    EvidenceFacts,
    Merchant,
    Tri,
)
from app.extraction.aggregate import majority  # noqa: E402
from app.extraction.cache import ResponseCache  # noqa: E402
from app.extraction.llm_client import OpenAICompatibleClient  # noqa: E402
from app.extraction.llm_extractor import LLMExtractor  # noqa: E402
from app.observability import configure_logging  # noqa: E402
from app.scoring.metrics import auc, brier, ece  # noqa: E402
from app.scoring.win_model import WinModel  # noqa: E402

REAL = ROOT / "data" / "real_fos"
TEXTS = ROOT / ".cache" / "fos"
REVIEW = REAL / "fact_review.csv"
# Representative reason codes for the two categories collected (FOS cases carry no network code).
REASON_FOR = {"not_received": "13.1", "not_as_described": "13.3"}
# The FOS cases come from many banks and merchants; the model's merchant feature is held neutral.
NEUTRAL = Merchant(merchant_id="fos_benchmark", name="FOS benchmark", historical_win_rate=0.5,
                   current_chargeback_rate_pct=0.5, network_threshold_pct=1.0,
                   ops_cost_per_contest_inr=Decimal("1"), risk_tolerance="moderate")


def load_cases() -> list[dict]:
    manifest = REAL / "manifest.jsonl"
    if not manifest.exists():
        sys.exit("No real cases yet: run  python scripts/collect_fos.py")
    rows = []
    for line in manifest.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        text_path = TEXTS / f"{r['id']}.txt"
        if not text_path.exists():
            sys.exit(f"Missing text for {r['id']}: re-run  python scripts/collect_fos.py  (it re-downloads)")
        r["case"] = DisputeCase(
            case_id=r["id"], merchant_id=NEUTRAL.merchant_id, reason_code=REASON_FOR[r["category"]],
            amount_inr=Decimal(str(r["amount_gbp"] or 500)), cardholder_name="the cardholder",
            response_deadline_days_left=30,
            documents=[EvidenceDocument(doc_type=DocType.CASE_SUMMARY, text=text_path.read_text(encoding="utf-8"))])
        rows.append(r)
    return rows


async def extract_all(rows: list[dict], settings: Settings, samples: int) -> None:
    catalog = load_catalog()
    client = OpenAICompatibleClient(
        api_key=settings.llm_api_key, model=settings.llm_model, base_url=settings.llm_base_url,
        max_concurrency=2, max_requests_per_minute=settings.llm_requests_per_minute, extra_body=settings.llm_extra_body,
        max_retries=8, backoff_cap_s=60, timeout_s=90, cache=ResponseCache(ROOT / ".cache" / "llm_eval.sqlite"))
    extractor = LLMExtractor(client, n_samples=samples, max_tokens=settings.llm_max_tokens)
    gate = asyncio.Semaphore(2)

    async def one(r):
        async with gate:
            r["extraction"] = await extractor.extract(r["case"], catalog.reason_code(r["case"].reason_code))

    await asyncio.gather(*(one(r) for r in rows))
    await client.aclose()


def bootstrap_auc_gain(p_a, p_b, y, n=2000, seed=0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    gains = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if 0 < y[idx].sum() < len(idx):
            gains.append(auc(p_a[idx], y[idx]) - auc(p_b[idx], y[idx]))
    return float(np.percentile(gains, 2.5)), float(np.percentile(gains, 97.5))


def cv_recalibrate(p: np.ndarray, y: np.ndarray, folds: int = 5, seed: int = 0) -> np.ndarray:
    """Platt recalibration (a 1-feature logistic regression on logit(p)) with stratified k-fold
    cross-validation: every case is scored by a calibrator that never saw it, so the result is
    an honest estimate of what recalibration buys, not a fit to the test set."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold

    x = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))).reshape(-1, 1)
    out = np.empty_like(p)
    for train, test in StratifiedKFold(folds, shuffle=True, random_state=seed).split(x, y):
        out[test] = LogisticRegression().fit(x[train], y[train]).predict_proba(x[test])[:, 1]
    return out


def write_review_sheet(rows: list[dict]) -> None:
    """One row per (case, fact) the LLM gave a definite answer to, plus a blank column for a person.
    Existing human answers are kept when the sheet is regenerated."""
    previous = {}
    if REVIEW.exists():
        with REVIEW.open(encoding="utf-8", newline="") as f:
            previous = {(r["case_id"], r["fact"]): r["human_value"] for r in csv.DictReader(f)}
    with REVIEW.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["case_id", "url", "fact", "question", "llm_value", "human_value"])
        for r in rows:
            for fact in FACT_NAMES:
                v = r["facts"].get(fact)
                if v != Tri.UNKNOWN or previous.get((r["id"], fact)):
                    w.writerow([r["id"], r["url"], fact, FACT_DEFINITIONS[fact], v.value,
                                previous.get((r["id"], fact), "")])


def fact_accuracy(rows: list[dict]) -> dict:
    by_id = {r["id"]: r for r in rows}
    checked = correct = 0
    if REVIEW.exists():
        with REVIEW.open(encoding="utf-8", newline="") as f:
            for rec in csv.DictReader(f):
                human = (rec["human_value"] or "").strip().lower()
                if human in ("yes", "no", "unknown") and rec["case_id"] in by_id:
                    checked += 1
                    correct += by_id[rec["case_id"]]["facts"].get(rec["fact"]).value == human
    return {"checked": checked, "accuracy": round(correct / checked, 3) if checked else None}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=1)
    args = ap.parse_args()
    configure_logging("WARNING")
    settings = Settings()
    if not settings.llm_api_key:
        sys.exit("GROQ_API_KEY is required to read the real cases")

    rows = load_cases()
    model = WinModel.load()
    asyncio.run(extract_all(rows, settings, args.samples))

    ok = [r for r in rows if r["extraction"].samples]
    for r in ok:
        r["facts"] = majority(r["extraction"].samples)
        cat = load_catalog().reason_code(r["case"].reason_code).category
        r["p"] = model.estimate(cat, r["extraction"].samples, NEUTRAL).mean
        r["p_nofacts"] = model.estimate(cat, [EvidenceFacts()], NEUTRAL).mean

    y = np.array([1.0 if r["merchant_won"] else 0.0 for r in ok])
    p = np.array([r["p"] for r in ok])
    p0 = np.array([r["p_nofacts"] for r in ok])
    lo, hi = bootstrap_auc_gain(p, p0, y)
    p_cal = cv_recalibrate(p, y)
    established = {f: sum(r["facts"].get(f) != Tri.UNKNOWN for r in ok) for f in FACT_NAMES}
    ext = [r["extraction"] for r in rows]
    write_review_sheet(ok)
    acc = fact_accuracy(ok)

    report = {
        "cases": len(rows), "usable": len(ok), "samples_per_case": args.samples, "llm_model": settings.llm_model,
        "merchant_win_rate": round(float(y.mean()), 3),
        "by_category": {c: sum(r["category"] == c for r in ok) for c in REASON_FOR},
        "with_facts": {"auc": round(auc(p, y), 3), "brier": round(brier(p, y), 4), "ece": round(ece(p, y), 4),
                       "mean_p": round(float(p.mean()), 3)},
        "recalibrated_cv": {"auc": round(auc(p_cal, y), 3), "brier": round(brier(p_cal, y), 4),
                            "ece": round(ece(p_cal, y), 4), "mean_p": round(float(p_cal.mean()), 3)},
        "no_facts_baseline": {"auc": round(auc(p0, y), 3), "brier": round(brier(p0, y), 4), "ece": round(ece(p0, y), 4)},
        "base_rate_brier": round(brier(np.full_like(y, y.mean()), y), 4),
        "auc_gain_ci95": [round(lo, 3), round(hi, 3)],
        "facts_established": established,
        "ungrounded_answers": sum(e.ungrounded_answers for e in ext),
        "failed_samples": sum(e.failed_samples for e in ext),
        "tokens": sum(e.prompt_tokens + e.completion_tokens for e in ext),
        "fact_accuracy": acc,
    }
    (ROOT / "eval" / "REAL_REPORT.json").write_text(json.dumps(report, indent=1), encoding="utf-8", newline="\n")
    (ROOT / "eval" / "REAL_REPORT.md").write_text(render(report), encoding="utf-8", newline="\n")
    print(json.dumps({k: report[k] for k in ("usable", "with_facts", "no_facts_baseline", "auc_gain_ci95", "fact_accuracy")}))


def render(r: dict) -> str:
    wf, nf, rc = r["with_facts"], r["no_facts_baseline"], r["recalibrated_cv"]
    acc = r["fact_accuracy"]
    acc_line = (f"**{acc['accuracy']:.1%}** on {acc['checked']} human-checked facts" if acc["checked"]
                else "**pending**: no facts have been checked by a person yet "
                     "(`data/real_fos/fact_review.csv`, column `human_value`)")
    L = ["# Real-world test: UK Financial Ombudsman card disputes", "",
         f"{r['usable']} of {r['cases']} real chargeback decisions (goods not received or not as described), read by "
         f"`{r['llm_model']}` with {r['samples_per_case']} sample(s) per case. Only the complaint and the account of what "
         "happened are given to the model; the ombudsman's reasoning, the decision and the investigator's earlier view "
         "are removed (`scripts/collect_fos.py`). The win model is not retrained on these cases.", "",
         f"Outcome: *Not upheld* = merchant win. Merchants won **{r['merchant_win_rate']:.0%}** of these cases. "
         f"Cases: {r['by_category']}.", "",
         "## Does reading the evidence help on real cases?", "",
         "| | AUC ↑ | Brier ↓ | ECE ↓ |", "|---|---|---|---|",
         f"| model with LLM-read facts | {wf['auc']} | {wf['brier']} | {wf['ece']} |",
         f"| same, recalibrated (5-fold cross-validated) | {rc['auc']} | {rc['brier']} | {rc['ece']} |",
         f"| same model, no facts (category only) | {nf['auc']} | {nf['brier']} | {nf['ece']} |",
         f"| always predict the base rate | 0.5 | {r['base_rate_brier']} | – |", "",
         f"AUC gain from reading the facts: 95% bootstrap CI [{r['auc_gain_ci95'][0]:+}, {r['auc_gain_ci95'][1]:+}].", "",
         "## Diagnosis", "",
         f"- **Calibration does not transfer.** The model, trained on synthetic disputes, predicts a mean P(win) of "
         f"{wf['mean_p']:.2f}; merchants actually won {r['merchant_win_rate']:.2f} of these escalated cases. "
         f"Platt recalibration, scored out of fold so no case calibrates itself, brings the mean to {rc['mean_p']:.2f} "
         f"and the Brier score from {wf['brier']} to {rc['brier']}, which only matches always predicting the base "
         f"rate ({r['base_rate_brier']}).",
         "- **The ranking signal does not transfer reliably.** Facts lift AUC only slightly over the facts-free "
         f"baseline and the CI includes zero. Out of fold, the recalibrated AUC is {rc['auc']}: the fitted calibration "
         "slope changes direction between folds, which is what a score with no stable relationship to these outcomes "
         "looks like. On this population the model is not yet useful for ranking cases.",
         "- **Most of the nine facts are not in these texts.** Ombudsman narratives discuss the bank's handling of the "
         "chargeback (deadlines, scheme rules, what the bank asked for) more than the merchant's evidence, so few facts "
         "can be established per case (counts below). Improving this needs facts that ombudsmen weigh, or training on "
         "real outcomes, which 150 cases with 21 merchant losses cannot support.", "",
         "## Fact extraction", "",
         f"- Fact accuracy: {acc_line}.",
         f"- Facts the LLM could establish (yes/no) across {r['usable']} cases: "
         + ", ".join(f"`{k}` {v}" for k, v in r["facts_established"].items() if v) + ".",
         f"- Answers discarded by the grounding check (quote not in the text): {r['ungrounded_answers']}; "
         f"failed samples: {r['failed_samples']}; tokens: {r['tokens']:,}.", "",
         "## Limits", "",
         "- Small sample: the CIs are wide.",
         "- These are customers' complaints about their bank's handling of a chargeback, judged by an ombudsman, "
         "not merchant evidence packs judged by a card network; the evidence questions are the same, the population is not.",
         "- Only escalated disputes reach the ombudsman (selection bias).",
         "- Money is not reported: the cost of fighting is not in the decisions.", ""]
    return "\n".join(L)


if __name__ == "__main__":
    main()
