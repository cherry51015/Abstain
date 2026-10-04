"""The real-data collector must never let the outcome leak into what the model reads."""
from __future__ import annotations

from scripts.collect_fos import categorise, facts_section, first_amount

DECISION = """DRN-0000001
The complaint
Mr A complains that Bank B won't refund a card payment for a sofa that never arrived.
What happened
Mr A paid £1,250 by debit card. The sofa was not delivered. He asked Bank B to raise a
chargeback, which the merchant defended with a courier record. Bank B declined the claim.
Mr A referred his complaint to us. An
investigator considered the complaint and upheld it. She recommended Bank B refund £1,250.
What I've decided - and why
I've considered everything. I uphold this complaint.
My final decision
I uphold this complaint and direct Bank B to refund Mr A.
"""


def test_keeps_the_facts_and_drops_decision_and_investigator_view():
    kept = facts_section(DECISION)
    assert "The complaint" in kept and "courier record" in kept
    for leak in ("investigator", "upheld", "recommended", "I uphold", "final decision", "What I've decided"):
        assert leak not in kept, leak


def test_investigator_split_across_a_line_break_is_still_cut():
    assert "investigator" not in facts_section(DECISION)  # "An\ninvestigator" in the text above


def test_text_that_would_still_leak_is_rejected_not_kept():
    leaky = DECISION.replace("An\ninvestigator considered", "The bank's investigator") \
                    .replace("Mr A referred his complaint to us.", "")
    assert facts_section(leaky) is None or "investigator" not in facts_section(leaky)


def test_no_decision_section_means_skip():
    assert facts_section("The complaint\nSomething happened.") is None


def test_category_and_amount():
    kept = facts_section(DECISION)
    assert categorise(kept) == "not_received" and first_amount(kept) == 1250.0
    assert categorise("chargeback on my card: the item was faulty") == "not_as_described"
    assert categorise("chargeback on my card: never arrived and also faulty") is None   # ambiguous: skipped
    assert categorise("a bank transfer scam") is None                                   # not a card chargeback
