# Real-world test: UK Financial Ombudsman card disputes

150 of 150 real chargeback decisions (goods not received or not as described), read by `qwen/qwen3.8-27b` with 1 sample(s) per case. Only the complaint and the account of what happened are given to the model; the ombudsman's reasoning, the decision and the investigator's earlier view are removed (`scripts/collect_fos.py`). The win model is not retrained on these cases.

Outcome: *Not upheld* = merchant win. Merchants won **86%** of these cases. Cases: {'not_received': 51, 'not_as_described': 99}.

## Does reading the evidence help on real cases?

| | AUC ↑ | Brier ↓ | ECE ↓ |
|---|---|---|---|
| model with LLM-read facts | 0.549 | 0.461 | 0.5824 |
| same, recalibrated (5-fold cross-validated) | 0.408 | 0.1206 | 0.0098 |
| same model, no facts (category only) | 0.504 | 0.4592 | 0.5803 |
| always predict the base rate | 0.5 | 0.1204 | – |

AUC gain from reading the facts: 95% bootstrap CI [-0.083, +0.177].

## Diagnosis

- **Calibration does not transfer.** The model, trained on synthetic disputes, predicts a mean P(win) of 0.29; merchants actually won 0.86 of these escalated cases. Platt recalibration, scored out of fold so no case calibrates itself, brings the mean to 0.86 and the Brier score from 0.461 to 0.1206, which only matches always predicting the base rate (0.1204).
- **The ranking signal does not transfer reliably.** Facts lift AUC only slightly over the facts-free baseline and the CI includes zero. Out of fold, the recalibrated AUC is 0.408: the fitted calibration slope changes direction between folds, which is what a score with no stable relationship to these outcomes looks like. On this population the model is not yet useful for ranking cases.
- **Most of the nine facts are not in these texts.** Ombudsman narratives discuss the bank's handling of the chargeback (deadlines, scheme rules, what the bank asked for) more than the merchant's evidence, so few facts can be established per case (counts below). Improving this needs facts that ombudsmen weigh, or training on real outcomes, which 150 cases with 21 merchant losses cannot support.

## Fact extraction

- Fact accuracy: **pending**: no facts have been checked by a person yet (`data/real_fos/fact_review.csv`, column `human_value`).
- Facts the LLM could establish (yes/no) across 150 cases: `delivery_confirmed` 12, `signed_by_cardholder` 10, `customer_acknowledged_receipt` 27, `item_matches_description` 7, `return_or_refund_offered` 35, `ip_consistent_with_cardholder` 1, `amount_matches_agreement` 8.
- Answers discarded by the grounding check (quote not in the text): 5; failed samples: 0; tokens: 0.

## Limits

- Small sample: the CIs are wide.
- These are customers' complaints about their bank's handling of a chargeback, judged by an ombudsman, not merchant evidence packs judged by a card network; the evidence questions are the same, the population is not.
- Only escalated disputes reach the ombudsman (selection bias).
- Money is not reported: the cost of fighting is not in the decisions.
