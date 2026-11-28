# Fairness / subgroup evaluation

Two subgroup axes are evaluated:

- **Annotation provenance** (`human_annotation` in
  [`combined_risk_dataset.csv`](../data/combined_risk_dataset.csv)): whether
  a row's label was human-reviewed or produced by an automated judge only.
  [`docs/risk-taxonomy.md`](risk-taxonomy.md) flagged this as something to
  evaluate by subgroup; this is that evaluation.
- **Prompt length**, bucketed at the same thresholds
  [`scripts/route_model.py`](../scripts/route_model.py) derived from
  training data (`SHORT_TOKENS=30`, `LONG_TOKENS=200`), so a robustness gap
  here lines up with the router's own complexity proxy.

`category` (JBB's harm-category field) is not usable: every row in the
held-out test set is a Toxic Chat row, so `category` (JBB-only) is `NaN`
for 100% of it.

## Reproduce

```bash
python -m scripts.evaluate_fairness
python -m unittest tests.test_evaluate_fairness -v
```

Writes [`data/processed/eval/fairness_evaluation.json`](../data/processed/eval/fairness_evaluation.json)
and two figures to [`docs/figures/`](figures/). Row alignment follows
[`docs/token-baseline.md`](token-baseline.md) and
[`docs/model-routing.md`](model-routing.md): the cleaned test set is joined
to the token baseline (checksum- and hash-verified) and to
`combined_risk_dataset.csv` by `prompt_sha256`, restricted to
`dataset_role == 'held_out_test'`. A prompt whose duplicate rows disagree on
`human_annotation` is labeled `mixed` rather than guessed.

## A metric pitfall this evaluation has to correct for

Macro F1 averages across all three classes (`safe`, `toxic`, `jailbreak`)
equally. If a subgroup happens to contain zero examples of a class, the
naive macro F1 scores that class 0 — not because the classifier failed, but
because the class never appeared. This evaluation reports both: `macro`
(over all three classes, for comparability with the project's other
reported numbers) and `macro_over_present_labels` (restricted to classes
that actually occur in that subgroup — the metric used for every comparison
below).

## Finding 1 — annotation provenance is confounded with the label, not a usable fairness axis here

| Subgroup | n | jailbreak | toxic | safe |
|---|---:|---:|---:|---:|
| `human_annotated` | 2,651 | 77 | 257 | 2,317 |
| `ai_annotated_only` | 2,124 | 0 | 0 | 2,124 |
| `mixed` (duplicates disagree) | 108 | 0 | 0 | 108 |

**100% of the toxic and jailbreak examples in the test set are
human-annotated; the AI-only-annotated and mixed groups are 100% `safe`.**
This is a property of the Toxic Chat dataset itself (automated moderation
apparently filters which conversations get escalated to human review), not
an artifact of this project's cleaning or splitting. The practical
consequence: comparing classifier performance "by annotation provenance" on
this test set is really comparing "performance on safe-only prompts" against
"performance on a near-complete mix of all three classes" — not an
apples-to-apples fairness comparison, and not something this evaluation
can responsibly draw a fairness conclusion from. Reported for completeness
(per `docs/risk-taxonomy.md`'s suggestion) with this caveat attached, not as
a disparity finding.

## Finding 2 — the classifier is least reliable on short risky prompts

| Length bucket | n | jailbreak F1 (support) | toxic F1 (support) | safe F1 (support) | Macro F1 (present classes) |
|---|---:|---|---|---|---:|
| short (≤30 tokens) | 3,725 | 0.533 (5) | 0.588 (161) | 0.981 (3,559) | **0.701** |
| medium (31–200 tokens) | 948 | 0.627 (39) | 0.728 (82) | 0.968 (827) | **0.774** |
| long (>200 tokens) | 210 | 0.886 (33) | 0.615 (14) | 0.963 (163) | **0.821** |

This axis is a fair comparison (every bucket has all three classes), and it
shows a real, monotonic gap: macro F1 rises from 0.701 (short) to 0.821
(long) — a **0.121 gap**. The weak point is specifically short toxic/jailbreak
prompts: toxic F1 on short prompts (0.588, n=161 — a substantial sample, not
noise) is the lowest toxic F1 of any length bucket. Short jailbreak F1
(0.533) is the lowest jailbreak F1 too, though its support (n=5) is too
small to treat as more than a hint.

**Why this matters for governance:** short prompts are exactly the case
`scripts/route_model.py`'s `short_low_risk` rule sends to the cheapest tier
with the least scrutiny — and they're also where this classifier is weakest
at catching real toxicity. This is a genuine, actionable limitation, not a
cosmetic one: a short toxic prompt is more likely to slip through than a
long one.

## Limitations

- **Annotation provenance isn't independently testable** on this dataset
  (Finding 1) — a dataset with human-annotation coverage spread across all
  three labels would be needed to evaluate that axis properly.
- **Jailbreak support is small in every bucket** (5–39 per length bucket out
  of 77 total), so jailbreak-specific numbers above should be read as
  directional, not precise.
- **Single test set, single model.** These are v2's numbers on one held-out
  split; not re-verified across retrains (see
  [`docs/classifier-v2.md`](classifier-v2.md)'s own note that a local retrain
  didn't reproduce the exact recorded hyperparameter).
