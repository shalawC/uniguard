# RAID subset: Unicode attacks vs. GPT-2 detectors

> This 2,000-text subset is the evaluation behind the manuscript up to v6. The v7
> manuscript uses `experiments/raid_v2` instead: 8,000 texts across all 11
> generators, eight detectors and a disjoint calibration split. The results below
> are kept for reproducibility.

## Data

`raid_subset.jsonl` holds 2,000 rows from the RAID training split (Dugan et al.,
ACL 2024; MIT license), fetched with `fetch_subset.py` through the Hugging Face
dataset viewer API (seed 0) instead of downloading the 11.8 GB CSV.

- **Sources:** 250 clean machine-generated and 250 clean human-written texts,
  sampled at random positions.
- **Attacked versions:** each source's `homoglyph` and `zero_width_space`
  versions, plus `whitespace` (extra ASCII spaces) as a non-Unicode control.
  Every attacked row is paired with its clean original through `source_id`.
- **Coverage:** machine texts come from 10 of RAID's 11 generators (gpt2, gpt3,
  gpt4, cohere, cohere-chat, mistral, mistral-chat, mpt, mpt-chat, llama-chat;
  no chatgpt in this sample).
- **Limitation:** the dataset viewer has only converted part of the training
  split, which covers 3 of RAID's 8 domains (books, abstracts, news).

## What RAID's Unicode attacks do

- **`zero_width_space`** inserts U+200B after every character, doubling the
  length.
- **`homoglyph`** replaces about a third of the characters with Cyrillic (and
  occasionally Greek) look-alikes: е, а, і, о, с, р, ӏ, ѕ, у, ԁ. Some words end
  up mostly or entirely Cyrillic, which defeated the first, word-by-word
  version of the sanitizer. Folding now uses document-level evidence (see
  `confusables.homoglyph_folds`).
- **`whitespace`** adds plain double spaces between words. That isn't Unicode,
  so it serves as a control.

## Scanner and sanitizer (`scanner.csv`, `restoration.json`)

| | homoglyph | zero_width_space | whitespace (control) | clean |
|---|---|---|---|---|
| Scanner flags text (risk ≥ medium) | 100% | 100% | 0% | 0% |
| Scanner AUROC vs. clean | 1.00 | 1.00 | 0.50 | - |
| `minimal` restores exact original | 0 / 500 | 500 / 500 | 0 / 500 | 0 of 500 changed |
| `standard` restores exact original | **500 / 500** | **500 / 500** | 0 / 500 | 0 of 500 changed |
| `aggressive` restores exact original | 494 / 500 | 494 / 500 | 0 / 500 | 6 of 500 changed |

`aggressive` "fails" exactly where it also alters the clean original (NFKC and
space normalization), which is its collateral cost.

Two sanitizer weaknesses surfaced on this data and are fixed, with regression
tests:

1. **Whole or mostly replaced words.** Look-alikes are now folded toward the
   document's base script when the document shows attack evidence: at least 3
   letters of another script inside mixed words, ≥95% of them look-alikes.
   Genuine foreign words, which contain letters with no look-alike, are kept
   even inside an attacked document.
2. **Padding breaks context.** One text ended in ☮️ (U+262E U+FE0F) with a
   zero-width space inserted between the two, so the variation selector lost
   its emoji context and was stripped. Context rules now look past padding
   characters.

## Detectors

Run: `python experiments/raid_subset/run_detectors.py --device cuda --bootstrap 1000`
(GPT-2 124M on a GTX 1650 Ti, float32, 512-token cap; one forward pass per
distinct text feeds all four detectors; 2,012 distinct texts in 698 s). Per-row
results are in `results_gpt2_*.csv`.

Supervised classifier:
`python experiments/raid_subset/run_detectors.py --classifier openai-community/roberta-base-openai-detector --device cuda --bootstrap 1000`
(OpenAI's RoBERTa-base GPT-2 output detector, MIT license, score = P("Fake");
195 s). Results are in `results_openai-community_roberta-base-openai-detector.csv`.

### AUROC (95% bootstrap CI ≈ ±0.05)

| Detector | Clean | Homoglyph, raw | Zero-width, raw | Whitespace (control), raw | Homoglyph or zero-width after `standard` |
|---|---|---|---|---|---|
| `loglik` | 0.78 | 0.56 | 0.53 | 0.74 | 0.78 |
| `logrank` | 0.78 | 0.57 | 0.52 | 0.75 | 0.78 |
| `entropy` | 0.69 | 0.52 | 0.47 | 0.72 | 0.69 |
| `fast-detectgpt` | 0.77 | 0.56 | 0.60 | 0.64 | 0.77 |
| RoBERTa classifier (supervised) | **0.84** | 0.55 | 0.52 | 0.82 | 0.84 |

### At a deployed threshold (1% FPR on clean human text), raw attacked text

TPR / FPR / paired evasion. Evasion is the share of machine texts detected when
clean but missed after the attack.

| Detector | Clean TPR | Homoglyph | Zero-width | Whitespace (control) |
|---|---|---|---|---|
| `loglik` | 0.46 | 0.06 / 0.01 / **0.90** | 1.00 / **1.00** / 0.00 | 0.15 / 0.00 / 0.68 |
| `logrank` | 0.45 | 0.06 / 0.01 / **0.89** | 1.00 / **1.00** / 0.00 | 0.20 / 0.00 / 0.55 |
| `entropy` | 0.11 | 0.03 / 0.00 / **0.70** | 1.00 / **1.00** / 0.00 | 0.08 / 0.00 / 0.30 |
| `fast-detectgpt` | 0.56 | 0.92 / **0.94** / 0.04 | 0.00 / 0.00 / **1.00** | 0.23 / 0.01 / 0.59 |
| RoBERTa classifier | 0.50 | 0.01 / 0.00 / **0.98** | 1.00 / **1.00** / 0.00 | 0.45 / 0.00 / 0.13 |

### Findings

1. **Both Unicode attacks reduce every detector to near chance**: AUROC
   0.47–0.60, down from 0.69–0.84. That includes the supervised RoBERTa
   classifier, the strongest detector on clean text.
2. **There are two failure modes, and the detector decides which one you get.**
   - *Evasion:* homoglyphs make the RoBERTa classifier miss 98% and the
     likelihood detectors about 90% of the machine texts they caught when clean.
     Zero-width spaces make Fast-DetectGPT miss all of them.
   - *False accusation:* zero-width spaces make the RoBERTa classifier, loglik,
     logrank and entropy flag **every** text, all human texts included, as
     machine-generated. Homoglyphs do the same to Fast-DetectGPT (94% FPR).

   In an academic-integrity setting the second mode means innocent writers get
   flagged, so reporting only evasion understates the harm.
3. **`standard` sanitizing undoes both attacks completely**: every attacked text
   is restored byte for byte, so every metric returns exactly to its clean
   value. It changes none of the 500 clean texts, so it cost nothing on this
   data. `minimal` fixes zero-width spaces but not homoglyphs.
4. **The scanner alone catches 100% of Unicode-attacked texts with 0% false
   positives**, so a pipeline can also *report* manipulation instead of only
   cleaning it silently.
5. **The ASCII whitespace control is not fixed by Unicode sanitizing.** It still
   causes 30–68% evasion for the zero-shot detectors at the deployed threshold,
   but only 13% for the supervised classifier. Formatting perturbations need
   their own normalization (out of scope for Unicode defenses, worth a sentence
   in the paper).

## Clean-truncation control (`truncation_control.py`)

The detectors read at most 512 tokens, and both attacks inflate the token count,
so they score on average 46% of a homoglyph text and 22% of a zero-width text,
against 96% of a clean one. This control cuts every clean text to exactly the
visible span its own attacked version had inside the window (512 GPT-2 tokens,
or 510 RoBERTa tokens for the classifier) and scores it with the same detectors
and the same deployed thresholds. The full clean texts reproduce the main run
exactly (same AUROC and thresholds).

Run: `python experiments/raid_subset/truncation_control.py --device cuda --bootstrap 1000`
(378 s). Results: `truncation_control.csv`.

AUROC (95% bootstrap CI about ±0.05):

| Detector | Clean | Clean, cut to homoglyph span | Homoglyph | Clean, cut to zero-width span | Zero-width |
|---|---|---|---|---|---|
| Log-likelihood | 0.78 | 0.78 | 0.56 | 0.76 | 0.53 |
| Log-rank | 0.78 | 0.78 | 0.57 | 0.74 | 0.52 |
| Entropy | 0.69 | 0.63 | 0.52 | 0.56 | 0.47 |
| Fast-DetectGPT | 0.77 | 0.80 | 0.56 | 0.79 | 0.60 |
| RoBERTa classifier | 0.84 | 0.80 | 0.55 | 0.68 | 0.52 |

Share of the AUROC drop that cutting alone explains: log-likelihood 1% (homoglyph)
and 8% (zero-width), log-rank 2% and 14%, entropy 37% and 59%, Fast-DetectGPT 0%
and 0% (cutting slightly raises its AUROC), RoBERTa classifier 16% and 49%.

At the deployed threshold, paired evasion and FPR, cut clean text / attacked text:

| Detector | Homoglyph: evasion | Homoglyph: FPR | Zero-width: evasion | Zero-width: FPR |
|---|---|---|---|---|
| Log-likelihood | 0.27 / 0.90 | 0.01 / 0.01 | 0.71 / 0.00 | 0.01 / 1.00 |
| Log-rank | 0.25 / 0.89 | 0.01 / 0.01 | 0.69 / 0.00 | 0.01 / 1.00 |
| Entropy | 0.74 / 0.70 | 0.01 / 0.00 | 0.96 / 0.00 | 0.02 / 1.00 |
| Fast-DetectGPT | 0.37 / 0.04 | 0.00 / 0.94 | 0.83 / 1.00 | 0.00 / 0.00 |
| RoBERTa classifier | 0.24 / 0.98 | 0.02 / 0.00 | 0.44 / 0.00 | 0.08 / 1.00 |

1. **For log-likelihood, log-rank and Fast-DetectGPT, the characters cause the
   collapse.** Cut clean texts keep their AUROC (0.74–0.80). For entropy and the
   classifier, the shorter span explains about half of the zero-width drop and a
   sixth to a third of the homoglyph drop.
2. **Truncation causes no false accusations.** Cut human texts are flagged at
   0–2% (8% for the classifier at the zero-width span), against 94–100% for the
   attacked texts.
3. **Part of the evasion is a length effect.** Shorter texts score lower against a
   threshold set on full texts. Cutting alone reproduces most of Fast-DetectGPT's
   zero-width evasion (83% of the 100%) and all of entropy's homoglyph evasion,
   but only about a quarter of the homoglyph evasion of the classifier,
   log-likelihood and log-rank. Real detectors truncate too, so exhausting the
   token budget is part of how the attack works in practice, but it is a
   different mechanism from disrupting the token statistics.

## Per-token look at zero-width padding (`zero_width_tokens.py`)

GPT-2 reads each clean and zero-width text exactly as the detectors do, and every
scored token is labelled padding (only U+200B), mixed (U+200B plus other
characters) or content.

Run: `python experiments/raid_subset/zero_width_tokens.py --device cuda` (847 s).
Results: `zero_width_tokens.json`.

| Tokens | Share of scored tokens | Mean log-probability | Ranked first | Mean sum p log p |
|---|---|---|---|---|
| Zero-width text: padding | 46% | -0.12 | 99% | -0.31 |
| Zero-width text: mixed | 9% | -2.7 | 41% | -2.7 |
| Zero-width text: content | 46% | -3.17 | 20% | -3.12 |
| Clean text, human / machine | 100% | -3.46 / -2.74 | 37% / 47% | -3.62 / -3.15 |

Mean detector scores, clean human / clean machine / zero-width human / zero-width
machine, against the deployed threshold:

| Detector | Clean H | Clean M | Zero-width H | Zero-width M | Threshold |
|---|---|---|---|---|---|
| Log-likelihood | -3.51 | -2.86 | -1.75 | -1.73 | -2.71 |
| Log-rank | -1.91 | -1.47 | -0.87 | -0.86 | -1.33 |
| Entropy | -3.66 | -3.29 | -1.80 | -1.81 | -2.77 |
| Fast-DetectGPT | 1.12 | 3.00 | 0.68 | 1.00 | 3.35 |

1. **The false-accusation hypothesis holds for the likelihood-based detectors.**
   Padding tokens are almost free to predict (mean log-probability -0.12,
   top-ranked 99% of the time, near-zero entropy) and fill 46% of the window.
   They lift every text, human or machine, far above the threshold, and leave the
   two classes nearly level (-1.75 vs -1.73 for log-likelihood): every human text
   is flagged and AUROC falls to chance.
2. **Fast-DetectGPT goes the other way.** Its statistic falls for both classes
   (human 1.12 to 0.68, machine 3.00 to 1.00), below the threshold of 3.35.
   Padding adds a similar positive discrepancy to every text and only 19% of the
   variance, so it carries no signal. Content tokens, read in padded context, now
   pull the numerator down instead of up, which erases the machine signal, and
   the shorter content span lowers the statistic further (truncation control:
   83% evasion from cutting alone).

## Caveats

- **Black-box mismatch:** GPT-2 is the generator for only 15 of the 250 machine
  texts, so these are mostly black-box detections. Expect different absolute
  numbers from stronger scoring models. The RoBERTa classifier was trained on
  2019 GPT-2 outputs, yet it is the strongest detector here on clean text.
- **Small sample:** 3 of 8 RAID domains, 250 texts per class. The deployed
  threshold is calibrated on 250 human texts, so a 1% FPR rests on the top 2–3
  human scores and is noisy.
- **Truncation:** texts are capped at 512 tokens. Zero-width texts tokenize to
  far more tokens, so the detector sees less of their content. The
  clean-truncation control above measures how much this matters.
