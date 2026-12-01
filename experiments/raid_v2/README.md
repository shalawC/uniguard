# RAID v2: more texts, all generators, modern detectors, disjoint calibration

This experiment replaces the 2,000-text `raid_subset` evaluation used up to the
v6 manuscript. Everything is defensive measurement on RAID's own published
attacked texts; no code here generates perturbations.

## Data (`fetch_raid.py`, `data/`)

RAID (Dugan et al., ACL 2024; MIT license) ships as an 11.8 GB `train.csv`. The
Hugging Face dataset viewer has converted the part that covers three of RAID's
eight domains (abstracts, books, news) with all 11 generators, and its filter API
can query it row by row. Rows in order of RAID's `id` (a random UUID), starting
from a seed-derived UUID, form a reproducible random sample.

- `eval.jsonl`: 1,000 machine sources stratified over the 33 domain x generator
  cells (30 or 31 each) and 1,000 human sources (333 or 334 per domain), each
  with its `homoglyph`, `zero_width_space` and `whitespace` versions, paired
  through `source_id`: 8,000 rows.
- `calibration.jsonl`: 1,002 clean human texts (334 per domain) used only to set
  each detector's deployed threshold. None shares a RAID document
  (`raid_source_id`) with any evaluation row.
- `fetch_info.json`: counts by generator, domain and decoding setting.

The other five domains (poetry, recipes, reddit, reviews, wiki) exist only in
the full CSV. On the 0.25 MB/s connection used here a full pass would take about
13 hours, so they are not included.

```powershell
python -I experiments/raid_v2/fetch_raid.py --machine 1000 --human 1000 --calibration 1002
```

## Detectors (`score_texts.py`, `scores/`)

| Family | Model | Scores | Precision |
|---|---|---|---|
| `gpt2` | GPT-2 (124M) | log-likelihood, log-rank, entropy, white-box Fast-DetectGPT | float32 |
| `qwen` | Qwen2.5-0.5B | white-box Fast-DetectGPT (and log-likelihood, log-rank, entropy) | bfloat16 weights, float32 compute |
| `binoculars` | Qwen2.5-0.5B observer, Qwen2.5-0.5B-Instruct performer | Binoculars (negated, so higher = machine) | bfloat16 weights, float32 compute |
| `roberta-openai` | `openai-community/roberta-base-openai-detector` | P("Fake") | float32 |
| `radar` | `TrustSafeAI/RADAR-Vicuna-7B` (RoBERTa-large) | P(AI-generated), label index 0 as in the authors' demo code | float32 |

Each family scores every distinct text once: evaluation and calibration texts,
raw and after each sanitization policy, plus the truncation-control texts (each
clean text cut to the visible span of its attacked version in that family's own
token window). Scores are cached per text (SHA-1) in `scores/<family>.jsonl`, so
re-running scores only what is missing. The language-model scores are computed
on the GPU by one shared function, and each run starts with a check: the GPT-2
run compares its scores with `uniguard.zeroshot` (NumPy). On the GTX 1650 Ti
float16 matrix products are about five times slower than float32, so the Qwen2.5
models keep bfloat16 weights and compute in float32; the Qwen run checks that
this matches a float32 model, and the Binoculars run checks that its chunked code
(128 positions at a time, to fit two models in 4 GB) matches the full computation
and NumPy.

```powershell
python -I experiments/raid_v2/score_texts.py --family gpt2
python -I experiments/raid_v2/score_texts.py --family roberta-openai
python -I experiments/raid_v2/score_texts.py --family qwen
python -I experiments/raid_v2/score_texts.py --family binoculars
python -I experiments/raid_v2/score_texts.py --family radar
```

## Metrics (`analyze.py`, `results/metrics.json`)

- AUROC with a 95% percentile bootstrap CI (1,000 resamples; machine and human
  texts resampled independently).
- Deployed threshold tau: 1% FPR on the calibration split, per policy. TPR, FPR
  and paired evasion at tau, each with a Wilson 95% interval.
- Truncation control and breakdowns by domain and by generator.
- `--extra` also reports the Qwen2.5 log-likelihood, log-rank and entropy
  scores (supplementary; the paper does not use them).

```powershell
python -I experiments/raid_v2/analyze.py --bootstrap 1000 --extra
```

## Token-level analyses (`token_analysis.py`)

- `--part homoglyph`: GPT-2 fragmentation and the Fast-DetectGPT numerator and
  variance split into look-alike and content tokens.
- `--part zerowidth`: GPT-2 padding, mixed and content tokens (the v6 analysis on
  the v2 data).
- `--part classifier`: how U+200B tokenizes for the two RoBERTa classifiers, its
  share of the window, P(machine) saturation, and a masking probe (padding tokens
  hidden from attention; no new text is made).

## Figures (`make_figures.py`)

Fig. 1 (AUROC with CIs), Fig. 2 (score distributions against tau) and Fig. 3
(AUROC by domain and by generator, cividis heatmaps): Okabe-Ito colours for the
categorical plots, 600 dpi PNG and vector PDF in `results/figures/`.

```powershell
python -I experiments/raid_v2/make_figures.py
```

## Results (`report.py`, `results/summary.md`)

`report.py` writes every table above (AUROC with CIs, deployed-threshold TPR,
FPR and paired evasion, sanitization, truncation control, domain and generator
ranges, scanner flags and restoration) to `results/summary.md` straight from the
result files, so the numbers there are never typed by hand.

```powershell
python -I experiments/raid_v2/report.py
```

The defense numbers come from `defense_eval.py` (`results/defense.json`): scanner
flags under rule sets v1 and v2, exact restoration per policy, and clean texts
each policy changes.

```powershell
python -I experiments/raid_v2/defense_eval.py
```
