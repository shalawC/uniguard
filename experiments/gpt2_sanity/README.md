# GPT-2 sanity check (clean text)

Purpose: confirm the detector adapters behave as published on a real model, and
measure whether sanitizing *clean* text changes detection (the cost side of
RQ5). This experiment contains no attacked text. Robustness to Unicode attacks
is measured later on RAID's attacked samples.

## Protocol

- **Human:** 100 prose paragraphs from Python's bundled language reference
  (`pydoc_data.topics`), 60–250 words each, code blocks excluded.
- **Machine:** GPT-2 (124M) continues the first 30 tokens of each paragraph with
  pure sampling (temperature 1, no top-k/top-p), 100–170 new tokens, the
  DetectGPT / Fast-DetectGPT protocol. Each pair is trimmed to the same number
  of words.
- **Detectors:** `loglik`, `logrank`, `entropy`, `fast-detectgpt` (white-box:
  GPT-2 scores its own text). Binoculars and the classifier need other models
  and are not part of this check.
- **Policies:** raw, minimal, standard, aggressive. AUROC with 1,000 bootstrap
  resamples for 95% CIs.

## Run

```powershell
python experiments/gpt2_sanity/make_data.py --out experiments/gpt2_sanity/data_pure.jsonl
python experiments/gpt2_sanity/make_data.py --top-k 40 --out experiments/gpt2_sanity/data_topk40.jsonl
$env:PYTHONPATH = "src"
foreach ($set in "pure", "topk40") {
    foreach ($d in "loglik", "logrank", "entropy", "fast-detectgpt") {
        python -m uniguard eval "experiments/gpt2_sanity/data_$set.jsonl" --detector $d --model gpt2 --policies raw minimal standard aggressive --bootstrap 1000 -o "experiments/gpt2_sanity/results_${set}_$d.csv"
    }
}
```

## Results (2026-11-25, GPT-2 124M on a GTX 1650 Ti, seed 0)

AUROC on raw text with 95% bootstrap CIs (100 human vs. 100 GPT-2 texts):

| Detector | Pure sampling | Top-k 40 | Top-k 40: TPR at 1% FPR |
|---|---|---|---|
| `loglik` | 0.09 [0.05, 0.14] | 0.73 [0.66, 0.80] | 0.10 |
| `logrank` | 0.09 [0.05, 0.13] | 0.78 [0.72, 0.84] | 0.19 |
| `entropy` | 0.15 [0.10, 0.20] | 0.48 [0.39, 0.56] | 0.06 |
| `fast-detectgpt` | 0.14 [0.09, 0.19] | 0.89 [0.84, 0.93] | 0.28 |

1. **Scoring checks out.** On 6 texts, `loglik` matches the Hugging Face causal-LM
   loss to within 3.5e-7.
2. **Pure sampling inverts detection.** GPT-2 finds the human paragraphs more
   predictable (3.14 nats per token) than its own pure-sampled text (4.04), so
   every likelihood-based detector ranks human text as more machine-like.
   Pure sampling picks rare words, and the formulaic, widely copied Python
   documentation is probably familiar to GPT-2.
3. **Top-k 40 sampling restores the expected order**, Fast-DetectGPT > log-rank >
   log-likelihood > entropy, as in the literature. Absolute values are below
   published white-box numbers, and TPR at 1% FPR is low for every detector.
4. **Sanitizing clean text costs nothing here.** `minimal` and `standard`
   leave AUROC unchanged; their only edit removed one zero-width space that
   GPT-2 itself generated under pure sampling. `aggressive` moves AUROC by at
   most 0.0023, even though 67 of 200 texts contain non-ASCII characters.
5. **Token inflation with GPT-2's tokenizer:** a one-sentence sample with one
   look-alike letter, one zero-width space and one em space is 11 tokens raw and
   5 after `standard` sanitizing (2.2×). Persian text with ZWNJ and an emoji
   sample tokenize identically before and after.

**For the paper:** report the decoding strategy for every machine-text source,
prefer human corpora a detector's model is unlikely to have seen, and always
report TPR at low FPR next to AUROC.

## Caveats

- GPT-2 was likely trained on web text that includes Python documentation, so
  the "human" side may be partly familiar to the model.
- White-box detection (the generator scores its own text) is the easiest
  setting. Expect lower numbers for black-box detection of modern LLMs.
- 100 pairs give wide confidence intervals. Treat the numbers as a sanity
  check, not a result.
