# uniguard

Defense toolkit for the research project *Evaluating the Robustness of
AI-Generated Text Detectors Against Unicode-Based Text Steganography*.

**Try it in your browser: <https://shalawc.github.io/uniguard/>**. The page runs
uniguard's own Python code in the browser (with Pyodide), so the text you paste
is not uploaded anywhere.

It does three things:

1. **Scan** text for Unicode features that can hide information: zero-width and
   other invisible characters, bidi controls, variation selectors, tag
   characters, blank-looking fillers, exotic spaces, stacked combining marks,
   mixed-script words (homoglyphs), and styled letters such as math-bold.
2. **Sanitize** text under one of three policies, logging every edit with the
   rule that caused it.
3. **Evaluate** detector robustness and defense cost: detector AUROC and TPR at
   1% FPR per attack and policy, the scanner's own detection performance, and
   collateral damage on clean text.

The scanner, sanitizer and harness use only the Python standard library (Python
3.9+). The detector adapters also need NumPy, PyTorch and `transformers`
(`pip install -e ".[detectors]"`). It contains no code for embedding or
generating perturbations: attacked samples come from published benchmarks such
as RAID.

## Quick start

```powershell
pip install -e .
python -m uniguard scan sample.txt
python -m uniguard sanitize sample.txt --policy standard -o clean.txt --log
python -m unittest discover -s tests -v
```

```python
from uniguard import scan, sanitize

report = scan(text)
report.risk, report.max_severity, report.counts, report.findings

result = sanitize(text, "standard")
result.text, result.rule_counts()
```

## Web interface

```powershell
python -m uniguard ui
```

This opens a page in your browser, served from your own computer
(`http://localhost:8765`; `--port` picks another, `--no-browser` only prints
the address). Paste text and it shows:

- a verdict, the risk score and what was found;
- the text as a detector reads it: hidden characters as labelled boxes
  (`ZWSP`, `RLO`, `VS16`, ...), look-alike letters highlighted, and joiners
  that are part of normal writing (Persian ZWNJ, emoji ZWJ) marked as kept;
- every finding with its code points;
- the cleaned text under each policy, with each edit and the rule behind it;
- optionally, AI-text detector scores for the original and the cleaned text:
  log-likelihood and Fast-DetectGPT on GPT-2, and the RoBERTa-base classifier,
  at the paper's thresholds (1% false positives on 1,002 human RAID texts).
  This part needs the `detectors` extra and loads the models on first use.

The samples include four RAID passages (MIT license) that show both failure
modes: a human abstract that zero-width spaces make two detectors call
machine-written, and a ChatGPT abstract that look-alike letters make them call
human. Cleaning reverses both.

The interface uses only the standard library, answers only pages served from
this computer, and can inspect and clean text but not add hidden characters.

The public demo is the same page: `docs/` holds a copy for GitHub Pages that
runs the standard-library modules in the visitor's browser with Pyodide, without
the detector panel, which needs PyTorch. After changing the interface or those
modules, rebuild it with `python tools/build_site.py`; `tests/test_site.py`
fails while `docs/` is out of date.

## Policies

| Policy | What it does | Keeps legitimate uses? |
|---|---|---|
| `minimal` | Strips hidden characters, replaces exotic spaces, drops stray controls | Yes (context rules) |
| `standard` | `minimal` + folds look-alike letters in mixed-script words + NFC | Yes |
| `aggressive` | Ignores context rules, folds same-script look-alikes, NFKC, replaces every non-ASCII space, caps combining marks at 4, drops private-use and unassigned code points | No: measures the cost of a blunt defense |

Context rules (in `context.py`) keep, for example: ZWNJ between letters of
Arabic-script and Indic languages (Persian, Kurdish Sorani, Hindi), ZWJ inside
emoji sequences, VS15/VS16 after emoji, ideographic variation selectors after
CJK ideographs, tag characters inside emoji subdivision flags, LRM/RLM in text
that contains right-to-left script, and a byte order mark at the very start.
They look past "padding" characters (zero-width space, word joiner and
similar), so an attacker who pads text cannot strip the protection from genuine
emoji sequences or ZWNJ.

Look-alike letters are folded toward the document's **base script**, the most
frequent script whose letters are not all look-alikes of another script present
(`confusables.homoglyph_folds`). Mixed-script words are always folded toward
it. Whole words made entirely of look-alikes (such as "a" written in Cyrillic)
are folded only when the document shows attack evidence: at least 3 letters of
another script inside mixed words, ≥95% of them look-alikes. Genuine foreign
words contain letters with no look-alike and are always kept.

Build your own policy with `custom_policy("standard", normalization="NFKC")`.

## Evaluation workflow

**1. Scanner as a manipulation detector** (RAID CSV, downloaded yourself):

```powershell
python -m uniguard scan-eval raid_train.csv --attacks none homoglyph zero_width_space whitespace --limit 20000 -o results/scanner.csv
```

**2. Detector robustness, raw vs. sanitized.** Use a built-in detector:

```powershell
python -m uniguard eval raid_train.csv --detector fast-detectgpt --model EleutherAI/gpt-neo-2.7B --attacks none homoglyph zero_width_space --limit 5000 --bootstrap 1000 -o results/fast_detectgpt.csv
```

| `--detector` | Score (higher = machine) | `--model` | `--ref-model` | Default models |
|---|---|---|---|---|
| `loglik` | mean token log-likelihood | language model | - | `gpt2` |
| `logrank` | negative mean log-rank | language model | - | `gpt2` |
| `entropy` | negative mean predictive entropy | language model | - | `gpt2` |
| `fast-detectgpt` | analytic sampling discrepancy (Bao et al., 2024) | scoring model | reference model (default: same) | `gpt2` |
| `binoculars` | negated Binoculars score (Hans et al., 2024) | performer | observer | `Qwen/Qwen2.5-0.5B-Instruct` / `Qwen/Qwen2.5-0.5B` |
| `classifier` | probability of the "machine" label | fine-tuned classifier | - | `openai-community/roberta-base-openai-detector` |

The defaults are small so the pipeline runs on modest hardware. For reported
results, use the papers' settings, for example gpt-neo-2.7B for Fast-DetectGPT
and falcon-7b (observer) with falcon-7b-instruct (performer) for Binoculars, and
check them against the official repositories. Models download from the Hugging
Face Hub the first time they are used, and `--model` also accepts a local folder.

`--device` picks `cpu` or `cuda` (default: the GPU if there is one). `--dtype
auto` uses bfloat16 on Ampere-or-newer GPUs and float32 elsewhere. On older
GPUs, `--dtype float16` halves memory use.

Or pass your own function as `module:function`. It takes a list of texts and
returns one score per text:

```python
# my_detectors.py
def my_detector(texts):
    ...
    return scores
```

```powershell
python -m uniguard eval raid_train.csv --detector my_detectors:my_detector -o results/mine.csv
```

The output has one row per (attack, policy) with `auroc`, `tpr_group` (threshold
set on that group's human texts) and `tpr_deploy` / `fpr_deploy` (threshold set
on clean human texts, as a deployed detector would be). Texts too short to score
are dropped and counted in `n_unscored`.

**Tokenizer fragmentation (RQ3).** Count tokens before and after sanitizing:

```powershell
python -m uniguard tokens corpora/raid_homoglyph_sample.txt --model gpt2 --policy standard
```

Some tokenizers normalize input themselves, for example with NFKC, which already
undoes part of an attack. Record each detector's tokenizer when you report
results.

**3. Collateral damage on clean text.** Put legitimate documents in a UTF-8 file
(one per line, or separated by blank lines), for example Persian or Kurdish
Sorani news, emoji-heavy social media posts, or Japanese text:

```powershell
python -m uniguard collateral corpora/sorani_clean.txt --json
```

## Source hygiene

Python sources must stay ASCII, with non-ASCII characters written as escapes,
so invisible or bidi characters can never hide in the code itself:

```powershell
python tools/escape_non_ascii.py --check src tests experiments tools
```

## Limitations to state in the paper

- **Script detection:** script lookup uses block ranges (`scripts.py`). The
  standard library has no Unicode Script property, so validate against
  `Scripts.txt` if exact script assignment matters.
- **Confusables:** the built-in table has about 65 high-confidence entries.
  For full coverage, download `confusables.txt` from the Unicode security data
  and pass `--confusables path/to/confusables.txt`.
- **Unicode version:** this Python has Unicode 14.0. Newer characters show up
  as `unassigned` and are only removed by `aggressive`.
- **Change positions:** a change's `index` is relative to the text at the start
  of that sanitizer stage, not the original text.
- **Detector math:** the scores are computed in NumPy from the model's logits
  (`zeroshot.py`). The tests check them against reference loops, and check
  Fast-DetectGPT against a sampling estimate. Binoculars follows the official
  code: perplexity under the performer, cross-perplexity averaged over all
  positions. Logits are copied to the CPU, which is slower on a GPU but fine at
  research scale. Each text is scored on its own and truncated to
  `--max-tokens`.
