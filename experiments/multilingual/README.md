# Multilingual collateral check

The RAID experiments are English only, so the paper's claim that context rules
protect ZWNJ, emoji sequences and similar characters rested on unit tests. This
check measures the cost side of the defense on clean, legitimate text: how often
the scanner flags genuine writing (false positives) and how often each
sanitizer policy changes it. No attacked text is involved.

## Data (`fetch_corpora.py`, `data/`)

- **Wikipedia** (`wikimedia/wikipedia`, 2023-11-01 dumps, CC BY-SA 4.0): 400
  paragraphs each of Persian, Central Kurdish (Sorani), Arabic and Hindi,
  200–2,000 characters long, at most 3 per article, from 420–525 random
  articles per language.
- **Emoji-heavy posts** (`ElKulako/stocktwits-emoji`, MIT per its dataset card):
  1,000 random StockTwits posts that contain at least one emoji.
- **Added after v6** (`fetch_heldout.py`, same protocol): 400 Japanese Wikipedia
  paragraphs (`20231101.ja`, 204 articles) as the CJK check, and 400 held-out
  Sorani paragraphs (`kurdish_sorani_heldout`) from 234 articles that share none
  with the first Sorani sample.

Fetched through the Hugging Face dataset viewer API with seed 0;
`data/fetch_info.json` records the sources.

```powershell
python -I experiments/multilingual/fetch_corpora.py --paragraphs 400 --posts 1000 --seed 0
python -I experiments/multilingual/fetch_heldout.py --paragraphs 400 --seed 0
python -I experiments/multilingual/check_collateral.py
python -I experiments/multilingual/scanner_v2_ablation.py
```

The check takes 7 s on a CPU. Results: `collateral_results.json`.

## Results

Share of texts flagged by the scanner (any medium or high finding) or changed
by each policy:

| Corpus | Texts | Texts with ZWNJ / ZWJ / variation selectors | Scanner flags | `minimal` | `standard` | `aggressive` |
|---|---|---|---|---|---|---|
| Persian | 400 | 379 / 1 / 0 | 1.0% | 0.8% | 0.8% | 95.0% |
| Kurdish Sorani | 400 | 38 / 0 / 0 | 9.8% | 8.5% | 8.5% | 10.2% |
| Arabic | 400 | 0 / 0 / 0 | 0.8% | 0.2% | 0.5% | 4.8% |
| Hindi | 400 | 3 / 11 / 0 | 1.5% | 1.8% | 1.8% | 11.5% |
| Japanese | 400 | 0 / 0 / 0 | 0.5% | 0.0% | 0.0% | 58.5% |
| Kurdish Sorani, held-out | 400 | 3 / 0 / 0 | 2.0% | 0.8% | 0.8% | 3.8% |
| Emoji posts | 1,000 | 0 / 44 / 86 | 0.0% | 0.0% | 0.0% | 12.3% |

`aggressive` changes 58.5% of the Japanese paragraphs through NFKC (full-width
characters), while `standard` changes none. No Japanese paragraph contains an
ideographic variation selector, so that context rule is still exercised only by
unit tests. The two flagged Japanese paragraphs are sentences without spaces
that contain a Greek letter (alpha) or "µg", so the whole sentence counts as one
mixed-script word.

What `standard` keeps and removes:

- **Persian:** keeps 1,948 of 1,953 ZWNJ, every one that sits between two
  letters. Removes 5 ZWNJ and 1 ZWJ next to punctuation or a space.
- **Kurdish Sorani:** keeps all 28 ZWNJ between two letters. Removes 67 that
  sit at word boundaries: 33 before a space, 25 after punctuation or another
  format character, 9 elsewhere at a boundary.
- **Hindi:** keeps all 48 ZWJ (46 after a virama). Removes 6 ZWNJ after a
  final virama before a space or punctuation, 3 bidirectional marks in text
  with no right-to-left script, and 2 soft hyphens inside words.
- **Emoji posts:** keeps all 116 variation selectors and 64 ZWJ.
- **Arabic:** replaces a hair space with a normal space, and folds a Latin "E"
  inside a Greek word to Greek.

None of the removed characters sits between two letters that could join, so
no removal changes how the text renders; a soft hyphen shows only as a hyphen
at a line break. `aggressive` strips ZWNJ from 95% of
Persian paragraphs, and all ZWJ and variation selectors from the emoji posts
and Hindi.

## Findings

1. **Context rules protect every character that affects rendering.** All
   letter-to-letter ZWNJ and ZWJ, and every emoji sequence, survive `standard`
   in all five corpora. The context-blind `aggressive` policy would damage 95%
   of Persian paragraphs.
2. **The remaining changes are invisible.** They remove word-boundary ZWNJ
   (common in Sorani Wikipedia: 67 of its 95), ZWNJ after a final virama, stray
   bidi marks and two soft hyphens, and replace a hair space with a normal
   space.
3. **The scanner over-flags Sorani.** Its false-positive rate is 0–1.5% for
   Persian, Arabic, Hindi and emoji text, but 9.8% for Sorani paragraphs: 34 of
   the 39 flagged texts contain only word-boundary ZWNJ, and 5 contain Latin
   letters attached to Kurdish words. Flagging for review would therefore fall
   on Kurdish writers unless the scanner treats both cases as low severity:
   neither a word-boundary ZWNJ nor a Latin letter in an Arabic-script word can
   change how text looks or imitate another letter. The scanner and sanitizer
   rules were fixed before this check and were not tuned on these corpora.
4. **Scanner and policy rates differ slightly.** The policies also strip
   low-severity characters the scanner does not flag (the 2 Hindi soft
   hyphens), and the scanner also flags Latin letters inside words of other
   scripts (1 Persian, 2 Arabic, 1 Hindi and 5 Sorani texts), which `minimal`
   never folds and `standard` folds only when they imitate a letter of that
   script (the Latin "E" in a Greek word).
5. **Minor:** for a Latin "E" inside a Greek word in Arabic text, the scanner's
   detail text names the document's base script ("imitating Arabic") instead
   of the word's script (Greek). The fold itself is correct.

## Scanner rules v2 (`scanner_v2_ablation.py`)

The v6 rules (now "v1") flag 9.8% of the first Sorani sample, mostly for
word-boundary ZWNJ. v2 reports two visible-only cases at low severity: a ZWNJ
with an Arabic-script letter on one side and a space, punctuation, a digit or the
text edge on the other, and a Latin letter inside an Arabic-script word that has
no Arabic-script look-alike. The rule was designed on the first Sorani sample
(the development split) and tested on the held-out one; the sanitizer is the same
under both rule sets. Results: `scanner_v2_ablation.json`.

| Corpus | v1 flags | v2 flags |
|---|---|---|
| Kurdish Sorani, development (400) | 9.8% | 0.2% |
| Kurdish Sorani, held-out (400) | 2.0% | 0.5% |
| Persian | 1.0% | 0.5% |
| Arabic | 0.8% | 0.5% |
| Hindi | 1.5% | 1.5% |
| Japanese | 0.5% | 0.5% |
| Emoji posts | 0.0% | 0.0% |
| RAID v2 clean texts (2,000) | 0.1% | 0.1% |
| RAID v2 homoglyph texts (2,000) | 100% | 100% |
| RAID v2 zero-width texts (2,000) | 100% | 100% |

On RAID both rule sets catch every attacked text; the two flagged clean RAID texts
(a Greek letter inside an invented Latin-script name, and a variation selector
after a bullet character) are not Arabic-script cases, so v2 leaves them as they
are. The held-out sample uses far fewer word-boundary ZWNJ than the first one (3
paragraphs contain ZWNJ, against 38), so its v1 rate is lower. What v2 still
flags: a doubled ZWNJ (development), a Greek pi and CJK letters inside Kurdish
words (held-out), ZWNJ or ZWJ next to non-Arabic letters (Persian), a hair space
and a Latin E inside a Greek word (Arabic), and the unchanged Hindi and Japanese
cases. v2 also reports word-boundary ZWNJ in Arabic-script text at low severity,
which is a low-capacity hiding place; `standard` still removes those characters.
