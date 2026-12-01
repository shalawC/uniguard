"""Collateral damage: how much a sanitization policy changes *clean* text.

Run this on legitimate corpora (e.g. Persian/Kurdish Sorani text with ZWNJ,
emoji-heavy social media text, Japanese, Hindi) to measure the cost side of
each defense.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable, List, Sequence, Union

from .confusables import DEFAULT, Confusables
from .sanitizer import Policy, sanitize


@dataclass
class CollateralReport:
    policy: str
    documents: int = 0
    documents_changed: int = 0
    characters: int = 0
    characters_changed: int = 0
    by_rule: Counter = field(default_factory=Counter)
    examples: List[dict] = field(default_factory=list)

    @property
    def doc_change_rate(self) -> float:
        return self.documents_changed / self.documents if self.documents else 0.0

    @property
    def changes_per_1k_chars(self) -> float:
        return 1000.0 * self.characters_changed / self.characters if self.characters else 0.0

    def to_dict(self) -> dict:
        return {
            "policy": self.policy,
            "documents": self.documents,
            "documents_changed": self.documents_changed,
            "doc_change_rate": round(self.doc_change_rate, 4),
            "characters": self.characters,
            "characters_changed": self.characters_changed,
            "changes_per_1k_chars": round(self.changes_per_1k_chars, 4),
            "by_rule": dict(self.by_rule),
            "examples": self.examples,
        }


def measure_collateral(
    texts: Iterable[str],
    policy: Union[str, Policy] = "standard",
    confusables: Confusables = DEFAULT,
    max_examples: int = 20,
) -> CollateralReport:
    name = policy if isinstance(policy, str) else policy.name
    rep = CollateralReport(policy=name)
    for doc_id, text in enumerate(texts):
        res = sanitize(text, policy, confusables)
        rep.documents += 1
        rep.characters += len(text)
        if res.changed:
            rep.documents_changed += 1
            counts = res.rule_counts()
            rep.by_rule.update(counts)
            rep.characters_changed += sum(counts.values())
            for ch in res.changes:
                if len(rep.examples) >= max_examples:
                    break
                lo, hi = max(ch.index - 15, 0), ch.index + 15
                rep.examples.append({
                    "doc": doc_id,
                    "rule": ch.rule,
                    "original": ascii(ch.original),
                    "replacement": ascii(ch.replacement),
                    "context": text[lo:hi],
                })
    return rep


def compare_policies(
    texts: Sequence[str],
    policies: Sequence[Union[str, Policy]] = ("minimal", "standard", "aggressive"),
    confusables: Confusables = DEFAULT,
) -> List[CollateralReport]:
    texts = list(texts)
    return [measure_collateral(texts, p, confusables) for p in policies]
