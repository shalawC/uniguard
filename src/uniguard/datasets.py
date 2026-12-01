"""Loaders for evaluation data.

* :func:`load_raid_csv` streams the RAID benchmark CSV (Dugan et al., 2024),
  which already ships attacked variants such as homoglyph and zero-width-space
  perturbations. Download it yourself; column names are configurable in case
  your copy differs.
* :func:`load_jsonl` reads your own labelled data.
* :func:`load_text_documents` reads clean text for collateral-damage runs.
"""

from __future__ import annotations

import csv
import json
import sys
from dataclasses import dataclass
from typing import Iterable, Iterator, List, Optional


@dataclass
class Record:
    text: str
    label: int            # 1 = machine-generated, 0 = human-written
    attack: str = "none"  # "none" for unattacked text
    domain: str = ""
    model: str = ""
    id: str = ""
    source_id: str = ""   # id of the unattacked original, when known


def _allowed(value: str, allowed: Optional[Iterable[str]]) -> bool:
    return allowed is None or value in set(allowed)


def load_raid_csv(
    path: str,
    attacks: Optional[Iterable[str]] = None,
    domains: Optional[Iterable[str]] = None,
    models: Optional[Iterable[str]] = None,
    limit: Optional[int] = None,
    text_col: str = "generation",
    model_col: str = "model",
    attack_col: str = "attack",
    domain_col: str = "domain",
    id_col: str = "id",
    source_col: str = "adv_source_id",
    human_value: str = "human",
) -> Iterator[Record]:
    """Stream RAID-style rows as :class:`Record` objects, with optional filters."""
    csv.field_size_limit(min(sys.maxsize, 2**31 - 1))
    attacks = set(attacks) if attacks is not None else None
    domains = set(domains) if domains is not None else None
    models = set(models) if models is not None else None
    n = 0
    with open(path, encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            attack = (row.get(attack_col) or "none").strip() or "none"
            model = (row.get(model_col) or "").strip()
            domain = (row.get(domain_col) or "").strip()
            if not (_allowed(attack, attacks) and _allowed(domain, domains) and _allowed(model, models)):
                continue
            yield Record(
                text=row.get(text_col) or "",
                label=0 if model == human_value else 1,
                attack=attack,
                domain=domain,
                model=model,
                id=row.get(id_col, "") or "",
                source_id=row.get(source_col, "") or "",
            )
            n += 1
            if limit is not None and n >= limit:
                return


def load_jsonl(
    path: str,
    text_key: str = "text",
    label_key: str = "label",
    attack_key: str = "attack",
) -> List[Record]:
    """One JSON object per line with at least ``text`` and ``label`` (1 = machine)."""
    out = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            out.append(Record(
                text=obj[text_key],
                label=int(obj[label_key]),
                attack=str(obj.get(attack_key, "none") or "none"),
                domain=str(obj.get("domain", "")),
                model=str(obj.get("model", "")),
                id=str(obj.get("id", "")),
                source_id=str(obj.get("source_id", "")),
            ))
    return out


def load_text_documents(path: str, split: str = "blank-line") -> List[str]:
    """Clean documents from a UTF-8 file: one per line, or separated by blank lines."""
    with open(path, encoding="utf-8") as fh:
        raw = fh.read()
    if split == "line":
        return [ln for ln in raw.splitlines() if ln.strip()]
    docs, cur = [], []
    for ln in raw.splitlines():
        if ln.strip():
            cur.append(ln)
        elif cur:
            docs.append("\n".join(cur))
            cur = []
    if cur:
        docs.append("\n".join(cur))
    return docs
