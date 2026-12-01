"""Detector adapters for the evaluation harness.

Every detector is a callable ``detector(texts) -> list[float]`` (higher = more
likely machine-generated), so it plugs straight into
:func:`uniguard.evaluate.evaluate_detector`. A text that is too short to score
gets ``nan``; the harness drops those and reports how many.

Language-model detectors read logits from a *logits source*: any object with
``name``, ``tokenize(text) -> list[int]`` and ``forward(text) -> (logits [T, V],
ids [T])`` as NumPy arrays. :class:`HFCausalLM` is the Hugging Face
implementation (needs ``torch`` and ``transformers``, imported only when used).

Built-in detectors, by name for :func:`build` and the CLI:

=================  ==========================================================
``loglik``         mean token log-likelihood
``logrank``        negative mean log-rank
``entropy``        negative mean predictive entropy
``fast-detectgpt`` Fast-DetectGPT analytic criterion (scoring + reference model)
``binoculars``     negated Binoculars score (performer + observer model)
``classifier``     probability of the "machine" label from a fine-tuned classifier
=================  ==========================================================
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import zeroshot

NAN = float("nan")

# Small defaults so the pipeline runs on modest hardware. The papers used larger
# models: Fast-DetectGPT gpt-neo-2.7B (or falcon-7b / falcon-7b-instruct), and
# Binoculars falcon-7b (observer) / falcon-7b-instruct (performer).
DEFAULTS: Dict[str, Dict[str, Optional[str]]] = {
    "loglik": {"model": "gpt2", "ref_model": None},
    "logrank": {"model": "gpt2", "ref_model": None},
    "entropy": {"model": "gpt2", "ref_model": None},
    "fast-detectgpt": {"model": "gpt2", "ref_model": None},
    "binoculars": {"model": "Qwen/Qwen2.5-0.5B-Instruct", "ref_model": "Qwen/Qwen2.5-0.5B"},
    "classifier": {"model": "openai-community/roberta-base-openai-detector", "ref_model": None},
}


def _require(*modules):
    """Import optional dependencies with an actionable error (also catches broken torch DLLs)."""
    import importlib

    try:
        return [importlib.import_module(m) for m in modules]
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            f"this detector needs {' and '.join(modules)} "
            f"(install with: pip install -e \".[detectors]\"); import failed: {exc}"
        ) from exc


def _dtype_kwarg(torch_dtype) -> dict:
    """transformers >= 4.56 calls the argument ``dtype``; older versions call it ``torch_dtype``."""
    import transformers

    parts = []
    for p in transformers.__version__.split(".")[:2]:
        digits = "".join(ch for ch in p if ch.isdigit())
        parts.append(int(digits or 0))
    return {"dtype": torch_dtype} if tuple(parts) >= (4, 56) else {"torch_dtype": torch_dtype}


class HFCausalLM:
    """Hugging Face causal language model that returns NumPy logits."""

    def __init__(self, model_name: str, device: Optional[str] = None,
                 max_tokens: int = 512, dtype: str = "auto"):
        torch, transformers = _require("torch", "transformers")
        AutoModelForCausalLM, AutoTokenizer = transformers.AutoModelForCausalLM, transformers.AutoTokenizer

        self._torch = torch
        self.name = model_name
        self.max_tokens = max_tokens
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if dtype == "auto":
            # Native bfloat16 needs an Ampere-or-newer GPU; older GPUs and CPUs get float32.
            dtype = "float32"
            if self.device.startswith("cuda") and torch.cuda.get_device_capability(self.device)[0] >= 8:
                dtype = "bfloat16"
        self.dtype = dtype
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, **_dtype_kwarg(getattr(torch, dtype)))
        self.model.to(self.device).eval()

    def tokenize(self, text: str) -> List[int]:
        return self.tokenizer(text, truncation=True, max_length=self.max_tokens)["input_ids"]

    def forward(self, text: str) -> Tuple[np.ndarray, np.ndarray]:
        enc = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=self.max_tokens)
        enc = {k: v.to(self.device) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
        with self._torch.no_grad():
            logits = self.model(**enc).logits[0]
        return logits.float().cpu().numpy(), enc["input_ids"][0].cpu().numpy()


class _LMDetector:
    """Shared plumbing: score each text, returning ``nan`` when it is too short."""

    def __call__(self, texts: Sequence[str]) -> List[float]:
        out = []
        for t in texts:
            try:
                out.append(self.score(t))
            except ValueError as exc:
                if "at least two tokens" not in str(exc):
                    raise
                out.append(NAN)
        return out

    def score(self, text: str) -> float:  # pragma: no cover - overridden
        raise NotImplementedError


class LogLikelihood(_LMDetector):
    def __init__(self, lm):
        self.lm = lm

    def score(self, text: str) -> float:
        return zeroshot.loglikelihood(*self.lm.forward(text))


class LogRank(_LMDetector):
    def __init__(self, lm):
        self.lm = lm

    def score(self, text: str) -> float:
        return zeroshot.logrank(*self.lm.forward(text))


class Entropy(_LMDetector):
    def __init__(self, lm):
        self.lm = lm

    def score(self, text: str) -> float:
        return zeroshot.entropy(*self.lm.forward(text))


def _same_tokens(a: np.ndarray, b: np.ndarray, what: str) -> None:
    if a.shape != b.shape or not np.array_equal(a, b):
        raise RuntimeError(f"{what}: the two models tokenize this text differently; "
                           "use models that share a tokenizer")


class FastDetectGPT(_LMDetector):
    """``scoring_lm`` scores the text; ``reference_lm`` (default: the same model) supplies the sampling distribution."""

    def __init__(self, scoring_lm, reference_lm=None):
        self.scoring_lm = scoring_lm
        self.reference_lm = reference_lm

    def score(self, text: str) -> float:
        score_logits, ids = self.scoring_lm.forward(text)
        if self.reference_lm is None or self.reference_lm is self.scoring_lm:
            return zeroshot.fast_detectgpt(score_logits, score_logits, ids)
        ref_logits, ref_ids = self.reference_lm.forward(text)
        _same_tokens(ids, ref_ids, "Fast-DetectGPT")
        return zeroshot.fast_detectgpt(ref_logits, score_logits, ids)


class Binoculars(_LMDetector):
    """Returns the *negated* Binoculars score so that higher = machine; see :meth:`raw`."""

    def __init__(self, performer_lm, observer_lm):
        self.performer_lm = performer_lm
        self.observer_lm = observer_lm

    def raw(self, text: str) -> float:
        perf_logits, ids = self.performer_lm.forward(text)
        obs_logits, obs_ids = self.observer_lm.forward(text)
        _same_tokens(ids, obs_ids, "Binoculars")
        return zeroshot.binoculars(obs_logits, perf_logits, ids)

    def score(self, text: str) -> float:
        return -self.raw(text)


_MACHINE_WORDS = ("fake", "machine", "chatgpt", "gpt", "generated", "ai")


class HFClassifier:
    """Fine-tuned sequence classifier; score = probability of the machine-generated label."""

    def __init__(self, model_name: str, machine_label: Optional[str] = None,
                 device: Optional[str] = None, max_tokens: int = 512):
        torch, transformers = _require("torch", "transformers")
        AutoModelForSequenceClassification = transformers.AutoModelForSequenceClassification
        AutoTokenizer = transformers.AutoTokenizer

        self._torch = torch
        self.name = model_name
        self.max_tokens = max_tokens
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(self.device).eval()
        labels = {i: str(l) for i, l in self.model.config.id2label.items()}
        self.machine_index = self._pick_label(labels, machine_label)

    @staticmethod
    def _pick_label(labels: Dict[int, str], wanted: Optional[str]) -> int:
        if wanted is not None:
            for i, l in labels.items():
                if l.lower() == wanted.lower():
                    return i
            raise ValueError(f"label {wanted!r} not in {labels}")
        for word in _MACHINE_WORDS:
            hits = [i for i, l in labels.items() if word in l.lower()]
            if len(hits) == 1:
                return hits[0]
        raise ValueError(f"cannot tell which label means machine-generated in {labels}; "
                         "pass machine_label")

    def __call__(self, texts: Sequence[str]) -> List[float]:
        out = []
        for t in texts:
            enc = self.tokenizer(t, return_tensors="pt", truncation=True, max_length=self.max_tokens)
            enc = {k: v.to(self.device) for k, v in enc.items()}
            with self._torch.no_grad():
                probs = self._torch.softmax(self.model(**enc).logits[0].float(), dim=-1)
            out.append(float(probs[self.machine_index]))
        return out


_LM_CACHE: Dict[tuple, HFCausalLM] = {}


def load_lm(model_name: str, device: Optional[str] = None, max_tokens: int = 512,
            dtype: str = "auto") -> HFCausalLM:
    """Load (once per process) a Hugging Face causal LM."""
    key = (model_name, device, max_tokens, dtype)
    if key not in _LM_CACHE:
        _LM_CACHE[key] = HFCausalLM(model_name, device=device, max_tokens=max_tokens, dtype=dtype)
    return _LM_CACHE[key]


def build(name: str, model: Optional[str] = None, ref_model: Optional[str] = None,
          device: Optional[str] = None, max_tokens: int = 512, dtype: str = "auto"):
    """Build a built-in detector by name (see the module docstring).

    ``model``: the scoring model (Fast-DetectGPT), the performer (Binoculars),
    or the classifier. ``ref_model``: the reference/sampling model
    (Fast-DetectGPT) or the observer (Binoculars).
    """
    if name not in DEFAULTS:
        raise ValueError(f"unknown detector {name!r}; choose from {sorted(DEFAULTS)}")
    model = model or DEFAULTS[name]["model"]
    ref_model = ref_model or DEFAULTS[name]["ref_model"]
    if name == "classifier":
        return HFClassifier(model, device=device, max_tokens=max_tokens)
    lm = load_lm(model, device, max_tokens, dtype)
    if name == "loglik":
        return LogLikelihood(lm)
    if name == "logrank":
        return LogRank(lm)
    if name == "entropy":
        return Entropy(lm)
    if name == "fast-detectgpt":
        return FastDetectGPT(lm, load_lm(ref_model, device, max_tokens, dtype) if ref_model else None)
    return Binoculars(lm, load_lm(ref_model, device, max_tokens, dtype))


class HFTokenizer:
    """Tokenizer only (no model weights, no torch): enough for :func:`token_inflation`."""

    def __init__(self, model_name: str, max_tokens: Optional[int] = None):
        (transformers,) = _require("transformers")

        self.name = model_name
        self.max_tokens = max_tokens
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(model_name)

    def tokenize(self, text: str) -> List[int]:
        if self.max_tokens:
            return self.tokenizer(text, truncation=True, max_length=self.max_tokens)["input_ids"]
        return self.tokenizer(text)["input_ids"]


def token_inflation(lm, texts: Sequence[str], policy="standard") -> List[Tuple[int, int]]:
    """(tokens in raw text, tokens after sanitizing) per text: how much an attack fragments tokenization."""
    from .sanitizer import sanitize

    return [(len(lm.tokenize(t)), len(lm.tokenize(sanitize(t, policy).text))) for t in texts]
