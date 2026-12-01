"""Zero-shot detection scores computed from language-model logits (NumPy only).

Every function takes ``logits`` of shape ``[T, V]`` (row ``t`` is the model's
prediction *after* reading token ``t``) and the text's token ``ids`` of shape
``[T]``. Scores are oriented so that **higher = more likely machine-generated**,
except :func:`binoculars`, which returns the raw Binoculars score (lower =
machine) so it can be compared with published thresholds.

Keeping the math separate from model loading means it can be unit-tested
without PyTorch and reused with any model backend.
"""

from __future__ import annotations

import numpy as np


def log_softmax(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x)
    z = x - x.max(axis=-1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))


def _check(logits: np.ndarray, ids: np.ndarray):
    logits = np.asarray(logits)
    ids = np.asarray(ids, dtype=np.int64)
    if logits.ndim != 2 or ids.ndim != 1 or logits.shape[0] != ids.shape[0]:
        raise ValueError(f"expected logits [T, V] and ids [T], got {logits.shape} and {ids.shape}")
    if ids.shape[0] < 2:
        raise ValueError("need at least two tokens to score a text")
    return logits, ids


def token_logprobs(logits: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """log p(token t+1 | tokens <= t) for every predicted position, shape ``[T-1]``."""
    logits, ids = _check(logits, ids)
    lp = log_softmax(logits[:-1])
    return lp[np.arange(len(ids) - 1), ids[1:]]


def loglikelihood(logits: np.ndarray, ids: np.ndarray) -> float:
    """Mean token log-likelihood. Machine text tends to be more likely."""
    return float(np.mean(token_logprobs(logits, ids), dtype=np.float64))


def logrank(logits: np.ndarray, ids: np.ndarray) -> float:
    """Negative mean log-rank of the observed tokens (rank 1 = the model's top choice)."""
    logits, ids = _check(logits, ids)
    pred = logits[:-1]
    target = pred[np.arange(len(ids) - 1), ids[1:]]
    ranks = (pred > target[:, None]).sum(axis=1) + 1
    return -float(np.mean(np.log(ranks), dtype=np.float64))


def entropy(logits: np.ndarray, ids: np.ndarray) -> float:
    """Negative mean predictive entropy. Machine text tends to sit where the model is confident."""
    logits, ids = _check(logits, ids)
    lp = log_softmax(logits[:-1])
    h = -(np.exp(lp) * lp).sum(axis=-1)
    return -float(np.mean(h, dtype=np.float64))


def fast_detectgpt(ref_logits: np.ndarray, score_logits: np.ndarray, ids: np.ndarray) -> float:
    """Analytic sampling discrepancy of Fast-DetectGPT (Bao et al., ICLR 2024).

    (log p(x) - E[log p(x~)]) / sqrt(Var[log p(x~)]), where x~ is drawn token by
    token from the reference model and log p is the scoring model. Pass the same
    logits twice for the white-box setting.
    """
    ref_logits, ids = _check(ref_logits, ids)
    score_logits, _ = _check(score_logits, ids)
    vocab = min(ref_logits.shape[-1], score_logits.shape[-1])
    lps = log_softmax(score_logits[:-1, :vocab])
    pref = np.exp(log_softmax(ref_logits[:-1, :vocab]))
    ll = lps[np.arange(len(ids) - 1), ids[1:]]
    mean = (pref * lps).sum(axis=-1)
    var = (pref * lps ** 2).sum(axis=-1) - mean ** 2
    return float((ll.sum(dtype=np.float64) - mean.sum(dtype=np.float64))
                 / np.sqrt(var.sum(dtype=np.float64)))


def white_box_scores(logits: np.ndarray, ids: np.ndarray) -> dict:
    """All single-model scores from one log-softmax: loglik, logrank, entropy, fast-detectgpt.

    Equivalent to calling each function separately (Fast-DetectGPT in its white-box
    setting, with the same model as reference and scorer), but much cheaper.
    """
    logits, ids = _check(logits, ids)
    lp = log_softmax(logits[:-1])
    p = np.exp(lp)
    rows = np.arange(len(ids) - 1)
    ll = lp[rows, ids[1:]]
    ranks = (lp > ll[:, None]).sum(axis=1) + 1
    mean = (p * lp).sum(axis=-1)
    var = (p * lp ** 2).sum(axis=-1) - mean ** 2
    return {
        "loglik": float(np.mean(ll, dtype=np.float64)),
        "logrank": -float(np.mean(np.log(ranks), dtype=np.float64)),
        "entropy": float(np.mean(mean, dtype=np.float64)),  # mean of sum(p log p) = -entropy
        "fast-detectgpt": float((ll.sum(dtype=np.float64) - mean.sum(dtype=np.float64))
                                / np.sqrt(var.sum(dtype=np.float64))),
    }


def binoculars(observer_logits: np.ndarray, performer_logits: np.ndarray, ids: np.ndarray) -> float:
    """Raw Binoculars score (Hans et al., ICML 2024): log-perplexity / cross-perplexity.

    Follows the official implementation: perplexity of the text under the
    performer, divided by the cross-entropy of the performer's log-probabilities
    against the observer's next-token distribution, averaged over all positions.
    Lower = more likely machine-generated.
    """
    observer_logits, ids = _check(observer_logits, ids)
    performer_logits, _ = _check(performer_logits, ids)
    if observer_logits.shape != performer_logits.shape:
        raise ValueError("observer and performer must share a tokenizer and vocabulary")
    lpp = log_softmax(performer_logits)
    ppl = -lpp[np.arange(len(ids) - 1), ids[1:]].mean(dtype=np.float64)
    p_obs = np.exp(log_softmax(observer_logits))
    x_ppl = -(p_obs * lpp).sum(axis=-1).mean(dtype=np.float64)
    return float(ppl / x_ppl)
