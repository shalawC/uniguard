import math
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from uniguard import zeroshot  # noqa: E402
from uniguard.datasets import Record  # noqa: E402
from uniguard.detectors import (  # noqa: E402
    DEFAULTS, Binoculars, Entropy, FastDetectGPT, HFClassifier, LogLikelihood, LogRank, build,
)
from uniguard.evaluate import evaluate_detector  # noqa: E402

ALPHABET = "abcdefghijklmnopqrstuvwxyz "


class BigramLM:
    """Toy logits source: next-token logits depend only on the current token."""

    def __init__(self, seed=0, vocab=32, name="bigram"):
        self.name = name
        self.vocab = vocab
        self.W = np.random.default_rng(seed).normal(0, 3, size=(vocab, vocab))

    def tokenize(self, text):
        return [ALPHABET.index(c) if c in ALPHABET else self.vocab - 1 for c in text]

    def forward(self, text):
        ids = np.array(self.tokenize(text), dtype=np.int64)
        return self.W[ids], ids

    def greedy_text(self, start="t", n=40):
        out = [ALPHABET.index(start)]
        for _ in range(n - 1):
            row = self.W[out[-1]][: len(ALPHABET)]
            out.append(int(np.argmax(row)))
        return "".join(ALPHABET[i] for i in out)


def naive_fast_detectgpt(ref, score, ids):
    ll = mean = var = 0.0
    for t in range(len(ids) - 1):
        lps = score[t] - np.log(np.exp(score[t]).sum())
        pr = np.exp(ref[t]) / np.exp(ref[t]).sum()
        ll += lps[ids[t + 1]]
        m = float((pr * lps).sum())
        mean += m
        var += float((pr * lps ** 2).sum()) - m * m
    return (ll - mean) / math.sqrt(var)


def naive_binoculars(obs, perf, ids):
    nll = [-(perf[t] - np.log(np.exp(perf[t]).sum()))[ids[t + 1]] for t in range(len(ids) - 1)]
    xent = []
    for t in range(len(ids)):
        po = np.exp(obs[t]) / np.exp(obs[t]).sum()
        lpp = perf[t] - np.log(np.exp(perf[t]).sum())
        xent.append(-(po * lpp).sum())
    return float(np.mean(nll) / np.mean(xent))


class ZeroShotMathTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.T, self.V = 12, 9
        self.ref = rng.normal(size=(self.T, self.V))
        self.score = rng.normal(size=(self.T, self.V))
        self.ids = rng.integers(0, self.V, size=self.T)

    def test_log_softmax(self):
        lp = zeroshot.log_softmax(self.score)
        np.testing.assert_allclose(np.exp(lp).sum(axis=-1), 1.0, rtol=1e-12)

    def test_uniform_logits(self):
        z = np.zeros((6, 7))
        ids = np.array([0, 3, 1, 6, 2, 5])
        self.assertAlmostEqual(zeroshot.loglikelihood(z, ids), -math.log(7))
        self.assertAlmostEqual(zeroshot.entropy(z, ids), -math.log(7))

    def test_logrank(self):
        row = np.array([5.0, 4.0, 3.0, 2.0, 1.0])
        logits = np.stack([row, row, row])
        ids = np.array([0, 0, 2])  # predicted tokens: 0 (rank 1) then 2 (rank 3)
        self.assertAlmostEqual(zeroshot.logrank(logits, ids), -(math.log(1) + math.log(3)) / 2)

    def test_fast_detectgpt_matches_naive(self):
        self.assertAlmostEqual(
            zeroshot.fast_detectgpt(self.ref, self.score, self.ids),
            naive_fast_detectgpt(self.ref, self.score, self.ids), places=10)

    def test_fast_detectgpt_matches_sampling(self):
        """The analytic criterion equals the z-score of log p(x) among samples x~ ~ q."""
        rng = np.random.default_rng(2)
        T, V, N = 30, 8, 40000
        ref = rng.normal(size=(T, V))
        score = rng.normal(size=(T, V))
        ids = rng.integers(0, V, size=T)
        lps = zeroshot.log_softmax(score[:-1])
        pref = np.exp(zeroshot.log_softmax(ref[:-1]))
        sampled = np.zeros(N)
        for t in range(T - 1):
            draws = rng.choice(V, size=N, p=pref[t])
            sampled += lps[t, draws]
        observed = lps[np.arange(T - 1), ids[1:]].sum()
        z = (observed - sampled.mean()) / sampled.std()
        self.assertAlmostEqual(zeroshot.fast_detectgpt(ref, score, ids), z, delta=0.05)

    def test_white_box_scores_match_individual_functions(self):
        got = zeroshot.white_box_scores(self.score, self.ids)
        self.assertAlmostEqual(got["loglik"], zeroshot.loglikelihood(self.score, self.ids), places=10)
        self.assertAlmostEqual(got["logrank"], zeroshot.logrank(self.score, self.ids), places=10)
        self.assertAlmostEqual(got["entropy"], zeroshot.entropy(self.score, self.ids), places=10)
        self.assertAlmostEqual(got["fast-detectgpt"],
                               zeroshot.fast_detectgpt(self.score, self.score, self.ids), places=10)

    def test_binoculars_matches_naive(self):
        self.assertAlmostEqual(
            zeroshot.binoculars(self.ref, self.score, self.ids),
            naive_binoculars(self.ref, self.score, self.ids), places=10)

    def test_input_validation(self):
        with self.assertRaises(ValueError):
            zeroshot.loglikelihood(np.zeros((1, 4)), np.array([0]))
        with self.assertRaises(ValueError):
            zeroshot.binoculars(np.zeros((3, 4)), np.zeros((3, 5)), np.array([0, 1, 2]))


class DetectorPlumbingTests(unittest.TestCase):
    def test_detectors_return_one_score_per_text(self):
        lm = BigramLM()
        texts = ["hello world", "a", "the cat sat"]
        for det in (LogLikelihood(lm), LogRank(lm), Entropy(lm), FastDetectGPT(lm),
                    Binoculars(lm, BigramLM(seed=5))):
            scores = det(texts)
            self.assertEqual(len(scores), 3)
            self.assertTrue(math.isnan(scores[1]), type(det).__name__)
            self.assertTrue(all(math.isfinite(s) for s in (scores[0], scores[2])))

    def test_model_text_scores_higher_than_random_text(self):
        lm = BigramLM()
        machine = lm.greedy_text()
        rng = np.random.default_rng(3)
        human = "".join(rng.choice(list(ALPHABET), size=40))
        for det in (LogLikelihood(lm), LogRank(lm), FastDetectGPT(lm)):
            m, h = det([machine, human])
            self.assertGreater(m, h, type(det).__name__)

    def test_binoculars_is_negated_raw_score(self):
        det = Binoculars(BigramLM(seed=1), BigramLM(seed=2))
        self.assertAlmostEqual(det(["some text"])[0], -det.raw("some text"))

    def test_tokenizer_mismatch_is_an_error(self):
        class OtherTokenizer(BigramLM):
            def tokenize(self, text):
                return [0] + super().tokenize(text)[:-1]

        with self.assertRaises(RuntimeError):
            FastDetectGPT(BigramLM(), OtherTokenizer(seed=4))(["some text"])

    def test_classifier_label_choice(self):
        pick = HFClassifier._pick_label
        self.assertEqual(pick({0: "Human", 1: "ChatGPT"}, None), 1)
        self.assertEqual(pick({0: "Fake", 1: "Real"}, None), 0)
        self.assertEqual(pick({0: "LABEL_0", 1: "LABEL_1"}, "LABEL_1"), 1)
        with self.assertRaises(ValueError):
            pick({0: "LABEL_0", 1: "LABEL_1"}, None)

    def test_build_rejects_unknown_names(self):
        self.assertIn("fast-detectgpt", DEFAULTS)
        with self.assertRaises(ValueError):
            build("not-a-detector")

    def test_harness_drops_unscorable_texts(self):
        recs = [Record("the cat sat on the mat", 1), Record("a", 1),
                Record("zq xj vk", 0), Record("b", 0)]
        rows = evaluate_detector(recs, LogLikelihood(BigramLM()), policies=(None,))
        self.assertEqual(rows[0]["n_unscored"], 2)
        self.assertEqual(rows[0]["n_machine"], 1)


if __name__ == "__main__":
    unittest.main()
