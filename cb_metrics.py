"""BLEU-1..4 and CIDEr-D, implemented from the papers (pure Python, no extra dependency).

* BLEU (Papineni et al., 2002): clipped n-gram precision, geometric mean over n = 1..N,
  corpus-level brevity penalty with the reference length closest to each hypothesis.
  It rewards shared word sequences with any of the references.
* CIDEr-D (Vedantam et al., 2015): TF-IDF weighted n-gram vectors (n = 1..4), cosine with each
  reference, averaged; hypothesis weights clipped by the reference weights, Gaussian length
  penalty (sigma = 6), x10. The IDF is computed over the references of the evaluated split, so
  n-grams that appear for many images count less.

Both follow the conventions of the COCO evaluation code (pycocoevalcap), including its two
small quirks: BLEU's 1e-15 / 1e-9 smoothing constants, and CIDEr-D's length measured as the
number of bigrams. Both were checked against pycocoevalcap's Bleu and Cider scorers on the
1,000 val images and give identical scores; self_test() keeps small hand-checkable cases.

Inputs are already tokenized: a hypothesis is a list of words, references a list of lists.
"""
from __future__ import annotations

import math
from collections import Counter


def ngrams(words: list[str], n_max: int = 4) -> Counter:
    """Count every sequence of 1 to 4 consecutive words in a sentence."""
    c = Counter()
    for k in range(1, n_max + 1):
        for i in range(len(words) - k + 1):
            c[tuple(words[i:i + k])] += 1
    return c


# --------------------------------------------------------------------------------------- BLEU
def bleu(hyps: list[list[str]], refs: list[list[list[str]]], n_max: int = 4) -> list[float]:
    """Corpus BLEU-1..n_max. Returns [BLEU-1, ..., BLEU-n_max]."""
    tiny, small = 1e-15, 1e-9
    # totals over the whole set: matched n-grams, n-grams written, and lengths
    correct = [0] * n_max
    guess = [0] * n_max
    test_len = 0
    ref_len = 0
    for hyp, rs in zip(hyps, refs):
        # an n-gram can be matched at most as many times as it appears in one of the references
        max_counts: dict = {}
        for r in rs:
            for g, c in ngrams(r, n_max).items():
                if c > max_counts.get(g, 0):
                    max_counts[g] = c
        h = ngrams(hyp, n_max)
        for g, c in h.items():
            correct[len(g) - 1] += min(c, max_counts.get(g, 0))
        lh = len(hyp)
        for k in range(1, n_max + 1):
            guess[k - 1] += max(0, lh - k + 1)
        test_len += lh
        ref_len += min((abs(len(r) - lh), len(r)) for r in rs)[1]   # closest reference length
    # BLEU-n = geometric mean of the precisions of 1-grams .. n-grams
    scores = []
    b = 1.0
    for k in range(n_max):
        b *= (correct[k] + tiny) / (guess[k] + small)
        scores.append(b ** (1.0 / (k + 1)))
    # brevity penalty: sentences shorter than the references are penalised
    ratio = (test_len + tiny) / (ref_len + small)
    if ratio < 1:
        scores = [s * math.exp(1 - 1 / ratio) for s in scores]
    return scores


# ------------------------------------------------------------------------------------ CIDEr-D
class CiderD:
    """CIDEr-D with document frequencies taken from a fixed set of reference lists.

    Build it once per split (``CiderD(all_refs_of_split)``), then call ``score`` on hypotheses
    of that split. Reference vectors are cached, so scoring several caption sets on the same
    split (model, baselines, human) costs the reference side only once.
    """

    def __init__(self, refs: list[list[list[str]]], n_max: int = 4, sigma: float = 6.0):
        self.n, self.sigma = n_max, sigma
        self.refs = refs
        # df[g] = for how many images the n-gram g appears in the references
        # (an n-gram used for many images is less informative)
        df: Counter = Counter()
        self._ref_counts = []
        for rs in refs:
            counts = [ngrams(r, n_max) for r in rs]
            self._ref_counts.append(counts)
            for g in set(g for c in counts for g in c):
                df[g] += 1
        self.df = df
        self.log_n_docs = math.log(float(len(refs)))
        self._ref_vecs = [[self._vec(c) for c in counts] for counts in self._ref_counts]

    def _vec(self, counts: Counter):
        """TF-IDF weight of each n-gram of a sentence, the norm per n, and the sentence length."""
        vec = [dict() for _ in range(self.n)]
        norm = [0.0] * self.n
        length = 0
        for g, tf in counts.items():
            k = len(g) - 1
            w = float(tf) * (self.log_n_docs - math.log(max(1.0, self.df.get(g, 0.0))))
            vec[k][g] = w
            norm[k] += w * w
            if k == 1:              # pycocoevalcap's convention: the length counts bigrams
                length += tf
        return vec, [math.sqrt(x) for x in norm], length

    def _sim(self, hv, rv) -> float:
        """Similarity of one generated sentence with one reference (cosine, clipped, length penalty)."""
        (vh, nh, lh), (vr, nr, lr) = hv, rv
        delta = float(lh - lr)
        pen = math.exp(-(delta ** 2) / (2 * self.sigma ** 2))
        total = 0.0
        for k in range(self.n):
            s = 0.0
            ref_k = vr[k]
            for g, w in vh[k].items():
                r = ref_k.get(g)
                if r is not None:
                    s += min(w, r) * r
            if nh[k] != 0 and nr[k] != 0:
                s /= nh[k] * nr[k]
            total += s * pen
        return total / self.n

    def score_one(self, hyp: list[str], i: int, exclude: int | None = None) -> float:
        """CIDEr-D of one sentence against the references of image i (optionally leaving one out)."""
        hv = self._vec(ngrams(hyp, self.n))
        rvs = [v for j, v in enumerate(self._ref_vecs[i]) if j != exclude]
        return 10.0 * sum(self._sim(hv, rv) for rv in rvs) / len(rvs)

    def score(self, hyps: list[list[str]], indices: list[int] | None = None) -> tuple[float, list[float]]:
        """Mean CIDEr-D of hyps[k] against refs[indices[k]] (default: refs[k])."""
        if indices is None:
            indices = list(range(len(hyps)))
        per = [self.score_one(h, i) for h, i in zip(hyps, indices)]
        return sum(per) / max(1, len(per)), per


def consensus_index(refs_one_image: list[list[str]], cider: CiderD, i: int) -> int:
    """Index of the caption with the highest CIDEr-D against the image's other captions."""
    best, best_j = -1.0, 0
    for j, cap in enumerate(refs_one_image):
        s = cider.score_one(cap, i, exclude=j)
        if s > best:
            best, best_j = s, j
    return best_j


def self_test() -> None:
    """Hand-checkable cases. Values for the CIDEr-D case are those of pycocoevalcap's Cider."""
    refs = [[["a", "small", "bird", "with", "a", "red", "head"],
             ["this", "bird", "has", "a", "red", "head"]]]
    hyp = [["a", "small", "bird", "with", "a", "red", "head"]]
    b = bleu(hyp, refs)
    assert abs(b[0] - 1.0) < 1e-9 and abs(b[3] - 1.0) < 1e-9, b
    b = bleu([["bird"]], [[["a", "small", "bird"]]])
    # one correct unigram, brevity penalty exp(1 - 3/1)
    assert abs(b[0] - math.exp(-2)) < 1e-6, b
    # CIDEr-D: identical hypothesis and reference over two images with no shared n-gram.
    # Unigram and bigram cosines are 1, there are no 3- and 4-grams: (1 + 1 + 0 + 0) / 4 x 10.
    c = CiderD([[["red", "head"]], [["blue", "wing"]]])
    assert abs(c.score([["red", "head"]], [0])[0] - 5.0) < 1e-9
    assert c.score([["blue", "wing"]], [0])[0] == 0.0
