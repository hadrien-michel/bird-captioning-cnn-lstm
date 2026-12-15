"""Species-from-caption: a measure that a caption written without looking at the bird cannot win.

A linear classifier reads a caption (TF-IDF weighted unigrams and bigrams) and predicts one of
the 200 species. It is trained on training captions only, and the epoch is chosen on the val
human captions. It is high only when the caption contains species-discriminative content that
is true for this bird's species; a constant caption names the same species for every image and
scores about 1/200.

Cross-fitting removes a leak. The nearest-neighbour baseline outputs a *training* caption; a
classifier trained on that very caption recognises it, and the baseline then scores above the
human captions. The training images are split into
two folds, stratified by species, and one classifier is trained per fold. A retrieved caption is
scored by the classifier of the other fold, which never saw it. Every other caption (model,
constant, human) is scored by the average of the two folds' probabilities, so every row uses
classifiers of the same strength.
A third classifier on all training captions is reported to show the size of that leak.
"""
from __future__ import annotations

import math
import random
from collections import Counter

import torch
import torch.nn as nn
import torch.nn.functional as F

from cb_utils import epoch_generator, log


def caption_ngrams(tokens: list[str]) -> list[str]:
    """The words of a caption and its pairs of neighbouring words ("white belly")."""
    return tokens + [a + " " + b for a, b in zip(tokens, tokens[1:])]


class NgramTfidf:
    """Turns a caption into a weighted bag of words and word pairs (TF-IDF)."""

    def __init__(self, train_captions_tok, min_count: int):
        # count the words / word pairs of the training captions; rare ones are dropped
        df = Counter()
        tf = Counter()
        for toks in train_captions_tok:
            g = caption_ngrams(toks)
            tf.update(g)
            df.update(set(g))
        feats = sorted(w for w, c in tf.items() if c >= min_count)
        self.index = {w: i for i, w in enumerate(feats)}
        n = len(train_captions_tok)
        # IDF: a word found in many captions ("bird", "has") gets a small weight
        self.idf = torch.tensor([math.log((1 + n) / (1 + df[w])) + 1.0 for w in feats])

    def __len__(self):
        return len(self.index)

    def rows(self, captions_tok):
        """One (feature ids, L2-normalised TF-IDF weights) pair per caption."""
        out = []
        for toks in captions_tok:
            c = Counter(self.index[g] for g in caption_ngrams(toks) if g in self.index)
            ids = torch.tensor(list(c.keys()), dtype=torch.int64)
            if len(c):
                w = torch.tensor(list(c.values()), dtype=torch.float32) * self.idf[ids]
            else:
                w = torch.zeros(0)
            out.append((ids, w / w.norm() if len(c) else w))
        return out


def pack(rows):
    """List of (ids, weights) -> (flat ids, offsets, flat weights) for nn.EmbeddingBag."""
    lens = torch.tensor([len(i) for i, _ in rows], dtype=torch.int64)
    offsets = torch.cat([torch.zeros(1, dtype=torch.int64), lens.cumsum(0)[:-1]])
    return (torch.cat([i for i, _ in rows]), offsets, torch.cat([w for _, w in rows]))


class TextClassifier(nn.Module):
    """A linear classifier: one score per species, as a weighted sum over the caption's n-grams."""

    def __init__(self, n_features: int, n_classes: int):
        super().__init__()
        self.bag = nn.EmbeddingBag(n_features, n_classes, mode="sum")
        nn.init.zeros_(self.bag.weight)
        self.bias = nn.Parameter(torch.zeros(n_classes))

    def forward(self, ids, offsets, weights):
        """Encoded captions -> one score per species."""
        return self.bag(ids, offsets, per_sample_weights=weights) + self.bias


class SpeciesClassifier:
    """Trains a TextClassifier on training captions; keeps the epoch that is best on val."""

    def __init__(self, name, train_tok, train_y, val_tok, val_y, n_classes, cfg):
        self.name = name
        self.vec = NgramTfidf(train_tok, cfg.clf_min_count)
        torch.manual_seed(cfg.seed)
        self.model = TextClassifier(len(self.vec), n_classes)
        opt = torch.optim.AdamW(self.model.parameters(), lr=cfg.clf_lr,
                                weight_decay=cfg.clf_weight_decay)
        tr = self.vec.rows(train_tok)
        va = self.vec.rows(val_tok)
        ytr = torch.as_tensor(train_y)
        yva = torch.as_tensor(val_y)
        best_acc, best_state, best_epoch = -1.0, None, 0
        n = len(train_y)
        for epoch in range(1, cfg.clf_epochs + 1):
            self.model.train()
            perm = torch.randperm(n, generator=epoch_generator(cfg.seed, epoch, salt=31))
            for s in range(0, n, cfg.clf_batch):
                k = perm[s:s + cfg.clf_batch]
                loss = F.cross_entropy(self.model(*pack([tr[i] for i in k.tolist()])), ytr[k])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            # accuracy on the human val captions decides which epoch is kept
            acc = (self._proba(va).argmax(1) == yva).float().mean().item()
            if acc > best_acc:
                best_acc, best_epoch = acc, epoch
                best_state = {k: v.clone() for k, v in self.model.state_dict().items()}
        self.model.load_state_dict(best_state)
        self.val_acc, self.best_epoch = best_acc, best_epoch
        log(f"  species classifier '{name}': {len(train_y)} training captions, {len(self.vec)} "
            f"n-gram features, val human-caption top-1 {best_acc:.3f} (epoch {best_epoch})")

    @torch.no_grad()
    def _proba(self, rows, batch: int = 4096) -> torch.Tensor:
        """Probability of each species, for already-encoded captions."""
        self.model.eval()
        return torch.cat([F.softmax(self.model(*pack(rows[s:s + batch])), dim=1)
                          for s in range(0, len(rows), batch)])

    def predict_proba(self, captions_tok) -> torch.Tensor:
        """Probability of each species, for tokenized captions."""
        return self._proba(self.vec.rows(captions_tok))


def species_folds(train_rows: list[int], species_id: list[int], seed: int) -> dict[int, int]:
    """Two folds of training images, stratified by species: row -> 0 or 1."""
    by_sp: dict[int, list[int]] = {}
    for r in train_rows:
        by_sp.setdefault(species_id[r], []).append(r)
    rng = random.Random(seed)
    fold, turn = {}, 0
    for s in sorted(by_sp):
        rows = sorted(by_sp[s])
        rng.shuffle(rows)
        for r in rows:             # alternate, carrying the turn over species with odd counts
            fold[r] = turn % 2
            turn += 1
    return fold


class SpeciesProbe:
    """The three classifiers (full, fold 0, fold 1) and the scoring rules."""

    def __init__(self, tables, train_rows, val_rows, tokcache, cfg):
        sp = tables.species_id
        self.fold = species_folds(train_rows, sp, cfg.seed)

        def caps(rows):
            """All the captions of these images, with their species as label."""
            tok, y = [], []
            for r in rows:
                for t in tokcache[r]:
                    tok.append(t)
                    y.append(sp[r])
            return tok, y

        vt, vy = caps(val_rows)
        n_cls = len(tables.species_names)
        # one classifier on all training captions, and one per half (fold) of the training images
        self.full = SpeciesClassifier("all train", *caps(train_rows), vt, vy, n_cls, cfg)
        self.folds = [SpeciesClassifier(f"fold {f}", *caps([r for r in train_rows if self.fold[r] == f]),
                                        vt, vy, n_cls, cfg) for f in (0, 1)]

    def score(self, captions_tok, true_species, source_rows=None) -> dict:
        """Top-1 / top-5 accuracy. If source_rows is given (captions retrieved from training
        images), each caption is scored by the fold classifier that did not see it."""
        y = torch.as_tensor(true_species)
        p0 = self.folds[0].predict_proba(captions_tok)
        p1 = self.folds[1].predict_proba(captions_tok)
        if source_rows is None:
            p = (p0 + p1) / 2      # captions not taken from the training set: average of both halves
        else:
            # a caption retrieved from a fold-0 image is scored by classifier 1, and the reverse
            use1 = torch.tensor([self.fold.get(r, 0) == 0 for r in source_rows])
            p = torch.where(use1[:, None], p1, p0)
        pf = self.full.predict_proba(captions_tok)
        top5 = p.topk(5, dim=1).indices
        return {"species_top1": (p.argmax(1) == y).float().mean().item(),
                "species_top5": (top5 == y[:, None]).any(1).float().mean().item(),
                "species_top1_fullclf": (pf.argmax(1) == y).float().mean().item()}
