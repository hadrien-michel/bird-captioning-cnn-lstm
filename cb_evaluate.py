"""Judging captions: every measure for one caption set, the baselines, the selection rule, figures.

Each caption set is scored the same way:
  BLEU-1..4 and CIDEr-D against the ten references of each image (cb_metrics);
  species-from-caption top-1 / top-5, cross-fitted (cb_probes);
  attribute fact-check: fact precision, shuffled-image control, grounding gap (cb_factcheck);
  distinct captions, distinct words, mean length, share copied verbatim from the training set.
"""
from __future__ import annotations

from collections import Counter

import numpy as np
import torch

from cb_metrics import CiderD, bleu, consensus_index


class Judge:
    """Scores caption sets on one split (val or test)."""

    def __init__(self, rows, refs_tok, species, probe, factchecker, train_caption_set):
        self.rows = list(rows)
        self.refs = refs_tok                      # list (per image) of 10 token lists
        self.species = species                    # true species per image
        self.cider = CiderD(refs_tok)
        self.probe = probe
        self.fc = factchecker
        self.train_set = train_caption_set

    def score(self, hyps_tok, source_rows=None, refs=None, cider=None) -> dict:
        """Every measure for one set of captions (one caption per image of the split)."""
        refs = refs or self.refs
        cider = cider or self.cider
        # 1. overlap with the human captions
        b = bleu(hyps_tok, refs)
        c, _ = cider.score(hyps_tok)
        out = {"bleu1": b[0], "bleu2": b[1], "bleu3": b[2], "bleu4": b[3], "cider": c}
        # 2. does the caption say something true and specific about this bird?
        out.update(self.probe.score(hyps_tok, self.species, source_rows))
        out.update(self.fc.report(hyps_tok, self.rows))
        # 3. variety: how many different captions and words, and how many are copies of training captions
        strings = [" ".join(h) for h in hyps_tok]
        out["distinct_captions"] = len(set(strings))
        out["distinct_words"] = len(set(w for h in hyps_tok for w in h))
        out["mean_length"] = float(np.mean([len(h) for h in hyps_tok]))
        out["copied_from_train"] = sum(s in self.train_set for s in strings) / max(1, len(strings))
        out["n_images"] = len(hyps_tok)
        return out

    def human(self) -> dict:
        """One human caption per image (the first), against the other nine."""
        hyps = [r[0] for r in self.refs]
        others = [r[1:] for r in self.refs]
        return self.score(hyps, refs=others, cider=CiderD(others))


def most_common_caption(train_caps_tok) -> list[str]:
    """The caption that appears most often in the training set (the constant baseline)."""
    c = Counter(" ".join(t) for t in train_caps_tok)
    return c.most_common(1)[0][0].split()


def nearest_neighbour_captions(query_f, train_f, train_rows, train_refs, train_cider):
    """For each query image: the training image with the highest cosine similarity of the
    encoder features, and that neighbour's consensus caption (highest CIDEr-D against its
    other nine). Returns (captions, neighbour rows)."""
    # cosine similarity = dot product of vectors scaled to length 1
    q = torch.nn.functional.normalize(query_f.float(), dim=1)
    t = torch.nn.functional.normalize(train_f.float(), dim=1)
    nn_idx = []
    for s in range(0, len(q), 1024):
        nn_idx.append((q[s:s + 1024] @ t.T).argmax(1))
    nn_idx = torch.cat(nn_idx).tolist()
    # each neighbour's consensus caption is computed once, then reused
    consensus = {}
    caps, rows = [], []
    for j in nn_idx:
        if j not in consensus:
            consensus[j] = train_refs[j][consensus_index(train_refs[j], train_cider, j)]
        caps.append(consensus[j])
        rows.append(train_rows[j])
    return caps, rows


def select(candidates: dict[str, dict]) -> tuple[str, str]:
    """The selection rule, fixed before the full run and applied on val:
    1. exclude a candidate whose shuffled-image loss gap is <= 0 (it ignores the image);
    2. rank by cross-fitted species-from-caption top-1;
    3. within 1 point of the best, prefer the higher CIDEr-D.
    Returns (chosen key, explanation)."""
    ok = {k: m for k, m in candidates.items() if m.get("shuffle_gap", 1.0) > 0}
    excluded = sorted(set(candidates) - set(ok))
    if not ok:
        ok = candidates
    # candidates within 1 point of the best species score; among them, the best CIDEr-D wins
    best_sp = max(m["species_top1"] for m in ok.values())
    close = {k: m for k, m in ok.items() if m["species_top1"] >= best_sp - 0.01}
    choice = max(sorted(close), key=lambda k: close[k]["cider"])
    why = (f"species top-1 best {best_sp:.3f}; within 1 point: {sorted(close)}; "
           f"highest CIDEr-D among them: {choice}")
    if excluded:
        why += f"; excluded (shuffled-image gap <= 0): {excluded}"
    return choice, why


# ------------------------------------------------------------------------------- figures
def plot_curves(histories: dict, path, title: str) -> None:
    """Train loss (left) and val loss (right) per epoch, one line per run."""
    import matplotlib
    matplotlib.use("Agg")           # draw to a file, no window needed
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for name, h in histories.items():
        if not h:
            continue
        e = [r["epoch"] for r in h]
        ax[0].plot(e, [r["train_loss"] for r in h], "-o", label=name)
        ax[1].plot(e, [r["val_loss"] for r in h], "-o", label=name)
    for a, t in zip(ax, ("train loss", "val loss")):
        a.set_xlabel("epoch")
        a.set_title(t)
        a.legend(fontsize=8)
        a.grid(alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_examples(image_paths, model_caps, human_caps, path, title) -> None:
    """A grid of photos, each with the model's caption and one human caption."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    n = len(image_paths)
    fig, axes = plt.subplots(2, (n + 1) // 2, figsize=(4.4 * ((n + 1) // 2), 11))
    for ax, p, m, h in zip(axes.flat, image_paths, model_caps, human_caps):
        ax.imshow(Image.open(p))
        ax.axis("off")
        ax.set_title(_wrap("model: " + m) + "\n" + _wrap("human: " + h), fontsize=7, loc="left")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _wrap(s, width=48):
    """Cut a long caption into lines of about `width` characters for the figure."""
    words, lines, cur = s.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > width:
            lines.append(cur)
            cur = w
        else:
            cur = (cur + " " + w).strip()
    lines.append(cur)
    return "\n".join(lines)
