"""Tables, tokenizer and vocabulary (pure Python, no torch).

One *example* for the decoder is one (image, caption) pair: 49,940 training pairs per epoch.
Every caption is used in every epoch, and the val loss is averaged over all 10,000 val pairs,
which makes it less noisy than one random caption per image. Evaluation is per image: one
generated caption per image, scored against all ten human captions.
"""
from __future__ import annotations

import csv
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

# the four special tokens always have these numbers
PAD, SOS, EOS, UNK = 0, 1, 2, 3
SPECIALS = ["<pad>", "<sos>", "<eos>", "<unk>"]

_WORD = re.compile(r"[a-z]+")   # a "word" is a run of letters


def tokenize(text: str) -> list[str]:
    """Lowercase, keep runs of letters. Punctuation and digits are dropped.

    The same function tokenizes references and generated captions before BLEU / CIDEr-D,
    as the COCO evaluation code tokenizes both sides the same way.
    """
    return _WORD.findall(text.lower())


@dataclass
class Tables:
    """The three CSV files, joined on image_id. Row order = images.csv order."""

    image_ids: list[int]
    species_id: list[int]            # 0-based (species_id - 1)
    species_names: list[str]         # indexed by 0-based species id
    split: list[str]                 # 'train' / 'val' / 'test'
    captions: list[list[str]]        # raw caption strings, 10 per image
    attributes: list[list[int]]      # 312 x {0,1} per image
    attribute_names: list[str]
    index_of: dict[int, int] = field(default_factory=dict)  # image_id -> row

    def indices(self, split: str) -> list[int]:
        """Rows of the images that belong to one split ('train', 'val' or 'test')."""
        return [i for i, s in enumerate(self.split) if s == split]


def load_tables(cub_dir: Path) -> Tables:
    """Read the CUB files and gather, for each image, its species, split, captions and attributes."""
    # images.csv: one row per image, in a fixed order that every other table follows
    with open(cub_dir / "images.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    image_ids = [int(r["image_id"]) for r in rows]
    index_of = {iid: i for i, iid in enumerate(image_ids)}
    species_id = [int(r["species_id"]) - 1 for r in rows]
    names = {}
    for r in rows:
        names[int(r["species_id"]) - 1] = r["species"]
    species_names = [names[k] for k in range(len(names))]
    split = [r["split"] for r in rows]

    # captions.csv: ten rows per image, attached to the right image through image_id
    captions: list[list[str]] = [[] for _ in image_ids]
    with open(cub_dir / "captions.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            captions[index_of[int(r["image_id"])]].append(r["caption"])

    # attributes.csv: 312 yes/no columns per image
    attributes: list[list[int]] = [[] for _ in image_ids]
    with open(cub_dir / "attributes.csv", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)                # skip the header line
        for r in reader:
            attributes[index_of[int(r[0])]] = [int(x) for x in r[1:]]

    with open(cub_dir / "attribute_names.txt", encoding="utf-8") as f:
        attribute_names = [line.strip() for line in f if line.strip()]

    t = Tables(image_ids, species_id, species_names, split, captions, attributes,
               attribute_names, index_of)
    _check_tables(t)
    return t


def _check_tables(t: Tables) -> None:
    """Stop at once if the data is not the expected one (wrong split sizes, missing captions...)."""
    counts = Counter(t.split)
    assert counts == {"train": 4994, "val": 1000, "test": 5794}, f"unexpected split sizes {counts}"
    assert all(len(c) == 10 for c in t.captions), "every image must have ten captions"
    assert all(len(a) == 312 for a in t.attributes), "every image must have 312 attributes"
    assert len(t.attribute_names) == 312
    assert len(t.species_names) == 200


class Vocabulary:
    """Word <-> id. Four special tokens at fixed positions: PAD=0, SOS=1, EOS=2, UNK=3."""

    def __init__(self, itos: list[str]):
        assert itos[:4] == SPECIALS
        self.itos = list(itos)                               # id -> word
        self.stoi = {w: i for i, w in enumerate(self.itos)}  # word -> id

    @classmethod
    def build(cls, tokenized_captions, min_count: int) -> "Vocabulary":
        """Keep the training words seen at least `min_count` times."""
        counts = Counter(w for toks in tokenized_captions for w in toks)
        # Sorted by decreasing count, then alphabetically: the same ids on every machine.
        words = sorted((w for w, c in counts.items() if c >= min_count), key=lambda w: (-counts[w], w))
        return cls(SPECIALS + words)

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, tokens: list[str], max_len: int) -> list[int]:
        """<sos> w1 .. wn <eos>, with n truncated to max_len words."""
        ids = [self.stoi.get(w, UNK) for w in tokens[:max_len]]   # unknown words become <unk>
        return [SOS] + ids + [EOS]

    def decode(self, ids) -> list[str]:
        """Ids -> words, stopping at <eos>. <unk> is written 'unk' so that it survives tokenize()."""
        out = []
        for i in ids:
            i = int(i)
            if i == EOS:
                break
            if i in (PAD, SOS):
                continue
            out.append("unk" if i == UNK else self.itos[i])
        return out


def vocabulary_report(train_tok, val_tok, thresholds=(1, 2, 3, 5, 10)) -> dict:
    """Distinct training words, words kept at each threshold, and the val token UNK rate.

    Computed on train and val only: the test captions are never looked at here.
    """
    counts = Counter(w for toks in train_tok for w in toks)
    val_tokens = [w for toks in val_tok for w in toks]
    rows = []
    for k in thresholds:
        # for each possible threshold: how many words survive, and how much val text they miss
        kept = {w for w, c in counts.items() if c >= k}
        unk = sum(1 for w in val_tokens if w not in kept)
        rows.append({"min_count": k, "words_kept": len(kept),
                     "val_unk_rate": unk / max(1, len(val_tokens))})
    lengths = sorted(len(t) for t in train_tok)

    def pct(p):
        """Caption length below which a share p of the captions falls."""
        return lengths[min(len(lengths) - 1, int(p * len(lengths)))]

    return {"train_captions": len(train_tok), "distinct_train_words": len(counts),
            "thresholds": rows,
            "length_median": pct(0.5), "length_p95": pct(0.95), "length_p99": pct(0.99),
            "length_max": lengths[-1]}
