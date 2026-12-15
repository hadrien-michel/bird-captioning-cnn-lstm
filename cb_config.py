"""Every setting of the pipeline in one place, with the --smoke overrides."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field


@dataclass
class Config:
    """All the numbers the pipeline uses. Change a value here, not in the code."""

    seed: int = 42
    smoke: bool = False

    # --- data ---
    min_count: int = 5               # a word must appear 5 times in the training captions to be kept
    max_len: int = 32                # longer captions are cut (only about 1 % of them)
    smoke_images: tuple = (48, 16, 16)   # train / val / test images used by --smoke

    # --- encoder ---
    image_size: int = 128
    cache_batch: int = 128
    aux_lambda: float = 10.0         # weight of the attribute loss next to the species loss
    aux_epochs: int = 12
    aux_patience: int = 3
    aux_batch: int = 64
    aux_lr_layer4: float = 1e-4      # small steps for the pretrained block...
    aux_lr_heads: float = 1e-3       # ...bigger steps for the new heads
    aux_weight_decay: float = 1e-4
    aux_dropout: float = 0.2
    probe_epochs: int = 30           # linear probe on the plain ImageNet features

    # --- decoder ---
    emb_dim: int = 256               # size of a word vector
    hidden: int = 512                # size of the LSTM memory
    img_hidden: int = 512            # size of the image once projected
    dropout: float = 0.3
    batch_size: int = 128
    lr: float = 1e-3
    clip: float = 5.0                # gradients are cut to this size to avoid sudden jumps
    max_epochs: int = 12             # upper bound on decoder epochs;
                                     # early stopping on val loss ends a run sooner if it stops improving
    patience: int = 3                # stop after 3 epochs without a better val loss
    bucket_chunk: int = 50           # batches per length-sorted chunk
    beam_width: int = 3

    # --- the four designs compared: which encoder, which image vector, how the image enters ---
    runs: dict = field(default_factory=lambda: {
        "A": {"encoder": "imagenet", "vector": "f", "mode": "par"},
        "B": {"encoder": "finetuned", "vector": "f", "mode": "par"},
        "C": {"encoder": "finetuned", "vector": "f+p", "mode": "par"},
        "D": {"encoder": "finetuned", "vector": "f+p", "mode": "init"},
    })
    # a fifth design, only run on request (--runs E): the image as the first word
    optional_runs: dict = field(default_factory=lambda: {
        "E": {"encoder": "finetuned", "vector": "f+p", "mode": "pre"},
    })

    # --- the classifier that guesses the species from a caption ---
    clf_min_count: int = 3
    clf_epochs: int = 12
    clf_lr: float = 5e-3
    clf_weight_decay: float = 1e-5
    clf_batch: int = 256

    def apply_smoke(self) -> "Config":
        """Shrink everything so the whole pipeline runs in seconds (--smoke)."""
        self.smoke = True
        self.min_count = 1           # with 48 images, almost no word would reach 5
        self.aux_epochs = 1
        self.probe_epochs = 2
        self.max_epochs = 1
        self.clf_epochs = 2
        self.clf_min_count = 1
        self.batch_size = 32
        return self

    def to_dict(self) -> dict:
        """The settings as a plain dictionary."""
        return asdict(self)

    def hash(self, *keys) -> str:
        """Short hash of some settings, used to tell whether a cached artefact is still valid."""
        d = self.to_dict()
        sub = {k: d[k] for k in keys} if keys else d
        return hashlib.sha1(json.dumps(sub, sort_keys=True, default=str).encode()).hexdigest()[:12]
