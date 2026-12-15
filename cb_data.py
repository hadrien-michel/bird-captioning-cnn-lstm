"""Datasets, the padding collate function and the length-bucketed batch sampler.

Shapes and dtypes:
  one image            (3, 128, 128)  float32, ImageNet-normalised
  one encoded caption  (L,)           int64, <sos> w1 .. wn <eos>, n <= 32
  caption batch        (B, L_max)     int64, padded with PAD=0 to the longest caption *of the batch*
  image vector batch   (B, d)         float32 (d = 512 for f, 824 for [f ; p])
  species / attributes (B,) int64 / (B, 312) float32
"""
from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, Sampler

from cb_text import PAD
from cb_utils import epoch_generator

# colour statistics of ImageNet: the pretrained weights expect images normalised with them
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


class BirdImages(Dataset):
    """Photographs, normalised with ImageNet's statistics (what the pretrained weights expect).

    Only a horizontal flip is used as augmentation, and it is applied when the frozen-layer cache
    is computed (cb_encoder): a mirrored bird is the same bird, whereas a colour change would make
    a caption that says "red wings" false, and a random crop could cut off the bill or the tail the
    caption mentions. Fewer than 0.05 % of training captions say "left" or "right".
    """

    def __init__(self, tables, rows: list[int], cub_dir: Path, image_size: int = 128):
        self.t, self.rows, self.dir, self.size = tables, list(rows), Path(cub_dir) / "images", image_size

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, k):
        """Load photo k and return (image, species, attributes, index)."""
        r = self.rows[k]
        img = Image.open(self.dir / f"{self.t.image_ids[r]}.jpg").convert("RGB")
        if img.size != (self.size, self.size):
            img = img.resize((self.size, self.size), Image.BILINEAR)
        # pixels 0-255 -> tensor (3, H, W) in [0, 1] -> ImageNet normalisation
        x = torch.frombuffer(bytearray(img.tobytes()), dtype=torch.uint8)
        x = x.view(self.size, self.size, 3).permute(2, 0, 1).float().div_(255.0)
        x = (x - IMAGENET_MEAN) / IMAGENET_STD
        return (x,
                torch.tensor(self.t.species_id[r], dtype=torch.int64),
                torch.tensor(self.t.attributes[r], dtype=torch.float32),
                torch.tensor(k, dtype=torch.int64))


class CaptionPairs(Dataset):
    """One example = one (image, caption) pair. The image enters as its cached feature vector:
    the encoder is frozen under the decoder, so its output is a fixed function of the photo.

    For training images a second vector, computed on the mirrored photo, is stored; each epoch
    picks one of the two per pair, from a generator seeded by (seed, epoch).
    """

    def __init__(self, image_pos: list[int], captions: list[torch.Tensor], vectors: torch.Tensor,
                 vectors_flip: torch.Tensor | None = None, seed: int = 0):
        assert len(image_pos) == len(captions)
        self.pos = torch.as_tensor(image_pos, dtype=torch.int64)   # which image each caption belongs to
        self.caps = captions
        self.vec = vectors
        self.vec_flip = vectors_flip
        self.seed = seed
        self.flip = torch.zeros(len(captions), dtype=torch.bool)

    def set_epoch(self, epoch: int) -> None:
        """Draw, for this epoch, which pairs use the mirrored photo (half of them, at random)."""
        if self.vec_flip is not None:
            g = epoch_generator(self.seed, epoch, salt=1)
            self.flip = torch.rand(len(self.caps), generator=g) < 0.5

    def lengths(self) -> list[int]:
        """Length of every caption, used to group captions of similar length."""
        return [len(c) for c in self.caps]

    def __len__(self):
        return len(self.caps)

    def __getitem__(self, k):
        """Return (image vector, caption, index) for pair k."""
        p = int(self.pos[k])
        v = self.vec_flip[p] if (self.vec_flip is not None and bool(self.flip[k])) else self.vec[p]
        return v, self.caps[k], k


def collate_captions(batch):
    """Stack the image vectors; pad the captions to the longest one in *this* batch."""
    vecs, caps, idx = zip(*batch)
    v = torch.stack(vecs).float()
    c = pad_sequence(list(caps), batch_first=True, padding_value=PAD)
    return v, c, torch.as_tensor(idx, dtype=torch.int64)


class BucketBatchSampler(Sampler):
    """Shuffle, cut into chunks of `chunk` batches, sort each chunk by length, form batches,
    shuffle the batch order. Little padding, still random, reproducible from (seed, epoch)."""

    def __init__(self, lengths: list[int], batch_size: int, chunk: int = 50, seed: int = 0,
                 shuffle: bool = True):
        self.lengths = torch.as_tensor(lengths)
        self.bs, self.chunk, self.seed, self.shuffle = batch_size, chunk, seed, shuffle
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        """Tell the sampler which epoch it is, so each epoch gets its own (reproducible) order."""
        self.epoch = epoch

    def _batches(self):
        """Build the list of batches (lists of pair indices) for the current epoch."""
        n = len(self.lengths)
        if not self.shuffle:   # evaluation: one fixed order, sorted by length
            order = torch.argsort(self.lengths, stable=True).tolist()
            return [order[i:i + self.bs] for i in range(0, n, self.bs)]
        # training: shuffle everything, then sort by length inside chunks of 50 batches
        g = epoch_generator(self.seed, self.epoch, salt=2)
        perm = torch.randperm(n, generator=g)
        size = self.bs * self.chunk
        batches = []
        for s in range(0, n, size):
            part = perm[s:s + size]
            part = part[torch.argsort(self.lengths[part], stable=True)].tolist()
            batches += [part[i:i + self.bs] for i in range(0, len(part), self.bs)]
        # finally shuffle the order of the batches, so short and long ones are mixed over the epoch
        order = torch.randperm(len(batches), generator=g).tolist()
        return [batches[i] for i in order]

    def __iter__(self):
        """Hand the batches of this epoch to the DataLoader, one by one."""
        return iter(self._batches())

    def __len__(self):
        return (len(self.lengths) + self.bs - 1) // self.bs
