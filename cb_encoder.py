"""The CNN encoder: ResNet-18 with ImageNet weights, a frozen trunk, a fine-tuned last block.

  photo (3,128,128) -> conv1..layer3 (frozen, always eval) -> layer3 maps (256,8,8)   [cache A]
  layer3 maps -> layer4 -> global average pool -> f (512)                            [cache B]
                                             -> attribute head -> p = sigmoid (312)  [cache B]

* conv1..layer3 are frozen for good: requires_grad=False *and* eval mode. Freezing weights does
  not freeze batch normalisation: a BN layer in train mode keeps updating its running mean and
  variance. FrozenTrunk.train() therefore always puts the trunk in eval mode, and
  check_frozen_bn() asserts that the running statistics do not move during a training step.
* Their output is a fixed function of the pixels, so it is computed once for every photo (and
  for the mirrored photo of every training image) and cached: cache A.
* layer4 is fine-tuned once on an auxiliary task, species (200-way CE) + the 312 per-image CUB
  attributes (BCE): L = CE + lambda * BCE. lambda = 10 puts the two terms on the same scale
  (the mean BCE over 312 mostly-zero attributes is about 0.25, the species CE about 2-3);
  it was not tuned. The fine-tune runs layer4 only, on cache A, which is what makes it cheap on
  a CPU. Then layer4 is frozen too, and f and p are cached for every photo: cache B.
* The plain ImageNet layer4 is kept as the baseline encoder (run A). The auxiliary task is
  measured against it on val twice: here, with a linear probe on the plain features (species
  top-1, attribute mAP), and at caption level, run A vs run B.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from cb_utils import epoch_generator, log


def load_resnet18():
    """ResNet-18 with its ImageNet weights (downloaded once by torchvision, then cached)."""
    from torchvision.models import ResNet18_Weights, resnet18
    return resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)


class FrozenTrunk(nn.Module):
    """conv1 .. layer3 of ResNet-18. No gradient, and eval mode whatever train() is asked."""

    def __init__(self, net):
        super().__init__()
        # the first part of the network, up to layer3 included
        self.body = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool,
                                  net.layer1, net.layer2, net.layer3)
        for p in self.body.parameters():
            p.requires_grad_(False)          # these weights never change
        self.train(False)

    def train(self, mode: bool = True):
        return super().train(False)      # batch norm stays in eval mode: running stats frozen

    def forward(self, x):
        """Photos -> layer3 maps."""
        return self.body(x)


def check_frozen_bn(trunk: FrozenTrunk, x: torch.Tensor) -> None:
    """Self-check: a forward pass after trunk.train() must leave every BN statistic unchanged."""
    bns = [m for m in trunk.modules() if isinstance(m, nn.BatchNorm2d)]
    # remember the batch-norm statistics, ask for train mode, run one batch, compare
    before = [(m.running_mean.clone(), m.running_var.clone(), int(m.num_batches_tracked)) for m in bns]
    trunk.train()
    trunk(x)
    for m, (mu, var, nb) in zip(bns, before):
        assert torch.equal(m.running_mean, mu) and torch.equal(m.running_var, var), "frozen BN drifted"
        assert int(m.num_batches_tracked) == nb
    assert not any(p.requires_grad for p in trunk.parameters())
    # and the control: the same layer in train mode *would* have moved
    probe = copy.deepcopy(bns[0]).train()
    mu0 = probe.running_mean.clone()
    probe(torch.randn(4, probe.num_features, 8, 8) * 3 + 1)
    assert not torch.equal(probe.running_mean, mu0)
    log(f"[check] frozen trunk: {len(bns)} BatchNorm layers in eval mode, running stats unchanged "
        f"after a train-mode forward (a train-mode BN would have drifted)")


@torch.no_grad()
def compute_layer3_cache(trunk: FrozenTrunk, dataset, is_train: list[bool], batch: int) -> dict:
    """Layer3 maps (fp16) of every photo, plus the mirrored photo of each training image."""
    trunk.eval()
    n = len(dataset)
    # flip_slot[k] = where the mirrored version of photo k is stored (-1: no mirror, not a train photo)
    flip_slot = torch.full((n,), -1, dtype=torch.int64)
    n_flip = 0
    for k in range(n):
        if is_train[k]:
            flip_slot[k] = n_flip
            n_flip += 1
    maps = maps_flip = None
    loader = DataLoader(dataset, batch_size=batch, shuffle=False, num_workers=0)
    done = 0
    for x, _, _, k in loader:
        m = trunk(x)
        if maps is None:     # first batch: now we know the output shape, allocate the storage
            maps = torch.empty((n,) + tuple(m.shape[1:]), dtype=torch.float16)
            maps_flip = torch.empty((n_flip,) + tuple(m.shape[1:]), dtype=torch.float16)
        maps[k] = m.half()
        # training photos: also store the maps of the mirrored photo
        sel = flip_slot[k] >= 0
        if sel.any():
            maps_flip[flip_slot[k][sel]] = trunk(torch.flip(x[sel], dims=[3])).half()
        done += len(k)
        if done % (batch * 20) < batch:
            log(f"  layer3 cache: {done}/{n} photos")
    return {"maps": maps, "maps_flip": maps_flip, "flip_slot": flip_slot}


class AuxNet(nn.Module):
    """layer4 + pooling + two heads (species, attributes), trained on cached layer3 maps."""

    def __init__(self, layer4: nn.Module, n_species: int, n_attr: int, dropout: float):
        super().__init__()
        self.layer4 = layer4
        self.drop = nn.Dropout(dropout)
        self.species = nn.Linear(512, n_species)   # guesses the species
        self.attr = nn.Linear(512, n_attr)         # guesses the 312 attributes

    def features(self, m3):
        """The image vector f: layer4, then the average over the spatial positions."""
        return self.layer4(m3).mean(dim=(2, 3))      # global average pool -> (B, 512)

    def heads(self, f):
        """Species scores and attribute scores computed from f."""
        h = self.drop(f)
        return self.species(h), self.attr(h)

    def forward(self, m3):
        """layer3 maps -> (image vector f, species scores, attribute scores)."""
        f = self.features(m3)
        return (f,) + self.heads(f)


def aux_loss(sp_logits, at_logits, species, attrs, lam):
    """Auxiliary loss: species error + lambda x attribute error."""
    return F.cross_entropy(sp_logits, species) + lam * F.binary_cross_entropy_with_logits(at_logits, attrs)


def mean_average_precision(scores: np.ndarray, labels: np.ndarray) -> float:
    """Macro mean of the average precision of each attribute (columns with a positive only)."""
    aps = []
    for j in range(labels.shape[1]):
        y = labels[:, j]
        npos = y.sum()
        if npos == 0:
            continue
        # rank the images by score; precision is read at each image that really has the attribute
        order = np.argsort(-scores[:, j], kind="stable")
        hits = y[order]
        prec = np.cumsum(hits) / np.arange(1, len(hits) + 1)
        aps.append(float((prec * hits).sum() / npos))
    return float(np.mean(aps)) if aps else float("nan")


class AuxTask:
    """Everything the auxiliary fine-tune needs, as train_epoch / validate callbacks for fit()."""

    def __init__(self, net: AuxNet, cache: dict, pos_train, pos_val, species, attrs, cfg):
        self.net, self.cache, self.cfg = net, cache, cfg
        self.pos_train = torch.as_tensor(pos_train)
        self.pos_val = torch.as_tensor(pos_val)
        self.species = species          # (N,) int64 over cache positions
        self.attrs = attrs              # (N, 312) float32

    def batch_maps(self, pos, flips):
        """Cached layer3 maps of a batch, taking the mirrored photo where `flips` says so."""
        m = self.cache["maps"][pos]
        if flips is not None and flips.any():
            m = m.clone()
            m[flips] = self.cache["maps_flip"][self.cache["flip_slot"][pos[flips]]]
        return m.float()

    def train_epoch(self, epoch, optimizer) -> dict:
        """One pass over the training photos (random order, half of them mirrored)."""
        self.net.train()
        g = epoch_generator(self.cfg.seed, epoch, salt=11)
        order = self.pos_train[torch.randperm(len(self.pos_train), generator=g)]
        flips = torch.rand(len(order), generator=g) < 0.5
        tot, n = 0.0, 0
        bs = self.cfg.aux_batch
        for s in range(0, len(order), bs):
            pos, fl = order[s:s + bs], flips[s:s + bs]
            _, sp, at = self.net(self.batch_maps(pos, fl))
            loss = aux_loss(sp, at, self.species[pos], self.attrs[pos], self.cfg.aux_lambda)
            # the usual three steps: reset gradients, compute them, update the weights
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            tot += loss.item() * len(pos)
            n += len(pos)
        return {"loss": tot / n}

    @torch.no_grad()
    def validate(self) -> dict:
        """Val loss, species accuracy and attribute mAP on the val photos."""
        self.net.eval()
        losses, sp_all, at_all = [], [], []
        for s in range(0, len(self.pos_val), 256):
            pos = self.pos_val[s:s + 256]
            _, sp, at = self.net(self.batch_maps(pos, None))
            losses.append(aux_loss(sp, at, self.species[pos], self.attrs[pos],
                                   self.cfg.aux_lambda).item() * len(pos))
            sp_all.append(sp)
            at_all.append(at)
        sp, at = torch.cat(sp_all), torch.cat(at_all)
        y = self.species[self.pos_val]
        return {"loss": sum(losses) / len(self.pos_val),
                "species_top1": (sp.argmax(1) == y).float().mean().item(),
                "attr_map": mean_average_precision(torch.sigmoid(at).numpy(),
                                                   self.attrs[self.pos_val].numpy())}


@torch.no_grad()
def compute_vectors(net_or_layer4, cache: dict, with_attr: bool, batch: int = 256) -> dict:
    """Cache B: pooled features f (and attribute probabilities p) for every photo and flip."""
    if isinstance(net_or_layer4, AuxNet):
        net = net_or_layer4
    else:   # plain ImageNet layer4: no heads
        net = AuxNet(net_or_layer4, 1, 1, 0.0)
    net.eval()

    def run(maps):
        """f (or [f ; p]) for a stack of layer3 maps, computed batch by batch."""
        fs, ps = [], []
        for s in range(0, len(maps), batch):
            f = net.features(maps[s:s + batch].float())
            fs.append(f)
            if with_attr:
                ps.append(torch.sigmoid(net.attr(f)))   # probability of each attribute
        f = torch.cat(fs)
        return torch.cat([f, torch.cat(ps)], 1) if with_attr else f

    out = run(cache["maps"])
    # same vectors for the mirrored photos, stored at the position of their original photo
    flip = torch.zeros_like(out)
    slot = cache["flip_slot"]
    has = slot >= 0
    if has.any():
        flip_vecs = run(cache["maps_flip"])
        flip[has] = flip_vecs[slot[has]]
    return {"vec": out, "vec_flip": flip}


def linear_probe(f: torch.Tensor, f_flip: torch.Tensor, pos_train, pos_val, species, attrs,
                 n_species, cfg) -> dict:
    """Species + attribute linear heads on frozen plain-ImageNet features (the baseline encoder)."""
    torch.manual_seed(cfg.seed)
    # only two linear layers are trained: the ImageNet features themselves do not change
    sp_head = nn.Linear(f.shape[1], n_species)
    at_head = nn.Linear(f.shape[1], attrs.shape[1])
    opt = torch.optim.Adam(list(sp_head.parameters()) + list(at_head.parameters()),
                           lr=cfg.aux_lr_heads, weight_decay=cfg.aux_weight_decay)
    pos_train = torch.as_tensor(pos_train)
    pos_val = torch.as_tensor(pos_val)
    best = None
    for epoch in range(1, cfg.probe_epochs + 1):
        g = epoch_generator(cfg.seed, epoch, salt=13)
        order = pos_train[torch.randperm(len(pos_train), generator=g)]
        flips = torch.rand(len(order), generator=g) < 0.5
        for s in range(0, len(order), cfg.aux_batch):
            pos, fl = order[s:s + cfg.aux_batch], flips[s:s + cfg.aux_batch]
            x = torch.where(fl[:, None], f_flip[pos], f[pos])
            loss = aux_loss(sp_head(x), at_head(x), species[pos], attrs[pos], cfg.aux_lambda)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        # score on val after each epoch and keep the epoch with the lowest val loss
        with torch.no_grad():
            x = f[pos_val]
            sp, at = sp_head(x), at_head(x)
            vloss = aux_loss(sp, at, species[pos_val], attrs[pos_val], cfg.aux_lambda).item()
            res = {"epoch": epoch, "loss": vloss,
                   "species_top1": (sp.argmax(1) == species[pos_val]).float().mean().item(),
                   "attr_map": mean_average_precision(torch.sigmoid(at).numpy(), attrs[pos_val].numpy())}
        if best is None or vloss < best["loss"]:
            best = res
    return best
