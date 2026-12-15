"""Captioning birds: a CNN encoder and an LSTM decoder joined by one vector.

Deep Learning course project, IMT Mines Albi, 2026.

    python caption_birds.py            full pipeline: train, choose on val, test once, print results
    python caption_birds.py --smoke    the same pipeline on 48/16/16 images, 1 epoch per stage, < 90 s
    python caption_birds.py --resume   continue from the last completed stage / epoch

Pipeline (one stage = one restart point under --resume):

  data       tables joined on image_id; tokenizer; vocabulary from training captions only
  cache_a    ResNet-18 (ImageNet weights) conv1..layer3, frozen with BN in eval mode: layer3 maps of
             every photo and of every mirrored training photo, computed once
  aux        layer4 fine-tuned on species + 312 attributes (on cache A), early stopping on val loss
  vectors    cache B: f (512) from the plain ImageNet layer4 and from the fine-tuned one, plus the
             attribute probabilities p (312); linear probe of the plain features (val)
  probe      species-from-caption classifiers (all train, and two cross-fitting folds)
  run:A..D   decoder runs of the experiment matrix, each with checkpoints and early stopping:
               A  ImageNet layer4,   v = f,       image concatenated to every step (par-inject)
               B  fine-tuned layer4, v = f,       par-inject      -> A vs B: does the aux task help?
               C  fine-tuned layer4, v = [f ; p], par-inject      -> B vs C: do explicit attributes help?
               D  fine-tuned layer4, v = [f ; p], initial state   -> C vs D: how should the image enter?
             The epoch of each run is the one with the lowest val loss.
  selection  on val only: shuffled-image gap > 0, then species-from-caption top-1, CIDEr-D within
             1 point; then greedy vs beam search (width 3) by the same rule
  test       once: the selected model and the baselines on the 5,794 test images

Data is read from data/cub (unzipped from data/cub.zip if needed; another folder can be given
with --data); everything written goes to outputs/full (or outputs/smoke).

RESULTS
=======
One full run on a laptop (Intel i7-1355U, 16 GB, CPU only): about 110 min in total, a little over
2 min per decoder epoch. It was stopped during run A, epoch 2, and restarted with --resume: it
picked up at epoch 2 with the same batch losses.

1. Data
   3,740 distinct words in the training captions; 1,152 appear at least 5 times, so with the 4
   special tokens the vocabulary has 1,156 words. Val words that become <unk>: 0.22 % at threshold
   1, 0.41 % at 3, 0.54 % at 5, 0.86 % at 10. Captions are cut at 32 words (0.9 % are longer).
   -> Threshold 5 keeps a third of the words but covers 99.5 % of the val text. Going down to 3
      would add 370 output rows that each see only 3 or 4 examples, for almost no gain.
   Before training the loss is 7.04-7.07, for ln V = 7.05.
   -> The model starts from a uniform guess, as it should. Only 15 of 49,940 captions say "left"
      or "right", so mirroring the photos keeps the captions true.

2. Encoder: does the auxiliary task help? (val)
     ImageNet layer4 + linear probe              species 0.495   attribute mAP 0.323
     layer4 fine-tuned on species + attributes   species 0.576   attribute mAP 0.345
   -> Fine-tuning adds 8 points of species. The ImageNet baseline is already strong because
      ImageNet contains birds, so only the gap between the two lines comes from the task.

3. Four decoder designs (val, greedy decoding, best epoch by val loss)
     run  encoder     image vector  injection   val loss  shuffled  BLEU-4  CIDEr-D  species  fact (gap)    distinct  copied
     A    ImageNet    f             every step  1.826     2.187     0.517   0.442    0.101    0.569 (0.31)  281       62 %
     B    fine-tuned  f             every step  1.815     2.203     0.536   0.472    0.123    0.570 (0.30)  320       63 %
     C    fine-tuned  [f ; p]       every step  1.825     2.205     0.510   0.440    0.115    0.561 (0.30)  298       59 %
     D    fine-tuned  [f ; p]       init state  1.796     2.166     0.514   0.453    0.095    0.572 (0.31)  271       60 %
   shuffled = val loss with each caption paired with another bird's image. species = species
   predicted from the caption (cross-fitted classifier). fact = share of colour claims that are
   true; gap = true on its own bird minus true on another bird. copied = captions found word for
   word in the training set. For scale, on val: constant caption species 0.005; one human caption
   species 0.237, fact 0.645.
   -> A vs B: the fine-tuned encoder wins on every column, CIDEr-D included. The attribute half of
      the auxiliary loss is the likely reason: it teaches layer4 what captions talk about.
   -> B vs C: adding the 312 attribute probabilities does not help. They are computed from f
      itself, so they add inputs but no information (LSTM-A, Yao et al. 2017, used detectors
      trained separately).
   -> C vs D: putting the image in the initial state gives the best val loss but the least
      specific captions. Tanti et al. saw the same thing: the image fades as the sentence grows.
   -> All four designs use the image: the loss goes up by 0.36-0.39 with shuffled images, and the
      image-path check finds no dead or saturated unit.

4. Choosing on val
   The rule, fixed before the run: drop any design that ignores the image (shuffled gap <= 0),
   take the best species score, and break ties within 1 point with CIDEr-D. It picks run B. The
   lowest val loss is run D.
   -> Val loss and caption content disagree on the best design: val loss picks the epoch, not the
      design.
   Greedy vs beam search (width 3) on run B:
     greedy   BLEU-4 0.536   CIDEr-D 0.472   species 0.123   distinct 320   copied 63 %
     beam     BLEU-4 0.674   CIDEr-D 0.776   species 0.091   distinct  67   copied 100 %
   -> Beam looks far better on BLEU and CIDEr, but it only returns 67 stock sentences from the
      training set and loses 3 points of species: it finds the most likely sentence, which is the
      most generic one (Vijayakumar et al., 2018). Greedy is kept.

5. Test, used once (5,794 images, ten human captions each)
     caption                BLEU-1  BLEU-2  BLEU-3  BLEU-4  CIDEr-D  species (top-5)  fact (gap)    distinct
     model (B, greedy)      0.877   0.757   0.638   0.527   0.453    0.110 (0.310)    0.578 (0.31)  850
     constant caption       0.874   0.771   0.673   0.576   0.400    0.005 (0.026)    0.321 (0.00)  1
     nearest neighbour      0.871   0.711   0.561   0.441   0.516    0.201 (0.405)    0.530 (0.27)  2,039
     one human caption      0.735   0.528   0.356   0.232   0.229    0.239 (0.478)    0.625 (0.38)  5,746
   (The human caption is scored against the other nine, so its BLEU and CIDEr-D use 9 references.)
   Val loss of the chosen model: 1.815 with the true images, 2.203 with shuffled images.
   -> BLEU / CIDEr-D: the constant caption beats the model on BLEU-4 and is close on CIDEr-D. CUB
      captions share a few stock phrasings, so these scores reward sounding like a CUB caption
      more than describing this bird. Humans, who phrase things their own way, score lowest.
   -> Species: the model's captions identify the species 11 % of the time, 22 times chance and in
      half as often as a human caption (24 %).
   -> Fact-check: 58 % of its colour claims are true for its own bird, 27 % for a random other
      bird. The gap is 80 % of the human one: the model does look at the bird, but it says common
      things ("brown wings, white belly") that fit many species. True is not the same as
      discriminative (Hendricks et al., 2016).
   -> Retrieval: copying the caption of the nearest training image gives 20 % species. Scored by a
      classifier that had seen those very captions it would show 31 %, above the humans;
      cross-fitting removes that leak.
   -> Image use: 850 different captions, and the loss rises by 0.39 when images are shuffled. But
      62 % of the captions are copied from the training set: the model mostly picks the stock
      sentence that fits the bird's colours, a known habit of RNN captioners (Devlin et al., 2015).
      The most frequent one, "this bird has wings that are brown and has a white belly", covers
      533 images.
   -> The main lesson is that the metrics disagree. Val loss prefers D; BLEU and CIDEr prefer beam
      search, and BLEU-4 even prefers the constant caption; species and diversity prefer B with
      greedy decoding. Each one measures something different, which is why the choices rest on
      species, the one score a caption written without looking at the bird cannot win.

Limits: one run per design, so B vs C (0.8 points of species) is within noise; val loss was still
falling slowly at epoch 12; lambda = 10 in the auxiliary loss was not tuned; the fact-check only
reads colours, and CUB attributes are noisy (humans reach 0.645).

References: Papineni et al., BLEU (ACL 2002); Vedantam et al., CIDEr (CVPR 2015); Tanti, Gatt &
Camilleri, Where to put the image in an image caption generator (Natural Language Engineering
2018) and M. Tanti's PhD thesis (2019); Yao et al., Boosting image captioning with attributes
(ICCV 2017); Devlin et al., Language models for image captioning: the quirks and what works (ACL
2015); Hendricks et al., Generating visual explanations (ECCV 2016); Vijayakumar et al., Diverse
beam search (AAAI 2018).
"""
from __future__ import annotations

import argparse
import random
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
from cb_config import Config
from cb_data import BirdImages, CaptionPairs
from cb_decoder import CaptionDecoder, check_teacher_forcing
from cb_encoder import (AuxNet, AuxTask, FrozenTrunk, check_frozen_bn, compute_layer3_cache,
                        compute_vectors, linear_probe, load_resnet18)
from cb_evaluate import (Judge, most_common_caption, nearest_neighbour_captions, plot_curves,
                         plot_examples, select)
from cb_factcheck import FactChecker, derangement
from cb_factcheck import self_test as factcheck_self_test
from cb_metrics import CiderD
from cb_metrics import self_test as metrics_self_test
from cb_probes import SpeciesProbe
from cb_text import EOS, Vocabulary, load_tables, tokenize, vocabulary_report
from cb_train import (check_untrained_loss, decoder_loss, decoder_train_epoch, fit, load_best,
                      resume_selftest)
from cb_data import BucketBatchSampler
from cb_utils import (Tee, Timer, atomic_json_save, atomic_torch_save, load_json, log, section,
                      table)


# ======================================================================================= setup
class Ctx:
    """What every stage needs: config, paths, data, state."""


def parse_args():
    """Read the command-line options: --smoke, --resume, --runs."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--smoke", action="store_true", help="whole pipeline on a handful of images, < 90 s")
    p.add_argument("--resume", action="store_true", help="continue from the last checkpoint")
    p.add_argument("--data", type=Path, default=HERE / "data",
                   help="folder that holds cub/ or cub.zip (default: ./data)")
    p.add_argument("--runs", default=None,
                   help="(optional) choose which designs to run, e.g. A,C or A,B,C,D,E")
    return p.parse_args()


def set_seed(seed: int) -> None:
    """Same seed for Python, NumPy and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def find_cub(data_dir: Path) -> Path:
    """Locate the CUB data in data_dir (unzip cub.zip the first time)."""
    cub = Path(data_dir) / "cub"
    if not (cub / "captions.csv").exists():
        z = Path(data_dir) / "cub.zip"
        if not z.exists():
            raise SystemExit(f"CUB data not found: expected {cub} or {z}")
        log(f"unzipping {z} into {z.parent} (once)")
        with zipfile.ZipFile(z) as f:
            f.extractall(z.parent)
    return cub


def save_state(c: Ctx) -> None:
    """Write state.json: which stages are finished, with their numbers."""
    atomic_json_save(c.state, c.out / "state.json")


def done(c: Ctx, stage: str) -> bool:
    """True if this stage already finished (then --resume skips it)."""
    return stage in c.state["stages"]


def mark(c: Ctx, stage: str, record: dict, seconds: float) -> None:
    """Record a finished stage, its results and its duration."""
    record["seconds"] = round(seconds, 1)
    c.state["stages"][stage] = record
    save_state(c)


# ======================================================================================= data
def stage_data(c: Ctx) -> None:
    """Load the tables, cut captions into words, build the vocabulary and the (image, caption) pairs."""
    section("data: tables, tokenizer, vocabulary")
    t0 = Timer()
    cfg = c.cfg
    c.cub = find_cub(c.data_dir)
    t = load_tables(c.cub)
    c.tables = t
    train, val, test = t.indices("train"), t.indices("val"), t.indices("test")
    log(f"images: {len(train)} train / {len(val)} val / {len(test)} test (fixed split, as given)")
    if cfg.smoke:
        # --smoke: a few random images of each split, always the same ones
        rng = random.Random(cfg.seed)
        n_tr, n_va, n_te = cfg.smoke_images
        train, val, test = (sorted(rng.sample(train, n_tr)), sorted(rng.sample(val, n_va)),
                            sorted(rng.sample(test, n_te)))
        log(f"--smoke: using {len(train)} / {len(val)} / {len(test)} images")
    # every image used gets a position: train first, then val, then test
    c.rows_all = train + val + test
    c.pos_train = list(range(len(train)))
    c.pos_val = list(range(len(train), len(train) + len(val)))
    c.pos_test = list(range(len(train) + len(val), len(c.rows_all)))
    c.tok = {r: [tokenize(s) for s in t.captions[r]] for r in c.rows_all}

    # vocabulary from the training captions only; the report shows what each threshold would keep
    train_tok = [x for r in train for x in c.tok[r]]
    val_tok = [x for r in val for x in c.tok[r]]
    rep = vocabulary_report(train_tok, val_tok)
    c.vocab = Vocabulary.build(train_tok, cfg.min_count)
    log(f"one example = one (image, caption) pair: {len(train_tok)} training pairs per epoch")
    log(f"distinct words in training captions: {rep['distinct_train_words']}")
    log(table([[r["min_count"], r["words_kept"], 100 * r["val_unk_rate"]] for r in rep["thresholds"]],
              ["min count", "words kept", "val tokens -> <unk> (%)"]))
    log(f"vocabulary: words seen >= {cfg.min_count} times in training captions + 4 special tokens "
        f"= {len(c.vocab)}")
    trunc = sum(len(x) > cfg.max_len for x in train_tok) / len(train_tok)
    lr_count = sum(1 for x in train_tok if "left" in x or "right" in x)
    log(f"caption length (words): median {rep['length_median']}, p95 {rep['length_p95']}, "
        f"p99 {rep['length_p99']}, max {rep['length_max']}; max_len {cfg.max_len} truncates "
        f"{100 * trunc:.2f} % of training captions")
    log(f"training captions saying 'left' or 'right': {lr_count} of {len(train_tok)} "
        f"(a horizontal flip keeps the others true)")

    def pairs(positions):
        """One (image position, encoded caption) pair per caption: ten pairs per image."""
        pos, caps = [], []
        for p in positions:
            for x in c.tok[c.rows_all[p]]:
                pos.append(p)
                caps.append(torch.tensor(c.vocab.encode(x, cfg.max_len), dtype=torch.int64))
        return pos, caps

    c.train_pairs = pairs(c.pos_train)
    c.val_pairs = pairs(c.pos_val)
    p, caps = c.train_pairs
    assert caps[0].dtype == torch.int64 and int(caps[0][0]) == 1 and int(caps[0][-1]) == EOS
    c.data_report = {**rep, "vocab_size": len(c.vocab), "truncated_share": trunc,
                     "left_right_captions": lr_count}
    log(f"data ready in {t0():.1f}s")


# ======================================================================================= encoder
def stage_cache_a(c: Ctx) -> None:
    """Run every photo once through the frozen part of ResNet-18 and store the result (cache A)."""
    section("cache_a: frozen ResNet-18 conv1..layer3 (ImageNet weights)")
    t0 = Timer()
    cfg = c.cfg
    net = load_resnet18()
    c.resnet = net
    trunk = FrozenTrunk(net)
    images = BirdImages(c.tables, c.rows_all, c.cub, cfg.image_size)
    # a first batch, to show the image format and to check that batch norm stays frozen
    x = torch.stack([images[k][0] for k in range(min(8, len(images)))])
    log(f"one image: {tuple(x[0].shape)} {x.dtype}; ImageNet mean/std normalisation "
        f"(batch mean {x.mean():.2f}, std {x.std():.2f})")
    check_frozen_bn(trunk, x)
    path = c.out / "cache" / "layer3.pt"
    key = f"{cfg.hash('image_size', 'seed', 'smoke')}-{hash_rows(c.rows_all)}"
    # nothing is trained in this part, so a cache made from the same photos can be reused
    if path.exists():
        cached = torch.load(path, map_location="cpu", weights_only=False)
        if cached.get("key") == key:
            c.cache_a = cached
            log(f"layer3 maps loaded from {path.name} (frozen ImageNet layers: nothing trained, "
                f"same photos) in {t0():.1f}s")
            mark(c, "cache_a", {"reused": True}, t0())
            return
    train_set = set(c.pos_train)
    is_train = [p in train_set for p in range(len(c.rows_all))]
    cache = compute_layer3_cache(trunk, images, is_train, cfg.cache_batch)
    cache["key"] = key
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_torch_save(cache, path)
    c.cache_a = cache
    log(f"layer3 maps {tuple(cache['maps'].shape)} + {len(cache['maps_flip'])} mirrored, float16, "
        f"in {t0():.0f}s")
    mark(c, "cache_a", {"reused": False, "shape": list(cache["maps"].shape)}, t0())


def hash_rows(rows) -> str:
    """Short fingerprint of a list of images (to know if a cache was made from the same ones)."""
    import hashlib
    return hashlib.sha1(",".join(map(str, rows)).encode()).hexdigest()[:10]


def ensure_cache_a(c: Ctx) -> None:
    """Make cache A available (load or compute it) if it is not in memory yet."""
    if not hasattr(c, "cache_a"):
        stage_cache_a(c)


def labels(c: Ctx):
    """Species and 312 attributes of every image, as tensors (targets of the auxiliary task)."""
    sp = torch.tensor([c.tables.species_id[r] for r in c.rows_all], dtype=torch.int64)
    at = torch.tensor([c.tables.attributes[r] for r in c.rows_all], dtype=torch.float32)
    return sp, at


def stage_aux(c: Ctx) -> None:
    """Fine-tune layer4 to recognise the species and the attributes; keep the best epoch on val."""
    section("aux: fine-tune layer4 on species + 312 attributes (cached layer3 maps)")
    t0 = Timer()
    cfg = c.cfg
    ensure_cache_a(c)
    torch.manual_seed(cfg.seed)
    import copy
    net = AuxNet(copy.deepcopy(c.resnet.layer4), len(c.tables.species_names), 312, cfg.aux_dropout)
    sp, at = labels(c)
    task = AuxTask(net, c.cache_a, c.pos_train, c.pos_val, sp, at, cfg)
    # two learning rates: small for the pretrained layer4, larger for the new heads
    opt = torch.optim.Adam([{"params": net.layer4.parameters(), "lr": cfg.aux_lr_layer4},
                            {"params": list(net.species.parameters()) + list(net.attr.parameters()),
                             "lr": cfg.aux_lr_heads}], weight_decay=cfg.aux_weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=1)
    log(f"L = CE(species) + {cfg.aux_lambda} x BCE(attributes); Adam, lr {cfg.aux_lr_layer4} "
        f"(layer4) / {cfg.aux_lr_heads} (heads); horizontal flips from the cache")
    res = fit("aux", c.out / "ckpt" / "aux", net, opt, sched,
              lambda e: task.train_epoch(e, opt), task.validate,
              cfg.aux_epochs, cfg.aux_patience, c.resume, meta={"cfg": cfg.hash()})
    load_best(net, c.out / "ckpt" / "aux")
    val = task.validate()
    c.aux_net = net
    log(f"fine-tuned encoder (best epoch {res['best_epoch']}): val species top-1 "
        f"{val['species_top1']:.3f}, attribute mAP {val['attr_map']:.3f}")
    mark(c, "aux", {"val": val, "best_epoch": res["best_epoch"], "history": res["history"]}, t0())


def stage_vectors(c: Ctx) -> None:
    """Compute the image vectors (cache B) for both encoders, and compare the two encoders on val."""
    section("vectors: cache B (pooled features and attribute probabilities)")
    t0 = Timer()
    cfg = c.cfg
    ensure_cache_a(c)
    if not hasattr(c, "aux_net"):      # after a --resume: reload the fine-tuned layer4
        import copy
        c.aux_net = AuxNet(copy.deepcopy(c.resnet.layer4), len(c.tables.species_names), 312,
                           cfg.aux_dropout)
        load_best(c.aux_net, c.out / "ckpt" / "aux")
    vec = {"imagenet": compute_vectors(c.resnet.layer4, c.cache_a, with_attr=False),
           "finetuned": compute_vectors(c.aux_net, c.cache_a, with_attr=True)}
    # the plain ImageNet encoder gets a simple linear probe, to compare it fairly with the fine-tuned one
    sp, at = labels(c)
    probe = linear_probe(vec["imagenet"]["vec"], vec["imagenet"]["vec_flip"], c.pos_train, c.pos_val,
                         sp, at, len(c.tables.species_names), cfg)
    fine = c.state["stages"]["aux"]["val"]
    log("auxiliary task vs plain ImageNet encoder, on val:")
    log(table([["ImageNet layer4 + linear probe", probe["species_top1"], probe["attr_map"]],
               ["fine-tuned layer4 (species + attributes)", fine["species_top1"], fine["attr_map"]]],
              ["encoder", "species top-1", "attribute mAP"]))
    atomic_torch_save(vec, c.out / "cache" / "vectors.pt")
    c.vectors = vec
    del c.cache_a                       # 0.5 GB no longer needed
    mark(c, "vectors", {"probe_imagenet": probe, "finetuned": fine}, t0())


def ensure_vectors(c: Ctx) -> None:
    """Load cache B from disk if it is not in memory (after a --resume)."""
    if not hasattr(c, "vectors"):
        c.vectors = torch.load(c.out / "cache" / "vectors.pt", map_location="cpu", weights_only=False)


def run_vectors(c: Ctx, spec: dict):
    """The image vectors of a run, standardised with the mean and std of the training images
    (cb_decoder explains why). Returns (vectors, vectors of the mirrored photos)."""
    v = c.vectors[spec["encoder"]]
    vec, flip = v["vec"], v["vec_flip"]
    if spec["vector"] == "f":
        vec, flip = vec[:, :512], flip[:, :512]      # f only, without the attribute probabilities
    # mean and spread are measured on the training images only, then applied to every image
    train = vec[c.pos_train]
    mu, sd = train.mean(0), train.std(0).clamp(min=1e-6)
    return (vec - mu) / sd, (flip - mu) / sd


# ======================================================================================= judging
def stage_probe(c: Ctx) -> None:
    """Prepare the two image-specific measures: species-from-caption classifiers and fact-check."""
    section("probe: species-from-caption classifiers and attribute fact-check")
    t0 = Timer()
    t = c.tables
    rows_train = [c.rows_all[p] for p in c.pos_train]
    rows_val = [c.rows_all[p] for p in c.pos_val]
    path = c.out / "cache" / "species_probe.pt"
    settings = c.cfg.hash("clf_min_count", "clf_epochs", "clf_lr", "clf_weight_decay", "clf_batch",
                          "seed", "smoke")
    key = f"{settings}-{hash_rows(rows_train)}-{hash_rows(rows_val)}"
    # reuse the classifiers if they were trained with the same settings on the same captions
    cached = torch.load(path, map_location="cpu", weights_only=False) if path.exists() else None
    if cached is not None and cached["key"] == key:
        c.probe = cached["probe"]
        log(f"species classifiers loaded from {path.name} (trained on training captions only)")
    else:
        c.probe = SpeciesProbe(t, rows_train, rows_val, c.tok, c.cfg)
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_torch_save({"key": key, "probe": c.probe}, path)
    c.fc = FactChecker(t.attribute_names, t.attributes, t.species_id, rows_train)
    c.train_caption_set = {" ".join(x) for r in rows_train for x in c.tok[r]}
    c.val_judge = make_judge(c, c.pos_val)
    rec = {"val_top1_fullclf_human": c.probe.full.val_acc,
           "val_top1_fold0_human": c.probe.folds[0].val_acc,
           "val_top1_fold1_human": c.probe.folds[1].val_acc}
    if not done(c, "probe"):
        mark(c, "probe", rec, t0())


def make_judge(c: Ctx, positions) -> Judge:
    """A Judge that scores captions for these images against their ten human captions."""
    rows = [c.rows_all[p] for p in positions]
    return Judge(rows, [c.tok[r] for r in rows], [c.tables.species_id[r] for r in rows],
                 c.probe, c.fc, c.train_caption_set)


# ======================================================================================= decoder
def make_decoder(c: Ctx, spec: dict, img_dim: int) -> CaptionDecoder:
    """A new, untrained decoder for one design."""
    cfg = c.cfg
    return CaptionDecoder(len(c.vocab), img_dim, spec["mode"], cfg.emb_dim, cfg.hidden,
                          cfg.img_hidden, cfg.dropout)


def make_optim(c: Ctx, model):
    """Adam, and a schedule that halves the learning rate when val loss stops improving."""
    opt = torch.optim.Adam(model.parameters(), lr=c.cfg.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=1)
    return opt, sched


def datasets(c: Ctx, spec: dict):
    """Training pairs (with mirrored photos), val pairs, and val pairs with shuffled images."""
    vec, vec_flip = run_vectors(c, spec)
    ds_train = CaptionPairs(*c.train_pairs, vec, vec_flip, seed=c.cfg.seed)
    ds_val = CaptionPairs(*c.val_pairs, vec)
    # shuffled control: every val caption paired with another val image's vector
    perm = dict(zip(c.pos_val, derangement(c.pos_val, c.cfg.seed)))
    ds_shuf = CaptionPairs([perm[p] for p in c.val_pairs[0]], c.val_pairs[1], vec)
    return ds_train, ds_val, ds_shuf, vec


def decode(c: Ctx, model, vec, positions, how: str) -> list[list[str]]:
    """Write one caption per image (greedy or beam search), 500 images at a time."""
    out = []
    for s in range(0, len(positions), 500):
        v = vec[positions[s:s + 500]].float()
        ids = model.greedy(v, c.cfg.max_len) if how == "greedy" else model.beam(v, c.cfg.max_len,
                                                                                 c.cfg.beam_width)
        out += [c.vocab.decode(row)[:c.cfg.max_len] for row in ids.tolist()]
    return out


def stage_run(c: Ctx, key: str, spec: dict, index: int) -> None:
    """Train one decoder design, then measure it on val with every measure."""
    cfg = c.cfg
    section(f"run:{key}: encoder {spec['encoder']}, image vector {spec['vector']}, "
            f"injection {spec['mode']}")
    t0 = Timer()
    ds_train, ds_val, ds_shuf, vec = datasets(c, spec)
    ckpt = c.out / "ckpt" / f"run_{key}"
    torch.manual_seed(cfg.seed + 101 * index)
    model = make_decoder(c, spec, vec.shape[1])
    opt, sched = make_optim(c, model)
    n_params = sum(p.numel() for p in model.parameters())
    log(f"decoder: {n_params:,} parameters; image vector {vec.shape[1]} -> {cfg.img_hidden}; "
        f"{len(ds_train)} training pairs, batch {cfg.batch_size}")
    # before training a new model: two sanity checks
    fresh = not (c.resume and (ckpt / "last.pt").exists())
    if fresh:
        check_untrained_loss(model, ds_val, len(c.vocab))
        from cb_data import collate_captions
        v, caps, _ = collate_captions([ds_val[k] for k in range(min(16, len(ds_val)))])
        log(f"one batch: vectors {tuple(v.shape)} {v.dtype}, captions {tuple(caps.shape)} {caps.dtype}")
        check_teacher_forcing(model, v, caps)
    # training, with a checkpoint after every epoch
    sampler = BucketBatchSampler(ds_train.lengths(), cfg.batch_size, cfg.bucket_chunk, cfg.seed)
    res = fit(f"run {key}", ckpt, model, opt, sched,
              lambda e: decoder_train_epoch(model, ds_train, sampler, opt, cfg.clip, e),
              lambda: {"loss": decoder_loss(model, ds_val)},
              cfg.max_epochs, cfg.patience, c.resume,
              meta={"vocab": c.vocab.itos, "spec": spec, "cfg": cfg.hash()})
    # evaluation of the best epoch: loss with the right images and with shuffled images, then captions
    load_best(model, ckpt)
    val_loss = decoder_loss(model, ds_val)
    shuf_loss = decoder_loss(model, ds_shuf)
    hyps = decode(c, model, vec, c.pos_val, "greedy")
    m = c.val_judge.score(hyps)
    m.update({"val_loss": val_loss, "val_loss_shuffled": shuf_loss, "shuffle_gap": shuf_loss - val_loss,
              "best_epoch": res["best_epoch"], "epochs_run": len(res["history"])})
    log(f"run {key} (best epoch {res['best_epoch']}): val loss {val_loss:.4f}, with shuffled images "
        f"{shuf_loss:.4f} (gap {shuf_loss - val_loss:+.4f}); greedy on val: BLEU-4 {m['bleu4']:.3f}, "
        f"CIDEr-D {m['cider']:.3f}, species top-1 {m['species_top1']:.3f}, fact precision "
        f"{m['fact_precision']:.3f} (gap {m['grounding_gap']:+.3f}), distinct {m['distinct_captions']}"
        f"/{len(hyps)}")
    for h in hyps[:3]:
        log(f"   e.g. {' '.join(h)}")
    write_captions(c, c.pos_val, hyps, c.out / f"captions_val_run{key}.txt")
    mark(c, f"run:{key}", {"spec": spec, "val": m, "history": res["history"],
                           "examples": [" ".join(h) for h in hyps[:10]]}, t0())


def load_run_model(c: Ctx, key: str):
    """Rebuild a trained decoder from its best checkpoint."""
    spec = c.state["stages"][f"run:{key}"]["spec"]
    vec, _ = run_vectors(c, spec)
    model = make_decoder(c, spec, vec.shape[1])
    load_best(model, c.out / "ckpt" / f"run_{key}")
    model.eval()
    return model, vec, spec


# ======================================================================================= choose
def stage_selection(c: Ctx, keys: list[str]) -> None:
    """Choose the design, then greedy or beam search, using val only."""
    section("selection: on val only")
    t0 = Timer()
    runs = {k: c.state["stages"][f"run:{k}"]["val"] for k in keys}
    cols = ["run", "val loss", "shuffled", "gap", "BLEU-4", "CIDEr-D", "species", "fact prec",
            "fact gap", "claims", "distinct"]
    log(table([[k, m["val_loss"], m["val_loss_shuffled"], m["shuffle_gap"], m["bleu4"], m["cider"],
                m["species_top1"], m["fact_precision"], m["grounding_gap"], m["claims_per_caption"],
                m["distinct_captions"]] for k, m in runs.items()], cols))
    # 1. which design
    best_run, why = select(runs)
    log(f"selected run: {best_run}  ({why})")
    by_loss = min(runs, key=lambda k: runs[k]["val_loss"])
    if by_loss != best_run:
        log(f"note: the lowest val loss is run {by_loss}; the rule chose {best_run} on caption content")

    # 2. greedy or beam search, for the chosen design, with the same rule
    model, vec, spec = load_run_model(c, best_run)
    beam_hyps = decode(c, model, vec, c.pos_val, "beam")
    mb = c.val_judge.score(beam_hyps)
    mg = runs[best_run]
    decoding, why_dec = select({"greedy": {**mg, "shuffle_gap": 1.0}, "beam": {**mb, "shuffle_gap": 1.0}})
    log(table([[d, m["bleu4"], m["cider"], m["species_top1"], m["fact_precision"], m["distinct_captions"],
                m["mean_length"]] for d, m in (("greedy", mg), ("beam", mb))],
              ["decoding", "BLEU-4", "CIDEr-D", "species", "fact prec", "distinct", "length"]))
    log(f"selected decoding: {decoding}  ({why_dec})")

    # baselines on val, for context (the choices above do not use them)
    base = baselines(c, c.pos_val, c.val_judge, spec)
    log("baselines on val (context only):")
    log(table([[n, m["bleu4"], m["cider"], m["species_top1"], m["fact_precision"], m["grounding_gap"]]
               for n, m in base.items()],
              ["caption", "BLEU-4", "CIDEr-D", "species", "fact prec", "fact gap"]))
    mark(c, "selection", {"run": best_run, "why": why, "lowest_val_loss_run": by_loss,
                          "decoding": decoding, "why_decoding": why_dec, "beam_val": mb,
                          "baselines_val": base}, t0())


def baselines(c: Ctx, positions, judge: Judge, spec: dict) -> dict:
    """Constant caption, nearest training image (by the selected encoder's features), one human."""
    # constant: the same, most frequent training caption for every image
    train_tok = [x for p in c.pos_train for x in c.tok[c.rows_all[p]]]
    const = most_common_caption(train_tok)
    out = {"constant": judge.score([const] * len(positions))}
    # nearest neighbour: the caption of the most similar training photo
    f = c.vectors[spec["encoder"]]["vec"][:, :512]
    train_rows = [c.rows_all[p] for p in c.pos_train]
    train_refs = [c.tok[r] for r in train_rows]
    if not hasattr(c, "train_cider"):
        c.train_cider = CiderD(train_refs)
    caps, src = nearest_neighbour_captions(f[positions], f[c.pos_train], train_rows, train_refs,
                                           c.train_cider)
    out["nearest neighbour"] = judge.score(caps, source_rows=src)
    out["one human caption"] = judge.human()
    out["constant"]["caption"] = " ".join(const)
    return out


# ======================================================================================= test
def stage_test(c: Ctx) -> dict:
    """The only place where the test images are used: the chosen model and the baselines, once."""
    section("test: touched once, with the selected model and the baselines")
    t0 = Timer()
    sel = c.state["stages"]["selection"]
    model, vec, spec = load_run_model(c, sel["run"])
    judge = make_judge(c, c.pos_test)
    hyps = decode(c, model, vec, c.pos_test, sel["decoding"])
    write_captions(c, c.pos_test, hyps, c.out / "captions_test.txt")
    res = {f"model (run {sel['run']}, {sel['decoding']})": judge.score(hyps)}
    res.update(baselines(c, c.pos_test, judge, spec))
    # examples figure: six test photos, fixed choice
    rng = random.Random(c.cfg.seed)
    pick = rng.sample(range(len(c.pos_test)), min(6, len(c.pos_test)))
    rows = [c.rows_all[c.pos_test[k]] for k in pick]
    plot_examples([c.cub / "images" / f"{c.tables.image_ids[r]}.jpg" for r in rows],
                  [" ".join(hyps[k]) for k in pick], [c.tables.captions[r][0] for r in rows],
                  c.out / "test_examples.png", f"test photos: run {sel['run']}, {sel['decoding']}")
    out = {"results": res, "examples": [" ".join(h) for h in hyps[:20]],
           "most_frequent_generated": most_frequent(hyps)}
    mark(c, "test", out, t0())
    return out


def write_captions(c: Ctx, positions, hyps, path) -> None:
    """One line per image: image_id, generated caption, first human caption (for reading by eye)."""
    with open(path, "w", encoding="utf-8") as f:
        f.write("image_id\tgenerated\thuman (first of ten)\n")
        for p, h in zip(positions, hyps):
            r = c.rows_all[p]
            f.write(f"{c.tables.image_ids[r]}\t{' '.join(h)}\t{c.tables.captions[r][0]}\n")


def most_frequent(hyps, n=5):
    """The captions the model writes most often, with their counts."""
    from collections import Counter
    return Counter(" ".join(h) for h in hyps).most_common(n)


# ======================================================================================= report
def report(c: Ctx, keys) -> None:
    """Print the summary of the whole run and save results.json."""
    st = c.state["stages"]
    section("RESULTS (summary of the run)")
    d = c.data_report
    log(f"vocabulary: {d['distinct_train_words']} distinct training words, {d['vocab_size']} kept "
        f"(min count {c.cfg.min_count}, incl. 4 special tokens); val <unk> rate at 5: "
        f"{100 * [r for r in d['thresholds'] if r['min_count'] == 5][0]['val_unk_rate']:.2f} %")
    pr, fi = st["vectors"]["probe_imagenet"], st["vectors"]["finetuned"]
    log(f"encoder (val): ImageNet + linear probe species {pr['species_top1']:.3f}, attr mAP "
        f"{pr['attr_map']:.3f} | fine-tuned species {fi['species_top1']:.3f}, attr mAP {fi['attr_map']:.3f}")
    log("experiment matrix (val, greedy):")
    log(table([[k, st[f"run:{k}"]["val"]["best_epoch"], st[f"run:{k}"]["val"]["val_loss"],
                st[f"run:{k}"]["val"]["val_loss_shuffled"], st[f"run:{k}"]["val"]["bleu4"],
                st[f"run:{k}"]["val"]["cider"], st[f"run:{k}"]["val"]["species_top1"],
                st[f"run:{k}"]["val"]["fact_precision"], st[f"run:{k}"]["val"]["grounding_gap"],
                st[f"run:{k}"]["val"]["distinct_captions"]] for k in keys],
              ["run", "epoch", "val loss", "shuffled", "BLEU-4", "CIDEr-D", "species", "fact", "fact gap",
               "distinct"]))
    sel = st["selection"]
    log(f"selected: run {sel['run']} ({sel['why']}); decoding {sel['decoding']}")
    res = st["test"]["results"]
    log("test (5,794 images in a full run), touched once:")
    log(table([[n, m["bleu1"], m["bleu2"], m["bleu3"], m["bleu4"], m["cider"], m["species_top1"],
                m["species_top5"], m["fact_precision"], m["grounding_gap"], m["claims_per_caption"],
                m["distinct_captions"]] for n, m in res.items()],
              ["caption", "B1", "B2", "B3", "B4", "CIDEr-D", "sp@1", "sp@5", "fact", "f.gap", "claims",
               "distinct"]))
    nn = res["nearest neighbour"]
    log(f"nearest neighbour species with the full classifier "
        f"(leaky): "
        f"{nn['species_top1_fullclf']:.3f} vs cross-fitted {nn['species_top1']:.3f}")
    log(f"most frequent test captions: {st['test']['most_frequent_generated'][:3]}")
    image_path_diagnostic(c, keys)
    log("timings (s): " + ", ".join(f"{k} {v.get('seconds', 0):.0f}" for k, v in st.items()))
    atomic_json_save(st, c.out / "results.json")


@torch.no_grad()
def image_path_diagnostic(c: Ctx, keys) -> None:
    """How much of the image reaches the LSTM, per run (val images, eval mode).

    dead: share of image-projection units (after the ReLU) that are 0 for every val image (par / pre).
    spread: mean over units of the std across val images of what the LSTM receives from the image
    (the projection for par / pre, h0 for init). Zero spread means the LSTM gets the same thing for
    every photo, so nothing it writes can depend on the photo.
    For init, also: the share of h0 / c0 units saturated (|tanh| > 0.99 for every image), and the
    size of the image term W v against the bias b in the pre-activation W v + b."""
    rows = []
    for k in keys:
        model, vec, spec = load_run_model(c, k)
        v = vec[c.pos_val].float()
        img = model.img_proj(v)
        extra, dead = "-", float("nan")
        if spec["mode"] == "init":
            parts = []
            for name, lin in (("h0", model.init_h), ("c0", model.init_c)):
                wx = img @ lin.weight.T
                state = torch.tanh(wx + lin.bias)
                sat = (state.abs().min(0).values > 0.99).float().mean().item()
                parts.append(f"{name}: spread {state.std(0).mean().item():.4f}, saturated {sat:.2f}, "
                             f"|Wv| {wx.abs().mean().item():.3f} vs |b| {lin.bias.abs().mean().item():.3f}")
            extra = "; ".join(parts)
            spread = torch.tanh(model.init_h(img)).std(0).mean().item()
        else:
            dead = (img.max(0).values <= 0).float().mean().item()
            spread = img.std(0).mean().item()
        rows.append([k, spec["mode"], dead, spread, extra])
    log("image path into the LSTM (val):")
    log(table(rows, ["run", "injection", "dead units", "spread", "initial state (init only)"]))


# ======================================================================================= main
def main() -> None:
    """Run the whole pipeline, stage by stage, skipping the stages already done under --resume."""
    args = parse_args()
    cfg = Config()
    if args.smoke:
        cfg.apply_smoke()
    keys = [k.strip() for k in args.runs.split(",")] if args.runs else list(cfg.runs)
    specs = {**cfg.runs, **cfg.optional_runs}
    unknown = [k for k in keys if k not in specs]
    if unknown:
        raise SystemExit(f"unknown runs {unknown}; known: {sorted(specs)}")

    # outputs go to outputs/full (or outputs/smoke), and everything printed is also saved in log.txt
    c = Ctx()
    c.cfg, c.resume = cfg, args.resume
    c.data_dir = args.data
    c.out = HERE / "outputs" / ("smoke" if cfg.smoke else "full")
    c.out.mkdir(parents=True, exist_ok=True)
    sys.stdout = Tee(c.out / "log.txt", append=args.resume)
    total = Timer()
    set_seed(cfg.seed)
    log(f"caption_birds.py {' '.join(sys.argv[1:])}  |  torch {torch.__version__}, "
        f"{torch.get_num_threads()} CPU threads, outputs in {c.out}")

    # state.json lists the stages already done; --resume refuses it if the settings have changed
    state = load_json(c.out / "state.json") if args.resume else None
    if state is not None and state.get("config_hash") != cfg.hash():
        raise SystemExit("state.json was made with other settings: run without --resume to start again")
    if state is None:
        if args.resume:
            log("--resume: nothing to resume, starting from the beginning")
        state = {"config_hash": cfg.hash(), "stages": {}}
        # a new pipeline: no checkpoint of an earlier one may be picked up by a later --resume
        import shutil
        shutil.rmtree(c.out / "ckpt", ignore_errors=True)
    else:
        log(f"--resume: completed stages {list(state['stages'])}")
    c.state = state
    save_state(c)

    try:
        # quick checks of the scoring code, then the stages in order
        metrics_self_test()
        factcheck_self_test()
        stage_data(c)
        if not done(c, "vectors"):
            ensure_cache_a(c)
            if not done(c, "aux"):
                stage_aux(c)
            else:
                log("aux: already done (resume)")
            stage_vectors(c)
        else:
            log("cache_a, aux, vectors: already done (resume)")
        ensure_vectors(c)
        stage_probe(c)
        # check once that saving and resuming training gives exactly the same model
        if not done(c, "selftest"):
            section("self-test: --resume continues exactly")
            spec = cfg.runs["C"]
            ds_train, ds_val, _, vec = datasets(c, spec)
            small_tr = CaptionPairs(ds_train.pos[:512].tolist(), ds_train.caps[:512], ds_train.vec,
                                    ds_train.vec_flip, seed=cfg.seed)
            small_va = CaptionPairs(ds_val.pos[:256].tolist(), ds_val.caps[:256], ds_val.vec)

            def make():
                """A fresh decoder with its optimizer and schedule."""
                m = make_decoder(c, spec, vec.shape[1])
                return (m,) + make_optim(c, m)
            t0 = Timer()
            diff = resume_selftest(make, small_tr, small_va, cfg, c.out / "ckpt" / "selftest")
            mark(c, "selftest", {"max_weight_diff": diff}, t0())
        # the decoder designs, one after the other
        for i, k in enumerate(keys):
            if done(c, f"run:{k}"):
                log(f"run:{k}: already done (resume)")
                continue
            stage_run(c, k, specs[k], i)
        histories = {k: c.state["stages"][f"run:{k}"]["history"] for k in keys}
        plot_curves(histories, c.out / "decoder_curves.png", "decoder runs")
        plot_curves({"aux": c.state["stages"]["aux"]["history"]}, c.out / "aux_curves.png",
                    "auxiliary fine-tune of layer4")
        if not done(c, "selection"):
            stage_selection(c, keys)
        if not done(c, "test"):
            stage_test(c)
        else:
            log("test: already done; printing the saved results (the test split is not used again)")
        report(c, keys)
    except KeyboardInterrupt:          # Ctrl+C: everything up to the last epoch is saved
        log("\ninterrupted: run again with --resume to continue from the last checkpoint")
        sys.exit(1)

    secs = total()
    log(f"\ntotal {secs:.0f}s ({secs / 60:.1f} min)")
    if cfg.smoke:
        if secs < 90:
            log("smoke run OK (< 90 s)")
        else:   # a slow machine is not a broken pipeline: warn, do not fail
            log(f"WARNING: --smoke took {secs:.0f}s, over the 90 s budget (every stage completed)")


if __name__ == "__main__":
    main()
