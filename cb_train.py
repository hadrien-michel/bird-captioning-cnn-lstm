"""Training loop with full checkpoints, --resume, early stopping, and the resume self-test.

A checkpoint (last.pt, written after every epoch) holds everything needed to *continue*:
model weights, optimizer state (Adam moments), scheduler state, the epoch reached, the
early-stopping counters, the history, the RNG states (dropout masks continue exactly), and the
metadata the weights mean nothing without (vocabulary, run settings). best.pt holds the weights
of the epoch with the lowest val loss: that is the model evaluated afterwards.

Shuffling and flips of epoch k come from a generator seeded by (seed, k), so they are the same
whether epochs 1..k-1 ran in this process or in a previous one.
"""
from __future__ import annotations

import math
import shutil
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from cb_data import BucketBatchSampler, CaptionPairs, collate_captions
from cb_decoder import caption_loss
from cb_text import PAD
from cb_utils import Timer, atomic_torch_save, log, rng_states, set_rng_states


def fit(name: str, ckpt_dir: Path, model, optimizer, scheduler, train_epoch, validate,
        max_epochs: int, patience: int, resume: bool, meta: dict, quiet: bool = False) -> dict:
    """Generic epoch loop. train_epoch(epoch) -> {'loss'}; validate() -> {'loss', ...}."""
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    last, best = ckpt_dir / "last.pt", ckpt_dir / "best.pt"
    history, best_val, best_epoch, bad, stopped, start = [], math.inf, 0, 0, False, 1

    # --resume: reload everything from the last checkpoint and continue from the next epoch
    if resume and last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=False)
        if ck["meta"] != meta:
            raise SystemExit(f"{name}: the checkpoint was made with other settings or another "
                             f"vocabulary; run without --resume to start again.")
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        history, best_val, best_epoch = ck["history"], ck["best_val"], ck["best_epoch"]
        bad, stopped = ck["bad_epochs"], ck["stopped"]
        set_rng_states(ck["rng"])
        start = ck["epoch"] + 1
        if not quiet:
            log(f"resumed {name} from epoch {ck['epoch']} ({last.name}); "
                f"next epoch {start}, best val loss so far {best_val:.4f} at epoch {best_epoch}")
    elif not resume:
        # a fresh start: remove old checkpoints so they cannot be mixed with this run
        for f in (last, best):
            if f.exists():
                f.unlink()

    for epoch in range(start, max_epochs + 1):
        if stopped:
            break
        t = Timer()
        tr = train_epoch(epoch)
        va = validate()
        scheduler.step(va["loss"])          # lowers the learning rate if val loss stops improving
        rec = {"epoch": epoch, "train_loss": tr["loss"], "val_loss": va["loss"],
               "lr": optimizer.param_groups[0]["lr"], "seconds": t()}
        rec.update({k: v for k, v in va.items() if k != "loss"})
        history.append(rec)
        # keep the weights of the best epoch so far (lowest val loss) in best.pt
        if va["loss"] < best_val - 1e-6:
            best_val, best_epoch, bad = va["loss"], epoch, 0
            atomic_torch_save({"model": model.state_dict(), "epoch": epoch, "val_loss": best_val,
                               "meta": meta}, best)
        else:
            bad += 1
        stopped = bad >= patience           # early stopping
        # last.pt: everything needed to continue training from here
        atomic_torch_save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                           "scheduler": scheduler.state_dict(), "epoch": epoch,
                           "history": history, "best_val": best_val, "best_epoch": best_epoch,
                           "bad_epochs": bad, "stopped": stopped, "rng": rng_states(),
                           "meta": meta}, last)
        if not quiet:
            extra = "  ".join(f"{k} {v:.3f}" for k, v in va.items() if k != "loss")
            log(f"{name} epoch {epoch}/{max_epochs}: train {tr['loss']:.4f}  val {va['loss']:.4f}  "
                f"{extra}  lr {rec['lr']:.1e}  {rec['seconds']:.0f}s"
                + ("  *best*" if best_epoch == epoch else "")
                + ("  (early stop)" if stopped else ""))
    return {"history": history, "best_val": best_val, "best_epoch": best_epoch}


def load_best(model, ckpt_dir: Path) -> dict:
    """Put the weights of the best epoch (lowest val loss) into the model."""
    ck = torch.load(Path(ckpt_dir) / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    return ck


# ------------------------------------------------------------------------------- decoder
def decoder_train_epoch(model, ds: CaptionPairs, sampler: BucketBatchSampler, optimizer,
                        clip: float, epoch: int, progress: bool = True) -> dict:
    """One pass over the 49,940 training pairs. Returns the mean loss per word."""
    ds.set_epoch(epoch)
    sampler.set_epoch(epoch)
    loader = DataLoader(ds, batch_sampler=sampler, collate_fn=collate_captions, num_workers=0)
    model.train()
    tot, ntok, t = 0.0, 0, Timer()
    nb = len(sampler)
    for b, (v, caps, _) in enumerate(loader, 1):
        # teacher forcing: the model reads words 0..T-1 and must predict words 1..T
        tgt = caps[:, 1:]
        logits = model(v, caps[:, :-1])
        s = caption_loss(logits, tgt)
        n = int((tgt != PAD).sum())                 # number of real words (padding not counted)
        optimizer.zero_grad(set_to_none=True)
        (s / n).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)   # avoid sudden huge updates
        optimizer.step()
        tot += s.item()
        ntok += n
        if progress and b % 100 == 0:
            el = t()
            log(f"    batch {b}/{nb}  loss {tot / ntok:.4f}  {el:.0f}s elapsed, "
                f"~{el / b * (nb - b):.0f}s left in this epoch")
    return {"loss": tot / ntok}


@torch.no_grad()
def decoder_loss(model, ds: CaptionPairs, batch: int = 256) -> float:
    """Mean cross-entropy per real token (padding excluded), in a fixed order."""
    model.eval()
    sampler = BucketBatchSampler(ds.lengths(), batch, shuffle=False)
    loader = DataLoader(ds, batch_sampler=sampler, collate_fn=collate_captions, num_workers=0)
    tot, ntok = 0.0, 0
    for v, caps, _ in loader:
        tgt = caps[:, 1:]
        tot += caption_loss(model(v, caps[:, :-1]), tgt).item()
        ntok += int((tgt != PAD).sum())
    return tot / ntok


def check_untrained_loss(model, ds: CaptionPairs, vocab_size: int) -> float:
    """Self-check: an untrained model is a uniform guess, so its loss is close to ln V."""
    loss = decoder_loss(model, ds)
    ln_v = math.log(vocab_size)
    assert abs(loss - ln_v) < 0.5, f"untrained loss {loss:.3f} is far from ln V = {ln_v:.3f}"
    log(f"[check] untrained loss {loss:.3f}  vs  ln V = ln {vocab_size} = {ln_v:.3f}")
    return loss


def resume_selftest(make, train_ds: CaptionPairs, val_ds: CaptionPairs, cfg, tmp: Path) -> float:
    """Resume check: train two epochs straight; separately train one epoch, save, load into a fresh
    model and optimizer, train one more. The weights must be the same."""
    tmp = Path(tmp)
    if tmp.exists():
        shutil.rmtree(tmp)

    def run(directory, epochs, resume, seed):
        """Train a new small model for `epochs` epochs, possibly continuing a saved run."""
        torch.manual_seed(seed)
        model, opt, sched = make()
        sampler = BucketBatchSampler(train_ds.lengths(), cfg.batch_size, cfg.bucket_chunk, cfg.seed)
        fit("selftest", directory, model, opt, sched,
            lambda e: decoder_train_epoch(model, train_ds, sampler, opt, cfg.clip, e, progress=False),
            lambda: {"loss": decoder_loss(model, val_ds)},
            max_epochs=epochs, patience=99, resume=resume, meta={"selftest": 1}, quiet=True)
        return model

    straight = run(tmp / "straight", 2, False, cfg.seed)     # 2 epochs in one go
    run(tmp / "split", 1, False, cfg.seed)                   # 1 epoch, saved...
    resumed = run(tmp / "split", 2, True, cfg.seed + 1)      # fresh objects, other init: loaded
    # compare every weight of the two models
    diff = max((a - b).abs().max().item() for a, b in
               zip(straight.state_dict().values(), resumed.state_dict().values()))
    assert diff <= 1e-6, f"resume is not exact: max weight difference {diff:.2e}"
    log(f"[check] resume: 2 epochs straight == 1 epoch + save/load into a fresh model and "
        f"optimizer + 1 epoch (max weight difference {diff:.1e})")
    shutil.rmtree(tmp, ignore_errors=True)
    return diff
