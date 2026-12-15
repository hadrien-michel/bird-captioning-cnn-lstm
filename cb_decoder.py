"""The LSTM decoder and caption generation (greedy and beam search).

The image enters as one vector v (512 = f, or 824 = [f ; p]). Like any input of a network, v is
standardised feature by feature with the mean and std of the *training* images (caption_birds.
run_vectors): the cached f is a global average of ReLU outputs, so every component is >= 0 with
its own scale, and p lies in [0, 1]. A one-signed input is a known trap here. Adam moves every
weight by about the learning rate per step, so when the loss pushes all images towards the same
target (early on, "this bird has ..." does not depend on the image), the 512-824 weights of a
unit all move the same way and their effects add up: the image term grows fast, a ReLU behind it
dies, a tanh behind it saturates. With zero-mean inputs that common push can only go through
the bias, and the weights only learn what differs between images.

  par / pre : v -> Linear -> ReLU -> Dropout -> 512 (par) or 256 (pre)
  init      : h0 = tanh(W v + b), c0 = tanh(W' v + b'), on the standardised v (no ReLU in between:
              it would make the input of the tanh one-signed again)

image_path_diagnostic() in caption_birds.py measures, on val, how much of the image reaches the
LSTM in every run (dead units, spread across images, saturation of the initial state).

Three ways of feeding the image to the LSTM:

  par  : concatenated to every word embedding, at every step       input (B, T, 256 + 512)
  init : as the LSTM's initial hidden and cell state               h0 = tanh(W v), c0 = tanh(W' v)
  pre  : as the first step of the input sequence, before <sos>

Teacher forcing: input = caps[:, :-1], target = caps[:, 1:]. The output at step t is compared with
the word at step t + 1. check_teacher_forcing() tests that the shift is right and that the output
at step t does not depend on inputs after t.

Generation keeps the LSTM state (h, c) between steps and feeds the image exactly as in training.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from cb_text import EOS, PAD, SOS
from cb_utils import log


class CaptionDecoder(nn.Module):
    """Turns an image vector into a sentence, one word at a time."""

    def __init__(self, vocab_size: int, img_dim: int, mode: str, emb: int = 256, hidden: int = 512,
                 img_hidden: int = 512, dropout: float = 0.3):
        super().__init__()
        assert mode in ("par", "init", "pre")
        self.mode, self.hidden = mode, hidden
        # how the image is prepared depends on where it enters the LSTM
        if mode == "init":
            self.img_proj = nn.Dropout(dropout)          # h0, c0 are computed from v itself
            self.init_h = nn.Linear(img_dim, hidden)
            self.init_c = nn.Linear(img_dim, hidden)
        else:
            proj_out = emb if mode == "pre" else img_hidden
            self.img_proj = nn.Sequential(nn.Linear(img_dim, proj_out), nn.ReLU(), nn.Dropout(dropout))
        self.embed = nn.Embedding(vocab_size, emb, padding_idx=PAD)   # word id -> word vector
        self.drop = nn.Dropout(dropout)
        lstm_in = emb + img_hidden if mode == "par" else emb
        self.lstm = nn.LSTM(lstm_in, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, vocab_size)                       # LSTM output -> score per word
        # forget-gate bias at 1: the cell remembers by default early in training
        for name, p in self.lstm.named_parameters():
            if name.startswith("bias_ih"):
                with torch.no_grad():
                    p[hidden:2 * hidden].fill_(1.0)

    # -- shared pieces ---------------------------------------------------------------------
    def start(self, v):
        """Project the image; return (image term, initial state)."""
        img = self.img_proj(v)
        B = v.shape[0]
        if self.mode == "init":
            # the image sets the LSTM's starting memory
            h0 = torch.tanh(self.init_h(img)).unsqueeze(0)
            c0 = torch.tanh(self.init_c(img)).unsqueeze(0)
            return img, (h0, c0)
        # otherwise the LSTM starts from an empty memory
        z = v.new_zeros(1, B, self.hidden)
        state = (z, z.clone())
        if self.mode == "pre":
            _, state = self.lstm(img.unsqueeze(1), state)   # the image is step 0
        return img, state

    def step_inputs(self, tokens, img):
        """(B, T) tokens -> LSTM inputs (B, T, lstm_in)."""
        e = self.drop(self.embed(tokens))
        if self.mode == "par":
            # glue the image vector next to every word vector
            e = torch.cat([e, img.unsqueeze(1).expand(-1, e.shape[1], -1)], dim=2)
        return e

    # -- training: teacher forcing ---------------------------------------------------------
    def forward(self, v, caps_in):
        """v (B, d), caps_in (B, T) = caps[:, :-1]  ->  logits (B, T, V) for targets caps[:, 1:]."""
        img, state = self.start(v)
        out, _ = self.lstm(self.step_inputs(caps_in, img), state)   # the whole caption in one pass
        return self.fc(self.drop(out))

    # -- generation --------------------------------------------------------------------------
    def _step(self, tok, img, state):
        """Feed one word, get the probabilities of the next one and the new LSTM state."""
        out, state = self.lstm(self.step_inputs(tok.unsqueeze(1), img), state)
        return F.log_softmax(self.fc(out[:, 0]), dim=-1), state

    @torch.no_grad()
    def greedy(self, v, max_len: int):
        """Most likely word at each step, fed back; stop at <eos> or after max_len words.
        Returns (B, <= max_len + 1) token ids (the <eos> included when produced)."""
        self.eval()
        img, state = self.start(v)
        B = v.shape[0]
        tok = torch.full((B,), SOS, dtype=torch.long)       # every caption starts with <sos>
        done = torch.zeros(B, dtype=torch.bool)
        out = []
        for _ in range(max_len + 1):
            logp, state = self._step(tok, img, state)       # the state is carried to the next step
            tok = logp.argmax(-1)                           # take the most likely word
            tok = torch.where(done, torch.full_like(tok, PAD), tok)
            out.append(tok)
            done |= tok == EOS
            if done.all():                                  # every caption has ended
                break
        return torch.stack(out, 1)

    @torch.no_grad()
    def beam(self, v, max_len: int, width: int = 3):
        """Beam search, batched over images; final choice by length-normalised log-probability."""
        self.eval()
        B, K = v.shape[0], width
        img, (h, c) = self.start(v)
        # keep K candidate sentences per image, side by side in the batch
        img = img.repeat_interleave(K, 0)
        h, c = h.repeat_interleave(K, 1), c.repeat_interleave(K, 1)
        tok = torch.full((B * K,), SOS, dtype=torch.long)
        score = torch.full((B, K), float("-inf"))
        score[:, 0] = 0.0                                   # one live beam at the start
        done = torch.zeros(B, K, dtype=torch.bool)
        length = torch.zeros(B, K)
        hist = torch.zeros(B, K, 0, dtype=torch.long)       # the words chosen so far
        for _ in range(max_len + 1):
            logp, (h, c) = self._step(tok, img, (h, c))
            V = logp.shape[1]
            logp = logp.view(B, K, V)
            # a finished beam keeps its score and can only be extended by PAD
            fin = torch.full((V,), float("-inf"))
            fin[PAD] = 0.0
            logp = torch.where(done[:, :, None], fin.view(1, 1, V), logp)
            # among all (candidate, next word) pairs, keep the K best total scores
            cand = (score[:, :, None] + logp).view(B, K * V)
            score, idx = cand.topk(K, dim=1)
            beam_idx, tok_bk = idx // V, idx % V
            # reorder the LSTM states and the word histories to follow the kept candidates
            gather = (beam_idx + torch.arange(B)[:, None] * K).view(-1)
            h, c = h[:, gather], c[:, gather]
            hist = torch.cat([hist.gather(1, beam_idx[:, :, None].expand(-1, -1, hist.shape[2])),
                              tok_bk[:, :, None]], dim=2)
            was_done = done.gather(1, beam_idx)
            length = length.gather(1, beam_idx) + (~was_done).float()
            done = was_done | (tok_bk == EOS)
            tok = tok_bk.view(-1)
            if done.all():
                break
        # pick the best candidate per image, dividing by length so short sentences are not favoured
        best = (score / length.clamp(min=1)).argmax(1)
        return hist[torch.arange(B), best]


def caption_loss(logits, targets):
    """Cross-entropy over every position except padding. Sum (caller divides by token count)."""
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1),
                           ignore_index=PAD, reduction="sum")


def check_teacher_forcing(model: CaptionDecoder, v, caps) -> None:
    """Self-check: right shift, and step t of the output sees only inputs 0..t."""
    inp, tgt = caps[:, :-1], caps[:, 1:]
    # the target is the input moved one word to the left, and the input starts with <sos>
    assert torch.equal(inp[:, 1:], tgt[:, :-1]) and bool((inp[:, 0] == SOS).all())
    model.eval()
    with torch.no_grad():
        base = model(v, inp)
        # change the word at position t: outputs before t must not move, the output at t must
        t = inp.shape[1] // 2
        changed = inp.clone()
        changed[:, t] = (changed[:, t] % (model.fc.out_features - 4)) + 4   # another real word
        alt = model(v, changed)
    assert torch.allclose(base[:, :t], alt[:, :t], atol=1e-6), "output depends on future inputs"
    assert not torch.allclose(base[:, t], alt[:, t]), "output ignores the current input"
    log(f"[check] teacher forcing ({model.mode}): input = caps[:, :-1], target = caps[:, 1:]; "
        f"step t depends on inputs <= t only")
