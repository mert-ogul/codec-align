import math
import re
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from aac_metrics.functional import fense
from transformers import get_cosine_schedule_with_warmup

from data import WIN

AUDIO = "<audio>"
CAPTION = "Describe the sound in one sentence."
LABEL = "Which sound is this? Choose one of: {}. Answer with the label only."

BRIDGES = {
    "linear": lambda d, h: nn.Linear(d, h),
    "mlp": lambda d, h: nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Linear(h, h)),
}


@dataclass
class Head:
    codec: str
    bridge: str
    net: nn.Module
    feats: torch.Tensor  # (clips, tokens, dim) on the GPU


def tokens(lat, train, n):
    """Standardise latent frames with training-clip statistics, then join the frames of each
    80 ms window into one token, so every codec reaches the LLM at 12.5 tokens per second."""
    z = lat["z"].float()
    valid = torch.arange(z.shape[1]) < lat["n"][:, None]
    ref = z[valid & torch.from_numpy(train)[:, None]]
    z = (z - ref.mean(0)) / ref.std(0) * valid[..., None]
    fpw, t = round(lat["fps"] * WIN), int(n.max())
    z = F.pad(z, (0, 0, 0, max(0, t * fpw - z.shape[1])))[:, :t * fpw]
    return z.reshape(len(z), t, -1).half()


def ids(tok, s):
    return tok(s, add_special_tokens=False).input_ids


def prompt(tok, instruction):
    """Token ids before and after the audio slot of the user turn."""
    msgs = [{"role": "user", "content": f"{AUDIO}\n{instruction}"}]
    pre, post = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True).split(AUDIO)
    return ids(tok, pre), ids(tok, post)


def answer(tok, s):
    """The assistant turn as the chat template writes it, end-of-turn token included."""
    msgs = [{"role": "user", "content": ""}]
    head = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    full = tok.apply_chat_template(msgs + [{"role": "assistant", "content": s}], tokenize=False)
    assert full.startswith(head)
    return ids(tok, full[len(head):])


def prompts(tok, ds):
    out = {"caption": prompt(tok, CAPTION)}
    if ds.labels is not None:
        out["label"] = prompt(tok, LABEL.format(", ".join(ds.classes)))
    return out


def examples(tok, ds, rng):
    """Endless (clip, task, answer ids) over the training clips. Caption or label with equal
    chance; clips without captions always get the label."""
    caps = [[answer(tok, c) for c in cs] for cs in ds.captions]
    labs = [answer(tok, c) for c in ds.classes] if ds.labels is not None else None
    while True:
        for i in rng.permutation(np.flatnonzero(~ds.test)):
            if caps[i] and (labs is None or rng.random() < 0.5):
                yield i, "caption", caps[i][rng.integers(len(caps[i]))]
            else:
                yield i, "label", labs[ds.labels[i]]


def assemble(rows, n, pad, left=False):
    """Pad (pre, post, answer) id lists with n[i] audio slots into one batch. Returns ids,
    attention mask, audio-slot mask, the (row, position) pairs whose next token is an
    answer token, and those answer tokens."""
    seqs = [pre + [-1] * k + post + ans for (pre, post, ans), k in zip(rows, n)]
    width = max(map(len, seqs))
    tok_ids = torch.full((len(seqs), width), pad)
    mask = torch.zeros_like(tok_ids)
    pos, tgt = [], []
    for i, (s, (_, _, ans)) in enumerate(zip(seqs, rows)):
        o = width - len(s) if left else 0
        tok_ids[i, o:o + len(s)] = torch.tensor(s)
        mask[i, o:o + len(s)] = 1
        start = o + len(s) - len(ans)
        pos += [(i, start - 1 + j) for j in range(len(ans))]
        tgt += ans
    audio = tok_ids == -1
    tok_ids[audio] = pad
    pos, tgt = torch.tensor(pos, dtype=torch.long).view(-1, 2), torch.tensor(tgt, dtype=torch.long)
    assert (tok_ids[pos[:, 0], pos[:, 1] + 1] == tgt).all()  # each position predicts the next answer token
    return tok_ids.cuda(), mask.cuda(), audio.cuda(), pos.cuda(), tgt.cuda()


def embed_batch(model, heads, idx, tok_ids, audio, n):
    """One copy of the text embeddings per head, with that head's audio tokens in the slots."""
    text = model.get_input_embeddings()(tok_ids)
    valid = torch.arange(heads[0].feats.shape[1], device="cuda") < n[idx, None]
    out = []
    for h in heads:
        x = text.clone()
        x[audio] = h.net(h.feats[idx][valid].float()).to(x.dtype)
        out.append(x)
    return torch.cat(out)


def head_losses(model, heads, idx, batch, n):
    """Summed answer-token cross-entropy per head. Logits are computed only at answer positions."""
    tok_ids, mask, audio, pos, tgt = batch
    k, b = len(heads), len(tok_ids)
    x = embed_batch(model, heads, idx, tok_ids, audio, n)
    hid = model.model(inputs_embeds=x, attention_mask=mask.repeat(k, 1), use_cache=False).last_hidden_state
    rows = (pos[:, 0] + b * torch.arange(k, device="cuda")[:, None]).flatten()
    logits = model.lm_head(hid[rows, pos[:, 1].repeat(k)]).float()
    return F.cross_entropy(logits, tgt.repeat(k), reduction="none").view(k, -1).sum(1)


def train(model, tok, ds, heads, n, steps, batch, micro, lr=1e-3, seed=0):
    """Train all heads in one loop. The LLM is frozen and each head gets gradient only from its
    own loss, so the updates equal those of separate runs, at one LLM pass per step instead
    of one per head. Recipe of LLaVA-1.5 stage 1: AdamW, 3% warm-up, cosine decay."""
    rng = np.random.default_rng(seed)
    pp = prompts(tok, ds)
    stream = examples(tok, ds, rng)
    opt = torch.optim.AdamW([p for h in heads for p in h.net.parameters()], lr=lr, weight_decay=0)
    sched = get_cosine_schedule_with_warmup(opt, math.ceil(0.03 * steps), steps)  # warm-up steps as the HF Trainer counts them
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    log = []
    for step in range(steps):
        # sorted by length so each micro-batch pads little
        ex = sorted((next(stream) for _ in range(batch)), key=lambda e: len(pp[e[1]][1]) + len(e[2]))
        total = sum(len(e[2]) for e in ex)
        loss = 0
        for part in np.array_split(np.arange(batch), micro):
            sub = [ex[i] for i in part]
            idx = torch.tensor([e[0] for e in sub], device="cuda")
            rows = [(*pp[task], ans) for _, task, ans in sub]
            part_loss = head_losses(model, heads, idx, assemble(rows, n[idx].tolist(), tok.pad_token_id), n) / total
            part_loss.sum().backward()
            loss = loss + part_loss.detach()
        for h in heads:
            nn.utils.clip_grad_norm_(h.net.parameters(), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        if step % 50 == 0 or step == steps - 1:
            loss = loss.tolist()
            log += [(step, h.codec, h.bridge, v) for h, v in zip(heads, loss)]
            print(step, "  ".join(f"{h.codec}/{h.bridge} {v:.3f}" for h, v in zip(heads, loss)), flush=True)
    model.gradient_checkpointing_disable()
    model.eval()
    return log


@torch.inference_mode()
def generate(model, tok, heads, clips, pre_post, n, max_new, chunk):
    """Greedy answers: out[k][j] is head k's answer for clips[j]."""
    out = [[] for _ in heads]
    for j in range(0, len(clips), chunk):
        idx = torch.tensor(clips[j:j + chunk], device="cuda")
        tok_ids, mask, audio, _, _ = assemble([(*pre_post, [])] * len(idx), n[idx].tolist(), tok.pad_token_id, left=True)
        x = embed_batch(model, heads, idx, tok_ids, audio, n)
        gen = model.generate(inputs_embeds=x, attention_mask=mask.repeat(len(heads), 1), max_new_tokens=max_new,
                             do_sample=False, pad_token_id=tok.pad_token_id)
        text = tok.batch_decode(gen, skip_special_tokens=True)
        for k in range(len(heads)):
            out[k] += [t.strip() for t in text[k * len(idx):(k + 1) * len(idx)]]
    return out


def norm(s):
    return " ".join(re.sub(r"[^a-z]+", " ", s.lower()).split())


def evaluate(model, tok, ds, heads, n, chunk=32):
    """One row per (head, test clip): generated caption and its FENSE, and the answer to the label question."""
    pp = prompts(tok, ds)
    test = np.flatnonzero(ds.test).tolist()
    caps = generate(model, tok, heads, test, pp["caption"], n, 40, chunk)
    has = [j for j, i in enumerate(test) if ds.captions[i]]
    scores = fense([caps[k][j] for k in range(len(heads)) for j in has],
                   [ds.captions[test[j]] for _ in heads for j in has])[1]["fense"].view(len(heads), -1).tolist()
    if ds.labels is not None:
        answers = generate(model, tok, heads, test, pp["label"], n, 10, chunk)
        index = {norm(c): i for i, c in enumerate(ds.classes)}
    groups = ds.class_groups
    rows = []
    for k, h in enumerate(heads):
        f = dict(zip(has, scores[k]))
        for j, i in enumerate(test):
            r = {"clip": ds.paths[i].name, "codec": h.codec, "bridge": h.bridge, "caption": caps[k][j], "fense": f.get(j, np.nan)}
            if ds.labels is not None:
                pred = index.get(norm(answers[k][j]), -1)
                r |= {"answer": answers[k][j], "invalid": pred < 0, "correct": pred == ds.labels[i],
                      "group_correct": pred >= 0 and groups[pred] == ds.groups[i]}
            rows.append(r)
    return rows
