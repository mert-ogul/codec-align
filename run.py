import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

import bridge
import data
import metrics
import nac
import text


def cached(path, fn):
    """Load path if it exists, else compute it with fn and save it there."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(fn(), path)
    return torch.load(path, weights_only=False)


def scores(ds, info, latent, captions, a, w):
    torch.backends.cuda.matmul.allow_tf32 = False  # RAVEL ranks clips by frame similarities, so keep full float32
    audio = {c: nac.pool(latent(c), info["keep"]) for c in a.codecs} | {"logmel": info["logmel"]}
    z = np.column_stack([info["logmel"], info["duration"]])
    table, clips, layers = [], [], []
    frame_sim = {}  # RAVEL audio side, once per codec: pair below is the same for every LLM
    for m in a.llms:
        t = {k: v.float().numpy() for k, v in captions(m).items()}
        y = metrics.unit(t["cap1"][:, -2])
        rows = {k: metrics.unit(v) for k, v in audio.items()} | {"caption2": metrics.unit(t["cap2"][:, -2])}
        y_class = metrics.unit(t["class"][:, -2], ref=t["cap1"][:, -2])
        pair = metrics.valid(y) & metrics.valid(rows["caption2"])  # clips with at least two captions
        zp = z[pair]
        d = SimpleNamespace(labels=ds.labels[pair], groups=ds.groups[pair], z=(zp - zp.mean(0)) / zp.std(0))
        table.append({"llm": m, "row": "chance", **metrics.chance(d, ds.class_groups)})
        names = [p.name for p, ok in zip(ds.paths, pair) if ok]
        one = lambda v: list(v[pair][:, None])  # a pooled vector is a clip with a single frame
        for c in a.codecs:
            if c not in frame_sim:
                kept = [f.float().numpy() for f, ok in zip(nac.frames(latent(c), info["keep"]), pair) if ok]
                frame_sim[c] = metrics.ravel_sim(kept)
        sx = frame_sim | {"logmel": metrics.ravel_sim(one(info["logmel"])), "caption2": metrics.ravel_sim(one(t["cap2"][:, -2]))}
        sy = metrics.ravel_sim(one(t["cap1"][:, -2]))
        for name, x in rows.items():
            print(m, name, flush=True)
            r = {"llm": m, "row": name, **metrics.pairwise(x[pair], y[pair], d)}
            bank = ~ds.test & metrics.valid(x) & metrics.valid(y)
            query = ds.test & metrics.valid(x)
            for key, (k, p) in metrics.ASIF.items():
                pred = metrics.asif(x[bank], y[bank], x[query], y_class, k, p)
                r[key] = (pred == ds.labels[query]).mean()
                r[key + "_group"] = (ds.class_groups[pred] == ds.groups[query]).mean()
            rv = metrics.ravel(sx[name], sy)
            r["ravel"] = rv.mean()
            table.append(r)
            o = metrics.overlap(x[pair], y[pair])
            clips += [{"llm": m, "row": name, "clip": c, "overlap": u, "ravel": v} for c, u, v in zip(names, o, rv)]
        for layer in range(t["cap1"].shape[1]):
            yl = metrics.unit(t["cap1"][:, layer])[pair]
            for name in audio:
                layers.append({"llm": m, "row": name, "layer": layer, "mknn": metrics.overlap(rows[name][pair], yl).mean()})
    pd.DataFrame(clips).to_csv(w / "overlap.csv", index=False)
    pd.DataFrame(layers).to_csv(w / "layers.csv", index=False)
    table = pd.DataFrame(table)
    table.to_csv(w / "scores.csv", index=False)
    print(table.round(4).to_string())


def train(ds, info, latent, a, w):
    n = torch.tensor([len(k) for k in info["keep"]])  # audio tokens per clip, one per 80 ms window
    feats = {c: bridge.tokens(latent(c), ~ds.test, n).cuda() for c in a.codecs}
    n = n.cuda()
    for m in a.llms:
        tok, model = text.load(m)
        h = model.config.hidden_size
        torch.manual_seed(0)
        heads = [bridge.Head(c, b, bridge.BRIDGES[b](f.shape[2], h).cuda(), f) for c, f in feats.items() for b in a.bridges]
        zeros = torch.zeros(len(n), int(n.max()), 1, dtype=torch.half, device="cuda")
        heads.append(bridge.Head("zeros", "mlp", bridge.BRIDGES["mlp"](1, h).cuda(), zeros))  # floor: no audio
        log = bridge.train(model, tok, ds, heads, n, a.steps, a.batch, a.micro)
        clips = pd.DataFrame(bridge.evaluate(model, tok, ds, heads, n))
        out = w / m
        out.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(log, columns=["step", "codec", "bridge", "loss"]).to_csv(out / "loss.csv", index=False)
        clips.to_csv(out / "clips.csv", index=False)
        cols = [c for c in ["correct", "group_correct", "invalid", "fense"] if c in clips]
        summary = clips.groupby(["codec", "bridge"])[cols].mean()
        summary["distinct_captions"] = clips.groupby(["codec", "bridge"]).caption.nunique()
        summary.to_csv(out / "bridges.csv")
        print(summary.round(4).to_string())
        del model, heads
        torch.cuda.empty_cache()


def compare(a, w):
    s = pd.read_csv(w / "scores.csv")
    overlap = pd.read_csv(w / "overlap.csv")
    for m in a.llms:
        b = pd.read_csv(w / m / "bridges.csv")
        acc = b.pivot(index="codec", columns="bridge", values="correct").add_prefix("acc_")
        if {"acc_linear", "acc_mlp"} <= set(acc):
            acc["mlp_minus_linear"] = acc.acc_mlp - acc.acc_linear
        side = s[s.llm == m].drop(columns="llm").set_index("row").join(acc)
        side.to_csv(w / m / "summary.csv")
        print(f"\n{m}: training-free scores next to trained accuracy\n{side.round(3).to_string()}")
        c = pd.read_csv(w / m / "clips.csv").merge(overlap[overlap.llm == m], left_on=["clip", "codec"], right_on=["clip", "row"])
        right_wrong = c.groupby(["codec", "bridge", "correct"]).overlap.mean().unstack()
        print(f"\n{m}: mean mutual-kNN overlap of test clips the bridge got right and wrong\n{right_wrong.round(3).to_string()}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["audio", "text", "scores", "train", "compare"])
    p.add_argument("--dataset", default="esc50", choices=list(data.DATASETS))
    p.add_argument("--data", type=Path, default=Path("/workspace/data"))
    p.add_argument("--work", type=Path, default=Path("/workspace/work"))
    p.add_argument("--codecs", nargs="+", default=list(nac.CODECS))
    p.add_argument("--llms", nargs="+", default=list(text.LLMS))
    p.add_argument("--bridges", nargs="+", default=list(bridge.BRIDGES))
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--micro", type=int, default=2, help="pieces each batch is split into; raise it if memory runs out")
    a = p.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    w = a.work / a.dataset
    ds = data.DATASETS[a.dataset](a.data)
    info = cached(w / "clips.pt", lambda: data.clip_info(ds.paths))
    latent = lambda c: cached(w / "audio" / f"{c}.pt", lambda: nac.encode(c, ds.paths))
    captions = lambda m: cached(w / "text" / f"{m}.pt", lambda: text.caption_features(*text.load(m), ds))

    if a.step == "audio":
        for c in a.codecs:
            latent(c)
    elif a.step == "text":
        for m in a.llms:
            captions(m)
    elif a.step == "scores":
        scores(ds, info, latent, captions, a, w)
    elif a.step == "train":
        train(ds, info, latent, a, w)
    else:
        compare(a, w)


if __name__ == "__main__":
    main()
