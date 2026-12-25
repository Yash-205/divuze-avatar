"""Transfer learning for one reader, in two stages.

Stage 1 keeps DINOv2 frozen and trains only the new output part. Stage 2 adds LoRA layers and trains both.
The version with the better dev score is kept. Everything resumes after a disconnect.

python -m avatar.train_reader face --data DATA --out RUNS [--steps1 3000 --steps2 5000]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .reader import Reader, loss_fn
from .spec import TASKS, Task
from .store import Crops


def move(b: dict[str, torch.Tensor], dev: str) -> dict[str, torch.Tensor]:
    b = {k: v.to(dev, non_blocking=True) for k, v in b.items()}
    b["image"] = b["image"].float() / 255
    return b


def trait_weights(ds: Crops, task: Task) -> list[torch.Tensor]:
    """Rare answers count more, but not without limit."""
    out, t = [], ds.z["traits"][ds.idx]
    for g, names in enumerate(task.traits.values()):
        n = np.bincount(t[:, g][t[:, g] >= 0], minlength=len(names)) + 1.0
        w = np.clip((n.sum() / len(n) / n) ** 0.5, 0.3, 4)
        out.append(torch.tensor(w, dtype=torch.float32))
    return out


@torch.no_grad()
def evaluate(net: Reader | None, dl: DataLoader, task: Task, dev: str, prior: dict | None = None) -> dict:
    """Scores on photos not used in training. `prior` replaces the model by the training average."""
    err, close, inter, union = [], [], 0.0, 0.0
    k_n = len(task.regions)
    inter, union = torch.zeros(k_n), torch.zeros(k_n)
    hit: list[list[np.ndarray]] = [[] for _ in task.traits]
    for b in dl:
        b = move(b, dev)
        n = len(b["image"])
        if net is not None:
            with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
                o = net(b["image"])
        else:
            assert prior is not None
            o = {k: v[None].expand(n, *v.shape).to(dev) for k, v in prior.items()}
        if task.points:
            w = b["points"][..., 2] > 0
            d = (o["points"] - b["points"][..., :2]).norm(dim=-1)
            if task.name == "face":
                has = w.all(1)
                e = b["points"][has]
                wh = e[..., :2].amax(1) - e[..., :2].amin(1)
                face = wh.prod(-1).sqrt().clamp(min=1e-3)  # face size; eye distance fails side-on
                err += (d[has].mean(1) / face).cpu().tolist()
                close += (d[has] / face[:, None] < 0.05).float().mean(1).cpu().tolist()
            else:  # within 5% of the photo's side
                close += (d < 0.05)[w].float().cpu().tolist()
                err += d[w].cpu().tolist()
        m = b["region"].long()
        r = torch.nn.functional.interpolate(o["region"].float(), m.shape[-2:], mode="bilinear").argmax(1)
        ok = m != 255
        for c in range(k_n):
            inter[c] += ((r == c) & (m == c) & ok).sum().cpu()
            union[c] += (((r == c) | (m == c)) & ok).sum().cpu()
        i = 0
        for g, names in enumerate(task.traits.values()):
            t = b["traits"][:, g]
            q = o["traits"][:, i : i + len(names)].argmax(1)
            i += len(names)
            hit[g].append(torch.stack([t, q], 1)[t >= 0].cpu().numpy())
    res: dict = {}
    if err:
        res["point_error_pct"] = 100 * float(np.mean(err))
        res["points_close_pct"] = 100 * float(np.mean(close))
    if float(union.sum()):
        res["overlap_pct"] = {n: 100 * float(inter[c] / union[c]) for c, n in enumerate(task.regions)
                              if c and union[c] > 0}  # fmt: skip
    if task.traits:  # mean over answers, so always saying the common one scores badly
        res["traits_pct"] = {}
        for (name, names), h in zip(task.traits.items(), hit, strict=True):
            a = np.concatenate(h) if h else np.zeros((0, 2), int)
            per = [(a[a[:, 0] == c, 1] == c).mean() for c in range(len(names)) if (a[:, 0] == c).any()]
            if len(per) > 1:
                res["traits_pct"][name] = 100 * float(np.mean(per))
    parts = []
    if "points_close_pct" in res:
        parts.append(res["points_close_pct"])
    for k in ("overlap_pct", "traits_pct"):
        if res.get(k):
            parts.append(float(np.mean(list(res[k].values()))))
    res["score"] = float(np.mean(parts)) if parts else 0.0
    return res


def average_answer(ds: Crops, task: Task) -> dict[str, torch.Tensor]:
    """The simplest possible method: always give the training average. A model must beat this."""
    out = {}
    if task.points:
        p = ds.z["points"][ds.idx]
        w = p[..., 2:] > 0
        out["points"] = torch.tensor((p[..., :2] * w).sum(0) / np.maximum(w.sum(0), 1), dtype=torch.float32)
    reg = np.zeros((len(task.regions), 192, 192), np.float32)
    n = 0
    for i in np.random.default_rng(0).permutation(len(ds))[:2000]:
        r = ds.raw(int(i))[1]
        if (r != 255).any():
            n += 1
            for c in range(len(task.regions)):
                reg[c] += r == c
    out["region"] = torch.tensor(reg / max(n, 1))
    if task.traits:
        t = ds.z["traits"][ds.idx]
        out["traits"] = torch.cat([torch.tensor(np.bincount(t[:, g][t[:, g] >= 0], minlength=len(v)) + 0.0)
                                   for g, v in enumerate(task.traits.values())]).float()  # fmt: skip
    return out


def save_atomic(obj: object, to: Path) -> None:
    tmp = to.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, to)


def stage(name: str, task: Task, a: argparse.Namespace, rank: int, steps: int, lr: float,
          start: Path | None) -> Path:  # fmt: skip
    out = a.out / task.name / name
    out.mkdir(parents=True, exist_ok=True)
    if (out / "config.json").exists():
        print(f"{name}: already finished", flush=True)
        return out
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)
    net = Reader(task, rank).to(dev)
    if start is not None:
        from safetensors.torch import load_file

        net.load_state_dict(load_file(start / "model.safetensors"), strict=False)
    head = [p for n, p in net.named_parameters() if p.requires_grad and n.startswith("head")]
    lora = [p for n, p in net.named_parameters() if p.requires_grad and not n.startswith("head")]
    opt = torch.optim.AdamW([{"params": head, "weight_decay": 0.05}, {"params": lora, "weight_decay": 0.0}], lr=lr)
    warm = max(1, min(300, steps // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warm, 0.5 * (1 + math.cos(math.pi * min(s / steps, 1))) + 0.01)
    )
    scaler = torch.amp.GradScaler(dev, enabled=dev == "cuda")
    ds = Crops(a.data, task, 0, a.seed)
    wts = [w.to(dev) for w in trait_weights(ds, task)] if task.traits else None
    step, best = 0, -1.0
    if (out / "state.pt").exists():
        st = torch.load(out / "state.pt", map_location=dev, weights_only=False)
        net.load_state_dict(st["net"], strict=False)
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        scaler.load_state_dict(st["scaler"])
        step, best = st["step"], st["best"]
        print(f"{name}: resumed at step {step}", flush=True)
    dv = DataLoader(Crops(a.data, task, 1, limit=a.dev_n), a.batch, num_workers=a.workers)
    params, log, t0 = head + lora, [], time.time()  # type: ignore[var-annotated]
    while step < steps:
        g = torch.Generator().manual_seed(a.seed + step)
        dl = DataLoader(ds, a.batch, shuffle=True, drop_last=True, num_workers=a.workers, generator=g,
                        pin_memory=dev == "cuda")  # fmt: skip
        if len(dl) == 0:
            raise RuntimeError("fewer training photos than one batch")
        for b in dl:
            net.train()
            b = move(b, dev)
            with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
                o = net(b["image"])
            parts = loss_fn(o, b, task, wts)
            loss = torch.stack(list(parts.values())).sum()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            log.append({k: float(v.detach()) for k, v in parts.items()})
            if step % a.every == 0 or step == steps:
                m = {
                    k: round(float(np.mean([x[k] for x in log if k in x])), 4) for k in {q for x in log for q in x}
                }
                print(f"{name} step {step}/{steps}  {time.time() - t0:.0f}s  {m}", flush=True)
                log = []
            if step % a.save == 0 or step == steps:
                net.eval()
                r = evaluate(net, dv, task, dev)
                print(f"{name} step {step}: dev {short(r)}", flush=True)
                if r["score"] > best:
                    best = r["score"]
                    save_atomic(net.trained(), out / "best.pt")
                st = {"net": net.trained(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                             "scaler": scaler.state_dict(), "step": step, "best": best}  # fmt: skip
                save_atomic(st, out / "state.pt")
            if step >= steps:
                break
    net.load_state_dict(torch.load(out / "best.pt", weights_only=True), strict=False)
    net.save(out, stage=name, steps=steps, dev_score=best, seed=a.seed)
    return out


def short(r: dict) -> str:
    return json.dumps({k: ({n: round(x, 1) for n, x in v.items()} if isinstance(v, dict) else round(v, 2))
                       for k, v in r.items()})  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=list(TASKS))
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps1", type=int, default=3000)
    ap.add_argument("--steps2", type=int, default=5000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--every", type=int, default=100)
    ap.add_argument("--save", type=int, default=500)
    ap.add_argument("--dev-n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    task = TASKS[a.task]
    s1 = stage("frozen", task, a, 0, a.steps1, 1e-3, None)
    s2 = stage("lora", task, a, a.rank, a.steps2, 3e-4, s1)
    score = {s.name: json.loads((s / "config.json").read_text())["dev_score"] for s in (s1, s2)}
    win = max(score, key=score.get)  # type: ignore[arg-type]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    te = DataLoader(Crops(a.data, task, 2), a.batch, num_workers=a.workers)
    final = Reader.load(a.out / task.name / win, dev)
    simple = average_answer(Crops(a.data, task, 0), task)
    res = {"kept": win, "dev_score": score, "test": evaluate(final, te, task, dev),
           "test_average_answer": evaluate(None, te, task, dev, simple)}  # fmt: skip
    best = a.out / task.name / "best"
    final.save(best, **res)
    if task.points:
        from .predict import norms

        (best / "norms.json").write_text(json.dumps(norms(a.data, task.name), indent=1))
    print("KEPT", win, score)
    print("TEST  model          ", short(res["test"]))
    print("TEST  average answer ", short(res["test_average_answer"]))


if __name__ == "__main__":
    main()
