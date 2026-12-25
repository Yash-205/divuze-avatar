"""Trains the try-on diffusion transformer, then compares it with two simple methods on unseen garments.

python -m avatar.train_tryon --data DATA --out RUNS
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from .contract import PANEL
from .tryon import LAT, Tools, TryOnDiT, alphas, generate, inputs, min_snr, param_count, shrink
from .tryon_data import Garments, fill


def step_loss(
    net: TryOnDiT, tools: Tools, b: dict, a: torch.Tensor, g: torch.Generator, drop: float
) -> torch.Tensor:
    """Predict the added noise. Only real cloth counts; cloth that was hidden counts most."""
    dev = b["cloth"].device
    n = len(b["cloth"])
    z = tools.encode(b["cloth"])
    cond, looks, given = inputs(tools, b["cloth"], b["seen"], b["shape"])
    given = given * (torch.rand(n, 1, generator=g) >= drop).to(dev)
    t = torch.randint(0, 1000, (n,), generator=g).to(dev)
    e = torch.randn(z.shape, generator=g).to(dev)
    at = a[t].view(-1, 1, 1, 1, 1)
    x = torch.cat([at.sqrt() * z + (1 - at).sqrt() * e, cond], 2)
    with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
        out = net(x, t, b["side"], looks, given)
    w = shrink(b["real"]) * (1 - 0.8 * shrink(b["seen"]))
    err = ((out.float() - e) ** 2).mean(2, keepdim=True)
    per = (err * w).flatten(1).sum(1) / w.flatten(1).sum(1).clamp(min=1)
    return (per * min_snr(t, a)).mean()


def move(b: dict, dev: str) -> dict:
    return {k: v.to(dev, non_blocking=True) for k, v in b.items()}


def save_atomic(obj: object, to: Path) -> None:
    tmp = to.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, to)


def batches(data: Path, a: argparse.Namespace, start: int):  # type: ignore[no-untyped-def]
    """Endless mix of front-and-back pairs and single photos. Equal amount of work per batch."""
    sets = {"pair": Garments(data, "pair", 0, a.seed), "one": Garments(data, "one", 0, a.seed)}
    size = {"pair": a.batch, "one": 2 * a.batch}
    its: dict = {}
    k = start
    rng = np.random.default_rng(a.seed + start)
    while True:
        mode = "pair" if rng.random() < a.pairs else "one"
        for _ in range(2):
            if mode not in its:
                sets[mode].epoch = k  # new random hiding every time round
                g = torch.Generator().manual_seed(a.seed + k)
                its[mode] = iter(DataLoader(sets[mode], size[mode], shuffle=True, drop_last=True,
                                            num_workers=a.workers, generator=g, pin_memory=True))  # fmt: skip
            try:
                b = next(its[mode])
                break
            except StopIteration:
                del its[mode]
        else:
            raise RuntimeError(f"fewer training photos than one batch ({mode})")
        k += 1
        yield b


def dev_loss(net: TryOnDiT, tools: Tools, data: Path, a: argparse.Namespace, al: torch.Tensor, dev: str) -> float:
    ds = Garments(data, "pair", 1)
    dl = DataLoader(Subset(ds, range(min(len(ds), a.dev_n))), a.batch)
    g = torch.Generator().manual_seed(1)  # same noise every time, so numbers can be compared
    net.eval()
    with torch.no_grad():
        v = [float(step_loss(net, tools, move(b, dev), al, g, 0.0)) for b in dl]
    net.train()
    return float(np.mean(v)) if v else float("nan")


def train(a: argparse.Namespace, net: TryOnDiT, tools: Tools, dev: str) -> None:
    out = a.out / "tryon"
    out.mkdir(parents=True, exist_ok=True)
    params = dict((n, p) for n, p in net.named_parameters() if p.requires_grad)
    lora = [p for n, p in params.items() if n.startswith(("blocks", "adaln"))]
    new = [p for n, p in params.items() if not n.startswith(("blocks", "adaln"))]
    opt = torch.optim.AdamW([{"params": lora, "lr": a.lr}, {"params": new, "lr": 2 * a.lr}], weight_decay=0.01)
    warm = max(1, min(300, a.steps // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warm, 0.5 * (1 + math.cos(math.pi * min(s / a.steps, 1))) + 0.02)
    )
    scaler = torch.amp.GradScaler(dev, enabled=dev == "cuda")
    ema = {n: p.detach().clone() for n, p in params.items()}
    step, hist = 0, []
    if (out / "state.pt").exists():
        st = torch.load(out / "state.pt", map_location=dev, weights_only=False)
        net.load_trained(st["net"])
        ema = st["ema"]
        for o, k in ((opt, "opt"), (sched, "sched"), (scaler, "scaler")):
            o.load_state_dict(st[k])
        step, hist = st["step"], st["hist"]
        print(f"resumed at step {step}", flush=True)
    al, log, t0, s0 = alphas(dev), [], time.time(), step
    g = torch.Generator().manual_seed(a.seed + step)
    net.train()
    net.checkpointing = True
    for b in batches(a.data, a, step) if step < a.steps else ():
        loss = step_loss(net, tools, move(b, dev), al, g, 0.1)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(list(params.values()), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        step += 1
        d = min(0.999, (1 + step) / (10 + step))
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.values()), list(params.values()), 1 - d)
        log.append(float(loss.detach()))
        if step % a.every == 0 or step == a.steps:
            each = (time.time() - t0) / (step - s0)
            left = each * (a.steps - step) / 60
            print(
                f"step {step}/{a.steps}  loss {np.nanmean(log):.4f}  {each:.2f} s/step  {left:.0f} min left",
                flush=True,
            )
            log = []
        if step % a.save == 0 or step == a.steps:
            now = {n: p.detach().clone() for n, p in params.items()}
            net.load_trained(ema)
            hist.append((step, dev_loss(net, tools, a.data, a, al, dev)))
            net.load_trained(now)
            print(f"step {step}: loss on unseen garments {hist[-1][1]:.4f}", flush=True)
            st = {"net": now, "ema": ema, "opt": opt.state_dict(), "sched": sched.state_dict(),
                  "scaler": scaler.state_dict(), "step": step, "hist": hist}  # fmt: skip
            save_atomic(st, out / "state.pt")
        if step >= a.steps:
            break
    net.load_trained(ema)
    net.eval()


# ---- the simple methods it must beat ----


def mirrored(front: np.ndarray, fs: np.ndarray, bs: np.ndarray) -> np.ndarray:
    """Copy the front to the back, mirrored and stretched to the back's outline."""
    box = lambda m: (np.nonzero(m.any(0))[0][[0, -1]], np.nonzero(m.any(1))[0][[0, -1]])  # noqa: E731
    img = fill(front, fs)[:, ::-1].astype(np.float32)
    (ax, ay), (bx, by) = box(fs[:, ::-1]), box(bs)
    sx, sy = (bx[1] - bx[0]) / max(ax[1] - ax[0], 1), (by[1] - by[0]) / max(ay[1] - ay[0], 1)
    m = np.array([[sx, 0, bx[0] - sx * ax[0]], [0, sy, by[0] - sy * ay[0]]], np.float32)
    return cv2.warpAffine(img, m, (PANEL, PANEL), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def one_colour(front: np.ndarray, fs: np.ndarray) -> np.ndarray:
    return np.broadcast_to(np.median(front[fs > 0], 0), front.shape).astype(np.float32).copy()


@torch.no_grad()
def compare(net: TryOnDiT, tools: Tools, a: argparse.Namespace, dev: str) -> dict:
    """Front photo in, back wanted. The real back was never shown. Two scores per method:
    likeness: how similar the pattern is to the real back (DINOv2 features, higher is better);
    colour: average colour error (Lab, lower is better)."""
    ds = Garments(a.data, "pair", 2)
    ids = np.random.default_rng(0).permutation(len(ds))[: a.test_n]
    res: dict[str, list[tuple[float, float]]] = {"model": [], "mirrored front": [], "one colour": []}
    sheet = []
    for k in range(0, len(ids), a.batch):
        b = move(torch.utils.data.default_collate([ds[int(i)] for i in ids[k : k + a.batch]]), dev)
        made = generate(net, tools, b["cloth"], b["seen"], b["shape"], b["side"], steps=a.sample_steps, seed=k)
        pic = lambda t: ((t.permute(1, 2, 0).cpu().numpy() + 1) * 127.5).astype(np.float32)  # noqa: E731
        for j in range(len(made)):
            f, real = pic(b["cloth"][j, 0]), pic(b["cloth"][j, 1])
            fs, bs = b["real"][j, 0, 0].cpu().numpy(), b["real"][j, 1, 0].cpu().numpy()
            made_by = {
                "model": pic(made[j, 1]),
                "mirrored front": mirrored(f, fs, bs),
                "one colour": one_colour(f, fs),
            }
            true = tools.looks(tensor(real, bs, dev))[0, 0]
            inside = torch.nn.functional.adaptive_avg_pool2d(b["real"][j, 1][None], 16).flatten() > 0.6
            for name, im in made_by.items():
                q = tools.looks(tensor(im, bs, dev))[0, 0]
                like = float(torch.cosine_similarity(q, true, -1)[inside].mean()) if inside.any() else float("nan")
                res[name].append((like, colour_error(im, real, bs)))
            if len(sheet) < 12:
                cells = [np.where(m[..., None] > 0, im, 255) for im, m in
                         [(f, fs), (real, bs), *((im, bs) for im in made_by.values())]]  # fmt: skip
                sheet.append(cv2.resize(np.hstack(cells), (5 * 192, 192), interpolation=cv2.INTER_AREA))
        print(f"  compared {min(k + a.batch, len(ids))}/{len(ids)}", flush=True)
    r = {n: np.array(v) for n, v in res.items()}
    gap = r["model"][:, 0] - r["mirrored front"][:, 0]
    boot = np.random.default_rng(0).choice(gap, (2000, len(gap))).mean(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    if sheet:
        h = np.full((26, 5 * 192, 3), 255, np.uint8)
        for i, w in enumerate(("front photo", "real back", *res)):
            cv2.putText(h, w, (8 + 192 * i, 18), 0, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        im = np.vstack([h, *sheet]).clip(0, 255).astype(np.uint8)
        cv2.imwrite(str(a.out / "tryon" / "examples.jpg"), im[..., ::-1])
    return {
        "garments": len(gap),
        "likeness_pct": {n: 100 * float(v[:, 0].mean()) for n, v in r.items()},
        "colour_error": {n: float(v[:, 1].mean()) for n, v in r.items()},
        "gain_over_mirrored_pct": [100 * float(gap.mean()), 100 * float(lo), 100 * float(hi)],
        "use_model": bool(lo > 0),
    }


def tensor(im: np.ndarray, m: np.ndarray, dev: str) -> torch.Tensor:
    x = torch.from_numpy((im / 127.5 - 1) * m[..., None]).float().to(dev)
    return x.permute(2, 0, 1)[None, None]


def colour_error(a: np.ndarray, b: np.ndarray, m: np.ndarray) -> float:
    def lab(x: np.ndarray) -> np.ndarray:
        q = cv2.GaussianBlur(np.dstack([x * m[..., None], m * 255.0]).astype(np.float32), (0, 0), 12)
        return cv2.cvtColor((q[..., :3] / np.maximum(q[..., 3:], 1)).clip(0, 1), cv2.COLOR_RGB2LAB)

    return float(np.linalg.norm(lab(a) - lab(b), axis=-1)[m > 0].mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=3)
    ap.add_argument("--pairs", type=float, default=0.6)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--every", type=int, default=50)
    ap.add_argument("--save", type=int, default=500)
    ap.add_argument("--dev-n", type=int, default=60)
    ap.add_argument("--test-n", type=int, default=150)
    ap.add_argument("--sample-steps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)
    net = TryOnDiT(a.rank)
    if dev == "cuda":
        for p in net.parameters():
            if not p.requires_grad:
                p.data = p.data.half()
    net.to(dev)
    n, total = param_count(net)
    print(f"training {n / 1e6:.1f}M of {total / 1e6:.0f}M numbers", flush=True)
    tools = Tools(dev)
    train(a, net, tools, dev)
    from safetensors.torch import save_file

    best = a.out / "tryon" / "best"
    best.mkdir(parents=True, exist_ok=True)
    save_file({k: v.float().contiguous().cpu() for k, v in net.trained().items()}, best / "model.safetensors")
    r = compare(net, tools, a, dev)
    cfg = {"rank": a.rank, "steps": a.steps, "panel": PANEL, "latent": LAT, "seed": a.seed, "test": r}
    (best / "config.json").write_text(json.dumps(cfg, indent=1))
    if (a.out / "tryon" / "examples.jpg").exists():
        (best / "examples.jpg").write_bytes((a.out / "tryon" / "examples.jpg").read_bytes())
    print(f"TEST on {r['garments']} garments it never saw: front photo in, back wanted")
    for m in r["likeness_pct"]:
        print(f"  {m:15s} likeness {r['likeness_pct'][m]:5.1f}   colour error {r['colour_error'][m]:5.1f}")
    g = r["gain_over_mirrored_pct"]
    print(f"  model minus mirrored front: {g[0]:+.1f} (95% range {g[1]:+.1f} to {g[2]:+.1f})")
    print("RESULT: the model wins, the app will use it" if r["use_model"]
          else "RESULT: the model does not beat simple mirroring yet, so the app should not use it")  # fmt: skip


if __name__ == "__main__":
    main()
