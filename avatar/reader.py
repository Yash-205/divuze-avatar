"""A photo reader: the frozen base plus one small trained add-on for face, body or garment."""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch import nn

from .backbone import Base
from .spec import TASKS, Task

SIDE = 336  # input pixels; 24 x 24 patches


def _up(i: int, o: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
        nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(8, o), nn.GELU(),
        nn.Conv2d(o, o, 3, padding=1), nn.GroupNorm(8, o), nn.GELU(),
    )  # fmt: skip


class Head(nn.Module):
    """Patch features -> points, point visibility, outline and traits. Unused outputs are not built."""

    def __init__(self, task: Task, dim: int, width: int = 256) -> None:
        super().__init__()
        self.task = task
        self.inp = nn.Sequential(nn.Conv2d(4 * dim, width, 1), nn.GroupNorm(8, width), nn.GELU())
        self.up = nn.Sequential(_up(width, width // 2), _up(width // 2, width // 2))  # 24 -> 96
        self.region = nn.Conv2d(width // 2, len(task.regions), 1)
        if task.points:
            self.heat = nn.Conv2d(width // 2, task.points, 1)
            self.seen = nn.Linear(width, task.points)
        self.query = nn.Parameter(torch.randn(1, 1, width) * 0.02)
        self.pool = nn.MultiheadAttention(width, 4, batch_first=True)
        self.norm = nn.LayerNorm(width)
        if task.traits:
            self.trait = nn.Linear(width, sum(len(v) for v in task.traits.values()))

    def forward(self, f: torch.Tensor) -> dict[str, torch.Tensor]:
        x = self.inp(f)
        g = self.up(x)
        t = x.flatten(2).transpose(1, 2)
        p = self.norm(self.pool(self.query.expand(len(t), -1, -1), t, t, need_weights=False)[0][:, 0])
        out = {"region": self.region(g).float()}
        if self.task.points:
            out["heat"] = self.heat(g).float()
            out["points"] = soft_argmax(out["heat"])
            out["seen"] = self.seen(p).float()
        if self.task.traits:
            out["traits"] = self.trait(p).float()
        return out


def soft_argmax(heat: torch.Tensor) -> torch.Tensor:
    """Heat maps (B, K, H, W) -> expected x, y in 0..1. Differentiable, and finer than one cell."""
    b, k, h, w = heat.shape
    p = heat.flatten(2).softmax(-1).view(b, k, h, w)
    x = (torch.arange(w, device=heat.device, dtype=p.dtype) + 0.5) / w
    y = (torch.arange(h, device=heat.device, dtype=p.dtype) + 0.5) / h
    return torch.stack([(p.sum(2) * x).sum(-1), (p.sum(3) * y).sum(-1)], -1)


class Reader(nn.Module):
    def __init__(self, task: Task, rank: int = 0, pretrained: bool = True) -> None:
        super().__init__()
        self.task, self.rank = task, rank
        self.base = Base(rank, pretrained)
        self.head = Head(task, self.base.dim)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        return self.head(self.base(x))

    def trained(self) -> dict[str, torch.Tensor]:
        """Only what was trained: about 10 MB, because the frozen base is not included."""
        return {k: v.detach().cpu().contiguous() for k, v in self.named_parameters() if v.requires_grad}

    def save(self, out: Path, **info: object) -> None:
        out.mkdir(parents=True, exist_ok=True)
        save_file(self.trained(), out / "model.safetensors")
        (out / "config.json").write_text(json.dumps({"task": self.task.name, "rank": self.rank, **info}, indent=1))

    @classmethod
    def load(cls, src: Path, device: str = "cpu") -> Reader:
        cfg = json.loads((src / "config.json").read_text())
        net = cls(TASKS[cfg["task"]], cfg["rank"])
        w = load_file(src / "model.safetensors")
        missing, extra = net.load_state_dict(w, strict=False)
        want = {k for k, v in net.named_parameters() if v.requires_grad}
        if extra or want - set(w):
            raise RuntimeError(f"weights do not fit: extra {extra[:3]}, missing {sorted(want - set(w))[:3]}")
        return net.to(device).eval()


def loss_fn(o: dict[str, torch.Tensor], y: dict[str, torch.Tensor], task: Task,
            weights: list[torch.Tensor] | None = None) -> dict[str, torch.Tensor]:  # fmt: skip
    """Labels may be missing per photo: weight 0 for a point, 255 for a pixel, -1 for a trait."""
    out = {}
    if task.points:
        w = y["points"][..., 2]
        n = w.sum().clamp(min=1)
        out["points"] = ((o["points"] - y["points"][..., :2]).abs().sum(-1) * w).sum() / n * 10
        h, s = o["heat"], o["heat"].shape[-1]
        yy, xx = torch.meshgrid(*[(torch.arange(s, device=h.device) + 0.5) / s] * 2, indexing="ij")
        d = (xx - y["points"][..., 0, None, None]) ** 2 + (yy - y["points"][..., 1, None, None]) ** 2
        goal = (-d / (2 * (1.5 / s) ** 2)).flatten(2)
        ce = -(goal.softmax(-1) * h.flatten(2).log_softmax(-1)).sum(-1)
        out["heat"] = (ce * w).sum() / n * 0.1
        k = y["seen"] >= 0
        if k.any():
            out["seen"] = F.binary_cross_entropy_with_logits(o["seen"][k], y["seen"][k]) * 0.2
    m = y["region"].long()
    if (m != 255).any():
        r = F.interpolate(o["region"], m.shape[-2:], mode="bilinear", align_corners=False)
        ce = F.cross_entropy(r, m, ignore_index=255)
        ok = (m != 255)[:, None]
        p, hot = r.softmax(1) * ok, F.one_hot(m.clamp(max=r.shape[1] - 1), r.shape[1]).permute(0, 3, 1, 2) * ok
        inter, tot = (p * hot).sum((0, 2, 3)), p.sum((0, 2, 3)) + hot.sum((0, 2, 3))
        there = hot.sum((0, 2, 3)) > 0
        out["region"] = ce + (1 - (2 * inter + 1) / (tot + 1))[there].mean()
    if task.traits:
        i, parts = 0, []
        for g, names in enumerate(task.traits.values()):
            t = y["traits"][:, g].long()
            if (t >= 0).any():
                parts.append(F.cross_entropy(o["traits"][:, i : i + len(names)], t, ignore_index=-1,
                                             weight=None if weights is None else weights[g]))  # fmt: skip
            i += len(names)
        if parts:
            out["traits"] = torch.stack(parts).mean()
    return out
