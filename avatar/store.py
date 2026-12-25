"""One compact file per task: 384 px JPEG crops with their labels. Fast to read on a 2-CPU machine."""

from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .reader import SIDE
from .spec import Task

KEEP, MASK = 384, 192  # stored crop and outline sizes


def crop_square(img: np.ndarray, box: tuple[float, float, float, float], size: int, nearest: bool = False,
                fill: int = 127) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """Cut a square around (cx, cy, side); returns the crop and the 2 x 3 matrix used."""
    cx, cy, side = box[:3]
    s = size / side
    m = np.array([[s, 0, size / 2 - cx * s], [0, s, size / 2 - cy * s]], np.float32)
    flag = cv2.INTER_NEAREST if nearest else (cv2.INTER_AREA if s < 0.6 else cv2.INTER_LINEAR)
    if s < 0.6 and not nearest:  # warpAffine has no area filter: shrink first
        k = max(s * 1.5, 1e-3)
        img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        flag, m = cv2.INTER_LINEAR, m @ np.array([[1 / k, 0, 0], [0, 1 / k, 0], [0, 0, 1]], np.float32)
    out = cv2.warpAffine(img, m, (size, size), flags=flag, borderValue=(fill,) * 3)
    s0 = size / side
    return out, np.array([[s0, 0, size / 2 - cx * s0], [0, s0, size / 2 - cy * s0]], np.float32)


class Writer:
    """Appends crops to disk, so preparing 60,000 photos needs little memory."""

    def __init__(self, out: Path, task: Task) -> None:
        out.mkdir(parents=True, exist_ok=True)
        self.out, self.task = out, task
        self.f = open(out / "blob.tmp", "wb")  # noqa: SIM115
        self.at, self.rows = 0, []  # type: ignore[var-annotated]

    def _put(self, b: bytes) -> tuple[int, int]:
        self.f.write(b)
        self.at += len(b)
        return self.at - len(b), self.at

    def add(self, img: np.ndarray, region: np.ndarray | None, points: np.ndarray | None,
            traits: list[int] | None, split: int, source: int = 0) -> None:  # fmt: skip
        j = self._put(cv2.imencode(".jpg", img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes())
        r = (0, 0) if region is None else self._put(cv2.imencode(".png", region)[1].tobytes())
        p = np.zeros((self.task.points, 3), np.float32) if points is None else points
        t = [-1] * len(self.task.traits) if traits is None else traits
        self.rows.append((j, r, p, t, split, source))

    def close(self) -> int:
        self.f.close()
        if not self.rows:
            raise RuntimeError("nothing was saved")
        c = list(zip(*self.rows, strict=True))
        np.savez(self.out / "labels.npz", jpg=np.array(c[0]), region=np.array(c[1]),
                 points=np.array(c[2], np.float32), traits=np.array(c[3], np.int16),
                 split=np.array(c[4], np.int8), source=np.array(c[5], np.int8))  # fmt: skip
        (self.out / "blob.tmp").rename(self.out / "blob.bin")
        return len(self.rows)


class Crops(Dataset):
    """split 0 = train (with changes to light, angle and sharpness), 1 = dev, 2 = test (untouched)."""

    def __init__(self, root: Path, task: Task, split: int, seed: int = 0, limit: int = 0) -> None:
        z = np.load(root / "labels.npz")
        self.z = {k: z[k] for k in z.files}
        self.idx = np.nonzero(self.z["split"] == split)[0]
        if limit:
            self.idx = np.random.default_rng(1).permutation(self.idx)[:limit]
        self.blob = np.memmap(root / "blob.bin", np.uint8, "r")
        self.task, self.split, self.seed = task, split, seed

    def __len__(self) -> int:
        return len(self.idx)

    def raw(self, i: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        r = self.idx[i]
        a, b = self.z["jpg"][r]
        img = cv2.imdecode(np.array(self.blob[a:b]), cv2.IMREAD_COLOR)[..., ::-1].copy()  # type: ignore[index]
        a, b = self.z["region"][r]
        reg = (cv2.imdecode(np.array(self.blob[a:b]), cv2.IMREAD_GRAYSCALE) if b > a
               else np.full((MASK, MASK), 255, np.uint8))  # fmt: skip
        return img, np.asarray(reg), self.z["points"][r].copy(), self.z["traits"][r]

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        img, reg, pts, tr = self.raw(i)
        if self.split == 0:
            g = np.random.default_rng((self.seed, int(torch.randint(1 << 31, (1,)))))
            img, reg, pts = augment(img, reg, pts, self.task, g)
        else:
            img = cv2.resize(img, (SIDE, SIDE), interpolation=cv2.INTER_AREA)
        return pack(img, reg, pts, tr)


def pack(img: np.ndarray, reg: np.ndarray, pts: np.ndarray, tr: np.ndarray) -> dict[str, torch.Tensor]:
    inside = ((pts[:, :2] > 0) & (pts[:, :2] < 1)).all(1) if len(pts) else np.zeros(0, bool)
    has = bool(len(pts)) and bool((pts[:, 2] != 0).any())
    seen = np.where((pts[:, 2] > 0) & inside, 1.0, 0.0) if has else np.full(len(pts), -1.0)
    pts = np.concatenate([pts[:, :2], ((pts[:, 2] > 0) & inside)[:, None]], 1) if len(pts) else pts
    return {
        "image": torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))),
        "region": torch.from_numpy(np.ascontiguousarray(reg)),
        "points": torch.from_numpy(pts.astype(np.float32)),
        "seen": torch.from_numpy(seen.astype(np.float32)),
        "traits": torch.from_numpy(np.asarray(tr, np.int64)),
    }


def augment(img: np.ndarray, reg: np.ndarray, pts: np.ndarray, task: Task,
            g: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:  # fmt: skip
    a = np.deg2rad(g.normal(0, 10))
    z = np.exp(g.uniform(-0.22, 0.22))
    flip = -1.0 if g.random() < 0.5 else 1.0
    c, s = np.cos(a) * z, np.sin(a) * z
    lin = np.array([[c * flip, -s], [s * flip, c]])
    off = 0.5 + g.uniform(-0.08, 0.08, 2) - lin @ np.array([0.5, 0.5])

    def warp(x: np.ndarray, o: int, flag: int, fill: int) -> np.ndarray:
        n = x.shape[0]
        m = np.concatenate([lin * o / n, (off * o)[:, None]], 1).astype(np.float32)
        return cv2.warpAffine(x, m, (o, o), flags=flag, borderValue=(fill,) * 3)

    img = warp(img, SIDE, cv2.INTER_LINEAR, 127)
    reg = warp(reg, MASK, cv2.INTER_NEAREST, 0 if (reg != 255).any() else 255)
    if len(pts):
        pts[:, :2] = pts[:, :2] @ lin.T + off
        if flip < 0:
            pts = pts[task.flip]
    # A phone photo: other light and white balance, some blur, noise and compression
    f = img.astype(np.float32) / 255
    f = np.clip(f, 0, 1) ** np.exp(g.normal(0, 0.25)) * np.exp(g.normal(0, 0.15)) * np.exp(g.normal(0, 0.06, 3))
    if g.random() < 0.15:
        f = np.repeat(f.mean(-1, keepdims=True), 3, -1)
    f = f.astype(np.float32)
    if g.random() < 0.3:
        f = cv2.GaussianBlur(f, (0, 0), g.uniform(0.5, 1.8))
    if g.random() < 0.3:
        f += g.normal(0, g.uniform(0.01, 0.04), f.shape).astype(np.float32)
    if g.random() < 0.3:  # something in front: a hand, a phone, hair
        w, h = (g.uniform(0.08, 0.3, 2) * SIDE).astype(int)
        x, y = g.integers(0, SIDE - w), g.integers(0, SIDE - h)
        f[y : y + h, x : x + w] = g.random(3)
        sc = MASK / SIDE
        k = np.s_[int(y * sc) : int((y + h) * sc) + 1, int(x * sc) : int((x + w) * sc) + 1]
        if (reg != 255).any():
            reg[k] = 255
    out = (np.clip(f, 0, 1) * 255).astype(np.uint8)
    if g.random() < 0.3:
        q = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, int(g.integers(35, 85))])[1]
        out = np.asarray(cv2.imdecode(q, cv2.IMREAD_COLOR))
    return out, reg, pts


def decode(b: bytes) -> np.ndarray:
    from PIL import Image, ImageOps

    return np.asarray(ImageOps.exif_transpose(Image.open(io.BytesIO(b))).convert("RGB"))
