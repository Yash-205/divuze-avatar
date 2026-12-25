"""Training photos for the try-on model: garments cut out of DeepFashion, grouped by item.

About 10,500 garments, 8,237 of them photographed from the front and from the back.
python -m avatar.tryon_data --raw RAW --out OUT [--limit N]
"""

from __future__ import annotations

import argparse
import io
import re
import tarfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .contract import PANEL
from .prepare import HF, fetch, split_of

REPO = ("zhengchong/DeepFashion", "28cb1ec2aba442da6e08f73897500971e909e0c3", "DeepFashion-1024.tar.gz")
NAME = re.compile(r"/(Images|Annotations/SCHP-LIP)/(\w+)/(\w+)/id_(\d+)/(\d+)_\d_(front|back|full)\.(jpg|png)$")
SKIP = {"Pants", "Shorts", "Skirts", "Denim", "Leggings", "Suiting"}
OUTER = {"Jackets_Coats", "Jackets_Vests", "Cardigans"}
INNER_LABELS, COAT = (5, 6, 10), 7  # numbers used by the dataset's outlines: top, dress, jumpsuit; coat


def whole(m: np.ndarray) -> np.ndarray:
    """The garment's outline: hands, hair and bags leave holes in the cut-out, and this closes them."""
    k = max(5, m.shape[0] // 12) | 1
    pad = cv2.copyMakeBorder(m, k, k, k, k, cv2.BORDER_CONSTANT)
    c = cv2.morphologyEx(pad, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    cs, _ = cv2.findContours(c, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = np.zeros_like(c)
    if cs:
        cv2.drawContours(out, [max(cs, key=cv2.contourArea)], -1, 1, -1)
    return out[k:-k, k:-k]


def cut(
    rgb: np.ndarray, mask: np.ndarray, size: int = PANEL, close: bool = True
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Photo and cut-out -> (cloth, seen, shape) on a square panel, garment centred with a small margin."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    if n < 2:
        return None
    big = st[1:, cv2.CC_STAT_AREA].max()
    m = np.isin(lab, 1 + np.flatnonzero(st[1:, cv2.CC_STAT_AREA] > 0.03 * big)).astype(np.uint8)
    yy, xx = np.nonzero(m)
    x0, x1, y0, y1 = xx.min(), xx.max() + 1, yy.min(), yy.max() + 1
    if max(x1 - x0, y1 - y0) < 100:
        return None
    s = size * 0.94 / max(x1 - x0, y1 - y0)
    mat = np.array([[s, 0, size / 2 - s * (x0 + x1) / 2], [0, s, size / 2 - s * (y0 + y1) / 2]])
    if s < 0.7:  # shrink smoothly first, otherwise thin stripes turn into noise
        rgb = cv2.GaussianBlur(rgb, (0, 0), 0.45 / s)
    img = cv2.warpAffine(rgb, mat, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    seen = cv2.warpAffine(m * 255, mat, (size, size), flags=cv2.INTER_LINEAR) > 200
    seen = cv2.erode(seen.astype(np.uint8), np.ones((3, 3), np.uint8))
    if seen.mean() < 0.05:
        return None
    return img, seen, whole(seen) | seen if close else seen


def own_pixels(lab: np.ndarray, kind: str) -> np.ndarray:
    """The pixels of the garment that the photo is about, not of what is worn under or over it."""
    inner, coat = np.isin(lab, INNER_LABELS), lab == COAT
    if kind in OUTER:
        return coat if coat.mean() > 0.03 else inner
    return inner if inner.mean() > 0.03 else coat


def prepare(raw: Path, out: Path, limit: int) -> None:
    if (out / "items.npz").exists():
        print("already prepared", flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)
    path = fetch(HF.format(*REPO), raw / REPO[2])
    rows: list[tuple[int, ...]] = []  # item, side, split, photo start, photo length, outline length, view
    keys: dict[str, int] = {}
    outlines: dict[tuple[str, str], bytes] = {}
    with tarfile.open(path, "r|gz") as t, open(out / "blob.tmp", "wb") as blob:
        for m in t:
            f = NAME.search(m.name)
            if not f or f[3] in SKIP:
                continue
            key, view = "/".join(f.group(2, 3, 4, 5)), f[6]
            data = t.extractfile(m).read()  # type: ignore[union-attr]
            if f[7] == "png":  # the archive holds all outlines before the photos
                outlines[key, view] = data
                continue
            png = outlines.pop((key, view), None)
            img = cv2.imdecode(np.frombuffer(data, np.uint8), 1)
            if png is None or img is None:
                continue
            lab = np.array(Image.open(io.BytesIO(png)))
            c = cut(img, own_pixels(lab, f[3])) if lab.shape == img.shape[:2] else None
            if c is None:
                continue
            a = cv2.imencode(".jpg", c[0], [cv2.IMWRITE_JPEG_QUALITY, 93])[1].tobytes()
            b = cv2.imencode(".png", c[1] + 2 * c[2])[1].tobytes()
            item = keys.setdefault(key, len(keys))
            rows.append(
                (item, int(view == "back"), split_of(int(f[4])), blob.tell(), len(a), len(b), view == "full")
            )
            blob.write(a + b)
            if len(rows) % 2000 == 0:
                print(f"  {len(rows)} photos ready", flush=True)
            if limit and len(rows) >= limit:
                break
    (out / "blob.tmp").rename(out / "blob.bin")
    np.savez(out / "items.npz", rows=np.array(rows, np.int64))
    sides = defaultdict(set)
    for r in rows:
        sides[r[0]].add(r[1])
    both = sum(len(v) == 2 for v in sides.values())
    print(f"{len(rows)} photos, {len(sides)} garments, {both} with front and back", flush=True)


def hide(g: np.random.Generator, seen: np.ndarray, most: float) -> np.ndarray:
    """Covers random parts, the way arms, hair and bags do."""
    n = seen.shape[0]
    cover = np.zeros((n, n), np.uint8)
    goal = g.uniform(0, most)
    for _ in range(12):
        if (cover & seen).sum() >= goal * seen.sum():
            break
        a = tuple(int(v) for v in g.integers(0, n, 2))
        if g.random() < 0.5:
            ax = tuple(int(v) for v in g.integers(n // 24, n // 5, 2))
            cv2.ellipse(cover, a, ax, float(g.uniform(0, 180)), 0, 360, 1, -1)
        else:
            b = tuple(int(v) for v in g.integers(0, n, 2))
            cv2.line(cover, a, b, 1, int(g.integers(n // 30, n // 7)))
    return seen * (1 - cover)


class Garments(Dataset):
    """mode 'pair': two photos of one garment; mode 'one': a single photo."""

    def __init__(self, root: Path, mode: str, split: int, seed: int = 0) -> None:
        self.root, self.mode, self.train, self.seed = root, mode, split == 0, seed
        r = np.load(root / "items.npz")["rows"]
        r = r[r[:, 2] == split]
        by: dict[int, list[np.ndarray]] = defaultdict(list)
        for x in r:
            by[int(x[0])].append(x)
        self.one = [x for v in by.values() for x in v]
        self.pairs = []
        for v in by.values():
            f = sorted((x for x in v if x[1] == 0), key=lambda x: x[6])  # close-up before full body
            b = [x for x in v if x[1] == 1]
            self.pairs += [(f[0], b[0])] if f and b else []
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.pairs if self.mode == "pair" else self.one)

    def load(self, row: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        with open(self.root / "blob.bin", "rb") as f:
            f.seek(int(row[3]))
            b = f.read(int(row[4]) + int(row[5]))
        img = cv2.imdecode(np.frombuffer(b[: row[4]], np.uint8), 1)[..., ::-1]
        m = cv2.imdecode(np.frombuffer(b[row[4] :], np.uint8), 0)
        return img, (m & 1).astype(np.uint8), (m >> 1).astype(np.uint8)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        rows = list(self.pairs[i]) if self.mode == "pair" else [self.one[i]]
        g = np.random.default_rng((self.seed, self.epoch, i) if self.train else (7, i))
        v = [self.load(r) for r in rows]
        side = np.array([int(r[1]) for r in rows])
        real = np.stack([x[1] for x in v])
        if not self.train and self.mode == "pair":
            seen = [v[0][1], np.zeros_like(v[1][1])]  # the main question: front photo only
        elif self.mode == "pair":
            u = g.random()
            seen = [hide(g, v[0][1], 0.3), hide(g, v[1][1], 0.3)]
            if u < 0.55:
                seen[1] = np.zeros_like(seen[1])
            elif u < 0.85:
                seen[0] = np.zeros_like(seen[0])
        else:
            seen = [hide(g, v[0][1], 0.7)]
        img = np.stack([fill(x[0], x[1]) for x in v])
        shape = np.stack([x[2] for x in v])
        s = np.stack(seen)
        if self.train:
            if g.random() < 0.5:
                img, real, shape, s = (q[:, :, ::-1] for q in (img, real, shape, s))
            img = np.clip(img * g.uniform(0.85, 1.12, 3) * g.uniform(0.85, 1.12), 0, 255)
        t = lambda q: torch.from_numpy(q.astype(np.float32).copy())  # noqa: E731
        return {"cloth": t(img).permute(0, 3, 1, 2) / 127.5 - 1, "real": t(real)[:, None], "seen": t(s)[:, None],
                "shape": t(shape)[:, None], "side": torch.from_numpy(side)}  # fmt: skip


def fill(img: np.ndarray, seen: np.ndarray) -> np.ndarray:
    """Spread the cloth's colours outwards, so that skin and hair never enter the training target."""
    w = seen.astype(np.float32)
    out, acc = img.astype(np.float32) * w[..., None], w.copy()
    for s in (3, 9, 27, 81):
        c, n = cv2.GaussianBlur(out, (0, 0), s), cv2.GaussianBlur(acc, (0, 0), s)
        hole = (acc < 0.5) & (n > 1e-3)
        out[hole] = c[hole] / n[hole, None]
        acc[hole] = 1.0
    return np.where(seen[..., None] > 0, img, np.clip(out, 0, 255)).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    prepare(a.raw, a.out, a.limit)


if __name__ == "__main__":
    main()
