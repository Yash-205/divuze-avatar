"""Draws a trained reader's answers on test photos, to judge them by eye."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from .reader import SIDE, Reader
from .store import Crops

COLOURS = np.array([[0, 0, 0], [0, 200, 80], [230, 60, 60], [60, 90, 255], [255, 200, 0], [200, 0, 200]])


def draw(img: np.ndarray, region: np.ndarray, points: np.ndarray, seen: np.ndarray, words: str) -> np.ndarray:
    im = img.copy()
    r = cv2.resize(region.astype(np.uint8), (SIDE, SIDE), interpolation=cv2.INTER_NEAREST)
    im = np.where((r > 0)[..., None], im * 0.6 + COLOURS[r] * 0.4, im).astype(np.uint8)
    for (x, y), s in zip(points, seen, strict=True):
        if s > 0.5:
            cv2.circle(im, (int(x * SIDE), int(y * SIDE)), 3, (255, 255, 0), -1)
    for k, line in enumerate(words.split("|")):
        for c, w in ((0, 3), (255, 1)):
            cv2.putText(im, line, (4, SIDE - 8 - 16 * k), 0, 0.42, (c, c, c), w, cv2.LINE_AA)
    return im


def pictures(model: Path, data: Path, n: int = 12, show: bool = True) -> Image.Image:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = Reader.load(Path(model), dev)
    task, ds, out = net.task, Crops(Path(data), net.task, 2, limit=n), []
    for i in range(len(ds)):
        d = ds[i]
        with torch.no_grad():
            o = net(d["image"][None].to(dev).float() / 255)
        words, k = [], 0
        for name, names in task.traits.items():
            j = int(o["traits"][0, k : k + len(names)].argmax())
            k += len(names)
            if names == ("no", "yes"):
                words += [name] if j else []
            else:
                words.append(f"{name}: {names[j]}")
        text = "|".join(", ".join(words[a : a + 3]) for a in range(0, len(words), 3))
        pts = o["points"][0].cpu().numpy() if task.points else np.zeros((0, 2))
        seen = o["seen"][0].sigmoid().cpu().numpy() if task.points else np.zeros(0)
        out.append(
            draw(d["image"].permute(1, 2, 0).numpy(), o["region"][0].argmax(0).cpu().numpy(), pts, seen, text)
        )
    while len(out) % 4:
        out.append(np.zeros_like(out[0]))
    im = Image.fromarray(np.concatenate([np.concatenate(out[a : a + 4], 1) for a in range(0, len(out), 4)], 0))
    im.save(Path(model) / "examples.jpg", quality=90)
    if show:
        from IPython.display import display

        display(im)
    return im
