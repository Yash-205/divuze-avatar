"""From garment photo(s) to the fixed try-on picture, with or without the trained models."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

import cv2
import numpy as np
from PIL import Image

from .contract import PANEL, Garment, check_tryon
from .train_tryon import mirrored
from .tryon_data import cut, fill


def plain_cut(img: np.ndarray, alpha: np.ndarray | None = None) -> np.ndarray:
    """Cut-out for a photo on a plain background. Used only while the garment reader is not trained."""
    if alpha is not None and (alpha < 128).mean() > 0.05:
        m = (alpha > 127).astype(np.uint8)
    else:
        lab = cv2.cvtColor(cv2.GaussianBlur(img, (0, 0), 1.5), cv2.COLOR_RGB2LAB).astype(np.float32)
        n = max(3, min(img.shape[:2]) // 50)
        rim = np.concatenate([lab[:n].reshape(-1, 3), lab[:, :n].reshape(-1, 3), lab[:, -n:].reshape(-1, 3)])
        bg = np.median(rim, 0)
        off = np.linalg.norm(rim - bg, axis=1)
        if np.percentile(off, 80) > 22:
            raise ValueError("the background is too busy; lay the garment flat on a plain floor, bed or wall")
        far = np.linalg.norm(lab - bg, axis=2) > max(9.0, float(np.percentile(off, 90)) * 1.6)
        k = max(3, min(img.shape[:2]) // 90) | 1
        e = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        m = cv2.morphologyEx(cv2.morphologyEx(far.astype(np.uint8), cv2.MORPH_CLOSE, e), cv2.MORPH_OPEN, e)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = np.zeros_like(m)
    if cs:
        cv2.drawContours(out, [max(cs, key=cv2.contourArea)], -1, 1, -1)
    if not 0.04 < out.mean() < 0.97:
        raise ValueError("no garment found; use a photo where the whole garment is visible on a plain background")
    return cv2.erode(out, np.ones((3, 3), np.uint8), iterations=max(1, min(img.shape[:2]) // 400))


def panel(img: np.ndarray, mask: np.ndarray, close: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    c = cut(img, mask, close=close)
    if c is None:
        raise ValueError("the garment is too small in this photo; move closer")
    return c


def picture(front: tuple | None, back: tuple | None, model: Any = None) -> Image.Image:
    """front and back are results of `panel`; one may be missing. `model` completes the garment when it is trained,
    otherwise the missing side is copied, mirrored, and small holes are closed with the nearest colours."""
    if front is None and back is None:
        raise ValueError("add at least one photo of the garment")
    sides = [front, back]
    if model is not None:
        rgb = model.complete(sides)
    else:
        rgb = []
        for k, s in enumerate(sides):
            if s is not None:
                rgb.append((fill(s[0], s[1]), s[2]))
            else:
                img, _, shape = sides[1 - k]  # type: ignore[misc]
                rgb.append((mirrored(img, sides[1 - k][1], shape[:, ::-1]), shape[:, ::-1]))  # type: ignore[index]
    out = np.zeros((PANEL, 2 * PANEL, 4), np.uint8)
    for k, (im, m) in enumerate(rgb):
        out[:, k * PANEL : (k + 1) * PANEL] = np.dstack([np.clip(im, 0, 255), m * 255.0]).astype(np.uint8)
    return check_tryon(Image.fromarray(out))


def guess(shape: np.ndarray) -> dict[str, Any]:
    """A first guess from the outline alone, for the person to correct, while the garment reader is not trained."""
    from .atlas import layout, sleeve_length

    at = layout(shape, True)
    pos = sleeve_length(shape, at)
    sleeve = "sleeveless" if pos < 0.16 else "short" if pos < 0.52 else "elbow" if pos < 0.62 else "long"
    mid = slice(
        int(at["top"] + 0.4 * (at["bottom"] - at["top"])), int(at["top"] + 0.6 * (at["bottom"] - at["top"]))
    )
    tall = float(at["bottom"] - at["top"]) / float(np.mean(at["right"][mid] - at["left"][mid]))
    length = "cropped" if tall < 0.85 else "hip" if tall < 1.5 else "thigh" if tall < 1.62 else "knee"
    kind = "dress" if sleeve == "sleeveless" and length == "knee" else "top"
    return asdict(Garment(type=kind, sleeve=sleeve, length=length, confidence=0.0, source="user"))
