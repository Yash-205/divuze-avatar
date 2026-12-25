"""Lays a complete garment picture (front and back) onto the cut of the 3D garment.

The result is one 1024 x 1024 picture that the website puts on the avatar:
  top row     torso front | torso back
  bottom row  front sleeve left | front sleeve right | back sleeve left | back sleeve right
Left and right are as seen on the avatar's own x axis (left = smaller x when you face it).
"""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

from .contract import PANEL, check, check_tryon
from .tryon_data import fill

SIZE = 1024
H = SIZE // 2


def _outline(m: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows = np.flatnonzero(m.any(1))
    left = np.array([np.flatnonzero(m[y])[0] for y in rows], np.float32)
    right = np.array([np.flatnonzero(m[y])[-1] for y in rows], np.float32)
    return rows, left, right


def _armpits(m: np.ndarray) -> list[tuple[float, float] | None]:
    """The inner corner between sleeve and body on each side, if the photo shows one."""
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=cv2.contourArea).reshape(-1, 1, 2)  # OpenCV 4 and 5 return different shapes
    hull = cv2.convexHull(c, returnPoints=False)
    hull[::-1].sort(axis=0)
    ds = cv2.convexityDefects(c, hull)
    rows, left, right = _outline(m)
    y0, h, mid = rows[0], rows[-1] - rows[0], (left.min() + right.max()) / 2
    best: list[tuple[float, float, float] | None] = [None, None]
    for s, e, f, d in ds.reshape(-1, 4) if ds is not None else ():
        x, y = c[f, 0]
        low = max(c[s, 0, 1], c[e, 0, 1])
        k = int(x > mid)
        if d / 256 < 0.035 * h or not y0 + 0.12 * h < y < y0 + 0.75 * h or low < y + 0.03 * h:
            continue
        if best[k] is None or d > best[k][2]:  # type: ignore[index]
            best[k] = (float(x), float(y), float(d))
    return [b and (b[0], b[1]) for b in best]


def layout(m: np.ndarray, sleeve: bool) -> dict[str, np.ndarray]:
    """Where the torso's two edges and the sleeves are inside one half of the picture."""
    m = (m > 0).astype(np.uint8)
    rows, left, right = _outline(m)
    y0, y1 = float(rows[0]), float(rows[-1])
    h = y1 - y0
    pits = _armpits(m) if sleeve else [None, None]
    wide = right - left
    low = rows > y0 + 0.6 * h
    if sleeve and pits[0] is None and pits[1] is None:  # arms close to the body: assume normal proportions
        mid = float(np.median((left + right)[low])) / 2
        half = 0.5 * float(np.median(wide[low])) * (0.8 if np.median(wide[low]) > 0.93 * wide.max() else 0.96)
        pits = [(mid - half, y0 + 0.36 * h), (mid + half, y0 + 0.36 * h)]
    elif sleeve:  # one side hidden: mirror the other
        mid = float(np.median((left + right)[low])) / 2
        a, b = pits
        a = a or (2 * mid - b[0], b[1])  # type: ignore[index]
        b = b or (2 * mid - a[0], a[1])
        pits = [a, b]
    ys = np.arange(PANEL, dtype=np.float32)
    edge = []
    for k, e in enumerate((left, right)):
        full = np.interp(ys, rows, e).astype(np.float32)
        if not sleeve:
            edge.append(cv2.GaussianBlur(full[:, None], (1, 31), 5)[:, 0])
            continue
        px, py = pits[k]  # type: ignore[misc]
        sign = -1 if k == 0 else 1
        out = full.copy()
        for y in range(int(py), PANEL):  # below the armpit follow the body, not a hanging sleeve
            row = np.flatnonzero(m[min(y, int(y1))])
            gaps = np.flatnonzero(np.diff(row) > 1)
            if len(gaps):
                cuts = np.r_[row[0], row[gaps + 1]] if k == 0 else np.r_[row[gaps], row[-1]]
                out[y] = cuts[np.argmin(np.abs(cuts - px))]
            limit = px + sign * 0.35 * abs(y - py)
            out[y] = max(out[y], limit) if k == 0 else min(out[y], limit)
        out[: int(py)] = px - sign * 0.02 * h
        edge.append(cv2.GaussianBlur(out[:, None], (1, 31), 5)[:, 0])
    # the shoulder line: top of the cloth halfway between neck and shoulder
    top = []
    for t in (0.2, 0.8):
        x = int(np.clip(edge[0][int(y0 + 0.3 * h)] * (1 - t) + edge[1][int(y0 + 0.3 * h)] * t, 0, PANEL - 1))
        col = np.flatnonzero(m[:, x])
        top.append(col[0] if len(col) else y0)
    out = {"left": edge[0], "right": edge[1], "top": np.float32(np.mean(top)), "bottom": np.float32(y1)}  # type: ignore[assignment]
    if sleeve:
        for k, name in enumerate(("sleeve_left", "sleeve_right")):
            out[name] = _sleeve(m, edge[k], pits[k], k, float(out["top"]), h)  # type: ignore[index,arg-type,assignment]
    return out  # type: ignore[return-value]


def _beside(m: np.ndarray, edge: np.ndarray, k: int) -> np.ndarray | None:
    """All points of the largest piece of cloth outside the torso on one side: the sleeve."""
    xs = np.arange(PANEL)[None]
    side = (m > 0) & ((xs < edge[:, None] - 2) if k == 0 else (xs > edge[:, None] + 2))
    thin = cv2.morphologyEx(side.astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(thin)
    if n < 2:
        return None
    yy, xx = np.nonzero(lab == 1 + st[1:, 4].argmax())
    return np.stack([xx, yy], 1).astype(np.float32)


def _sleeve(m: np.ndarray, edge: np.ndarray, pit: tuple[float, float], k: int, top: float, h: float) -> np.ndarray:
    """Four corners in the picture: outer shoulder, armpit, inner cuff, outer cuff."""
    sign = -1 if k == 0 else 1
    p = _beside(m, edge, k)
    sx = float(edge[int(np.clip(top, 0, PANEL - 1))])
    col = np.flatnonzero(m[:, int(np.clip(sx, 0, PANEL - 1))])  # start inside the cloth
    shoulder = np.array([sx, (col[0] if len(col) else top) + 0.025 * h])
    if p is not None and len(p) > 0.006 * h * h:
        root = (shoulder + pit) / 2
        far = p[np.linalg.norm(p - root, axis=1) > np.percentile(np.linalg.norm(p - root, axis=1), 85)].mean(0)
        axis = (far - root) / max(float(np.linalg.norm(far - root)), 1e-6)
        s = (p - root) @ axis
        end = p[s > np.percentile(s, 88)]
        across = np.array([-axis[1], axis[0]]) * sign  # points from the inner to the outer edge
        if across[1] > 0 or (abs(across[1]) < 0.2 and across[0] * sign < 0):
            across = -across
        c = (end - root) @ across
        tip = root + axis * float(np.percentile(s, 97))
        lo, hi = np.percentile(c, [6, 94])
        if hi - lo > 0.04 * h:
            return np.float32([shoulder, pit, tip + across * lo, tip + across * hi])
    # no visible sleeve: borrow cloth from the side of the body
    x, y = float(edge[int(np.clip(top + 0.3 * h, 0, PANEL - 1))]), top + 0.1 * h
    w = -sign * 0.22 * h
    return np.float32([[x, y], [x + w, y], [x + w, y + 0.6 * h], [x, y + 0.6 * h]])


def sleeve_length(m: np.ndarray, at: dict[str, np.ndarray]) -> float:
    """Longest sleeve measured from the armpit, compared with the width of the body."""
    width, h, best = float(np.median(at["right"] - at["left"])), float(at["bottom"] - at["top"]), 0.0
    for k, name in enumerate(("sleeve_left", "sleeve_right")):
        p = _beside(m, at["left" if k == 0 else "right"], k)
        if p is not None and len(p) > 0.006 * h * h:
            best = max(best, float(np.percentile(np.linalg.norm(p - at[name][1], axis=1), 98)) / width)
    return best


def _torso(img: np.ndarray, at: dict[str, np.ndarray]) -> np.ndarray:
    v = np.linspace(float(at["top"]), float(at["bottom"]) - 1.5, H, dtype=np.float32)
    ys = np.arange(PANEL, dtype=np.float32)
    a, b = np.interp(v, ys, at["left"]), np.interp(v, ys, at["right"])
    inset = 0.015 * (b - a)
    u = np.linspace(0, 1, H, dtype=np.float32)[None]
    mx = ((a + inset)[:, None] * (1 - u) + (b - inset)[:, None] * u).astype(np.float32)
    return cv2.remap(img, mx, np.repeat(v[:, None], H, 1), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def _arm(img: np.ndarray, q: np.ndarray) -> np.ndarray:
    """u: inner edge to outer edge, v: shoulder to cuff."""
    w = H // 2
    u, v = np.meshgrid(np.linspace(0.04, 0.96, w, dtype=np.float32), np.linspace(0, 0.985, H, dtype=np.float32))
    p = ((1 - v) * u)[..., None] * q[0] + ((1 - v) * (1 - u))[..., None] * q[1]
    p = p + (v * (1 - u))[..., None] * q[2] + (v * u)[..., None] * q[3]
    return cv2.remap(img, p[..., 0].astype(np.float32), p[..., 1].astype(np.float32), cv2.INTER_CUBIC,
                     borderMode=cv2.BORDER_REPLICATE)  # fmt: skip


def bake(picture: Image.Image, garment: dict) -> Image.Image:
    """picture and garment must follow the fixed formats; the result is what the website shows."""
    check_tryon(picture)
    check("garment", garment)
    a = np.asarray(picture)
    out = np.zeros((SIZE, SIZE, 3), np.uint8)
    sleeve = garment["sleeve"] != "sleeveless"
    for k in range(2):
        half = a[:, k * PANEL : (k + 1) * PANEL]
        m = (half[..., 3] > 127).astype(np.uint8)
        img = np.clip(fill(half[..., :3], cv2.erode(m, np.ones((5, 5), np.uint8))), 0, 255).astype(np.uint8)
        at = layout(m, sleeve)
        out[:H, k * H : (k + 1) * H] = _torso(img, at)
        if sleeve:
            q = [at["sleeve_left"], at["sleeve_right"]]
            for j in range(2):  # the back is seen from behind, so its sides are swapped
                x = (2 * k + j) * H // 2
                out[H:, x : x + H // 2] = _arm(img, q[j if k == 0 else 1 - j])
    return Image.fromarray(out)
