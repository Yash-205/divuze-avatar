"""Trained readers -> the fixed outputs in contract.py. Photos are read in memory and never saved."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from .contract import Body, Face, Garment
from .reader import SIDE, Reader
from .spec import FACE, GARMENT
from .store import crop_square


def _slider(v: float, mean: float, spread: float) -> float:
    """A measurement as a slider value: two spreads from the average is the end of the slider."""
    return float(np.clip((v - mean) / (2 * spread), -1, 1)) if np.isfinite(v) else 0.0


def _hex(rgb: np.ndarray) -> str:
    return "#" + "".join(f"{int(np.clip(round(float(c)), 0, 255)):02x}" for c in rgb)


def face_ratios(p: np.ndarray) -> dict[str, float]:
    """Distances between the 70 points, divided by the face height, so that photo size does not matter."""
    d = lambda a, b: float(np.linalg.norm(p[a] - p[b]))  # noqa: E731
    brow, chin = p[17:27].mean(0), p[8]
    h = max(float(np.linalg.norm(chin - brow)), 1e-6)
    eyes = (d(36, 39) + d(42, 45)) / 2
    return {
        "width": d(1, 15) / h, "jaw": d(5, 11) / h, "chin": float(np.linalg.norm(chin - p[57])) / h,
        "eye_size": (d(37, 41) + d(38, 40) + d(43, 47) + d(44, 46)) / 4 / h + eyes / h,
        "eye_gap": d(39, 42) / h, "nose_width": d(31, 35) / h, "nose_length": d(27, 33) / h,
        "mouth_width": d(48, 54) / h, "lip": (d(51, 62) + d(57, 66)) / h,
        "brow_height": float(np.linalg.norm(p[17:27].mean(0) - p[36:48].mean(0))) / h,
    }  # fmt: skip


def body_ratios(p: np.ndarray, region: np.ndarray) -> dict[str, float]:
    """Lengths relative to the torso, and the outline's width at the waist as a rough build."""
    d = lambda a, b: float(np.linalg.norm(p[a] - p[b]))  # noqa: E731
    sh, hp = (p[5] + p[6]) / 2, (p[11] + p[12]) / 2
    torso = max(float(np.linalg.norm(sh - hp)), 1e-6)
    n = region.shape[0]
    mid = sh * 0.35 + hp * 0.65
    row, x0 = region[int(np.clip(mid[1] * n, 0, n - 1))], int(np.clip(mid[0] * n, 0, n - 1))
    a = b = x0
    while a > 0 and row[a - 1]:
        a -= 1
    while b < n - 1 and row[b + 1]:
        b += 1
    return {
        "shoulder": d(5, 6) / torso, "hip": d(11, 12) / torso,
        "arm": (d(5, 7) + d(7, 9) + d(6, 8) + d(8, 10)) / 2 / torso,
        "leg": (d(11, 13) + d(13, 15) + d(12, 14) + d(14, 16)) / 2 / torso,
        "build": (b - a) / n / torso,
    }  # fmt: skip


class Predictor:
    """Loads one trained reader. `norms.json` holds the average and spread of every measurement."""

    def __init__(self, src: Path, device: str = "cpu") -> None:
        self.net, self.device = Reader.load(src, device), device
        self.task = self.net.task
        self.norms: dict[str, list[float]] = {}
        if self.task.points:
            self.norms = json.loads((src / "norms.json").read_text())
            if not self.norms:
                raise ValueError(f"{src}: this model comes from a quick check, not from the real training")

    @torch.inference_mode()
    def raw(self, img: np.ndarray, box: tuple[float, float, float] | None = None) -> dict[str, np.ndarray]:
        h, w = img.shape[:2]
        box = box or (w / 2, h / 2, float(max(h, w)))
        crop, m = crop_square(img, (*box, 0), SIDE)
        x = torch.from_numpy(crop.transpose(2, 0, 1).copy())[None].to(self.device).float() / 255
        o = self.net(x)
        r = torch.nn.functional.interpolate(o["region"], (SIDE, SIDE), mode="bilinear")[0].softmax(0)
        out = {"crop": crop, "matrix": m, "region": r.cpu().numpy()}
        if self.task.points:
            out["points"] = o["points"][0].cpu().numpy()
            out["seen"] = o["seen"][0].sigmoid().cpu().numpy()
        if self.task.traits:
            i = 0
            for name, names in self.task.traits.items():
                out["trait:" + name] = o["traits"][0, i : i + len(names)].softmax(0).cpu().numpy()
                i += len(names)
        return out

    def focus(self, img: np.ndarray) -> dict[str, np.ndarray]:
        """Two looks: the first finds the face or person, the second looks at it closely."""
        o = self.raw(img)
        if self.task.points:
            p = o["points"]
            m = o["matrix"]
            q = (p * SIDE - m[:, 2]) / m[0, 0]
            lo, hi = q.min(0), q.max(0)
            grow = 1.8 if self.task.name == "face" else 1.25
            side = float((hi - lo).max()) * grow
            if side > 24:
                o = self.raw(img, (*((lo + hi) / 2), side))
        else:
            on = o["region"][1:].sum(0) > 0.5
            if on.sum() > 200:
                m = o["matrix"]
                yy, xx = np.nonzero(on)
                q = (np.array([[xx.min(), yy.min()], [xx.max(), yy.max()]]) - m[:, 2]) / m[0, 0]
                o = self.raw(img, (*q.mean(0), float((q[1] - q[0]).max()) * 1.25))
        return o


def read_face(pr: Predictor, img: np.ndarray) -> dict[str, Any]:
    o = pr.focus(img)
    lab = o["region"].argmax(0)
    names = FACE.regions
    seen = float(o["seen"].mean())
    if seen < 0.4 or (lab == names.index("skin")).mean() < 0.03:
        raise ValueError("no clear face found; use a front photo with the whole face visible")
    yes = lambda n: float(o["trait:" + n][1])  # noqa: E731
    p = o["points"]
    ratios = face_ratios(p)
    shape = {k: _slider(v, *pr.norms[k]) for k, v in ratios.items()}
    # Skin tone from the cheeks and forehead only; the middle values ignore shine and shadow
    px = o["crop"].reshape(-1, 3)
    skin = cv2.erode((lab == names.index("skin")).astype(np.uint8), np.ones((9, 9), np.uint8)).ravel() > 0
    tone = np.median(px[skin], 0) if skin.sum() > 50 else np.array([198, 142, 101])
    hair = (lab == names.index("hair")).ravel()
    colour = np.median(px[hair], 0) if hair.sum() > 50 else np.array([29, 23, 20])
    chin = p[8, 1]
    low = o["region"][names.index("hair")][int(np.clip(chin * SIDE, 0, SIDE - 1)) :]
    area = hair.mean()
    if yes("bald") > 0.5 or area < 0.01:
        style = "bald"
    elif (low > 0.5).mean() > 0.04:
        style = "long"
    elif yes("bangs") > 0.5:
        style = "bangs"
    else:
        style = "receding" if yes("receding hairline") > 0.5 else "short"
    beard_area = float((lab == names.index("beard")).sum() / max((lab == names.index("skin")).sum(), 1))
    beard = ("full" if beard_area > 0.12 else "goatee" if yes("goatee") > 0.5 and beard_area > 0.01
             else "mustache" if yes("mustache") > 0.5 else "stubble" if beard_area > 0.03 or yes("no beard") < 0.3
             else "none")  # fmt: skip
    glasses = bool(yes("eyeglasses") > 0.5 or (lab == names.index("glasses")).mean() > 0.004)
    return asdict(Face(**shape, skin=_hex(tone), hair=style,
                       hair_texture="wavy" if yes("wavy hair") > yes("straight hair") else "straight",
                       hair_colour=_hex(colour), beard=beard, glasses=glasses,
                       confidence=round(seen, 3), source="model"))  # fmt: skip


def face_crop_from_body(img: np.ndarray, body_raw: dict[str, np.ndarray]) -> np.ndarray | None:
    """Crop a square centered on the head using the body reader's keypoints (0..4 head, 5..6 shoulders)."""
    p, s, m = body_raw["points"], body_raw["seen"], body_raw["matrix"]
    q = (p * SIDE - m[:, 2]) / m[0, 0]
    vis_head = [i for i in range(5) if s[i] > 0.3]
    if len(vis_head) < 2:
        return None
    cx, cy = q[vis_head].mean(0)
    if s[5] > 0.3 and s[6] > 0.3:
        size = float(np.linalg.norm(q[5] - q[6])) * 1.15
    else:
        span = float((q[vis_head].max(0) - q[vis_head].min(0)).max())
        size = max(span * 3.5, 160.0)
    h, w = img.shape[:2]
    size = max(size, 64.0)
    half = size / 2
    x0, x1 = max(0, int(round(cx - half))), min(w, int(round(cx + half)))
    y0, y1 = max(0, int(round(cy - half))), min(h, int(round(cy + half)))
    if x1 - x0 < 32 or y1 - y0 < 32:
        return None
    return img[y0:y1, x0:x1].copy()


def body_from_raw(pr: Predictor, o: dict[str, np.ndarray], height_cm: float) -> dict[str, Any]:
    s = o["seen"]
    if s[[5, 6, 11, 12]].min() < 0.4:
        raise ValueError(
            "shoulders and hips are not visible; use a photo that shows the whole body from the front"
        )
    r = body_ratios(o["points"], o["region"][1] > 0.5)
    v = {k: _slider(r[k], *pr.norms[k]) for k in r}
    if s[[13, 14, 15, 16]].min() < 0.4:
        v["leg"] = 0.0  # legs not in the photo: keep the average instead of guessing
    if s[[7, 8, 9, 10]].min() < 0.4:
        v["arm"] = 0.0
    return asdict(Body(height_cm=float(height_cm), **v, confidence=round(float(s.mean()), 3), source="model"))


def read_body(pr: Predictor, img: np.ndarray, height_cm: float) -> dict[str, Any]:
    return body_from_raw(pr, pr.focus(img), height_cm)


def read_garment(pr: Predictor, img: np.ndarray) -> tuple[dict[str, Any], np.ndarray]:
    """The garment's description and its cut-out (RGBA, square)."""
    o = pr.focus(img)
    on = o["region"][1:].sum(0)
    if (on > 0.5).mean() < 0.03:
        raise ValueError("no garment found; use a photo where the garment is clearly visible")
    best = {k: o["trait:" + k] for k in GARMENT.traits}
    pickd = {k: GARMENT.traits[k][int(v.argmax())] for k, v in best.items()}
    g = Garment(type=pickd["type"], sleeve=pickd["sleeve"], neck=pickd["neck"], collar=pickd["collar"] == "yes",
                length=pickd["length"], fit=pickd["fit"],
                confidence=round(float(np.mean([v.max() for v in best.values()])), 3), source="model")  # fmt: skip
    a = (np.clip((on - 0.35) / 0.3, 0, 1) * 255).astype(np.uint8)
    return asdict(g), np.dstack([o["crop"], a])


def norms(root: Path, task_name: str) -> dict[str, list[float]]:
    """Average and spread of each measurement over the training photos, robust to odd poses."""
    from .spec import TASKS
    from .store import Crops

    ds = Crops(root, TASKS[task_name], 0)
    ds.split = 1
    rows: list[dict[str, float]] = []
    for i in np.random.default_rng(0).permutation(len(ds)):
        _, reg, p, _ = ds.raw(int(i))
        if not (p[:, 2] > 0).all():
            continue
        if task_name == "face":
            q = p[:, :2]  # front-facing only: the nose sits between the two sides of the jaw
            left, right = np.linalg.norm(q[30] - q[2]), np.linalg.norm(q[30] - q[14])
            if min(left, right) / max(left, right, 1e-6) < 0.85:
                continue
            rows.append(face_ratios(q))
        else:
            q = p[:, :2]
            sh, hp = (q[5] + q[6]) / 2, (q[11] + q[12]) / 2
            upright = abs(sh[0] - hp[0]) < 0.35 * abs(sh[1] - hp[1])
            facing = np.linalg.norm(q[5] - q[6]) > 0.5 * np.linalg.norm(sh - hp)
            if not (upright and facing and hp[1] > sh[1]):
                continue
            rows.append(body_ratios(q, reg == 1))
        if len(rows) >= 4000:
            break
    if len(rows) < 8:
        print("too few front-facing photos to measure the average; fine for a quick check only", flush=True)
        return {}
    out = {}
    for k in rows[0]:
        v = np.array([r[k] for r in rows])
        lo, mid, hi = np.percentile(v, [16, 50, 84])
        out[k] = [float(mid), float(max((hi - lo) / 2, 1e-4))]
    return out
