"""The fixed outputs of every model. The website depends on this file only, never on a model.

Every number has a range and every word comes from a list; anything else raises ValueError.
`sample(...)` returns valid example outputs, so the website works before any model is trained.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, fields
from typing import Any

VERSION = "1"
PANEL = 384  # the try-on picture is 2 * PANEL wide and PANEL high: front left, back right

HAIR = ("bald", "short", "receding", "bangs", "long")
TEXTURE = ("straight", "wavy")
BEARD = ("none", "stubble", "mustache", "goatee", "full")
TYPE = ("shirt", "top", "sweater", "cardigan", "jacket", "vest", "dress", "jumpsuit")
SLEEVE = ("sleeveless", "short", "elbow", "three-quarter", "long")
NECK = ("round", "v", "wide", "high", "other")
LENGTH = ("cropped", "hip", "thigh", "knee", "long")
FIT = ("tight", "regular", "loose")
SOURCE = ("sample", "model", "user")


def _num(lo: float, hi: float) -> dict[str, Any]:
    return {"kind": "number", "lo": lo, "hi": hi}


def _one(*names: str) -> dict[str, Any]:
    return {"kind": "choice", "names": names}


COLOUR = {"kind": "colour"}
FLAG = {"kind": "flag"}

# Shape numbers are relative: 0 is the average person, -1 and 1 are the ends of the slider.
RULES: dict[str, dict[str, dict[str, Any]]] = {
    "face": {
        "width": _num(-1, 1), "jaw": _num(-1, 1), "chin": _num(-1, 1), "eye_size": _num(-1, 1),
        "eye_gap": _num(-1, 1), "nose_width": _num(-1, 1), "nose_length": _num(-1, 1),
        "mouth_width": _num(-1, 1), "lip": _num(-1, 1), "brow_height": _num(-1, 1),
        "skin": COLOUR, "hair": _one(*HAIR), "hair_texture": _one(*TEXTURE), "hair_colour": COLOUR,
        "beard": _one(*BEARD), "glasses": FLAG, "confidence": _num(0, 1), "source": _one(*SOURCE),
    },
    "body": {
        "height_cm": _num(120, 220), "shoulder": _num(-1, 1), "hip": _num(-1, 1), "arm": _num(-1, 1),
        "leg": _num(-1, 1), "build": _num(-1, 1), "confidence": _num(0, 1), "source": _one(*SOURCE),
    },
    "garment": {
        "type": _one(*TYPE), "sleeve": _one(*SLEEVE), "neck": _one(*NECK), "collar": FLAG,
        "length": _one(*LENGTH), "fit": _one(*FIT), "confidence": _num(0, 1), "source": _one(*SOURCE),
    },
}  # fmt: skip


def check(kind: str, value: dict[str, Any]) -> dict[str, Any]:
    """Returns the value unchanged if it follows the rules exactly, otherwise says what is wrong."""
    rules = RULES[kind]
    lost, extra = sorted(set(rules) - set(value)), sorted(set(value) - set(rules))
    if lost or extra:
        raise ValueError(f"{kind}: missing {lost}, unknown {extra}")
    for k, r in rules.items():
        v = value[k]
        if r["kind"] == "number":
            ok = (
                isinstance(v, (int, float))
                and not isinstance(v, bool)
                and math.isfinite(v)
                and r["lo"] <= v <= r["hi"]
            )
        elif r["kind"] == "choice":
            ok = v in r["names"]
        elif r["kind"] == "flag":
            ok = isinstance(v, bool)
        else:
            ok = isinstance(v, str) and re.fullmatch("#[0-9a-f]{6}", v) is not None
        if not ok:
            raise ValueError(f"{kind}.{k}: {v!r} does not follow the rule {r}")
    return value


@dataclass(frozen=True)
class Face:
    width: float = 0.0
    jaw: float = 0.0
    chin: float = 0.0
    eye_size: float = 0.0
    eye_gap: float = 0.0
    nose_width: float = 0.0
    nose_length: float = 0.0
    mouth_width: float = 0.0
    lip: float = 0.0
    brow_height: float = 0.0
    skin: str = "#c68e65"
    hair: str = "short"
    hair_texture: str = "straight"
    hair_colour: str = "#1d1714"
    beard: str = "none"
    glasses: bool = False
    confidence: float = 1.0
    source: str = "sample"

    def __post_init__(self) -> None:
        check("face", asdict(self))


@dataclass(frozen=True)
class Body:
    height_cm: float = 172.0
    shoulder: float = 0.0
    hip: float = 0.0
    arm: float = 0.0
    leg: float = 0.0
    build: float = 0.0
    confidence: float = 1.0
    source: str = "sample"

    def __post_init__(self) -> None:
        check("body", asdict(self))


@dataclass(frozen=True)
class Garment:
    type: str = "top"
    sleeve: str = "short"
    neck: str = "round"
    collar: bool = False
    length: str = "hip"
    fit: str = "regular"
    confidence: float = 1.0
    source: str = "sample"

    def __post_init__(self) -> None:
        check("garment", asdict(self))


KINDS = {"face": Face, "body": Body, "garment": Garment}


def check_tryon(image: Any) -> Any:
    """The try-on model's picture: RGBA, front left and back right, transparent where there is no cloth."""
    if image.mode != "RGBA" or image.size != (2 * PANEL, PANEL):
        raise ValueError(f"try-on: expected RGBA {2 * PANEL} x {PANEL}, got {image.mode} {image.size}")
    for side, box in (("front", (0, 0, PANEL, PANEL)), ("back", (PANEL, 0, 2 * PANEL, PANEL))):
        if image.crop(box).getchannel("A").getextrema()[1] < 255:
            raise ValueError(f"try-on: the {side} half is empty")
    return image


def sample(kind: str, i: int = 0) -> dict[str, Any]:
    """Valid example outputs for building the website."""
    sets: dict[str, list[Any]] = {
        "face": [
            Face(),
            Face(width=0.5, jaw=0.4, hair="receding", beard="full", glasses=True, skin="#8d5a3b"),
            Face(width=-0.3, hair="long", hair_texture="wavy", hair_colour="#4a2f1f", lip=0.4, skin="#e0ac85"),
        ],
        "body": [
            Body(),
            Body(height_cm=184, shoulder=0.6, build=0.5),
            Body(height_cm=160, hip=0.3, build=-0.4),
        ],
        "garment": [
            Garment(),
            Garment(type="shirt", sleeve="long", neck="v", collar=True),
            Garment(type="dress", sleeve="sleeveless", neck="wide", length="knee", fit="loose"),
        ],
    }
    s = sets[kind]
    return asdict(s[i % len(s)])  # type: ignore[call-overload]


def schema() -> dict[str, Any]:
    """The same rules as plain data, for the website's sliders and menus."""
    return {"version": VERSION, "panel": PANEL,
            "rules": {k: {f: dict(r) for f, r in v.items()} for k, v in RULES.items()}}  # fmt: skip


for _k, _c in KINDS.items():
    if {f.name for f in fields(_c)} != set(RULES[_k]):
        raise RuntimeError(f"{_k}: fields and rules differ")
