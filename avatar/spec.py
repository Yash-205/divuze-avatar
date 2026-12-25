"""What each reader predicts. Nothing here depends on torch, so the website can import it too."""

from __future__ import annotations

from dataclasses import dataclass, field

FACE_FLIP = (
    list(range(16, -1, -1)) + list(range(26, 16, -1)) + [27, 28, 29, 30] + [35, 34, 33, 32, 31]
    + [45, 44, 43, 42, 47, 46] + [39, 38, 37, 36, 41, 40]
    + [54, 53, 52, 51, 50, 49, 48, 59, 58, 57, 56, 55] + [64, 63, 62, 61, 60, 67, 66, 65] + [69, 68]
)  # fmt: skip
BODY_FLIP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
YN = ("no", "yes")


@dataclass(frozen=True)
class Task:
    name: str
    flip: list[int]  # which point each point becomes in a mirrored photo; empty = no points
    regions: tuple[str, ...]  # outline classes; 0 is the background
    traits: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @property
    def points(self) -> int:
        return len(self.flip)


FACE = Task(
    "face", FACE_FLIP, ("other", "skin", "hair", "beard", "glasses", "headwear"),
    {
        "bald": YN, "bangs": YN, "receding hairline": YN, "straight hair": YN, "wavy hair": YN,
        "black hair": YN, "brown hair": YN, "blond hair": YN, "gray hair": YN,
        "eyeglasses": YN, "goatee": YN, "mustache": YN, "no beard": YN, "sideburns": YN,
        "bushy eyebrows": YN, "hat": YN,
    },
)  # fmt: skip
BODY = Task("body", BODY_FLIP, ("other", "person"))
GARMENT = Task(
    "garment", [], ("other", "garment", "sleeve"),
    {
        "type": ("shirt", "top", "sweater", "cardigan", "jacket", "vest", "dress", "jumpsuit"),
        "sleeve": ("sleeveless", "short", "elbow", "three-quarter", "long"),
        "neck": ("round", "v", "wide", "high", "other"),
        "collar": YN,
        "length": ("cropped", "hip", "thigh", "knee", "long"),
        "fit": ("tight", "regular", "loose"),
    },
)  # fmt: skip
TASKS = {t.name: t for t in (FACE, BODY, GARMENT)}
