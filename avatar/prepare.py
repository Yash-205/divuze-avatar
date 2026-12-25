"""Downloads the public datasets and turns them into crops with labels.

python -m avatar.prepare face|body|garment --raw RAW --out OUT [--limit N]
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from .spec import BODY, FACE, GARMENT
from .store import KEEP, MASK, Writer, crop_square, decode

HF = "https://huggingface.co/datasets/{}/resolve/{}/{}"
FP = "https://s3.amazonaws.com/ifashionist-dataset/"


def fetch(url: str, to: Path) -> Path:
    """Resumable download with retries, because public servers sometimes say 'slow down'."""
    if to.exists():
        return to
    to.parent.mkdir(parents=True, exist_ok=True)
    part = to.with_suffix(to.suffix + ".part")
    for k in range(8):
        have = part.stat().st_size if part.exists() else 0
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-", "User-Agent": "divuze-avatar"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r, open(part, "ab" if r.status == 206 else "wb") as f:
                while b := r.read(1 << 20):
                    f.write(b)
            part.rename(to)
            print(f"got {to.name} {to.stat().st_size / 1e6:.0f} MB", flush=True)
            return to
        except OSError as e:
            if getattr(e, "code", 0) == 416:
                part.rename(to)
                return to
            if getattr(e, "code", 0) in (401, 403, 404):
                raise
            print(f"{to.name}: {e}; trying again", flush=True)
            time.sleep(min(20 * 2**k, 300))
    raise RuntimeError(f"could not download {url}")


def split_of(key: int) -> int:
    """90 / 5 / 5, fixed by the photo's id."""
    h = (key * 2654435761) % 1000
    return 0 if h < 900 else 1 if h < 950 else 2


def to_unit(p: np.ndarray, m: np.ndarray, size: int) -> np.ndarray:
    return (p @ m[:, :2].T + m[:, 2]) / size


def small(region: np.ndarray, box: tuple[float, float, float]) -> np.ndarray:
    return crop_square(region, (*box, 0), MASK, nearest=True, fill=0)[0]


# ---------------------------------------------------------------- face
SEG = np.zeros(256, np.uint8)
SEG[1:12] = 1  # skin, nose, eyes, brows, ears, mouth
SEG[13], SEG[14], SEG[16], SEG[17], SEG[255] = 2, 3, 4, 5, 255
CELEB = ("Bald", "Bangs", "Receding_Hairline", "Straight_Hair", "Wavy_Hair", "Black_Hair", "Brown_Hair",
         "Blond_Hair", "Gray_Hair", "Eyeglasses", "Goatee", "Mustache", "No_Beard", "Sideburns",
         "Bushy_Eyebrows", "Wearing_Hat")  # fmt: skip


def face(raw: Path, out: Path, limit: int) -> int:
    import pyarrow.parquet as pq

    w = Writer(out, FACE)
    n1, n2 = (limit * 2 // 3, limit // 3) if limit else (30_000, 40_000)
    n, shard = 0, 0
    names = json.load(urllib.request.urlopen("https://huggingface.co/api/datasets/pcuenq/face_synthetics_spiga"))
    files = sorted(s["rfilename"] for s in names["siblings"] if s["rfilename"].endswith(".parquet"))
    while n < n1:
        f = fetch(HF.format("pcuenq/face_synthetics_spiga", "main", files[shard]), raw / f"synth-{shard}.parquet")
        for rb in pq.ParquetFile(f).iter_batches(64, columns=["image", "image_seg", "landmarks"]):
            for r in rb.to_pylist():
                img = decode(r["image"]["bytes"])
                seg = cv2.imdecode(np.frombuffer(r["image_seg"]["bytes"], np.uint8), cv2.IMREAD_GRAYSCALE)
                pts = np.array([v.split()[:2] for v in r["landmarks"].strip().split("\n")], np.float32)
                if pts.shape != (70, 2) or seg is None:
                    continue
                lo, hi = pts.min(0), pts.max(0)
                g = np.random.default_rng(n)
                side = float((hi - lo).max() * g.uniform(1.55, 2.1))
                box = (*((lo + hi) / 2 + side * np.array([g.uniform(-0.05, 0.05), g.uniform(-0.12, -0.02)])), side)
                crop, m = crop_square(img, (*box, 0), KEEP)
                p = np.concatenate([to_unit(pts, m, KEEP), np.ones((70, 1))], 1).astype(np.float32)
                w.add(crop, small(SEG[seg], box), p, None, split_of(n), 0)
                n += 1
                if n >= n1:
                    break
            if n >= n1:
                break
        shard += 1
        if not limit:
            f.unlink()
        print(f"synthetic faces: {n}", flush=True)
    n, shard = 0, 0
    while n < n2:
        name = f"img_align+identity+attr/train-{shard:05d}-of-00019.parquet"
        f = fetch(HF.format("flwrlabs/celeba", "main", name.replace("+", "%2B")), raw / f"celeba-{shard}.parquet")
        for rb in pq.ParquetFile(f).iter_batches(128, columns=["image", "celeb_id", *CELEB]):
            for r in rb.to_pylist():
                img = decode(r["image"]["bytes"])
                crop, _ = crop_square(img, (img.shape[1] / 2, img.shape[0] / 2, max(img.shape[:2]), 0), KEEP)
                # split by person, so nobody is in both training and test
                w.add(crop, None, None, [int(r[c]) for c in CELEB], split_of(int(r["celeb_id"]) + 7), 1)
                n += 1
                if n >= n2:
                    break
            if n >= n2:
                break
        shard += 1
        if not limit:
            f.unlink()
        print(f"real faces: {n}", flush=True)
    return w.close()


# ---------------------------------------------------------------- body
def outline(seg: object, h: int, w: int) -> np.ndarray:
    from pycocotools import mask as cm

    r = seg if isinstance(seg, dict) else cm.merge(cm.frPyObjects(seg, h, w))
    if isinstance(r, dict) and isinstance(r["counts"], list):
        r = cm.frPyObjects(r, h, w)
    return np.asarray(cm.decode(r), np.uint8)


def body(raw: Path, out: Path, limit: int) -> int:
    z = fetch("http://images.cocodataset.org/annotations/annotations_trainval2017.zip", raw / "coco-ann.zip")
    w, n = Writer(out, BODY), 0
    for part, count in (("val", 0), ("train", limit or 60_000)):
        with zipfile.ZipFile(z) as f:
            d = json.load(f.open(f"annotations/person_keypoints_{part}2017.json"))
        by = defaultdict(list)
        for a in d["annotations"]:  # whole, large people: this is what a user's photo looks like
            if not a["iscrowd"] and a["num_keypoints"] >= 11 and a["bbox"][3] >= 150:
                k = np.array(a["keypoints"]).reshape(17, 3)
                if (k[[5, 6, 11, 12], 2] > 0).all():
                    by[a["image_id"]].append(a)
        size = {i["id"]: (i["height"], i["width"]) for i in d["images"]}
        for iid, img in coco_images(raw, part, set(by), limit):
            for a in by[iid]:
                x, y, bw, bh = a["bbox"]
                box = (x + bw / 2, y + bh / 2, max(bw, bh) * 1.2)
                crop, m = crop_square(img, (*box, 0), KEEP)
                k = np.array(a["keypoints"], np.float32).reshape(17, 3)
                p = np.concatenate([to_unit(k[:, :2], m, KEEP), np.where(k[:, 2:] > 0, 1, -1)], 1)
                reg = small(outline(a["segmentation"], *size[iid]), box)
                s = split_of(iid) if part == "train" else 2  # COCO's own validation photos are the test
                w.add(crop, reg, p.astype(np.float32), None, 0 if s == 2 and part == "train" else s)
                n += 1
            if part == "train" and n >= count:
                break
            if part == "val" and limit and n >= max(limit // 6, 4):
                break
        print(f"people after {part}: {n}", flush=True)
    return w.close()


def coco_images(raw: Path, part: str, want: set[int], limit: int):  # type: ignore[no-untyped-def]
    """Fetches only the photos needed, several at a time."""
    from concurrent.futures import ThreadPoolExecutor

    ids = sorted(want, key=lambda i: (i * 2654435761) % 2**32)
    if limit:
        ids = ids[:limit]

    def get(i: int) -> tuple[int, np.ndarray | None]:
        for k in range(4):
            try:
                u = f"http://images.cocodataset.org/{part}2017/{i:012d}.jpg"
                return i, decode(urllib.request.urlopen(u, timeout=30).read())
            except OSError:
                time.sleep(2**k)
        return i, None

    with ThreadPoolExecutor(16) as pool:
        for s in range(0, len(ids), 256):
            for i, img in pool.map(get, ids[s : s + 256]):
                if img is not None:
                    yield i, img
            if s % 5120 == 0:
                print(f"{part} photos: {s}/{len(ids)}", flush=True)


# ---------------------------------------------------------------- garment
TYPE = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 9: 4, 5: 5, 10: 6, 11: 7}
SLEEVE = {157: 1, 158: 2, 159: 3, 160: 4}
NECK = {181: 0, 182: 0, 185: 0, 183: 1, 184: 1, 192: 1, 195: 1, 186: 2, 187: 2, 189: 2, 190: 2, 191: 2, 200: 2,
        196: 3, 197: 3, 198: 3, 199: 3, 180: 4, 188: 4, 193: 4, 194: 4, 202: 4, 203: 4}  # fmt: skip
LENGTH = {146: 0, 147: 1, 148: 2, 149: 2, 150: 3, 151: 3, 152: 3, 153: 4, 154: 4, 155: 4}
FIT = {135: 0, 136: 1, 137: 2, 138: 2}


def pick(ids: list[int], table: dict[int, int]) -> int:
    got = {table[i] for i in ids if i in table}
    return got.pop() if len(got) == 1 else -1


def garment(raw: Path, out: Path, limit: int) -> int:
    w, n = Writer(out, GARMENT), 0
    for part, zname in (("val", "val_test2020"), ("train", "train2020")):
        if limit and part == "train":
            continue  # a quick check needs only the small part
        d = json.loads(
            fetch(f"{FP}annotations/instances_attributes_{part}2020.json", raw / f"fp-{part}.json").read_text()
        )
        zf = zipfile.ZipFile(fetch(f"{FP}images/{zname}.zip", raw / f"{zname}.zip"))
        where = {Path(x).name: x for x in zf.namelist() if x.endswith(".jpg")}
        by = defaultdict(list)
        for a in d["annotations"]:
            by[a["image_id"]].append(a)
        for im in d["images"]:
            if im["file_name"] not in where:
                continue
            h, wd = im["height"], im["width"]
            main = [a for a in by[im["id"]] if a["category_id"] in TYPE and min(a["bbox"][2:]) > 130]
            if not main:
                continue
            img = decode(zf.read(where[im["file_name"]]))
            if img.shape[:2] != (h, wd):
                continue
            parts = [a for a in by[im["id"]] if a["category_id"] in (28, 31, 33)]
            pm = {a["id"]: outline(a["segmentation"], h, wd) for a in parts}
            for a in main:
                gm = outline(a["segmentation"], h, wd)
                grown = cv2.dilate(gm, np.ones((9, 9), np.uint8))
                mine = [q for q in parts if (pm[q["id"]] & grown).sum() > 0.5 * pm[q["id"]].sum() > 0]
                sl = [q for q in mine if q["category_id"] == 31]
                reg = gm.copy()
                for q in sl:
                    reg[pm[q["id"]] > 0] = 2
                x, y, bw, bh = a["bbox"]
                box = (x + bw / 2, y + bh / 2, max(bw, bh) * 1.25)
                crop, _ = crop_square(img, (*box, 0), KEEP)
                neck = [i for q in mine if q["category_id"] == 33 for i in q["attribute_ids"]]
                # no sleeve marked: sleeveless, unless another layer on top may be hiding the sleeves
                layered = any(q is not a and q["category_id"] in (3, 4, 9, 12) for q in by[im["id"]])
                tr = [TYPE[a["category_id"]],
                      pick([i for q in sl for i in q["attribute_ids"]], SLEEVE) if sl else (-1 if layered else 0),
                      pick(neck, NECK), int(any(q["category_id"] == 28 for q in mine)),
                      pick(a["attribute_ids"], LENGTH), pick(a["attribute_ids"], FIT)]  # fmt: skip
                s = 2 if part == "val" else (0 if (v := split_of(im["id"])) == 2 else v)
                if limit:
                    s = [0, 0, 0, 1, 2][n % 5]
                w.add(crop, small(reg, box), None, tr, s)
                n += 1
            if limit and n >= limit:
                break
        print(f"garments after {part}: {n}", flush=True)
    return w.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["face", "body", "garment"])
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if (a.out / "blob.bin").exists():
        print("already prepared")
        return
    t = time.time()
    n = {"face": face, "body": body, "garment": garment}[a.task](a.raw, a.out, a.limit)
    s = np.load(a.out / "labels.npz")["split"]
    print(
        f"{n} crops in {time.time() - t:.0f}s; train {(s == 0).sum()}, dev {(s == 1).sum()}, test {(s == 2).sum()}"
    )


if __name__ == "__main__":
    main()
