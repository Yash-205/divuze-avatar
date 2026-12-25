"""The website's server. Photos are read in memory, turned into the fixed outputs, and forgotten.

python -m avatar.app            then open http://127.0.0.1:8000
Trained models are picked up from weights/face, weights/body, weights/garment and weights/tryon.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import os
import socket
import threading
import webbrowser
import zipfile
from pathlib import Path
from typing import Annotated, Any

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError

from . import predict
from .atlas import bake
from .contract import KINDS, Garment, check, check_tryon, schema
from .garments import guess, panel, plain_cut
from .garments import picture as complete

HERE = Path(__file__).parent
WEIGHTS = Path(os.environ.get("DIVUZE_WEIGHTS", HERE.parent / "weights"))
TEST_PHOTOS = HERE.parent / "test_photos"
MAX_BYTES, MAX_PIXELS = 20_000_000, 50_000_000
CSP = "default-src 'self'; img-src 'self' data: blob:; connect-src 'self' data: blob:; "
CSP += "style-src 'self' 'unsafe-inline'"
log = logging.getLogger("divuze")
Image.MAX_IMAGE_PIXELS = MAX_PIXELS

SAMPLES = {
    "striped-tee": (("striped-tee", None), Garment()),
    "kite-tee": (("kite-tee-front", "kite-tee-back"), Garment()),
    "block-print-kurta": (
        ("block-print-kurta", None),
        Garment(type="shirt", sleeve="long", neck="v", length="knee"),
    ),
    "dot-dress": (("dot-dress", None), Garment(type="dress", sleeve="sleeveless", length="knee")),
}


class Models:
    """Loads each trained model once, the first time it is needed."""

    def __init__(self, root: Path) -> None:
        self.root, self.have, self.lock = root, {}, threading.Lock()  # type: ignore[var-annotated]
        # zips from the training notebooks can be dropped in as they are
        for n in ("face", "body", "garment", "tryon"):
            z = root / f"{n}_trained.zip"
            if z.exists() and not (root / n / "model.safetensors").exists():
                with zipfile.ZipFile(z) as f:
                    f.extractall(root / n)

    def ready(self) -> dict[str, bool]:
        names = ("face", "body", "garment", "tryon")
        ok = {n: (self.root / n / "model.safetensors").exists() for n in names}
        if ok["tryon"]:  # used only if it won its own test against simple mirroring
            cfg = json.loads((self.root / "tryon" / "config.json").read_text())
            ok["tryon"] = bool(cfg["test"]["use_model"])
        return ok

    def get(self, name: str) -> Any:
        if not self.ready()[name]:
            return None
        with self.lock:
            if name not in self.have:
                if name == "tryon":
                    from .tryon import TryOn

                    self.have[name] = TryOn(self.root / name)
                else:
                    self.have[name] = predict.Predictor(self.root / name)
            return self.have[name]


def read(f: UploadFile) -> tuple[np.ndarray, np.ndarray | None]:
    data = f.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "This photo is larger than 20 MB. Use a smaller one.")
    try:
        im = Image.open(io.BytesIO(data))
        if im.format not in ("JPEG", "PNG", "WEBP"):
            raise UnidentifiedImageError
        im = ImageOps.exif_transpose(im)
        im.thumbnail((1600, 1600))
        alpha = np.asarray(im.convert("RGBA"))[..., 3] if im.mode in ("RGBA", "LA", "P") else None
        return np.asarray(im.convert("RGB")), alpha
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, ValueError) as e:
        raise HTTPException(415, "This file could not be read. Use a JPG, PNG or WebP photo.") from e


def url(im: Image.Image, kind: str = "PNG") -> str:
    b = io.BytesIO()
    im.save(b, kind, **({"quality": 92} if kind == "JPEG" else {}))
    return f"data:image/{kind.lower()};base64," + base64.b64encode(b.getvalue()).decode()


def create(weights: Path = WEIGHTS) -> FastAPI:
    app = FastAPI(title="Divuze", docs_url=None, redoc_url=None)
    models = Models(weights)
    busy = threading.Semaphore(2)  # a small machine should not run many models at once

    @app.exception_handler(ValueError)
    def bad_photo(_: Request, e: ValueError) -> JSONResponse:
        text = str(e)
        return JSONResponse({"detail": text[:1].upper() + text[1:] + "."}, 422)

    @app.middleware("http")
    async def headers(request: Request, call_next: Any) -> Any:
        r = await call_next(request)
        r.headers["X-Content-Type-Options"] = "nosniff"
        r.headers["Referrer-Policy"] = "no-referrer"
        r.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'"
        )
        return r

    @app.get("/api/status")
    def status() -> dict:
        people: list[dict[str, str]] = []
        fdir, bdir = TEST_PHOTOS / "faces", TEST_PHOTOS / "bodies"
        if fdir.is_dir() and bdir.is_dir():
            for fp in sorted(fdir.glob("face_*.jpg")):
                idx = fp.stem.removeprefix("face_")
                bp = bdir / f"body_{idx}.jpg"
                if bp.is_file():
                    people.append({"name": f"person_{idx}", "label": f"Person {idx}", "face": fp.name, "body": bp.name})
        gdir = TEST_PHOTOS / "garments"
        garments: list[dict[str, str | None]] = []
        if gdir.is_dir():
            files = sorted(p.name for p in gdir.glob("*.jpg"))
            by_key: dict[str, dict[str, str | None]] = {}
            for name in files:
                stem = Path(name).stem
                side = "back" if stem.endswith("_back") else "front"
                key = stem[: -len("_back")] if stem.endswith("_back") else stem[: -len("_front")] if stem.endswith("_front") else stem
                entry = by_key.setdefault(key, {"name": key, "front": None, "back": None})
                entry[side] = name
            for key, entry in by_key.items():
                if not entry["front"]:
                    continue
                parts = key.split("_")
                words = parts[2:] if parts[0] == "garment" and len(parts) > 2 else parts
                label = " ".join(words).capitalize()
                if entry["back"]:
                    label += " (F+B)"
                entry["label"] = label
                garments.append(entry)
        test_photos: dict[str, Any] = {"people": people, "garments": garments}
        return {"models": models.ready(), "samples": list(SAMPLES), "test_photos": test_photos, **schema()}

    @app.get("/api/test-photos/{kind}/{name}")
    def test_photo(kind: str, name: str) -> FileResponse:
        if (
            kind not in ("faces", "bodies", "garments")
            or Path(name).name != name
            or not name.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
        ):
            raise HTTPException(404, "No such test photo.")
        p = TEST_PHOTOS / kind / name
        if not p.is_file():
            raise HTTPException(404, "No such test photo.")
        return FileResponse(p)

    def need(name: str, what: str) -> Any:
        m = models.get(name)
        if m is None:
            raise HTTPException(503, f"The {name} model is not trained yet. {what}")
        return m

    @app.post("/api/face")
    def face(photo: Annotated[UploadFile, File()]) -> dict:
        m = need("face", "Set the face by hand for now.")
        with busy:
            return check("face", predict.read_face(m, read(photo)[0]))

    @app.post("/api/body")
    def body(photo: Annotated[UploadFile, File()], height_cm: Annotated[float, Form(ge=120, le=220)]) -> dict:
        m = need("body", "Set the body by hand for now.")
        with busy:
            return check("body", predict.read_body(m, read(photo)[0], height_cm))

    def dress(front: tuple | None, back: tuple | None, garment: dict) -> dict:
        tryon = models.get("tryon")
        pic = complete(front, back, tryon)
        both = front is not None and back is not None
        by = "photos" if both else "model" if tryon else "simple"
        cloth = url(bake(pic, garment), "JPEG")
        return {"garment": check("garment", garment), "picture": url(pic), "atlas": cloth, "completed_by": by}

    @app.post("/api/garment")
    def garment(front: Annotated[UploadFile | None, File()] = None,
                back: Annotated[UploadFile | None, File()] = None) -> dict:  # fmt: skip
        if front is None and back is None:
            raise HTTPException(422, "Add at least one photo of the garment.")
        reader = models.get("garment")
        sides: list[tuple | None] = [None, None]
        found: list[dict] = []
        with busy:
            for k, f in enumerate((front, back)):
                if f is None:
                    continue
                img, alpha = read(f)
                if reader is not None:
                    g, cutout = predict.read_garment(reader, img)
                    found.append(g)
                    sides[k] = panel(cutout[..., :3], cutout[..., 3] > 127)
                else:
                    m = plain_cut(img, alpha)
                    sides[k] = panel(img, m, close=False)
                    found.append(guess(sides[k][2]))  # type: ignore[index]
            return dress(sides[0], sides[1], found[0])

    @app.post("/api/bake")
    def rebake(picture: Annotated[UploadFile, File()], garment: Annotated[str, Form()]) -> dict:
        """The description was changed by hand: cut the same cloth again."""
        try:
            g, im = json.loads(garment), Image.open(picture.file)
            im.load()
        except (ValueError, OSError) as e:
            raise HTTPException(422, "This garment could not be read. Add it again.") from e
        check("garment", g)
        return {"garment": g, "atlas": url(bake(check_tryon(im), g), "JPEG")}

    @app.get("/api/sample/{name}")
    def sample(name: str) -> dict:
        if name not in SAMPLES:
            raise HTTPException(404, "There is no such sample.")
        files, g = SAMPLES[name]
        sides = []
        for f in files:
            img = np.asarray(Image.open(HERE / "samples" / f"{f}.jpg").convert("RGB")) if f else None
            sides.append(None if img is None else panel(img, plain_cut(img), close=False))
        return dress(sides[0], sides[1], {k: getattr(g, k) for k in KINDS["garment"].__dataclass_fields__})

    app.mount("/", StaticFiles(directory=HERE / "static", html=True))
    return app


def free_port(host: str, first: int, tries: int = 50) -> int:
    """The first port from `first` on that no other program is using."""
    for port in range(first, first + tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind((host, port))
                return port
            except OSError:
                continue
    raise SystemExit(f"No free port between {first} and {first + tries - 1}. Close some programs and try again.")


def main() -> None:
    import uvicorn

    host = os.environ.get("HOST", "127.0.0.1")
    # A port that was asked for by name is used as it is; otherwise take the first free one.
    port = int(os.environ["PORT"]) if "PORT" in os.environ else free_port(host, 8000)
    address = f"http://{host}:{port}"
    reload = os.environ.get("DIVUZE_RELOAD") == "1"
    mode = " (auto-reload on)" if reload else ""
    print(f"Divuze is running{mode}. Open {address}\nKeep this window open. Press Ctrl+C to stop.", flush=True)
    if os.environ.get("DIVUZE_OPEN"):
        threading.Timer(1.5, webbrowser.open, [address]).start()
    if reload:
        uvicorn.run(
            "avatar.app:create",
            factory=True,
            host=host,
            port=port,
            log_level="warning",
            reload=True,
            reload_dirs=[str(HERE), str(WEIGHTS)],
            reload_includes=["*.py", "*.zip"],
        )
    else:
        uvicorn.run(create(), host=host, port=port, log_level="warning")


if __name__ == "__main__":
    main()
