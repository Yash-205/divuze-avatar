import base64
import io
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from avatar.app import HERE, SAMPLES, create
from avatar.atlas import bake
from avatar.contract import PANEL, check, check_tryon, sample
from avatar.garments import plain_cut


@pytest.fixture(scope="module")
def web(tmp_path_factory):
    return TestClient(create(tmp_path_factory.mktemp("no-models")))


def picture(url):
    return Image.open(io.BytesIO(base64.b64decode(url.split(",")[1])))


def photo(name="striped-tee"):
    return (HERE / "samples" / f"{name}.jpg").read_bytes()


def test_status_and_page(web):
    s = web.get("/api/status").json()
    assert s["models"] == {"face": False, "body": False, "garment": False, "tryon": False} and s["panel"] == PANEL
    assert "Divuze" in web.get("/").text


@pytest.mark.parametrize("name", list(SAMPLES))
def test_samples(web, name):
    r = web.get(f"/api/sample/{name}").json()
    check("garment", r["garment"])
    check_tryon(picture(r["picture"]))
    assert picture(r["atlas"]).size == (1024, 1024)


def test_one_photo_and_two_photos(web):
    r = web.post("/api/garment", files={"front": photo()}).json()
    assert r["completed_by"] == "simple" and r["garment"]["sleeve"] == "short" and r["garment"]["length"] == "hip"
    files = {"front": photo("kite-tee-front"), "back": photo("kite-tee-back")}
    r = web.post("/api/garment", files=files).json()
    assert r["completed_by"] == "photos"
    a = np.asarray(picture(r["picture"]).convert("RGB")).astype(int)
    assert np.abs(a[:, :PANEL] - a[:, PANEL:]).mean() > 3  # the two sides stay different


def test_changing_the_description_cuts_the_cloth_again(web):
    r = web.get("/api/sample/striped-tee").json()
    g = {**r["garment"], "sleeve": "sleeveless", "source": "user"}
    p = base64.b64decode(r["picture"].split(",")[1])
    b = web.post("/api/bake", files={"picture": p}, data={"garment": json.dumps(g)})
    assert b.status_code == 200 and np.asarray(picture(b.json()["atlas"]))[600:].max() < 20
    bad = web.post("/api/bake", files={"picture": p}, data={"garment": json.dumps({**g, "sleeve": "wings"})})
    assert bad.status_code == 422 and "sleeve" in bad.json()["detail"]


def test_clear_messages(web):
    assert web.post("/api/garment").status_code == 422
    assert web.post("/api/garment", files={"front": b"not a photo"}).status_code == 415
    assert web.post("/api/garment", files={"front": b"0" * 20_000_001}).status_code == 413
    assert web.post("/api/face", files={"photo": photo()}).status_code == 503
    assert web.post("/api/body", files={"photo": photo()}, data={"height_cm": 20}).status_code == 422
    b = io.BytesIO()
    Image.fromarray(np.random.default_rng(0).integers(0, 255, (300, 300, 3), np.uint8)).resize((900, 900)).save(
        b, "PNG"
    )
    r = web.post("/api/garment", files={"front": b.getvalue()})
    assert r.status_code == 422 and "background" in r.json()["detail"]


def test_sleeves_look_the_same_on_a_symmetric_garment(web):
    r = web.get("/api/sample/striped-tee").json()
    a = np.asarray(picture(r["atlas"]).resize((128, 128))).astype(int)[66:126]
    assert np.abs(a[:, 2:30] - a[:, 34:62]).mean() < 25


@pytest.mark.parametrize("sleeve", ["sleeveless", "short", "long"])
def test_any_outline_can_be_laid_on(sleeve):
    """Odd outlines, such as one arm hidden, must still give a full picture."""
    g = {**sample("garment"), "sleeve": sleeve}
    for seed in range(8):
        rng = np.random.default_rng(seed)
        a = np.zeros((PANEL, 2 * PANEL, 4), np.uint8)
        for k in range(2):
            x, y = rng.integers(20, 160, 2)
            w, h = rng.integers(90, 200, 2)
            a[y : y + h, k * PANEL + x : k * PANEL + x + w] = (90, 160, 40, 255)
            a[y : y + 40, k * PANEL + max(x - 40, 0) : k * PANEL + x] = (90, 160, 40, 255)
        out = np.asarray(bake(Image.fromarray(a), g))
        assert out[:512].min() > 20


def test_plain_cut_with_transparency():
    im = np.zeros((200, 200, 3), np.uint8)
    al = np.zeros((200, 200), np.uint8)
    al[50:150, 60:140] = 255
    assert abs(plain_cut(im, al).mean() - 0.2) < 0.02


def test_a_trained_zip_can_be_dropped_in(tmp_path):
    import zipfile

    from avatar.app import Models

    with zipfile.ZipFile(tmp_path / "tryon_trained.zip", "w") as z:
        z.writestr("model.safetensors", b"")
        z.writestr("config.json", json.dumps({"test": {"use_model": False}}))
    m = Models(tmp_path)
    assert (tmp_path / "tryon" / "model.safetensors").exists()
    assert m.ready()["tryon"] is False  # it lost its own test, so the website must not use it


def test_a_busy_port_is_skipped():
    import socket

    from avatar.app import free_port

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        taken = s.getsockname()[1]
        assert free_port("127.0.0.1", taken) > taken


def test_test_photos_endpoint(web):
    tp = web.get("/api/status").json()["test_photos"]
    assert set(tp) == {"people", "garments"}
    if tp["people"]:
        p0 = tp["people"][0]
        r1 = web.get(f"/api/test-photos/faces/{p0['face']}")
        r2 = web.get(f"/api/test-photos/bodies/{p0['body']}")
        assert r1.status_code == 200 and r1.content[:2] == b"\xff\xd8"
        assert r2.status_code == 200 and r2.content[:2] == b"\xff\xd8"
    if tp["garments"]:
        g0 = tp["garments"][0]
        assert g0["front"]
        r = web.get(f"/api/test-photos/garments/{g0['front']}")
        assert r.status_code == 200 and r.content[:2] == b"\xff\xd8"
    assert web.get("/api/test-photos/other/face_1.jpg").status_code == 404
    assert web.get("/api/test-photos/faces/does-not-exist.jpg").status_code == 404
    assert web.get("/api/test-photos/../weights/face_trained.zip").status_code == 404
