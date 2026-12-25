import json

import numpy as np
import pytest
import torch

from avatar import train_reader
from avatar.reader import Head, Reader, loss_fn, soft_argmax
from avatar.spec import BODY, FACE, GARMENT, TASKS
from avatar.store import KEEP, MASK, Crops, Writer, augment, crop_square


def fill(root, task, n=24, seed=0):
    """Photos of a bright square whose place is the label, so that learning is possible."""
    g, w = np.random.default_rng(seed), Writer(root, task)
    for i in range(n):
        img = np.full((KEEP, KEEP, 3), 40, np.uint8)
        x, y = g.integers(60, 200, 2)
        img[y : y + 120, x : x + 120] = 220
        reg = np.zeros((MASK, MASK), np.uint8)
        reg[y // 2 : (y + 120) // 2, x // 2 : (x + 120) // 2] = 1
        p = np.ones((task.points, 3), np.float32) * [(x + 60) / KEEP, (y + 60) / KEEP, 1]
        w.add(
            img,
            reg,
            p.astype(np.float32) if task.points else None,
            [i % 2] * len(task.traits),
            [0, 0, 1, 2][i % 4],
        )
    assert w.close() == n


@pytest.mark.parametrize("task", list(TASKS.values()), ids=list(TASKS))
def test_mirror_twice_is_the_same(task):
    f = task.flip
    assert all(f[f[i]] == i for i in range(len(f)))


def test_crop_matrix_places_points_correctly():
    img = np.zeros((400, 300, 3), np.uint8)
    img[180:221, 80:121] = 255
    for side in (150, 900):
        c, m = crop_square(img, (120, 220, side, 0), 200)
        x, y = (np.array([100, 200]) @ m[:, :2].T + m[:, 2]).round().astype(int)
        yy, xx = np.nonzero(c[..., 0] > 200)
        assert abs(yy.mean() - y) < 2 and abs(xx.mean() - x) < 2


def test_augment_moves_points_with_the_picture():
    img = np.zeros((KEEP, KEEP, 3), np.uint8)
    img[100:120, 250:270] = 255
    reg = np.zeros((MASK, MASK), np.uint8)
    reg[50:60, 125:135] = 1
    hits = 0
    for s in range(30):
        p = np.ones((17, 3), np.float32) * [260 / KEEP, 110 / KEEP, 1]
        _, r, q = augment(img.copy(), reg.copy(), p, BODY, np.random.default_rng(s))
        yy, xx = np.nonzero(r == 1)
        if len(yy) > 20:
            hits += 1
            assert abs(xx.mean() / MASK - q[0, 0]) < 0.05 and abs(yy.mean() / MASK - q[0, 1]) < 0.05
    assert hits > 15


def test_soft_argmax_finds_the_peak():
    h = torch.full((1, 1, 96, 96), -20.0)
    h[0, 0, 30, 70] = 20
    assert torch.allclose(soft_argmax(h)[0, 0], torch.tensor([70.5 / 96, 30.5 / 96]), atol=1e-3)


@pytest.mark.parametrize("task", [FACE, BODY, GARMENT], ids=lambda t: t.name)
def test_missing_labels_cost_nothing(task):
    o = Head(task, 8, 32)(torch.randn(2, 32, 24, 24))
    y = {"points": torch.zeros(2, task.points, 3), "seen": torch.full((2, task.points), -1.0),
         "region": torch.full((2, MASK, MASK), 255, dtype=torch.uint8),
         "traits": torch.full((2, len(task.traits)), -1)}  # fmt: skip
    assert all(float(v) == 0 for v in loss_fn(o, y, task).values())


def test_train_resume_save_load(tmp_path, monkeypatch):
    fill(tmp_path / "d", BODY)
    args = ["x", "body", "--data", str(tmp_path / "d"), "--out", str(tmp_path / "r"), "--batch", "4",
            "--workers", "0", "--steps1", "4", "--steps2", "2", "--every", "2", "--save", "2"]  # fmt: skip
    real, n = train_reader.save_atomic, [0]

    def die(o, to):
        real(o, to)
        n[0] += to.name == "state.pt"
        if n[0] == 1:
            raise KeyboardInterrupt

    monkeypatch.setattr("sys.argv", args)
    monkeypatch.setattr(train_reader, "save_atomic", die)
    with pytest.raises(KeyboardInterrupt):
        train_reader.main()
    monkeypatch.setattr(train_reader, "save_atomic", real)
    train_reader.main()
    best = tmp_path / "r/body/best"
    cfg = json.loads((best / "config.json").read_text())
    assert cfg["kept"] in ("frozen", "lora") and "test" in cfg
    net = Reader.load(best)
    d = Crops(tmp_path / "d", BODY, 2)[0]
    with torch.no_grad():
        o = net(d["image"][None].float() / 255)
    assert o["points"].shape == (1, 17, 2) and o["region"].shape[1] == 2
    assert (best / "model.safetensors").stat().st_size < 20e6


def test_lora_starts_as_plain_dino():
    x = torch.rand(1, 3, 336, 336)
    from avatar.backbone import Base

    with torch.no_grad():
        assert torch.allclose(Base(0)(x), Base(8)(x), atol=1e-5)
