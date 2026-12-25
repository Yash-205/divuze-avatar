from dataclasses import replace

import numpy as np
import pytest
from PIL import Image

from avatar import predict
from avatar.contract import KINDS, PANEL, RULES, Face, check, check_tryon, sample, schema


@pytest.mark.parametrize("kind", list(KINDS))
def test_samples_follow_the_rules(kind):
    for i in range(5):
        assert check(kind, sample(kind, i))


BAD = [{"width": 1.5}, {"width": float("nan")}, {"width": True}, {"hair": "mohawk"}, {"skin": "red"}]
BAD += [{"skin": "#FFFFFF"}, {"glasses": 1}, {"source": "x"}]


@pytest.mark.parametrize("bad", BAD)
def test_anything_outside_the_rules_is_refused(bad):
    with pytest.raises(ValueError):
        replace(Face(), **bad)


def test_missing_and_unknown_fields_are_refused():
    v = sample("body")
    with pytest.raises(ValueError, match="missing"):
        check("body", {k: x for k, x in v.items() if k != "leg"})
    with pytest.raises(ValueError, match="unknown"):
        check("body", {**v, "weight": 70})


def test_tryon_picture():
    im = Image.new("RGBA", (2 * PANEL, PANEL), (200, 0, 0, 255))
    assert check_tryon(im) is im
    with pytest.raises(ValueError):
        check_tryon(im.convert("RGB"))
    im.paste((0, 0, 0, 0), (PANEL, 0, 2 * PANEL, PANEL))
    with pytest.raises(ValueError, match="back"):
        check_tryon(im)


def test_schema_covers_every_field():
    assert {k: set(v) for k, v in schema()["rules"].items()} == {k: set(v) for k, v in RULES.items()}


class Fake:
    """Stands in for a trained reader: any output inside the model's own shapes must give a valid answer."""

    def __init__(self, task, seed):
        g = np.random.default_rng(seed)
        self.task = task
        r = g.random((len(task.regions), 336, 336)) + 0.01
        r[1, 60:300, 60:300] += 9
        self.o = {"crop": g.integers(0, 256, (336, 336, 3)).astype(np.uint8), "region": r / r.sum(0),
                  "points": g.random((task.points, 2)), "seen": np.full(task.points, 0.9)}  # fmt: skip
        for k, v in task.traits.items():
            q = g.random(len(v))
            self.o["trait:" + k] = q / q.sum()
        names = (
            predict.face_ratios(g.random((70, 2)))
            if task.name == "face"
            else ("shoulder", "hip", "arm", "leg", "build")
        )
        self.norms = {k: [0.5, 0.1] for k in names}

    def focus(self, img):
        return self.o


@pytest.mark.parametrize("seed", range(12))
def test_every_model_answer_becomes_a_valid_output(seed):
    from avatar.spec import BODY, FACE, GARMENT

    img = np.zeros((10, 10, 3), np.uint8)
    check("face", predict.read_face(Fake(FACE, seed), img))
    check("body", predict.read_body(Fake(BODY, seed), img, 170))
    g, cut = predict.read_garment(Fake(GARMENT, seed), img)
    check("garment", g)
    assert cut.shape == (336, 336, 4)


def test_unusable_photos_get_a_clear_message():
    from avatar.spec import BODY, FACE

    for task, fn, a in ((FACE, predict.read_face, ()), (BODY, predict.read_body, (170,))):
        f = Fake(task, 0)
        f.o["seen"][:] = 0.1
        with pytest.raises(ValueError, match="photo"):
            fn(f, np.zeros((10, 10, 3), np.uint8), *a)
