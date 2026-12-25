import numpy as np
import pytest
import torch

from avatar.tryon import LAT, TryOnDiT, alphas, blend, min_snr, shrink
from avatar.tryon_data import cut, fill, hide, own_pixels, whole

TINY = dict(num_attention_heads=2, attention_head_dim=24, in_channels=4, out_channels=8, num_layers=2)
TINY |= dict(patch_size=2, sample_size=64, cross_attention_dim=48, caption_channels=32, interpolation_scale=1)
TINY |= dict(norm_num_groups=8)


@pytest.fixture(scope="module")
def net():
    torch.manual_seed(0)
    return TryOnDiT(4, TINY)


def batch(p=2):
    return (torch.randn(2, p, 10, LAT, LAT), torch.tensor([3, 900]), torch.arange(p)[None].repeat(2, 1),
            torch.randn(2, p, 256, 384), torch.ones(2, p))  # fmt: skip


def test_one_and_two_sides(net):
    for p in (1, 2):
        assert net(*batch(p)).shape == (2, p, 4, LAT, LAT)


def test_starts_as_the_pretrained_model(net):
    """New inputs and LoRA must change nothing before training."""
    x, t, s, looks, g = batch()
    y = x.clone()
    y[:, :, 4:] = 9.0
    assert torch.allclose(net(x, t, s, looks, g), net(y, t, s, looks, g), atol=1e-5)


def test_a_side_that_was_not_photographed_is_ignored(net):
    x, t, s, looks, g = batch()
    g[:, 1] = 0
    other = looks.clone()
    other[:, 1] = 5.0
    assert torch.allclose(net(x, t, s, looks, g), net(x, t, s, other, g), atol=1e-5)
    g[:, 1] = 1
    assert not torch.allclose(net(x, t, s, looks, g), net(x, t, s, other, g), atol=1e-5)


def test_front_reaches_back(net):
    x, t, s, looks, g = batch()
    y = x.clone()
    y[:, 0, :4] += 1
    assert (net(x, t, s, looks, g)[:, 1] - net(y, t, s, looks, g)[:, 1]).abs().max() > 1e-6


def test_only_the_add_ons_train(net):
    net.train()
    net(*batch()).square().mean().backward()
    for n, p in net.named_parameters():
        assert (p.grad is not None) == p.requires_grad, n
        assert p.requires_grad == n.endswith((".a", ".b")) or not n.startswith("blocks")
    w = net.trained()
    net.load_trained(w)
    with pytest.raises(ValueError):
        net.load_trained({"x": torch.zeros(1)})


def test_masks():
    m = torch.zeros(1, 1, 1, 16, 16)
    m[..., :9, :9] = 1
    assert shrink(m)[0, 0, 0].tolist() == [[1, 0], [0, 0]]
    assert shrink(m, "any")[0, 0, 0].tolist() == [[1, 1], [1, 1]]


def test_visible_cloth_is_copied_back():
    made, cloth, seen = torch.zeros(1, 1, 3, 64, 64), torch.ones(1, 1, 3, 64, 64), torch.zeros(1, 1, 1, 64, 64)
    seen[..., 16:48, 16:48] = 1
    b = blend(made, cloth, seen)
    assert b[..., 32, 32].min() == 1 and b[..., 4, 4].max() == 0 and b[..., 15, 30].max() == 0


def test_noise_weights():
    a = alphas("cpu")
    assert a[0] > 0.999 and a[-1] < 1e-4 and (a[1:] < a[:-1]).all()
    assert min_snr(torch.tensor([999]), a) == 1 and min_snr(torch.tensor([0]), a) < 0.01


def test_cutting_out_a_garment():
    img = np.full((400, 300, 3), 200, np.uint8)
    m = np.zeros((400, 300), bool)
    m[100:300, 80:220] = True
    m[180:200, 100:115] = False
    img[m] = (10, 60, 120)
    rgb, seen, shape = cut(img, m)
    assert (shape >= seen).all() and shape.sum() > seen.sum()
    assert abs(np.nonzero(seen.any(1))[0].mean() - 191.5) < 2
    assert np.abs(fill(rgb, seen)[shape > 0].astype(int) - (10, 60, 120)).max() < 12
    h = hide(np.random.default_rng(1), seen, 0.7)
    assert (h <= seen).all()
    assert cut(img, np.zeros_like(m)) is None and whole(np.zeros((50, 50), np.uint8)).sum() == 0


def test_the_right_garment_is_taken():
    lab = np.zeros((10, 10), np.uint8)
    lab[2:5], lab[5:9] = 7, 5
    assert own_pixels(lab, "Jackets_Coats")[3].all() and not own_pixels(lab, "Jackets_Coats")[6].any()
    assert own_pixels(lab, "Tees_Tanks")[6].all() and not own_pixels(lab, "Tees_Tanks")[3].any()


def test_same_answer_as_the_original_network():
    """With the changes switched off, our forward pass must equal PixArt's own."""
    from diffusers import PixArtTransformer2DModel

    torch.manual_seed(3)
    ours = TryOnDiT(4, TINY)
    torch.manual_seed(3)
    theirs = PixArtTransformer2DModel(**TINY)
    text = torch.randn(2, 7, 48)
    ours.look, theirs.caption_projection = torch.nn.Identity(), torch.nn.Identity()
    with torch.no_grad():
        ours.side.zero_()
        ours.look_side.zero_()
        ours.nothing.copy_(text[:1, :1])
        text[1, 0] = text[0, 0]
        x, t = torch.randn(2, 4, LAT, LAT), torch.tensor([5, 700])
        front = torch.zeros(2, 1, dtype=torch.long)
        a = ours(torch.cat([x, x, x[:, :2]], 1)[:, None], t, front, text[:, None, 1:], torch.ones(2, 1))
        extra = {"resolution": None, "aspect_ratio": None}
        b = theirs(x, text, timestep=t, added_cond_kwargs=extra).sample[:, :4]
    assert torch.allclose(a[:, 0], b, atol=1e-5)
