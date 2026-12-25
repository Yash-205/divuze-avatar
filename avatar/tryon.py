"""Model 4: the try-on diffusion transformer.

It sees the cloth that is visible in the garment photo(s) and paints the complete garment, front and back.

It starts from PixArt-Sigma (a 0.6B text-to-image diffusion transformer) and changes it in four places:
  1. Input: 10 channels instead of 4 (noisy picture, visible cloth, which pixels are visible, garment outline).
  2. Condition: DINOv2 features of the garment photo instead of text.
  3. Two panels, front and back, share one attention, so cloth can be carried from one to the other.
  4. LoRA add-ons on all attention layers. The original weights stay frozen.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from .backbone import MEAN, STD, LoRALinear, add_lora
from .contract import PANEL

DIT = ("PixArt-alpha/PixArt-Sigma-XL-2-512-MS", "76fb7eb5a9314bc1e4e479d2f13447517fca9be4")
VAE = ("PixArt-alpha/pixart_sigma_sdxlvae_T5_diffusers", "2c17b4e85261cd549b4068d086b7c2ba9d468e9f")
LAT = PANEL // 8  # the picture autoencoder makes everything 8 times smaller
LOOK = 224  # size at which DINOv2 looks at each side
GREY = 0.0  # background, in the -1..1 range


class TryOnDiT(nn.Module):
    def __init__(self, rank: int = 32, config: dict | None = None) -> None:
        """`config` builds a small untrained copy, for tests only."""
        super().__init__()
        from diffusers import PixArtTransformer2DModel
        from diffusers.models.embeddings import get_2d_sincos_pos_embed
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file

        if config is None:
            get = lambda f: hf_hub_download(DIT[0], f"transformer/{f}", revision=DIT[1])  # noqa: E731
            cfg = json.loads(Path(get("config.json")).read_text())
            net = PixArtTransformer2DModel.from_config({k: v for k, v in cfg.items() if k[0] != "_"})
            got = net.load_state_dict(load_file(get("diffusion_pytorch_model.safetensors")), strict=False)
            if got.missing_keys:
                raise RuntimeError(f"pretrained weights are missing {got.missing_keys[:5]}")
        else:
            net = PixArtTransformer2DModel(**config)
        net.requires_grad_(False)
        self.rank, d = rank, net.config.num_attention_heads * net.config.attention_head_dim
        add_lora(net, rank, ("to_q", "to_k", "to_v"))
        for b in net.transformer_blocks:
            for att in (b.attn1, b.attn2):
                att.to_out[0] = LoRALinear(att.to_out[0], rank)
        old = net.pos_embed.proj
        self.inp = nn.Conv2d(10, d, old.kernel_size, old.stride)
        with torch.no_grad():  # the new channels start at zero, so the first step behaves like PixArt
            self.inp.weight.zero_()
            self.inp.weight[:, :4] = old.weight
            self.inp.bias.copy_(old.bias)
        self.blocks, self.adaln = net.transformer_blocks, net.adaln_single
        self.norm_out, self.out, self.table = net.norm_out, net.proj_out, net.scale_shift_table
        n, base = LAT // 2, net.config.sample_size // 2
        pos = get_2d_sincos_pos_embed(d, n, base_size=base, output_type="pt").float()
        self.register_buffer("pos", pos.view(1, 1, n * n, d), persistent=False)
        self.side = nn.Parameter(torch.randn(2, d) * 0.02)  # tells front from back
        self.look = nn.Sequential(
            nn.LayerNorm(384), nn.Linear(384, d), nn.GELU(approximate="tanh"), nn.Linear(d, d)
        )
        self.look_side = nn.Parameter(torch.randn(2, d) * 0.02)
        self.nothing = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.d, self.checkpointing = d, False

    def forward(self, x: torch.Tensor, t: torch.Tensor, side: torch.Tensor, looks: torch.Tensor,
                given: torch.Tensor) -> torch.Tensor:  # fmt: skip
        """x: (B, P, 10, LAT, LAT); side: (B, P) with 0 front, 1 back; looks: (B, P, N, 384) DINOv2 features;
        given: (B, P) whether that side was in the photos. Returns the predicted noise (B, P, 4, LAT, LAT)."""
        b, p = x.shape[:2]
        h = self.inp(x.flatten(0, 1)).flatten(2).transpose(1, 2).reshape(b, p, -1, self.d)
        h = (h + self.pos + self.side[side][:, :, None]).flatten(1, 2)
        c = self.look(looks) + self.look_side[side][:, :, None]
        c = torch.cat([self.nothing.expand(b, 1, -1), c.flatten(1, 2)], 1)
        keep = given[:, :, None].expand(-1, -1, looks.shape[2]).flatten(1)
        keep = torch.cat([torch.ones_like(keep[:, :1]), keep], 1)
        mask = ((1 - keep.to(h.dtype)) * -10000.0)[:, None]
        temb, emb = self.adaln(t, {"resolution": None, "aspect_ratio": None}, batch_size=b, hidden_dtype=h.dtype)
        for block in self.blocks:
            if self.checkpointing and self.training:
                h = torch.utils.checkpoint.checkpoint(block, h, None, c, mask, temb, use_reentrant=False)
            else:
                h = block(h, None, c, mask, temb)
        shift, scale = (self.table[None] + emb[:, None]).chunk(2, 1)
        h = self.out(self.norm_out(h) * (1 + scale) + shift)
        n = LAT // 2
        h = h.reshape(b, p, n, n, 2, 2, -1).permute(0, 1, 6, 2, 4, 3, 5).reshape(b, p, -1, LAT, LAT)
        return h[:, :, :4]

    def trained(self) -> dict[str, torch.Tensor]:
        names = {n for n, q in self.named_parameters() if q.requires_grad}
        return {k: v.detach().clone() for k, v in self.state_dict().items() if k in names}

    def load_trained(self, w: dict[str, torch.Tensor]) -> None:
        want = {n for n, q in self.named_parameters() if q.requires_grad}
        if set(w) != want:
            raise ValueError(f"these are not try-on weights: {sorted(want ^ set(w))[:5]}")
        self.load_state_dict(w, strict=False)


class Tools(nn.Module):
    """Frozen helpers: the picture autoencoder and DINOv2."""

    def __init__(self, device: str) -> None:
        super().__init__()
        from diffusers import AutoencoderKL
        from transformers import AutoModel

        from .backbone import DINO

        self.vae = AutoencoderKL.from_pretrained(VAE[0], subfolder="vae", revision=VAE[1]).float()
        self.vit = AutoModel.from_pretrained(DINO[0], revision=DINO[1]).float()
        self.requires_grad_(False).eval().to(device)
        self.register_buffer("mean", torch.tensor(MEAN, device=device).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD, device=device).view(1, 3, 1, 1))

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        b, p = x.shape[:2]
        z = self.vae.encode(x.flatten(0, 1).float()).latent_dist.mode() * self.vae.config.scaling_factor
        return z.unflatten(0, (b, p))

    @torch.no_grad()
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        b, p = z.shape[:2]
        out = [self.vae.decode(q[None].float() / self.vae.config.scaling_factor).sample for q in z.flatten(0, 1)]
        return torch.cat(out).clamp(-1, 1).unflatten(0, (b, p))

    @torch.no_grad()
    def looks(self, x: torch.Tensor) -> torch.Tensor:
        b, p = x.shape[:2]
        s = F.interpolate(x.flatten(0, 1).float(), (LOOK, LOOK), mode="area") / 2 + 0.5
        return self.vit((s - self.mean) / self.std).last_hidden_state[:, 1:].unflatten(0, (b, p))


def shrink(m: torch.Tensor, how: str = "all") -> torch.Tensor:
    """Pixel mask (B, P, 1, H, W) to the small size: 'all' = every pixel is inside, 'any' = at least one is."""
    q = m.flatten(0, 1).float()
    s = -F.max_pool2d(-q, 8) if how == "all" else F.max_pool2d(q, 8)
    return s.unflatten(0, m.shape[:2])


def alphas(device: str | torch.device) -> torch.Tensor:
    return torch.cumprod(1 - torch.linspace(1e-4, 0.02, 1000, device=device), 0)


def inputs(tools: Tools, cloth: torch.Tensor, seen: torch.Tensor, shape: torch.Tensor) -> tuple:
    """cloth: (B, P, 3, H, W) in -1..1; seen: visible cloth pixels; shape: the whole garment's outline."""
    vis = cloth * seen + GREY * (1 - seen)
    cond = torch.cat([tools.encode(vis), shrink(seen), shrink(shape, "any")], 2)
    return cond, tools.looks(vis), seen.flatten(2).any(2).float()


@torch.no_grad()
def generate(
    net: TryOnDiT,
    tools: Tools,
    cloth: torch.Tensor,
    seen: torch.Tensor,
    shape: torch.Tensor,
    side: torch.Tensor,
    steps: int = 20,
    guidance: float = 1.5,
    seed: int = 0,
) -> torch.Tensor:
    """Paints the garment (DPM-Solver++ 2M). Pixels that were visible are copied back exactly at the end."""
    dev = cloth.device
    cond, looks, given = inputs(tools, cloth, seen, shape)
    a = alphas(dev)
    ts = torch.linspace(999, 0, steps + 1, device=dev).round().long()
    g = torch.Generator("cpu").manual_seed(seed)
    z = torch.randn(cond.shape[:2] + (4, LAT, LAT), generator=g).to(dev)
    lam = 0.5 * torch.log(a / (1 - a))
    old, old_h = None, None
    for i in range(steps):
        t, s = ts[i], ts[i + 1]
        x = torch.cat([z, cond], 2)
        tb = t.expand(len(z))
        with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            e = net(x, tb, side, looks, given).float()
            if guidance != 1:
                e0 = net(x, tb, side, looks, torch.zeros_like(given)).float()
                e = e0 + guidance * (e - e0)
        x0 = (z - (1 - a[t]).sqrt() * e) / a[t].sqrt()
        h = lam[s] - lam[t]
        d = x0 if old is None or i == steps - 1 else x0 + (x0 - old) * (h / old_h) / 2
        z = ((1 - a[s]) / (1 - a[t])).sqrt() * z - a[s].sqrt() * torch.expm1(-h) * d
        old, old_h = x0, h
    return blend(tools.decode(x0), cloth, seen)


def blend(made: torch.Tensor, cloth: torch.Tensor, seen: torch.Tensor) -> torch.Tensor:
    """Keep the real cloth where it was visible, with a soft edge of a few pixels towards the inside."""
    q = seen.flatten(0, 1).float()
    soft = F.avg_pool2d(-F.max_pool2d(-q, 7, 1, 3), 7, 1, 3).unflatten(0, seen.shape[:2]) * seen
    return made * (1 - soft) + cloth * soft


def min_snr(t: torch.Tensor, a: torch.Tensor, gamma: float = 5.0) -> torch.Tensor:
    snr = a[t] / (1 - a[t])
    return torch.clamp(snr, max=gamma) / snr


class TryOn:
    """The trained model, ready to complete a garment for the website."""

    def __init__(self, src: Path) -> None:
        from safetensors.torch import load_file

        mps = torch.backends.mps.is_available()
        self.device = "cuda" if torch.cuda.is_available() else "mps" if mps else "cpu"
        self.net = TryOnDiT(json.loads((src / "config.json").read_text())["rank"])
        self.net.load_trained(load_file(src / "model.safetensors"))
        self.net.eval().to(self.device)
        self.tools, self.steps = Tools(self.device), int(os.environ.get("DIVUZE_STEPS", "20"))

    def complete(self, sides: list) -> list[tuple]:
        """sides: [front, back] as (photo, seen, outline) or None. A missing side gets the mirrored outline."""
        import numpy as np

        from .tryon_data import fill

        cloth, seen, shape = [], [], []
        for k, s in enumerate(sides):
            if s is None:
                other = sides[1 - k][2][:, ::-1]
                cloth.append(np.full((*other.shape, 3), 127.5, np.float32))
                seen.append(np.zeros_like(other))
                shape.append(other)
            else:
                cloth.append(fill(s[0], s[1]))
                seen.append(s[1])
                shape.append(s[2])
        t = lambda v: torch.from_numpy(np.stack(v).astype(np.float32))[None].to(self.device)  # noqa: E731
        c = t(cloth).permute(0, 1, 4, 2, 3) / 127.5 - 1
        side = torch.tensor([[0, 1]], device=self.device)
        x = generate(self.net, self.tools, c, t(seen)[:, :, None], t(shape)[:, :, None], side, steps=self.steps)[0]
        out = ((x.permute(0, 2, 3, 1).cpu().numpy() + 1) * 127.5).astype(np.float32)
        return [(out[k], shape[k]) for k in range(2)]


def param_count(net: nn.Module) -> tuple[int, int]:
    q = [(p.numel(), p.requires_grad) for p in net.parameters()]
    return sum(n for n, r in q if r), sum(n for n, _ in q)


assert math.gcd(PANEL, 16) == 16
