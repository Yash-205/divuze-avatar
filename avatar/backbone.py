"""The shared base: a pretrained DINOv2 vision transformer, frozen, with optional LoRA add-ons."""

from __future__ import annotations

import math

import torch
from torch import nn

DINO = ("facebook/dinov2-small", "ed25f3a31f01632728cabb09d1542f84ab7b0056")
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
TAPS = (3, 6, 9, 12)


class LoRALinear(nn.Module):
    """y = Wx + (alpha / r) * B(A(x)). W stays frozen; B starts at zero, so training starts from DINOv2."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float = 16.0) -> None:
        super().__init__()
        self.base, self.scale = base, alpha / rank
        self.a = nn.Parameter(torch.empty(rank, base.in_features))
        self.b = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (x @ self.a.t().to(x.dtype) @ self.b.t().to(x.dtype)) * self.scale


def add_lora(net: nn.Module, rank: int, names: tuple[str, ...]) -> int:
    """Wrap the named linear layers. Raises if none matches, so a renamed library layer is noticed."""
    n = 0
    for parent in list(net.modules()):
        for key, child in list(parent.named_children()):
            if key in names and isinstance(child, nn.Linear):
                setattr(parent, key, LoRALinear(child, rank))
                n += 1
    if n == 0:
        raise RuntimeError(f"no layers named {names} found")
    return n


class Base(nn.Module):
    """Image (B, 3, H, W) in 0..1 -> patch features from four depths (B, 4 * dim, H/14, W/14)."""

    def __init__(self, rank: int = 0, pretrained: bool = True) -> None:
        super().__init__()
        from transformers import AutoConfig, AutoModel

        if pretrained:
            self.vit = AutoModel.from_pretrained(DINO[0], revision=DINO[1])
        else:
            self.vit = AutoModel.from_config(AutoConfig.from_pretrained(DINO[0], revision=DINO[1]))
        self.vit.requires_grad_(False)
        self.dim, self.rank = self.vit.config.hidden_size, rank
        if rank:
            add_lora(self.vit, rank, ("query", "value", "q_proj", "v_proj"))
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2] // 14, x.shape[-1] // 14
        with torch.set_grad_enabled(torch.is_grad_enabled() and self.rank > 0):
            hs = self.vit((x - self.mean) / self.std, output_hidden_states=True).hidden_states
            out = torch.cat([self.vit.layernorm(hs[i])[:, 1:] for i in TAPS], -1)
        return out.transpose(1, 2).reshape(len(x), -1, h, w)
