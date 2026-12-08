"""Uniform frozen-backbone wrapper used by every experiment.

`Backbone(x)` returns a `BackboneOutput` with:
  cls       [B, D]          final (normed) CLS token
  registers [B, R, D]       final (normed) register tokens (R may be 0)
  patches   [B, N, D]       final (normed) patch tokens, N = gh * gw
  layers    {i: [B, T, D]}  raw residual stream after block i (pre-norm), only for requested layers
  attn      [B, H, T, T]    softmax attention of the LAST block (if requested)
  q, k, v   [B, H, T, d]    last-block queries/keys/values (if requested)
  patch_embed [B, N, D]     output of the patch embedding (before pos-embed), if requested
  grid      (gh, gw)
Token order inside T is [CLS, registers, patches] for both hub and local models.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import torch
import torch.nn as nn

from .registry import ModelSpec, get_spec
from .vit import VisionTransformer

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class BackboneOutput:
    cls: torch.Tensor
    registers: torch.Tensor
    patches: torch.Tensor
    grid: tuple[int, int]
    num_registers: int
    layers: dict[int, torch.Tensor] = field(default_factory=dict)
    attn: torch.Tensor | None = None
    q: torch.Tensor | None = None
    k: torch.Tensor | None = None
    v: torch.Tensor | None = None
    patch_embed: torch.Tensor | None = None

    @property
    def n_prefix(self) -> int:
        return 1 + self.num_registers


def _flat_blocks(model) -> list[nn.Module]:
    if getattr(model, "chunked_blocks", False):
        return [b for chunk in model.blocks for b in chunk if not isinstance(b, nn.Identity)]
    return list(model.blocks)


class Backbone(nn.Module):
    def __init__(self, model: nn.Module, spec: ModelSpec):
        super().__init__()
        self.model = model.eval()
        self.spec = spec
        self.blocks = _flat_blocks(model)
        self.num_registers = int(getattr(model, "num_register_tokens", 0) or 0)
        self.patch_size = spec.patch_size
        self.embed_dim = spec.embed_dim
        self.depth = len(self.blocks)
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def forward(self, x: torch.Tensor, layers: Iterable[int] | str | None = None,
                return_attn: bool = False, return_qkv: bool = False,
                return_patch_embed: bool = False) -> BackboneOutput:
        B, _, H, W = x.shape
        p = self.patch_size
        assert H % p == 0 and W % p == 0, f"image size {(H, W)} must be a multiple of {p}"
        if layers == "all":
            layers = range(self.depth)
        wanted = set(layers or [])

        captured: dict[str, torch.Tensor] = {}
        handles = []
        if return_attn or return_qkv:
            handles.append(self.blocks[-1].attn.register_forward_pre_hook(
                lambda m, inp: captured.__setitem__("attn_in", inp[0])))
        if return_patch_embed:
            handles.append(self.model.patch_embed.register_forward_hook(
                lambda m, inp, out: captured.__setitem__("pe", out)))
        try:
            t = self.model.prepare_tokens_with_masks(x)
            out_layers = {}
            for i, blk in enumerate(self.blocks):
                t = blk(t)
                if i in wanted:
                    out_layers[i] = t
            normed = self.model.norm(t)
        finally:
            for h in handles:
                h.remove()

        R = self.num_registers
        out = BackboneOutput(cls=normed[:, 0], registers=normed[:, 1:1 + R], patches=normed[:, 1 + R:],
                             grid=(H // p, W // p), num_registers=R, layers=out_layers)
        if "attn_in" in captured:
            attn_mod = self.blocks[-1].attn
            xin = captured["attn_in"]
            Bq, N, C = xin.shape
            nh = attn_mod.num_heads
            qkv = attn_mod.qkv(xin).reshape(Bq, N, 3, nh, C // nh).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]
            if return_attn:
                a = (q.float() * attn_mod.scale) @ k.float().transpose(-2, -1)
                out.attn = a.softmax(dim=-1)
            if return_qkv:
                out.q, out.k, out.v = q, k, v
        if "pe" in captured:
            out.patch_embed = captured["pe"]
        return out


def _load_hub(spec: ModelSpec, repo: str) -> nn.Module:
    return torch.hub.load(repo, spec.hub_name, pretrained=True)


def _load_local(spec: ModelSpec) -> nn.Module:
    reg = spec.num_registers > 0
    model = VisionTransformer(img_size=518, patch_size=spec.patch_size, embed_dim=spec.embed_dim,
                              depth=spec.depth, num_heads=spec.num_heads,
                              num_register_tokens=spec.num_registers,
                              interpolate_offset=0.0 if reg else 0.1, interpolate_antialias=reg)
    if spec.weights_url is None:
        return model.init_random(seed=0)
    sd = torch.hub.load_state_dict_from_url(spec.weights_url, map_location="cpu", progress=True)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    missing = [k for k in missing if k != "mask_token"]
    if missing or unexpected:
        raise RuntimeError(f"State dict mismatch for {spec.name}: missing={missing} unexpected={unexpected}")
    return model


def _load_tiny(spec: ModelSpec, img_size: int = 224) -> nn.Module:
    return VisionTransformer(img_size=img_size, patch_size=spec.patch_size, embed_dim=spec.embed_dim,
                             depth=spec.depth, num_heads=spec.num_heads,
                             num_register_tokens=spec.num_registers).init_random(seed=0)


def load_backbone(name: str, backend: str = "hub", device: str | torch.device = "cpu",
                  hub_repo: str = "facebookresearch/dinov2") -> Backbone:
    """backend: 'hub' (official torch.hub code, default), 'local' (our re-implementation +
    official weights), or 'auto' (hub, falling back to local)."""
    spec = get_spec(name)
    if spec.weights_url is None and spec.hub_name is None:
        model = _load_tiny(spec)
    elif backend == "hub":
        model = _load_hub(spec, hub_repo)
    elif backend == "local":
        model = _load_local(spec)
    elif backend == "auto":
        try:
            model = _load_hub(spec, hub_repo)
        except Exception as e:  # pragma: no cover - network dependent
            import logging
            logging.getLogger("regvit").warning("torch.hub failed (%s); using local backend", e)
            model = _load_local(spec)
    else:
        raise ValueError(f"unknown backend {backend!r}")
    return Backbone(model, spec).to(device)
