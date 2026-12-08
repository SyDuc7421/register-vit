"""Model zoo. Only DINOv2 ships official with/without-register pairs (see README)."""
from __future__ import annotations

from dataclasses import dataclass

_FB = "https://dl.fbaipublicfiles.com/dinov2"


@dataclass(frozen=True)
class ModelSpec:
    name: str
    hub_name: str | None       # torch.hub entry in facebookresearch/dinov2
    weights_url: str | None    # for the `local` backend
    embed_dim: int
    depth: int
    num_heads: int
    num_registers: int
    patch_size: int = 14
    pair: str | None = None    # name of the matching model with/without registers

    @property
    def family(self) -> str:
        return self.name.replace("_reg", "")


def _dinov2(arch: str, dim: int, depth: int, heads: int, reg: bool) -> ModelSpec:
    name = f"dinov2_{arch}14" + ("_reg" if reg else "")
    w = f"{_FB}/dinov2_{arch}14/dinov2_{arch}14" + ("_reg4" if reg else "") + "_pretrain.pth"
    pair = f"dinov2_{arch}14" + ("" if reg else "_reg")
    return ModelSpec(name, name, w, dim, depth, heads, 4 if reg else 0, 14, pair)


MODELS: dict[str, ModelSpec] = {}
for _arch, _dim, _depth, _heads in [("vits", 384, 12, 6), ("vitb", 768, 12, 12), ("vitl", 1024, 24, 16)]:
    for _reg in (False, True):
        s = _dinov2(_arch, _dim, _depth, _heads, _reg)
        MODELS[s.name] = s

# Tiny random models for CPU smoke tests (same code path as the real ones).
MODELS["tiny_vit"] = ModelSpec("tiny_vit", None, None, 32, 2, 2, 0, 14, "tiny_vit_reg")
MODELS["tiny_vit_reg"] = ModelSpec("tiny_vit_reg", None, None, 32, 2, 2, 4, 14, "tiny_vit")


def get_spec(name: str) -> ModelSpec:
    if name not in MODELS:
        raise KeyError(f"Unknown model {name!r}. Known: {sorted(MODELS)}")
    return MODELS[name]
