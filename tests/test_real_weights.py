"""Optional: load official DINOv2 ViT-S weights with the local backend (downloads ~85 MB each).
Run with: pytest -m network"""
import pytest
import torch

from regvit.models import load_backbone


@pytest.mark.network
@pytest.mark.parametrize("name,R", [("dinov2_vits14", 0), ("dinov2_vits14_reg", 4)])
def test_load_official_weights(name, R):
    bb = load_backbone(name, backend="local")
    o = bb(torch.randn(1, 3, 224, 224), return_attn=True)
    assert o.patches.shape == (1, 256, 384) and o.registers.shape == (1, R, 384)
    assert torch.isfinite(o.patches).all()
