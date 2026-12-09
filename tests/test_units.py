import numpy as np
import torch

from regvit.config import apply_overrides, load_config
from regvit.metrics.detection import box_iou, corloc_hit
from regvit.metrics.norms import neighbor_cosine, outlier_threshold
from regvit.metrics.segmentation import ConfusionMatrix
from regvit.experiments.lost import gram, lost_box
from regvit.models import load_backbone


def test_config_inherit_and_override():
    cfg = load_config("configs/experiments/token_norms.yaml", ["data.max_images=5", "run.amp=false"])
    assert cfg["experiment"]["name"] == "token_norms"
    assert cfg["run"]["seed"] == 0 and cfg["run"]["amp"] is False
    assert cfg["data"]["max_images"] == 5 and cfg["data"]["root"] == "data/voc"


def test_backbone_token_layout():
    x = torch.randn(2, 3, 56, 84)
    for name, R in [("tiny_vit", 0), ("tiny_vit_reg", 4)]:
        bb = load_backbone(name)
        o = bb(x, layers="all", return_attn=True, return_qkv=True, return_patch_embed=True)
        assert o.grid == (4, 6) and o.patches.shape == (2, 24, 32)
        assert o.registers.shape == (2, R, 32) and o.n_prefix == 1 + R
        T = 1 + R + 24
        assert o.attn.shape == (2, 2, T, T)
        assert torch.allclose(o.attn.sum(-1), torch.ones(2, 2, T), atol=1e-4)
        assert o.k.shape == (2, 2, T, 16) and len(o.layers) == 2
        assert o.patch_embed.shape == (2, 24, 32)
        # last layer raw tokens -> final norm reproduces outputs
        assert torch.allclose(bb.model.norm(o.layers[1])[:, 1 + R:], o.patches, atol=1e-5)


def test_metrics():
    cm = ConfusionMatrix(3)
    cm.update(torch.tensor([0, 1, 2, 2]), torch.tensor([0, 1, 2, 255]))
    assert abs(cm.compute()["mIoU"] - 1.0) < 1e-6
    assert box_iou([[0, 0, 10, 10]], [[0, 0, 10, 10], [5, 5, 15, 15]]).round(3).tolist() == [[1.0, 0.143]]
    assert corloc_hit([0, 0, 10, 10], np.array([[1, 1, 10, 10]]))
    assert not corloc_hit([0, 0, 10, 10], np.zeros((0, 4)))
    norms = np.r_[np.full(1000, 10.0) + np.random.default_rng(0).normal(0, 1, 1000), [100, 120]]
    thr = outlier_threshold(norms)
    assert 12 < thr < 100 and (norms > thr).sum() == 2
    pe = torch.ones(1, 6, 4)
    assert torch.allclose(neighbor_cosine(pe, (2, 3)), torch.ones(1, 6))


def test_lost_finds_planted_object():
    # background patches all share one direction, object patches another -> LOST seeds on the object
    h = w = 8
    f = torch.zeros(h * w, 4)
    f[:, 0] = 1.0
    obj = [(y, x) for y in range(2, 5) for x in range(3, 6)]
    for y, x in obj:
        f[y * w + x] = torch.tensor([0.0, 1.0, 0, 0])
    box, seed, _ = lost_box(f, (h, w), patch=14, k_patches=9)
    assert box.tolist() == [3 * 14, 2 * 14, 6 * 14, 5 * 14]


def test_lost_center_bias_with_shared_component():
    # every patch shares a big common vector (like DINOv2 keys): plain gram is >0 everywhere,
    # centring recovers the planted object
    h = w = 8
    f = torch.zeros(h * w, 4)
    f[:, 0] = 1.0
    obj = [(y, x) for y in range(2, 5) for x in range(3, 6)]
    for y, x in obj:
        f[y * w + x, 1] = 1.0
    f[:, 3] = 10.0
    box, _, _ = lost_box(f, (h, w), patch=14, k_patches=9, gram_bias="center")
    assert lost_box(f, (h, w), patch=14, k_patches=9, gram_bias="q0.5")[0].tolist() == box.tolist()
    assert box.tolist() == [3 * 14, 2 * 14, 6 * 14, 5 * 14]


def test_lost_gram_stays_float32_inside_autocast():
    # experiments run inside autocast, where f @ f.t() drops to half precision and
    # torch.quantile then fails on CUDA
    f = torch.randn(16, 8)
    with torch.autocast("cpu"):
        assert gram(f, "q0.3").dtype == torch.float32
