"""Statistics for the 'high-norm outlier token' analysis (paper Sec. 2.1, Fig. 3-5)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def outlier_threshold(norms: np.ndarray, method: str | float = "mad", k: float = 5.0) -> float:
    """Threshold above which a token is called a high-norm outlier.
    The paper uses a fixed 150 for DINOv2 ViT-g; that number does not transfer to S/B, so by
    default we use a robust rule: median + k * MAD (computed on the model WITHOUT registers' own
    distribution). Pass a float to use a fixed threshold. ASSUMPTION, check the histograms."""
    if isinstance(method, (int, float)):
        return float(method)
    norms = np.asarray(norms, dtype=np.float64).ravel()
    med = np.median(norms)
    if method == "mad":
        mad = np.median(np.abs(norms - med)) * 1.4826
        return float(med + k * max(mad, 1e-6))
    if method == "iqr":
        q1, q3 = np.percentile(norms, [25, 75])
        return float(q3 + k * (q3 - q1))
    raise ValueError(method)


def bimodality_coefficient(x: np.ndarray) -> float:
    """Sarle's bimodality coefficient (>0.555 suggests bimodal) on log-norms."""
    x = np.log(np.asarray(x, dtype=np.float64).ravel() + 1e-6)
    n = len(x)
    if n < 4 or x.std() == 0:
        return 0.0
    from scipy.stats import kurtosis, skew
    g, k = skew(x), kurtosis(x)
    return float((g ** 2 + 1) / (k + 3 * (n - 1) ** 2 / ((n - 2) * (n - 3))))


def neighbor_cosine(patch_embed: torch.Tensor, grid: tuple[int, int]) -> torch.Tensor:
    """Mean cosine similarity of each patch embedding with its 4-neighbours (paper Fig. 5a).
    patch_embed [B, N, D] -> [B, N]."""
    B, N, D = patch_embed.shape
    h, w = grid
    x = F.normalize(patch_embed.float(), dim=-1).view(B, h, w, D)
    sims = torch.zeros(B, h, w, device=x.device)
    cnt = torch.zeros(1, h, w, device=x.device)
    for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        ys, yd = (slice(max(dy, 0), h + min(dy, 0)), slice(max(-dy, 0), h + min(-dy, 0)))
        xs, xd = (slice(max(dx, 0), w + min(dx, 0)), slice(max(-dx, 0), w + min(-dx, 0)))
        sims[:, yd, xd] += (x[:, ys, xs] * x[:, yd, xd]).sum(-1)
        cnt[:, yd, xd] += 1
    return (sims / cnt).view(B, N)


def hist_bins(x: np.ndarray, n: int = 200) -> np.ndarray:
    """Bin edges that never collapse (constant inputs happen with tiny random test models)."""
    x = np.asarray(x, dtype=np.float64)
    lo, hi = float(x.min()), float(x.max())
    if hi - lo < 1e-3 * max(1.0, abs(hi)):
        hi = lo + 1e-3 * max(1.0, abs(hi))
    return np.linspace(lo, hi, n + 1)


def per_layer_stats(layer_norms: np.ndarray, k: float = 5.0) -> list[dict]:
    """layer_norms [n_img, L, N] -> list of per-block stats."""
    out = []
    for li in range(layer_norms.shape[1]):
        ln = layer_norms[:, li].astype(np.float32)
        med = float(np.median(ln))
        t = outlier_threshold(ln, "mad", k)
        out.append({"layer": li, "median": med, "max": float(ln.max()),
                    "p99_over_median": float(np.percentile(ln, 99) / med),
                    "max_over_median": float(ln.max() / med), "outlier_frac": float((ln > t).mean())})
    return out


def pick_layer(spec, layer_stats: list[dict], start_frac: float = 0.5) -> int | None:
    """spec: None -> final normed output; int -> that block (negative from end);
    'peak' -> block with the largest max/median norm ratio among the last (1-start_frac) blocks.
    Early blocks are excluded because every model (with or without registers) shows a few large
    norms there that are not the artifact described in the paper."""
    L = len(layer_stats)
    if spec is None or spec == "final":
        return None
    if spec == "peak":
        cand = layer_stats[int(L * start_frac):]
        return max(cand, key=lambda r: r["max_over_median"])["layer"]
    return int(spec) % L
