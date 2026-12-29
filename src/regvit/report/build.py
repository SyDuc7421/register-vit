"""Aggregate every <results_dir>/<experiment>/<model>/metrics.json into
<results_dir>/report/{report.md, summary.csv, figures/*.png}.
Pairs each model with its with/without-register twin and reports the delta (reg - no reg)."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ..metrics.norms import hist_bins
from ..models.registry import MODELS
from ..utils import load_json

# (experiment, metric key, label, higher_is_better)
KEY_METRICS = [
    ("token_norms", "outlier_frac", "high-norm outlier fraction (peak block)", False),
    ("token_norms", "peak_layer", "peak block (0-based)", None),
    ("token_norms", "peak_layer_max_over_median", "max/median norm, peak block", False),
    ("token_norms", "final_normed_max_over_median", "max/median norm, final normed output", False),
    ("token_norms", "bimodality_coef", "bimodality coef. (log-norm)", False),
    ("token_norms", "nbr_cos_outlier", "nbr cos-sim of outliers", None),
    ("token_norms", "nbr_cos_normal", "nbr cos-sim of normal patches", None),
    ("token_norms", "outlier_in_background_frac", "outliers in background", None),
    ("attention_maps", "norm_entropy", "CLS-attn normalised entropy", None),
    ("attention_maps", "top1pct_mass", "CLS-attn mass on top-1% patches", False),
    ("attention_maps", "fg_mass_over_area", "CLS-attn fg mass / fg area", True),
    ("attention_maps", "outlier_mass", "CLS-attn mass on outliers", False),
    ("attention_maps", "register_mass", "CLS-attn mass on registers", None),
    ("seg_ade20k", "mIoU", "ADE20k linear seg mIoU", True),
    ("seg_voc", "mIoU", "VOC12 linear seg mIoU", True),
    ("depth_nyu", "rmse", "NYUd linear depth RMSE (m)", False),
    ("depth_nyu", "abs_rel", "NYUd abs rel", False),
    ("lost_voc07", "corloc", "LOST CorLoc VOC07", True),
    ("lost_voc12", "corloc", "LOST CorLoc VOC12", True),
    ("lost_coco20k", "corloc", "LOST CorLoc COCO20k", True),
    ("lost_voc12", "seed_on_outlier", "LOST seed on outlier token (VOC12)", False),
    ("cls_imagenet", "top1_cls", "ImageNet linear top-1 (CLS)", True),
    ("cls_imagenet", "top1_cls+avg", "ImageNet linear top-1 (CLS+avg)", True),
    ("cls_imagewoof", "top1_cls", "Imagewoof linear top-1 (CLS)", True),
    ("cls_imagewoof", "top1_cls+avg", "Imagewoof linear top-1 (CLS+avg)", True),
]


def collect(results_dir: Path) -> dict:
    res: dict = {}
    for f in sorted(results_dir.glob("*/*/metrics.json")):
        exp, model = f.parent.parent.name, f.parent.name
        res.setdefault(exp, {})[model] = load_json(f)
    return res


def _fmt(v):
    if v is None:
        return "–"
    if isinstance(v, float):
        return f"{v:.4f}" if abs(v) < 10 else f"{v:.1f}"
    return str(v)


def _pairs(models):
    seen, out = set(), []
    for m in sorted(models):
        spec = MODELS.get(m)
        base = spec.family if spec else m.replace("_reg", "")
        if base in seen:
            continue
        seen.add(base)
        out.append((base, base + "_reg"))
    return out


LEVELS = {"direct": "Trực tiếp", "trend": "Xu hướng (Δ)", "qualitative": "Định tính"}
DEFAULT_REFERENCE = Path(__file__).resolve().parents[3] / "configs" / "paper_reference.yaml"


def _num(v, scale=1.0, nd=2):
    return "–" if v is None else f"{v * scale:.{nd}f}"


def paper_table(res: dict, reference: str | Path | None) -> list[str]:
    """'Paper vs ours' table from configs/paper_reference.yaml."""
    import yaml
    ref_path = Path(reference) if reference else DEFAULT_REFERENCE
    if not ref_path.exists():
        return []
    ref = yaml.safe_load(ref_path.read_text())
    a = ref["model_family"]; b = a + "_reg"
    lines = [f"## Paper và Nhóm ({a} vs {b})", "",
             "Mức so sánh: **Trực tiếp** = cùng checkpoint và gần cùng protocol; **Xu hướng (Δ)** = chỉ so dấu và "
             "độ lớn của chênh lệch có/không registers; **Định tính** = so dạng hiện tượng.", "",
             "| mục | paper không reg | paper reg | paper Δ | checkpoint công khai (không reg / reg) | ta không reg | ta reg | ta Δ | cùng chiều? | mức so sánh | ghi chú |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in ref["rows"]:
        sc = r.get("scale", 1.0)
        nd = 3 if not r.get("scale") else 1
        pa, pb = r["paper"].get("no_reg"), r["paper"].get("reg")
        pd = (pb - pa) if pa is not None and pb is not None else None
        ours = res.get(r["experiment"], {})
        if r["id"] == "outliers_by_size":
            vals = []
            for fam in ["dinov2_vits14", "dinov2_vitb14", "dinov2_vitl14"]:
                x, y = ours.get(fam, {}).get(r["metric"]), ours.get(fam + "_reg", {}).get(r["metric"])
                if x is not None or y is not None:
                    vals.append(f"{fam.split('_')[1][:4]}: {_num(x, 1, 1)}→{_num(y, 1, 1)}")
            lines.append(f"| {r['label']} | – | – | – | – | {'; '.join(vals) or '–'} | | | | {LEVELS[r['level']]} | {r['note']} |")
            continue
        oa, ob = ours.get(a, {}).get(r["metric"]), ours.get(b, {}).get(r["metric"])
        od = (ob - oa) if oa is not None and ob is not None else None
        same = "–"
        if pd is not None and od is not None:
            same = "có" if (pd > 0) == (od > 0) or pd == 0 else "không"
        pub = r.get("public")
        pubs = f"{_num(pub.get('no_reg'), 1, nd)} / {_num(pub.get('reg'), 1, nd)} {pub.get('source', '')}" if pub else "–"
        lines.append(f"| {r['label']} | {_num(pa, 1, nd)} | {_num(pb, 1, nd)} | {_num(pd, 1, nd)} | {pubs} | "
                     f"{_num(oa, sc, nd)} | {_num(ob, sc, nd)} | {_num(od, sc, nd)} | {same} | {LEVELS[r['level']]} | {r['note']} |")
    return lines + [""]


def table1(res: dict, reference: str | Path | None) -> list[str]:
    """Paper Table 1: linear probe on CLS / one normal / one outlier patch token."""
    import yaml
    ref = yaml.safe_load((Path(reference) if reference else DEFAULT_REFERENCE).read_text())
    model, names = ref["model_family"], ("cls", "normal", "outlier")
    rows = []
    for ds, paper in ref["table1"].items():
        m = res.get(f"token_probe_{ds}", {}).get(model)
        if m:
            ours = " / ".join(f"{100 * m[f'top1_{n}']:.1f} ± {100 * m['details'][n]['std']:.1f}" for n in names)
            rows.append(f"| {ds} | {' / '.join(str(paper[n]) for n in names)} | {ours} | {m['kept_test_frac']:.0%} |")
    if not rows:
        return []
    return [f"## Table 1: linear probe trên một token ({model})", "",
            "Top-1 (%), CLS / normal / outlier. Paper dùng ViT-g, ta dùng ViT-L nên chỉ so xu hướng. ± là độ lệch chuẩn "
            "qua các lần chọn token. Chỉ tính ảnh có ít nhất một outlier.", "",
            "| dataset | paper (ViT-g) | ta | ảnh test có outlier |", "|---|---|---|---|", *rows, ""]


def build_report(results_dir: str | Path, reference: str | Path | None = None) -> Path:
    results_dir = Path(results_dir)
    out = results_dir / "report"
    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    res = collect(results_dir)
    models = sorted({m for e in res.values() for m in e})
    pairs = _pairs(models)

    lines = ["# ViT Registers reproduction report", "",
             f"Results dir: `{results_dir}`. Models: {', '.join(models) or 'none'}.", "",
             "Delta = with registers − without. Arrows show the direction the paper predicts "
             "(↑ better if higher, ↓ better if lower).", ""]
    rows_csv = []
    lines += ["## Summary", "", "| metric | " + " | ".join(f"{a} | {b} | Δ" for a, b in pairs) + " |",
              "|---|" + "---|---|---|" * len(pairs)]
    for exp, key, label, hib in KEY_METRICS:
        if exp not in res:
            continue
        arrow = {True: " ↑", False: " ↓", None: ""}[hib]
        cells = []
        for a, b in pairs:
            va, vb = res[exp].get(a, {}).get(key), res[exp].get(b, {}).get(key)
            d = vb - va if isinstance(va, (int, float)) and isinstance(vb, (int, float)) else None
            cells += [_fmt(va), _fmt(vb), _fmt(d)]
            rows_csv.append({"experiment": exp, "metric": key, "family": a, "no_reg": va, "reg": vb, "delta": d})
        lines.append(f"| {label}{arrow} | " + " | ".join(cells) + " |")
    lines.append("")

    lines += paper_table(res, reference)
    lines += table1(res, reference)
    lines += ["## Compute", "", "| experiment | model | seconds | peak GPU GB |", "|---|---|---|---|"]
    for exp in sorted(res):
        for m in sorted(res[exp]):
            meta = res[exp][m].get("_meta", {})
            lines.append(f"| {exp} | {m} | {_fmt(meta.get('seconds'))} | {_fmt(meta.get('peak_gpu_mem_gb'))} |")
    lines.append("")

    for a, b in pairs:
        lines += [f"## {a} vs {b}", ""]
        f1 = _norm_hist_pair(results_dir, a, b, figs)
        if f1:
            lines += [f"![norm histograms]({f1.relative_to(out)})", ""]
        f2 = _layer_pair(results_dir, a, b, figs)
        if f2:
            lines += [f"![per-layer outliers]({f2.relative_to(out)})", ""]
        f3 = _attn_pair(results_dir, a, b, figs)
        if f3:
            lines += [f"![attention maps]({f3.relative_to(out)})", ""]
        for exp, fig in [("lost_voc12", "lost_examples.png")]:
            for m in (a, b):
                p = results_dir / exp / m / fig
                if p.exists():
                    lines += [f"![{exp} {m}]({Path('..') / p.relative_to(results_dir)})", ""]

    if "seg_voc" in res:
        lines += ["## VOC segmentation per-class IoU", ""]
        ms = sorted(res["seg_voc"])
        classes = list(next(iter(res["seg_voc"].values()))["per_class_IoU"].keys())
        lines += ["| class | " + " | ".join(ms) + " |", "|---|" + "---|" * len(ms)]
        for c in classes:
            lines.append(f"| {c} | " + " | ".join(_fmt(res['seg_voc'][m]['per_class_IoU'].get(c)) for m in ms) + " |")
        lines.append("")

    (out / "report.md").write_text("\n".join(lines))
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["experiment", "metric", "family", "no_reg", "reg", "delta"])
        w.writeheader(); w.writerows(rows_csv)
    return out / "report.md"


def _load(results_dir, exp, model, fname):
    p = results_dir / exp / model / fname
    return np.load(p) if p.exists() else None


def _norm_hist_pair(results_dir, a, b, figs):
    da, db = _load(results_dir, "token_norms", a, "norms.npz"), _load(results_dir, "token_norms", b, "norms.npz")
    if da is None and db is None:
        return None
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for d, m, c in [(da, a, "#C44E52"), (db, b, "#4C72B0")]:
        if d is not None:
            v = d["final"].astype(np.float32).ravel()
            ax.hist(v, bins=hist_bins(v), log=True, histtype="step", lw=1.5, color=c, label=m)
    ax.set_xlabel("final-layer patch token norm"); ax.set_ylabel("count (log)"); ax.legend()
    ax.set_title("Token norm distribution (paper Fig. 3 / 7)")
    fig.tight_layout(); p = figs / f"norm_hist_{a}.png"; fig.savefig(p, dpi=150); plt.close(fig)
    return p


def _layer_pair(results_dir, a, b, figs):
    ma = load_json(results_dir / "token_norms" / a / "metrics.json") if (results_dir / "token_norms" / a / "metrics.json").exists() else None
    mb = load_json(results_dir / "token_norms" / b / "metrics.json") if (results_dir / "token_norms" / b / "metrics.json").exists() else None
    if not (ma and "per_layer" in ma) and not (mb and "per_layer" in mb):
        return None
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    for m, name, c in [(ma, a, "#C44E52"), (mb, b, "#4C72B0")]:
        if m and "per_layer" in m:
            pl = m["per_layer"]
            axes[0].plot([x["layer"] for x in pl], [x["outlier_frac"] for x in pl], "o-", color=c, label=name)
            axes[1].plot([x["layer"] for x in pl], [x.get("max_over_median", np.nan) for x in pl], "o-", color=c, label=name)
    axes[0].set_xlabel("block"); axes[0].set_ylabel("outlier fraction (per-layer MAD thr)"); axes[0].legend()
    axes[1].set_xlabel("block"); axes[1].set_ylabel("max / median patch norm"); axes[1].legend()
    fig.suptitle("Where high-norm tokens appear, raw residual stream (paper Fig. 4a)")
    fig.tight_layout(); p = figs / f"layers_{a}.png"; fig.savefig(p, dpi=150); plt.close(fig)
    return p


def _attn_pair(results_dir, a, b, figs, n=6):
    da, db = _load(results_dir, "attention_maps", a, "attn_vis.npz"), _load(results_dir, "attention_maps", b, "attn_vis.npz")
    if da is None or db is None:
        return None
    n = min(n, len(da["ids"]), len(db["ids"]))
    fig, axes = plt.subplots(3, n, figsize=(2 * n, 6.2))
    axes = np.array(axes).reshape(3, n)
    for i in range(n):
        axes[0, i].imshow(da["images"][i]); axes[1, i].imshow(da["maps"][i].astype(np.float32), cmap="inferno")
        axes[2, i].imshow(db["maps"][i].astype(np.float32), cmap="inferno")
        for r in range(3):
            axes[r, i].axis("off")
    axes[1, 0].set_title(a, fontsize=8, loc="left"); axes[2, 0].set_title(b, fontsize=8, loc="left")
    fig.suptitle("Last-layer CLS attention (paper Fig. 1)"); fig.tight_layout()
    p = figs / f"attn_{a}.png"; fig.savefig(p, dpi=120); plt.close(fig)
    return p
