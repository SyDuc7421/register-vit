# ViT Registers reproduction report

Results dir: `results_cpu`. Models: dinov2_vitb14, dinov2_vitb14_reg, dinov2_vitl14, dinov2_vitl14_reg, dinov2_vits14, dinov2_vits14_reg.

Delta = with registers − without. Arrows show the direction the paper predicts (↑ better if higher, ↓ better if lower).

## Summary

| metric | dinov2_vitb14 | dinov2_vitb14_reg | Δ | dinov2_vitl14 | dinov2_vitl14_reg | Δ | dinov2_vits14 | dinov2_vits14_reg | Δ |
|---|---|---|---|---|---|---|---|---|---|
| high-norm outlier fraction (peak block) ↓ | 0.0140 | 0.0006 | -0.0134 | – | – | – | 0.0106 | 0.0017 | -0.0089 |
| peak block (0-based) | 8 | 10 | 2 | – | – | – | 10 | 10 | 0 |
| max/median norm, peak block ↓ | 50.9 | 1.7372 | -49.2 | – | – | – | 4.1514 | 1.9641 | -2.1873 |
| max/median norm, final normed output ↓ | 1.2023 | 1.2211 | 0.0188 | – | – | – | 1.1968 | 1.2821 | 0.0853 |
| bimodality coef. (log-norm) ↓ | 0.8108 | 0.3295 | -0.4813 | – | – | – | 0.4494 | 0.3531 | -0.0963 |
| nbr cos-sim of outliers | 0.8494 | 0.7470 | -0.1024 | – | – | – | 0.8794 | 0.7856 | -0.0938 |
| nbr cos-sim of normal patches | 0.6447 | 0.6557 | 0.0111 | – | – | – | 0.6474 | 0.6893 | 0.0419 |
| outliers in background | 0.9319 | 0.6000 | -0.3319 | – | – | – | 0.9173 | 0.7711 | -0.1462 |
| CLS-attn normalised entropy | 0.7519 | 0.8373 | 0.0854 | – | – | – | 0.8330 | 0.8117 | -0.0213 |
| CLS-attn mass on top-1% patches ↓ | 0.3440 | 0.1597 | -0.1843 | – | – | – | 0.1562 | 0.1688 | 0.0126 |
| CLS-attn fg mass / fg area ↑ | 2.7276 | 3.8920 | 1.1644 | – | – | – | 4.0493 | 4.4142 | 0.3649 |
| CLS-attn mass on outliers ↓ | 0.2715 | 0.0012 | -0.2703 | – | – | – | 0.0142 | 0.0032 | -0.0109 |
| CLS-attn mass on registers | 0.0000 | 0.2435 | 0.2435 | – | – | – | 0.0000 | 0.1303 | 0.1303 |
| VOC12 linear seg mIoU ↑ | 0.6511 | 0.6345 | -0.0166 | – | – | – | 0.6280 | 0.6357 | 0.0077 |
| LOST CorLoc ↑ | 0.3467 | 0.2933 | -0.0533 | 0.2867 | 0.5867 | 0.3000 | 0.3100 | 0.3367 | 0.0267 |
| LOST seed on outlier token ↓ | – | – | – | 0.2467 | 0.0000 | -0.2467 | – | – | – |
| linear top-1 (CLS) ↑ | 0.9275 | 0.9275 | 0.0000 | – | – | – | 0.9125 | 0.9275 | 0.0150 |
| linear top-1 (CLS+avg) ↑ | 0.9325 | 0.9175 | -0.0150 | – | – | – | 0.9075 | 0.9225 | 0.0150 |

## Compute

| experiment | model | seconds | peak GPU GB |
|---|---|---|---|
| attention_maps | dinov2_vitb14 | 23.1 | – |
| attention_maps | dinov2_vitb14_reg | 24.9 | – |
| attention_maps | dinov2_vits14 | 8.3000 | – |
| attention_maps | dinov2_vits14_reg | 8.4000 | – |
| cls_probe | dinov2_vitb14 | 97.4 | – |
| cls_probe | dinov2_vitb14_reg | 95.6 | – |
| cls_probe | dinov2_vits14 | 30.8 | – |
| cls_probe | dinov2_vits14_reg | 30.9 | – |
| lost | dinov2_vitb14 | 100.1 | – |
| lost | dinov2_vitb14_reg | 98.7 | – |
| lost | dinov2_vitl14 | 160.6 | – |
| lost | dinov2_vitl14_reg | 165.4 | – |
| lost | dinov2_vits14 | 39.9 | – |
| lost | dinov2_vits14_reg | 35.7 | – |
| seg_probe | dinov2_vitb14 | 70.9 | – |
| seg_probe | dinov2_vitb14_reg | 75.0 | – |
| seg_probe | dinov2_vits14 | 44.9 | – |
| seg_probe | dinov2_vits14_reg | 42.4 | – |
| token_norms | dinov2_vitb14 | 23.4 | – |
| token_norms | dinov2_vitb14_reg | 23.6 | – |
| token_norms | dinov2_vits14 | 8.5000 | – |
| token_norms | dinov2_vits14_reg | 8.3000 | – |

## dinov2_vitb14 vs dinov2_vitb14_reg

![norm histograms](figures/norm_hist_dinov2_vitb14.png)

![per-layer outliers](figures/layers_dinov2_vitb14.png)

![attention maps](figures/attn_dinov2_vitb14.png)

![lost dinov2_vitb14](../lost/dinov2_vitb14/lost_examples.png)

![lost dinov2_vitb14_reg](../lost/dinov2_vitb14_reg/lost_examples.png)

## dinov2_vitl14 vs dinov2_vitl14_reg

![lost dinov2_vitl14](../lost/dinov2_vitl14/lost_examples.png)

![lost dinov2_vitl14_reg](../lost/dinov2_vitl14_reg/lost_examples.png)

## dinov2_vits14 vs dinov2_vits14_reg

![norm histograms](figures/norm_hist_dinov2_vits14.png)

![per-layer outliers](figures/layers_dinov2_vits14.png)

![attention maps](figures/attn_dinov2_vits14.png)

![lost dinov2_vits14](../lost/dinov2_vits14/lost_examples.png)

![lost dinov2_vits14_reg](../lost/dinov2_vits14_reg/lost_examples.png)

## Segmentation per-class IoU

| class | dinov2_vitb14 | dinov2_vitb14_reg | dinov2_vits14 | dinov2_vits14_reg |
|---|---|---|---|---|
| background | 0.8994 | 0.8932 | 0.8938 | 0.8851 |
| aeroplane | 0.5537 | 0.6609 | 0.5888 | 0.5839 |
| bicycle | 0.3443 | 0.2537 | 0.3726 | 0.3354 |
| bird | 0.7016 | 0.7767 | 0.7849 | 0.7407 |
| boat | 0.7182 | 0.5821 | 0.6101 | 0.6642 |
| bottle | 0.7308 | 0.7431 | 0.7023 | 0.7820 |
| bus | 0.7789 | 0.8153 | 0.8109 | 0.7909 |
| car | 0.7445 | 0.7244 | 0.7539 | 0.7818 |
| cat | 0.8221 | 0.8029 | 0.6938 | 0.7893 |
| chair | 0.3589 | 0.2973 | 0.2327 | 0.2521 |
| cow | 0.7467 | 0.7132 | 0.7674 | 0.7462 |
| diningtable | 0.5374 | 0.4877 | 0.5752 | 0.3798 |
| dog | 0.6277 | 0.6187 | 0.5654 | 0.6696 |
| horse | 0.6842 | 0.6470 | 0.5904 | 0.6227 |
| motorbike | 0.7998 | 0.7812 | 0.6866 | 0.6905 |
| person | 0.7487 | 0.7540 | 0.7670 | 0.7668 |
| pottedplant | 0.0900 | 0.0850 | 0.2861 | 0.3640 |
| sheep | 0.7313 | 0.6825 | 0.6840 | 0.6718 |
| sofa | 0.7049 | 0.6972 | 0.6311 | 0.6350 |
| train | 0.7431 | 0.7280 | 0.6655 | 0.6232 |
| tvmonitor | 0.6073 | 0.5799 | 0.5255 | 0.5757 |
