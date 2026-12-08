# regvit: tái lập "Vision Transformers Need Registers" trên 1 GPU T4

Tái lập một phần paper Darcet et al., ICLR 2024 ([arXiv 2309.16588](https://arxiv.org/abs/2309.16588))
chỉ bằng **inference + probe tuyến tính** trên các checkpoint DINOv2 chính thức có và không có registers.
Mọi logic nằm trong package `regvit`; notebook Colab chỉ gọi script.

## Cấu trúc

```
configs/
  base.yaml                 # mặc định chung (seed, device, amp, batch, đường dẫn)
  experiments/*.yaml        # 1 file / thực nghiệm, kế thừa base.yaml
  plans/*.yaml              # danh sách (thực nghiệm x model) để chạy hàng loạt
src/regvit/
  config.py                 # YAML + kế thừa + override --set a.b=c
  models/                   # registry model, wrapper Backbone (token theo layer, attention, q/k/v)
    vit.py                  # ViT tương thích tên tham số DINOv2 (backend local + model tí hon cho test)
  data/                     # VOC seg, VOC boxes, ImageFolder, dữ liệu giả cho test
  metrics/                  # mIoU, CorLoc, thống kê norm
  experiments/              # 5 thực nghiệm, mỗi file có run(cfg, backbone, out_dir, device) -> metrics
  report/build.py           # gom metrics.json -> report.md, summary.csv, hình so sánh
  runner.py                 # chạy 1 job / cả plan, bỏ qua job đã xong (resume được)
scripts/                    # run.py, run_plan.py, make_report.py, download_data.py, make_fake_data.py
tests/                      # unit + smoke end-to-end trên CPU (model ngẫu nhiên tí hon, dữ liệu giả)
notebooks/colab_runner.ipynb
```

Mỗi lần chạy tạo `results/<experiment>/<model>/` gồm `config.yaml` (config đã merge), `env.json`
(phiên bản, GPU, git commit), `metrics.json` (kèm thời gian chạy và VRAM đỉnh), `run.log` và hình.

## Model (baseline vs phương pháp)

| tên | registers | ghi chú |
|---|---|---|
| `dinov2_vits14` / `dinov2_vits14_reg` | 0 / 4 | cặp chính |
| `dinov2_vitb14` / `dinov2_vitb14_reg` | 0 / 4 | cặp chính |
| `dinov2_vitl14` / `dinov2_vitl14_reg` | 0 / 4 | tuỳ chọn (`plans/t4_large.yaml`) |
| `tiny_vit` / `tiny_vit_reg` | 0 / 4 | trọng số ngẫu nhiên, chỉ để test |

Backend: `hub` (code chính thức qua `torch.hub`), `local` (ViT của repo này + trọng số chính thức từ
dl.fbaipublicfiles.com, dùng khi GitHub/torch.hub lỗi), `auto` (hub, lỗi thì local). Đã kiểm tra
`local` nạp strict được trọng số `vits14` và `vits14_reg4`.

## Thực nghiệm

| tên | paper | dữ liệu | đo gì |
|---|---|---|---|
| `token_norms` | Sec 2.1-2.2, Fig 3, 4a, 5a | VOC12 val | histogram norm patch token, tỉ lệ outlier, outlier theo layer, cos-sim với 4 patch lân cận, outlier nằm ở nền hay vật |
| `attention_maps` | Fig 1, 9 | VOC12 val | bản đồ attention CLS ở layer cuối + entropy, khối lượng attention trên top-1%, trên vật, trên outlier, trên registers |
| `seg_probe` | Table 2 (thay ADE20k bằng VOC) | VOC12 train/val | mIoU probe tuyến tính trên patch token |
| `lost` | Table 3 | VOC12 trainval | CorLoc của LOST |
| `cls_probe` | Table 2 (ImageNet) | Imagenette / ImageNet-100 | top-1 probe tuyến tính trên CLS và CLS+avg |

## Cách chạy

```bash
pip install -e ".[dev]"
pytest -q -m "not network"                      # ~5 s trên CPU
python scripts/download_data.py voc2012 imagenette
python scripts/run_plan.py configs/plans/quick.yaml      # kiểm tra nhanh trên GPU
python scripts/run_plan.py configs/plans/t4_main.yaml    # plan chính, resume được
python scripts/run.py configs/experiments/lost.yaml --models dinov2_vits14_reg --set experiment.features=v
python scripts/make_report.py results
```

Trên Colab: mở `notebooks/colab_runner.ipynb`.

## Giả định cần biết (chưa khớp 100% paper)

1. **Kích thước model.** Paper (Fig 4b) cho thấy token norm cao xuất hiện chủ yếu từ ViT-L trở lên.
   ViT-S/B của DINOv2 là bản distill từ ViT-g nên vẫn có thể có artifact, nhưng có thể yếu hơn.
   Nếu S/B không thấy rõ, chạy thêm `plans/t4_large.yaml`.
2. **Đo norm ở đâu.** Paper nói đo "ở output của model". Với checkpoint DINOv2 S/B/L, LayerNorm cuối nén
   norm lại (max/median chỉ ~1.2 cả khi có lẫn không có registers), nên outlier gần như không thấy ở
   `x_norm_patchtokens`. Trong residual stream (trước LayerNorm cuối) ở các block cuối thì rất rõ:
   ViT-B block 8 max/median ≈ 51 lần, có registers còn ≈ 1.7. Vì vậy mặc định `norm_layer: peak`
   (block có tỉ lệ max/median lớn nhất trong nửa sau). Đặt `norm_layer: null` để đo ở output đã norm.
3. **Ngưỡng outlier.** Paper dùng ngưỡng cố định 150 cho ViT-g. Ở đây mặc định là `median + 5*MAD` của
   chính model đó (`experiment.threshold`, có thể đặt số cố định). Xem histogram trước khi kết luận.
4. **Segmentation.** Resize vuông 448, head BN + conv 1x1, đánh giá ở 448 chứ không ở độ phân giải gốc
   với sliding window như DINOv2. Paper báo ADE20k/NYUd, ở đây dùng VOC12 cho vừa T4.
5. **LOST.** Ảnh resize cạnh dài 448 (LOST gốc dùng độ phân giải gốc). Feature mặc định là key của layer cuối;
   đổi bằng `experiment.features=q|v|tokens`. Paper nói đã "thêm bias vào gram matrix" cho DINOv2 nhưng
   không ghi giá trị. Với key thô của DINOv2 thì gram > 0 ở mọi chỗ và LOST trả về box cả ảnh, nên
   `gram_bias` mặc định là `center` và cùng lúc tính CorLoc cho `none, mean, cos_mean, cos_center`.
   **Chưa tái lập được** con số LOST của paper (paper: ViT-L, VOC12 40.2 → 60.0); chạy thử ViT-S/B trên
   300 ảnh chỉ được ~0.29-0.35 và registers chưa giúp rõ. Đây là việc cần làm tiếp.
6. **Probe phân loại.** Chọn learning rate trên tập val (không có tập held-out riêng). Mặc định Imagewoof
   (10 giống chó) vì Imagenette bão hoà ~99% với ViT-S. Không so trực tiếp được với ImageNet-1k.
7. **Không có ablation số lượng registers**: chỉ có checkpoint 0 và 4 registers.
8. Ước lượng thời gian trong `plans/*.yaml` là phỏng đoán; thời gian thật nằm ở `_meta.seconds` của mỗi run.

## Kết quả chạy thử trên CPU (sanity check, KHÔNG phải kết quả chính thức)

Trọng số DINOv2 thật, VOC2012 thật, lấy mẫu nhỏ: 48 ảnh val cho norm/attention, 300 ảnh cho LOST,
seg probe 300 train / 150 val ở 224px, 15 epoch. Thư mục `sample_results_cpu/` chứa report đầy đủ.

| chỉ số | ViT-S | ViT-S+reg | ViT-B | ViT-B+reg |
|---|---|---|---|---|
| max/median norm, block đỉnh | 4.2 | 2.0 | 50.9 | 1.7 |
| tỉ lệ outlier (block đỉnh) | 1.1% | 0.2% | 1.4% | 0.06% |
| outlier nằm ở nền | 92% | 77% | 93% | 60% |
| attention CLS trên outlier | 1.4% | 0.3% | 27% | 0.1% |
| attention trên vật / diện tích vật | 4.0 | 4.4 | 2.7 | 3.9 |
| seg mIoU (nhỏ, 224px) | 0.628 | 0.636 | 0.651 | 0.635 |
| LOST CorLoc (`center`) | 0.31 | 0.34 | 0.35 | 0.29 |

Hiện tượng của paper thấy rõ ở ViT-B (và ViT-L: block 19 max/median ≈ 29 lần, có registers ≈ 1.4),
yếu ở ViT-S, khớp với Fig 4b của paper.
