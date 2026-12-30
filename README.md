# regvit: tái lập "Vision Transformers Need Registers" trên 1 GPU T4

Tái lập một phần paper Darcet et al., ICLR 2024 ([arXiv 2309.16588](https://arxiv.org/abs/2309.16588))
chỉ bằng **inference + probe tuyến tính** trên các checkpoint DINOv2 chính thức có và không có registers.
Mọi logic nằm trong package `regvit`; notebook Colab chỉ gọi script.

## Cấu trúc

```
configs/
  base.yaml                 # mặc định chung (seed, device, amp, batch, đường dẫn)
  experiments/*.yaml        # 1 file / thực nghiệm, kế thừa base.yaml
  plans/*.yaml              # danh sách (thực nghiệm x model): paper_vitl, table1, quick, voc_small_models, smoke
  paper_reference.yaml      # số của paper + checkpoint công khai cho bảng đối chiếu
src/regvit/
  config.py                 # YAML + kế thừa + override --set a.b=c
  models/                   # registry model, wrapper Backbone (token theo layer, attention, q/k/v)
    vit.py                  # ViT tương thích tên tham số DINOv2 (backend local + model tí hon cho test)
  data/                     # VOC, ADE20k, NYUd, COCO20k, ImageNet (HF stream), ImageFolder, dữ liệu giả
  metrics/                  # mIoU, RMSE/δ, CorLoc, thống kê norm
  experiments/              # token_norms, attention_maps, seg_probe, depth_probe, lost, cls_probe, token_probe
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
| `dinov2_vitl14` / `dinov2_vitl14_reg` | 0 / 4 | **cặp chính để đối chiếu paper** (paper dùng ViT-L) |
| `dinov2_vits14` / `dinov2_vits14_reg` | 0 / 4 | so theo kích thước model |
| `dinov2_vitb14` / `dinov2_vitb14_reg` | 0 / 4 | so theo kích thước model |
| `tiny_vit` / `tiny_vit_reg` | 0 / 4 | trọng số ngẫu nhiên, chỉ để test |

Backend: `hub` (code chính thức qua `torch.hub`), `local` (ViT của repo này + trọng số chính thức từ
dl.fbaipublicfiles.com, dùng khi GitHub/torch.hub lỗi), `auto` (hub, lỗi thì local).

**Lưu ý quan trọng khi đối chiếu số:** paper (Sec 3.1) tự train DINOv2 ViT-L trên ImageNet-22k cho Table 2-3.
Ta dùng checkpoint công khai (LVD-142M, distill từ ViT-g). Vì vậy với số của paper ta chỉ so được **xu hướng**
(dấu và độ lớn của chênh lệch có/không registers). Số tuyệt đối thì so với số công bố của chính checkpoint
công khai (DINOv2 paper/README), xem cột "checkpoint công khai" trong report.

## Thực nghiệm (tên = thư mục kết quả)

| tên | paper | dữ liệu | đo gì |
|---|---|---|---|
| `token_norms` | Fig 3, 4, 5a | VOC12 val | norm patch token theo block, tỉ lệ outlier, cos-sim lân cận, outlier ở nền hay vật |
| `attention_maps` | Fig 1, 9 | VOC12 val | attention CLS layer cuối + entropy, khối lượng attention trên outlier / vật / registers |
| `seg_ade20k` | Table 2, ADE20k | ADE20k train/val | mIoU probe tuyến tính (BN + 1x1), eval slide ở độ phân giải gốc |
| `depth_nyu` | Table 2, NYUd | NYU Depth v2 labeled | RMSE probe tuyến tính "lin. 1" (patch + CLS, 256 bins, Eigen crop) |
| `cls_imagenet` | Table 2, ImageNet | ImageNet-1k (stream từ HF) | top-1 probe tuyến tính trên CLS và CLS+avg |
| `lost_voc07`, `lost_voc12`, `lost_coco20k` | Table 3 | VOC07/VOC12 trainval, COCO20k | CorLoc của LOST, tỉ lệ seed rơi vào token outlier |
| `token_probe_{aircraft,dtd,flowers,pets}` | Table 1 (4/14 dataset) | tải qua torchvision, ~4.5 GB | top-1 probe tuyến tính trên 1 token/ảnh: CLS, patch thường, patch outlier |
| `seg_voc`, `cls_imagewoof` | (phụ) | VOC12, Imagewoof | bản rẻ hơn cho ViT-S/B |

`configs/paper_reference.yaml` chứa số của paper và số công bố của checkpoint công khai; `make_report.py`
sinh bảng **"Paper và Nhóm"** với cột mức so sánh (Trực tiếp / Xu hướng / Định tính) và "cùng chiều?".

## Cách chạy

```bash
pip install -e ".[dev]"
pytest -q -m "not network"                                  # ~20 s trên CPU
python scripts/download_data.py voc2012 voc2007 ade20k nyu coco20k
export HF_TOKEN=...                                         # ImageNet: chấp nhận điều khoản ở huggingface.co/datasets/ILSVRC/imagenet-1k
python scripts/run_plan.py configs/plans/quick.yaml         # ~30 phút trên T4, mọi dataset với ít ảnh
python scripts/run_plan.py configs/plans/paper_vitl.yaml    # plan chính, resume được
python scripts/run_plan.py configs/plans/table1.yaml        # Table 1, không cần HF_TOKEN
python scripts/run.py configs/experiments/lost_voc07.yaml --models dinov2_vitl14_reg --set data.max_images=500
python scripts/make_report.py results
```

Trên Colab: mở `notebooks/colab_runner.ipynb` (đặt kết quả trên Drive, cache feature trên đĩa local).
Trên Kaggle: mở `notebooks/kaggle_runner.ipynb` (GPU T4 x2, bật Internet, secrets `GITHUB_TOKEN` và `HF_TOKEN`;
kết quả ở `/kaggle/working`, cache ở `/kaggle/temp`). Run bằng CLI không đọc được Kaggle Secrets, nên
`cls_imagenet` cần chạy từ giao diện web (Save & Run All).

## Dung lượng và thời gian (T4, cặp ViT-L, ước lượng)

| thực nghiệm | dữ liệu tải về | cache | thời gian |
|---|---|---|---|
| LOST VOC07 + VOC12 + COCO20k | 0.45 + 2 + 3.5 GB | 0 | ~1.8 h (đo trên Kaggle T4) |
| ADE20k | 0.9 GB | ~27 GB/model (10k ảnh train) | ~4.8 h (đo trên Kaggle T4) |
| NYUd | 2.8 GB | RAM ~5 GB | ~45 phút (đo trên Kaggle T4) |
| ImageNet (128k train + 50k val, stream) | 0 (stream ~20 GB/model) | ~1 GB | ~1-1.5 h |

ImageNet train đầy đủ (1.28M ảnh, 140 GB) không cần tải: đặt `data.max_train_images=null` để stream toàn bộ
(~2-3 h/model, giới hạn bởi giải mã JPEG trên CPU Colab); feature được cache nên lỗi mạng giữa chừng không mất phần head.

## Giả định và chỗ lệch so với paper

1. **Checkpoint khác paper** (xem trên). Mọi so sánh với Table 2-3 là xu hướng.
2. **Đo norm ở đâu.** Paper đo ở output model. Với checkpoint công khai, LayerNorm cuối nén norm (max/median ~1.2),
   nên ta đo ở residual stream của block cuối có tỉ lệ max/median lớn nhất (`norm_layer: peak`).
3. **Ngưỡng outlier.** Paper dùng 150 cho ViT-g; ta dùng `median + 5*MAD` của từng model.
4. **ADE20k.** DINOv2 train 40k iter trên 20k ảnh với augmentation đa tỉ lệ; ta cache 1 crop 504 cố định/ảnh,
   không augmentation, mặc định 10k ảnh train (đĩa Colab), 10 epoch. Eval slide ở độ phân giải gốc như mmseg.
5. **NYUd.** DINOv2 train trên ~24k ảnh (split BTS); ta train trên 795 ảnh labeled, test trên đúng 654 ảnh Eigen.
   Head: BN + 1x1 conv → 256 bins, chuẩn hoá relu, SigLoss (bỏ gradient loss).
6. **ImageNet.** Mặc định subset ngẫu nhiên 128k ảnh train (stream), val đủ 50k. Chọn lr trên val.
   DINOv2 còn quét số layer ghép feature; ta chỉ dùng layer cuối.
7. **LOST.** Độ phân giải gốc như LOST, key layer cuối như paper. Bias gram matrix paper không công bố; ta trừ
   quantile 30% (`gram_bias: q0.3`), chọn trên 150 ảnh VOC12, và chạy kèm 4 bias khác. Bảng kết quả T4 chọn lại bias cho từng
   model trên VOC07; `results/report/` vẫn dùng chung `q0.3`.
   COCO20k: 19,817 ảnh theo danh sách của LOST, bỏ box iscrowd.
8. **Không có ablation số registers**: chỉ có checkpoint 0 và 4 registers.
9. **Table 1.** Paper dùng ViT-g và ngưỡng norm 150 ở output; ta dùng ViT-L, tìm outlier ở block đỉnh (`median + 5*MAD`, hiệu chỉnh trên
   256 ảnh train) rồi probe token output tại vị trí đó. Mỗi ảnh lấy ngẫu nhiên 1 outlier và 1 patch thường, lặp 3 lần; lr chọn trên 20% train
   tách riêng. Ảnh không có outlier bị loại khỏi cả ba probe.
   Trên cả 4 dataset, ảnh nào cũng có ít nhất một outlier nên không ảnh nào bị loại.

## Kết quả trên T4 (Kaggle, `paper_vitl.yaml`)

Chạy đủ dữ liệu của plan chính trên 1 T4 (Kaggle), trọng số công khai DINOv2, ~9 h tổng (ImageNet chạy riêng, ~1.4 h). Đây là **xu hướng**, không phải
tái lập số tuyệt đối của paper (xem "Giả định và chỗ lệch"). Báo cáo đầy đủ nằm ở `results/report/` (thư mục này không commit).

| chỉ số (ViT-L, không reg → có reg) | ta | paper |
|---|---|---|
| max/median norm, block đỉnh | 29.5 → 2.0 | định tính (Fig 3-4) |
| tỉ lệ outlier (block đỉnh) | 0.57% → 0.18% | 2.37% (ViT-g) |
| attention CLS trên token outlier | 30% → 0.8% | định tính (Fig 9) |
| ADE20k mIoU (%), 10k ảnh train, 2k val | 45.3 → 46.0 | 46.6 → 47.9 |
| NYUd RMSE (m), 795 ảnh train, 654 test | 0.481 → 0.473 | 0.378 → 0.366 |
| LOST CorLoc VOC07 (%), 5011 ảnh, bias riêng từng model | 31.6 → 54.2 | 35.3 → 55.4 |
| LOST CorLoc VOC12 (%), 11540 ảnh, bias riêng từng model | 36.9 → 59.9 | 40.2 → 60.0 |
| LOST CorLoc COCO20k (%), 19817 ảnh, bias riêng từng model | 24.0 → 42.6 | 26.9 → 42.0 |
| LOST seed rơi vào outlier (VOC12), cùng bias `q0.3` | 25.3% → 0.8% | |
| ImageNet top-1 (%), CLS+avg, 128k train / 50k val | 82.4 → 82.9 | 84.3 → 84.8 |

**LOST phụ thuộc mạnh vào bias của gram matrix** (paper có dùng bias nhưng không công bố giá trị). Bảng trên chọn bias tốt nhất
của từng model trên VOC07 rồi giữ cố định cho VOC12 và COCO20k: `none` cho model không reg, `q0.3` cho model có reg.
CorLoc (%) theo từng bias, không reg → có reg:

| bias | VOC07 | VOC12 | COCO20k |
|---|---|---|---|
| `none` | 31.6 → 31.6 | 36.9 → 36.9 | 24.0 → 24.0 |
| `center` | 26.5 → 27.4 | 29.1 → 30.3 | 25.6 → 26.6 |
| `q0.2` | 29.8 → 46.8 | 34.4 → 52.4 | 24.9 → 36.5 |
| `q0.3` | 21.6 → 54.2 | 24.5 → 59.9 | 20.4 → 42.6 |
| `q0.4` | 11.0 → 52.1 | 11.9 → 55.9 | 13.4 → 39.5 |

- Với `none`, box gần như phủ cả ảnh ở mọi model, nên 31.6 / 36.9 / 24.0 là mức tầm thường. Trên VOC07 và VOC12, model không reg không vượt
  mức này với bias nào đã thử.
- Dùng chung `q0.3` cho cả hai model làm chênh lệch lớn hơn paper (+32.6 so với +20.1 trên VOC07), vì `q0.3` làm hại model không reg.
- Với `none` và `center`, registers gần như không tạo khác biệt. Kết luận "registers giúp LOST" chỉ đúng khi bias phù hợp.
- VOC07 vừa dùng để chọn bias vừa để báo cáo, nên số VOC07 hơi lạc quan. `q0.3` ban đầu được đưa vào lưới sau khi thử trên 150 ảnh VOC12.

**Table 1: outlier token chứa thông tin global.** Top-1 (%) của probe tuyến tính trên một token mỗi ảnh, model không reg
(ta: ViT-L, trung bình ± độ lệch chuẩn qua 3 lần chọn token; paper: ViT-g). Chạy 4/14 dataset của paper, ~13 phút trên T4.

| dataset | CLS (ta / paper) | patch thường (ta / paper) | patch outlier (ta / paper) |
|---|---|---|---|
| Aircraft | 81.9 ± 0.1 / 87.3 | 21.9 ± 0.5 / 17.1 | 78.9 ± 0.3 / 79.1 |
| DTD | 83.4 ± 0.5 / 85.2 | 70.0 ± 1.0 / 63.1 | 84.0 ± 0.4 / 84.9 |
| Flowers | 99.7 ± 0.0 / 99.7 | 71.5 ± 0.8 / 59.5 | 99.4 ± 0.1 / 99.6 |
| Pets | 96.6 ± 0.1 / 96.9 | 54.8 ± 0.6 / 47.8 | 93.4 ± 0.1 / 94.1 |

Outlier hơn patch thường 14 đến 57 điểm và gần bằng CLS, cùng chiều với paper. Model khác paper nên không so số tuyệt đối. Ở Aircraft, lr tốt nhất
của CLS nằm ở mép trên của lưới (1e-2), nên số CLS có thể còn thấp hơn mức đạt được.

Theo kích thước (max/median norm tại block đỉnh, không reg → có reg): ViT-S 4.2 → 2.2, ViT-B 55.6 → 1.9, ViT-L 29.5 → 2.0.
**Khác paper:** Fig 4c của paper chỉ thấy outlier từ ViT-L trở lên, còn ở đây ViT-B có outlier rất rõ. Hai phép đo khác nhau (paper đo norm ở output,
ta đo ở block đỉnh) và checkpoint cũng khác; chưa kiểm chứng nguyên nhân.
Dấu của mọi chênh lệch có trong bảng trùng với paper. ADE20k và NYUd chênh nhỏ (+0.8 mIoU, -0.008 m) và chỉ có 1 seed, chưa đủ để nói về độ lớn.
Ở ViT-S và ViT-B, max/median norm của output cuối tăng nhẹ khi có registers (+0.13 và +0.08); chưa tìm hiểu nguyên nhân.
Ở ImageNet, lr tốt nhất (1e-3) nằm ở mép nhỏ nhất của lưới (1e-3, 3e-3, 1e-2), nên head có thể chưa được tinh chỉnh hết; số tuyệt đối
thấp hơn checkpoint công khai (86.3 / 86.7) một phần vì train trên subset 128k ảnh.

## Kết quả chạy thử trên CPU (sanity check, KHÔNG phải kết quả chính thức)

Trọng số DINOv2 thật, dữ liệu thật, lấy mẫu nhỏ: 48 ảnh VOC12 val cho norm/attention, 150-300 ảnh cho LOST,
seg probe 300 train / 150 val ở 224px, cls probe Imagewoof 600 train / 400 val. Report đầy đủ ở `sample_results_cpu/report/`.

| chỉ số | ViT-S | ViT-S+reg | ViT-B | ViT-B+reg | ViT-L | ViT-L+reg |
|---|---|---|---|---|---|---|
| max/median norm, block đỉnh | 4.2 | 2.0 | 50.9 | 1.7 | 29 | 1.4 |
| tỉ lệ outlier (block đỉnh) | 1.1% | 0.2% | 1.4% | 0.06% | | |
| attention CLS trên outlier | 1.4% | 0.3% | 27% | 0.1% | | |
| attention trên vật / diện tích vật | 4.0 | 4.4 | 2.7 | 3.9 | | |
| seg mIoU (nhỏ, 224px) | 0.628 | 0.636 | 0.651 | 0.635 | | |
| LOST CorLoc* | 0.31 | 0.34 | 0.26 | 0.35 | 0.29 | 0.59 |
| LOST seed rơi vào outlier | | | | | 25% | 0% |
| Imagewoof top-1 (CLS) | 0.913 | 0.928 | 0.928 | 0.928 | | |

Chạy thử thêm trên các dataset của paper (CPU, ít ảnh):

| chỉ số | không reg | reg | paper (ViT-L, không reg → reg) |
|---|---|---|---|
| LOST CorLoc VOC07, ViT-L, 150 ảnh, độ phân giải gốc | 0.27 | 0.55 | 35.3 → 55.4 |
| LOST seed rơi vào outlier, VOC07, ViT-L | 15% | 0.7% | |
| LOST CorLoc COCO20k, ViT-L, 150 ảnh, độ phân giải gốc | 0.21 | 0.50 | 26.9 → 42.0 |
| LOST seed rơi vào outlier, COCO20k, ViT-L | 11% | 2% | |
| ADE20k mIoU, ViT-S, 300 ảnh train / 60 ảnh val, 8 epoch | 0.206 | 0.205 | (ViT-L) 46.6 → 47.9 |
| NYUd RMSE, ViT-S, 200 ảnh train / 100 ảnh test | 0.521 | 0.535 | (ViT-L) 0.378 → 0.366 |

ViT-S yếu, ViT-B rõ ở norm/attention, ViT-L rõ cả ở LOST. Riêng ViT-B khác Fig 4c của paper (chỉ thấy outlier từ ViT-L trở lên). Ô trống là chưa chạy trên CPU. *LOST: S dùng bias `center` (chạy trước khi đổi mặc định), B và L dùng `q0.3`; B lấy từ script khảo sát riêng nên không có trong `sample_results_cpu`.
