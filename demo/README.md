# Demo trực quan flow của paper

`index.html` là trang tương tác đi theo flow của "Vision Transformers Need Registers": ảnh → patch/token →
token norm cao xuất hiện ở nửa sau mô hình → chúng chứa gì → thêm registers → hệ quả với LOST.
Mở trực tiếp `demo/index.html` trong trình duyệt (không cần server; dữ liệu nằm trong `data.js`).

`data.js` là kết quả chạy thật DINOv2 ViT-B/14 và ViT-L/14 (có/không registers) trên 6 ảnh COCO val2017 ở 448 px:
norm residual stream theo block (chia trung vị), attention CLS và registers ở block cuối, PCA đặc trưng, box/hạt giống LOST.
Số liệu Table 1 của paper (bước 4) được chép từ paper, chưa tái lập trong repo.

Tạo lại dữ liệu (CPU, khoảng 30 giây cho 6 ảnh):

```bash
python demo/precompute.py anh1.jpg anh2.jpg ... --models dinov2_vitb14,dinov2_vitb14_reg,dinov2_vitl14,dinov2_vitl14_reg
```
