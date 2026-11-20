# Blitzkrieg

Pipeline ECG MIT-BIH: sinh tín hiệu (GN) + phân loại nhịp BeatCNN dùng cho
adaptive windowing.

## Tổ chức

| Thư mục | Vai trò |
|---|---|
| `configs/` | cấu hình dataset, tiền xử lý/windowing, augmentation |
| `src/data/loader/` | loader cho luồng CF (`loader_cf`) và GN (`loader_gn`) |
| `src/data/preprocessing/` | lọc, chuẩn hoá, tạo mẫu VB/NVB (`augmentation`) |
| `src/data/segmentation/` | segmentation (`sg_gen`) + windowing (`windowing/`) |
| `src/data/labeling/` | dữ liệu & inference cho seq2seq label model |
| `src/models/beatcnn/` | BeatCNN tách theo phiên bản: `v0_paper`, `v1_paper_bn`, `v2_resnet`; `base.py` (I/O chung), `config.py` (registry + tham số) |
| `src/models/` | `seq2seq`, `transfusion`, `downstream`, `ts2vec` |
| `src/train/` | entrypoint train theo từng model |
| `src/evaluation/` | `evl_clf` (BeatCNN), `evl_gen` (GN) + `metrics/` |
| `src/utils/` | tiện ích dùng chung (`scores.py` nối CNN ↔ windowing) |
| `scripts/` | orchestrator pipeline và checker contract |

## Kiến trúc BeatCNN (versioning)

Mỗi kiến trúc nằm ở một file riêng; `v0` là paper gốc:

| Version | Alias chấp nhận | File | Kiến trúc |
|---|---|---|---|
| `v0` | `paper`, `niroshana`, `v0_paper` | `src/models/beatcnn/v0_paper.py` | Niroshana et al., Sci. Rep. 13:11039, 2023 - 5×(Conv-ReLU-Pool) |
| `v1` | `paper_bn`, `v1_paper_bn` | `src/models/beatcnn/v1_paper_bn.py` | v0 + BatchNorm sau mỗi conv |
| `v2` | `resnet`, `v2_resnet` | `src/models/beatcnn/v2_resnet.py` | ResNet pre-act + SE + kênh vị trí |

API cũ vẫn dùng được: `from src.models.beatcnn import build_model, load_checkpoint`.
Chạy train với `--arch v0` (hoặc `--arch paper`) để chọn phiên bản.

Thông số được lưu tự động để so sánh:

- `artifacts/beatcnn/architecture_params.json`: hyperparameter + số tham số của **mọi** phiên bản.
- `artifacts/beatcnn/train_params.json`: bổ sung `arch_version`, `arch_name`, `arch_reference`, `arch_params`, `n_params` của phiên bản đã train.
- Checkpoint `cnn_fold*.pt`: lưu thêm trường `version` (checkpoint cũ vẫn đọc được).

```bash
# Bảng so sánh (in ra stdout và ghi architecture_comparison.md)
python scripts/compare_beatcnn_archs.py
# So sánh nhiều lần train, mỗi lần ở một thư mục riêng
python scripts/compare_beatcnn_archs.py --runs artifacts/beatcnn_v0 artifacts/beatcnn_v1 artifacts/beatcnn_v2
```

## Chạy

```bash
# BeatCNN: train classification rồi đánh giá adaptive windowing
python scripts/run_beat_cnn_pipeline.py all --epochs 15 --k 10
# hoặc: python main.py beat-cnn all --epochs 15 --k 10

# Pipeline sinh (GN), dùng checkpoint BeatCNN nếu muốn adaptive windowing
python scripts/run_pipeline.py segment --windowing adaptive \
  --cnn_checkpoint artifacts/beatcnn/cnn_fold0.pt
python scripts/run_pipeline.py all --epochs 5 --seq_len 512
# hoặc: python main.py all --epochs 5 --seq_len 512

# Kiểm tra contract sau khi đổi cấu trúc
python scripts/check_pipeline.py
```

State giữa các stage: `artifacts/beatcnn_pipeline_state.json` (CF) và
`artifacts/pipeline_state.json` (GN).


# **PLAN**

- TS2vec 
- Training Fixed Segment: 512 Sibling
                          197 R 186 
- Labeling seq2seq

- Adaptive Segment (Giả lập nhân dự đoán với Hamliton-Pantokins)
  - CNN: 3 architecture






