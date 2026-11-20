# Blitzkrieg

Pipeline ECG MIT-BIH: sinh tín hiệu (GN) + phân loại nhịp BeatCNN dùng cho
adaptive windowing.

## Tổ chức

| Thư mục | Vai trò |
|---|---|
| `configs/` | cấu hình dataset, tiền xử lý/windowing, augmentation |
| `src/data/loader/` | loader cho luồng CF (`loader_cf`) và GN (`loader_gn`) |
| `src/data/preprocessing/` | lọc, chuẩn hoá, tạo mẫu VB/NVB (`augmentation`) |
| `src/data/segmentation/` | segmentation (`segment_gen`) + windowing (`windowing/`) |
| `src/data/labeling/` | dữ liệu & inference cho seq2seq label model |
| `configs/model.py` | registry + tham số của 3 phiên bản BeatCNN (`ARCH_SPECS`) |
| `src/models/beatcnn/` | BeatCNN tách theo phiên bản: `v0_paper`, `v1_paper_bn`, `v2_resnet`; `base.py` (I/O chung) |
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

## Adaptive RR-interval segmentation (giả lập bằng Hamilton-Tompkins)

Vì checkpoint BeatCNN chưa dùng được để làm `f^p()/f^c()`, đỉnh R được phát
hiện bằng Hamilton-Tompkins rồi đưa vào segmenter. So với bản Niroshana 2023
trong `adwin.py` (cắt **quanh một R**), bản mới cắt **toàn bộ đoạn RR**:

```
legacy:  [R - ceil(C̄·η_delta·η_ar), R + ceil(C̄·η_delta·(1-η_ar))]
RR:      [R_i - ceil(η_l·C̄), R_{i+1} + ceil(η_r·C̄)]
```

Cơ chế thích ứng giữ nguyên: C̄ = trung bình trượt `K`RR hợp lệ, khoảng chấp
nhận `[η_cmin·C̄, η_cmax·C̄]`, RR quá dài thì cắt bằng C̄ cũ và **không** cập
nhật C̄ (xử lý trường hợp sót R). `segments_I` dùng C̄ sau cập nhật,
`segments_II` dùng C̄ trước cập nhật.

| File | Vai trò |
|---|---|
| `src/data/segmentation/windowing/rpeak_detector.py` | `HamiltonTompkinsDetector`: band-pass 5-15 Hz → derivative → square → integration 150 ms → ngưỡng SPKI/NPKI + refractory + search-back |
| `src/data/segmentation/windowing/adwin_rr.py` | `AdaptiveRRIntervalSegmenter`, `AdaptiveRRWindower`, `legacy_rpeak_bounds` |
| `scripts/run_rr_adaptive.py` | chạy thử + so sánh với bản R-centered + evaluation theo annotation |

```bash
# Chạy trên 6 record, lưu JSON + ảnh minh hoạ
python scripts/run_rr_adaptive.py --records 100 101 103 105 111 113 \
  --plot_dir artifacts/rr_adaptive/plots

# Chỉ dùng RR, đổi biên trái/phải (η_l, η_r), cắt bớt tín hiệu
python scripts/run_rr_adaptive.py --records 100 --no_legacy \
  --eta_l 0.25 --eta_r 0.25 --max_samples 360000
```

Kết quả: `artifacts/rr_adaptive/rr_adaptive_eval.json` (số liệu từng record +
summary) và `artifacts/rr_adaptive/plots/<record>_rr_adaptive.png` (nếu truyền
`--plot_dir`). Script in ra độ chính xác phát hiện R, số cửa sổ, độ dài trung
bình, tỷ lệ annotation R nằm trong cửa sổ và IoU với RR reference từ annotation.

```python
from src.data.segmentation.windowing import (
    AdaptiveRRIntervalSegmenter, AdaptiveRRWindower,
)

seg = AdaptiveRRIntervalSegmenter(fs=360, eta_l=0.25, eta_r=0.25)
res = seg.segment_signal(ecg_1d)          # hoặc seg.segment_rpeaks(peaks, len(ecg))
spans = res.segments_I                    # [(start, end), ...] theo đoạn RR
windows, spans = AdaptiveRRWindower(seg, method="I").apply(ecg_2d)
```


## Trạng thái

- Fixed segment (512 mẫu), training + labeling seq2seq: đã có trong pipeline.
- Adaptive segment (Hamilton-Tompkins thay `f^p()/f^c()`): xem mục ở trên.
- BeatCNN: 3 kiến trúc (`v0` paper, `v1` +BatchNorm, `v2` ResNet/SE).
- TS2vec: chưa hiện thực.

Kiểm tra tính nhất quán cấu trúc sau mỗi lần đổi file/import:

```bash
python scripts/check_pipeline.py
```
