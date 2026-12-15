# Chuẩn bị dữ liệu huấn luyện

Tài liệu này mô tả cách hiện thực hóa yêu cầu chuẩn bị dữ liệu: chia tập theo
bệnh nhân, tiền xử lý theo bản ghi trên **chuyển đạo MLII mặc định**, phân đoạn
cố định và phân đoạn thích nghi theo khoảng RR, cùng cách lưu trace để truy hồi.

## 1. Chia dữ liệu theo bệnh nhân (DS1 / DS2 / paced)

Mã nguồn: `configs/base.py`, hàm `build_ds_split()`.

| Nhóm | Số bản ghi | Thành phần |
| --- | --- | --- |
| DS1 (train + val nội bộ) | 22 | `DS1_RECORDS` |
| → Train nội bộ DS1 | 18 | `DEFAULT_TRAIN_RECORDS` |
| → Validation nội bộ DS1 | 4 | `DEFAULT_VAL_RECORDS` = `116, 205, 220, 223` |
| DS2 (test, khóa cứng) | 21 | `DS2_RECORDS` (gồm 232) |
| Paced | 4 | `102, 104, 107, 217` |

- 201 và 202 thuộc cùng một bệnh nhân nên **luôn nằm cùng nhóm**. Trong split
  khóa, 202 được chuyển từ DS2 gốc của de Chazal sang DS1 cạnh 201.
- 207 bị loại khỏi split chính vì hình thái không rõ ràng trong dự án; nhờ vậy
  DS1 vẫn đủ 22 bản ghi.
- **Validation nằm bên trong DS1** và không đụng DS2. 4 bản ghi val được chọn
  theo cấp bệnh nhân, không tách 201/202, và giữ tỉ lệ nhịp S/V/F gần với toàn
  DS1 (theo annotation: DS1 N=46.384, S=892, V=3.597, F=416; val N=8.872,
  S=171, V=653, F=25). Tuyệt đối không dùng DS2 để chỉnh siêu tham số.
- **DS2 khóa cứng**: `DS2_LOCKED=True`, `assert_training_uses_ds1_only()` chặn
  mọi bản ghi DS2 trong train/val; `dataloader(..., include_test=False)` không
  mở `test.npy` trong lúc huấn luyện. DS2 chỉ được mở một lần cho báo cáo cuối.
- **Record 232** nằm trong DS2 test và chiếm phần lớn lớp S. Manifest/metadata
  ghi cờ `flags.record_232 = {split: "test", sensitive_class: "S", ...}` và mỗi
  dòng trace có cột `is_record_232` để báo cáo thêm con số có/không có 232.
- Các bản ghi paced tách thành trục riêng, không trộn vào so sánh train/test
  chính. 218 không có trong dữ liệu cục bộ nên không nằm trong `PACED_RECORDS`.
- `validate_groups()` kiểm tra trùng bản ghi và rò rỉ bệnh nhân cho bất kỳ cách
  chia nào. `build_dataset_split()` trả contract `train/val/test` mới
  (18/4/21) và bổ sung trường `paced`.
- `save_split_manifest()` ghi `split_manifest.json` gồm ID từng nhóm,
  `sha256` fingerprint, hash các file raw `.hea/.dat/.atr`, và khối `flags`
  (`record_232`, `ds2_locked`, `inner_validation`) để audit.

## 2. Tiền xử lý theo bản ghi, chuyển đạo MLII mặc định

Mã nguồn: `src/data/processing/preprocessing.py` (shim tương thích:
`src/data/processing/preprocess.py`).

- **Chọn chuyển đạo**: mặc định `MLII` được chọn **theo tên** và resolve riêng
  cho từng bản ghi vì thứ tự lead của MIT-BIH không cố định (ví dụ record 114 là
  `["V5", "MLII"]`, record 100 là `["MLII", "V5"]`). Hàm
  `resolve_lead()` trong `src/utils/utils.py` trả về cả index, tên, selector gốc
  và cờ fallback. Có thể truyền index hoặc tên qua `--lead`.
- Record không có MLII (102 và 104) sẽ **fallback về lead đầu tiên** (V5) và ghi
  `lead_fallback=true` vào trace/metadata. Dùng `--no-lead-fallback` nếu muốn
  báo lỗi thay vì fallback.

1. **Lọc nhiễu**: Butterworth band-pass bậc 2, 0.5–40 Hz, zero-phase bằng
   `scipy.signal.sosfiltfilt`. Cấu hình mặc định `PreprocessConfig`.
2. **Chuẩn hóa**: mặc định `zscore` theo bản ghi, `(x - mean) / (std + eps)`,
   để phương sai đơn vị phù hợp giả định nhiễu Gaussian của diffusion. Tùy chọn
   `robust_zscore` dùng `(x - median) / (max(IQR / 1.349, 0.5 * std) + eps)`
   (chuẩn hóa IQR theo thang Gaussian, floor bằng `0.5 * std` để tránh IQR sụp
   ở nhịp chậm/tín hiệu phẳng). Có thể giới hạn biên bằng `clip_sigma`.
3. Mọi bước tính trên **từng bản ghi** nên không rò rỉ thống kê giữa các tập.

`preprocess_record_traced()` trả về `raw`, `filtered`, `normalized`, thống kê
chuẩn hóa và metadata đầy đủ (tham số lọc, center/scale, công thức nghịch đảo).
`RecordPreprocessResult.denormalize()` phục hồi tín hiệu đã lọc từ tín hiệu đã
chuẩn hóa.

## 3. Phân đoạn

Mã nguồn: `src/data/segmentation/seg_gen.py`,
`src/data/segmentation/windowing/`.

### 3.1 Fixed segment (mặc định: R-peak aligned = B1a)

- `FixedWindowConfig(mode="rpeak_aligned")` (**B1a**): cửa sổ dài `seq_len=512`,
  tâm tại `r_peak_offset=256`, bước nhảy `step_beats=2` (dùng
  `RPeakAlignedWindowing`).
- `mode="hard"` dùng `HardFixedWindowing(seq_len, stride)` khi cần cắt đều.
- `mode="single_beat"` (**B1b**): lấy `before=108` mẫu trước + `after=180` mẫu
  sau mỗi R = 288 mẫu nguồn, rồi edge-pad lên `seq_len=512` sao cho R nằm tại
  mẫu `r_peak_offset=256` (`SingleBeatFixedWindowing`). Edge padding được dùng
  thay vì zero vì sau robust z-score, zero là trung bình tín hiệu chứ không phải
  đường đẳng điện. Metadata ghi `source_len=288`, `padded_to=512`.
- Mọi cửa sổ cố định có cùng độ dài `(N, seq_len, leads)`, phù hợp loader tĩnh.

### 3.2 Adaptive segment một nhịp (WP2, tham khảo Niroshana 2023)

- `AdaptiveRRIntervalSegmenter` dùng R-peak từ annotation MIT-BIH (`ann`), mỗi
  anchor được tinh chỉnh về `argmax_t |x(t) - median(x)|` trong ±`refine_half=18`
  mẫu (≈ ±50 ms). Có thể tắt bằng `--no-refine-anchor`.
- `C-bar` là trung bình **nhân quả** của `K=16` khoảng RR đã chặn pause:
  `RR_eff = min(RR, pause_cap=504)`. Pause > 504 mẫu (≈ 1,4 s ở 360 Hz) không
  kéo dài cửa sổ; `rr_pre`/`rr_post` thô vẫn được lưu.
- Mỗi cửa sổ là **một nhịp** quanh `R`:
  `[R - round(L*eta_l/(eta_l+eta_r)), R + round(L*eta_r/(eta_l+eta_r))]`
  với `L = clip(C-bar, min_len=144, max_len=540)` và mặc định
  `eta_l = eta_r = 0.5` nên R nằm giữa.
- Mỗi RR được double-check trong `[eta_cmin, eta_cmax] * C-bar = [0.45, 1.45] *
  C-bar`; trạng thái `seed/valid/short/pause` được ghi vào metadata.
- Cửa sổ bị chặn bởi trung điểm hai R lân cận (guard một nhịp). Nếu guard làm
  cửa sổ ngắn hơn 144 mẫu, cửa sổ được nới quanh R đến đúng 144; nếu vượt 540
  thì cắt còn 540. Vì vậy `L_j ∈ [144, 540]` là bất biến kiểm tra được.
- Cửa sổ dài ngắn khác nhau nên lưu dạng object array `(N,)`, mỗi phần tử
  `(T_i, leads)`; loader `ECGDataset` hỗ trợ ragged batch.
- Mỗi cửa sổ kèm **record một nhịp**: `signal` (mảng thô), `length`, `r_idx`,
  `rr_pre`, `rr_post`, `y_bin` (0=N, 1=S∪V∪F), `y_aami` (0..3), `record_id`.
  Các trường này có trong `*_trace.csv` và `cache/{split}/{record}.npz`. Q và
  non-beat không có nhãn và bị loại khỏi N/S/V/F.

### 3.3 Nguồn R-peak và provenance

Mã nguồn: `windowing/rpeak_detector.py`, `windowing/rpeak_sources.py`.

| Strategy | Cách lấy R-peak | Điều kiện / nguồn |
| --- | --- | --- |
| `ann` (mặc định) | Đọc file `.atr` MIT-BIH, giữ các symbol trong `beat_symbols` | Cần file annotation; là ground truth của MIT-BIH (Moody & Mark, 2001) |
| `detector` | Hamilton–Tompkins: band-pass 5–15 Hz, derivative, square, tích phân 150 ms, ngưỡng SPKI/NPKI, refractory 200 ms, search-back | Không cần checkpoint; Hamilton & Tompkins (1986), doi:10.1109/TBME.1986.325867 |
| `cnn` | BeatCNN `f^p` xác nhận/loại candidate, candidate do Hamilton–Tompkins sinh ra | Cần checkpoint BeatCNN; BeatCNN không có head hồi quy critical point nên `f^c` xấp xỉ bằng candidate detector. Cửa sổ 512 mẫu, 1 lead, min-max theo cửa sổ giống lúc train |

Mỗi kết quả `RPeakResult.metadata` ghi rõ strategy, tham số, checkpoint (nếu có),
số candidate/được chấp nhận và reference. Metadata này được lưu vào trace/cache.

## 4. Trace và tái lập

`run_segmentation()` tạo trong `processed_root_dir`:

```
train.npy / val.npy / test.npy / paced.npy
*_trace.csv                 # một dòng mỗi cửa sổ
metadata.json               # split, fingerprint, preprocess, windowing, rpeak
split/split_manifest.json   # ID + SHA-256 + hash file raw
cache/{split}/{record}.npz  # raw, filtered, normalized, rpeaks, spans
cache/{split}/{record}.json # metadata tiền xử lý + R-peak + windowing
cache/index.json
```

Cột trace: `record_id, split, segment_idx, window_idx, start_sample,
end_sample, length, source_length, r_idx, rr_pre, rr_post, r_ratio, y_bin,
y_aami, lead, lead_name, lead_requested, lead_fallback, norm_mean, norm_std,
norm_method, windowing, rpeak_strategy, anchor_rpeak, is_record_232`.
`lead` là index đã resolve cho record, `lead_name` là tên thực tế (MLII hoặc V5
khi fallback), còn `lead_requested`/`lead_fallback` ghi lại selector ban đầu và
việc đã fallback hay chưa. `source_length` là độ dài nguồn trước padding (B1b:
288), `length` là độ dài thực lưu trong `.npy` (adaptive: biến đổi; fixed: 512).

Nhờ `cache/*.npz`, có thể dựng lại đúng tín hiệu tại từng bước:
`raw -> filtered -> normalized -> windows`; `spans` cho biết cửa sổ lấy từ đâu
trong bản ghi. Cache còn lưu các mảng per-beat `r_idx, rr_pre, rr_post, y_bin,
y_aami, length, record_id` để đối chiếu trace. `cache/{split}/{record}.json`
ghi `is_record_232`, label counts và metadata tiền xử lý/R-peak/windowing.

## 5. Lệnh chạy

```bash
# Tiền xử lý toàn bộ split (mặc định robust_zscore, chuyển đạo MLII)
python scripts/01_preprocess.py

# B1a: fixed 512 tâm R-peak
python scripts/02_segment.py --method fixed --fixed-mode rpeak_aligned \
    --output-dir artifacts/data/processed/fixed_rpeak/mitdb

# B1b: một nhịp 108 + 180 = 288, edge-pad lên 512
python scripts/02_segment.py --method fixed --fixed-mode single_beat \
    --before 108 --after 180 --seq-len 512 \
    --output-dir artifacts/data/processed/fixed_single_beat/mitdb

# Adaptive một nhịp (mặc định K=16, gate [144,540], pause cap 504)
python scripts/02_segment.py --method adaptive --rpeak-strategy ann \
    --min-len 144 --max-len 540 --pause-cap 504 --refine-half 18 \
    --output-dir artifacts/data/processed/adaptive_rr/mitdb

# Chọn lead khác theo tên hoặc index (mặc định MLII)
python scripts/02_segment.py --method fixed --lead V1 --no-lead-fallback

# Audit WP1/WP2 + hình 10 beat
python scripts/06_wp1_wp2_audit.py --strict \
    --processed-dir artifacts/data/processed/adaptive_rr/mitdb

# Smoke test: raw -> filtered -> normalized -> segmented + so sánh 2 windower
python tests/smoke_segmentation.py --record 100
```

Smoke test lưu hai hình vào `artifacts/smoke/`:

- `01_pipeline_raw_filtered_normalized_segmented.png`
- `02_windowing_comparison_fixed_vs_adaptive.png`

## 6. Kiểm thử

```bash
python -m pytest tests/test_pretrain_realdata.py tests/test_segmentation_pipeline.py -q
```

Các test bao quát: split theo bệnh nhân, 201/202 cùng nhóm, manifest/fingerprint,
mặc định robust z-score `(x - median)/(IQR+eps)` và nghịch đảo chuẩn hóa, chọn
MLII theo tên với index khác nhau theo record và fallback khi thiếu MLII, R-peak
`ann`/`detector`, cửa sổ adaptive một nhịp với `length ∈ [144, 540]` và record
per-beat (`r_idx`, `rr_pre`, `rr_post`, `y_bin`, `y_aami`), baseline B1b
288→512, và artifact fixed/adaptive + cache.
