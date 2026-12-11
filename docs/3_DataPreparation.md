# Chuẩn bị dữ liệu huấn luyện

Tài liệu này mô tả cách hiện thực hóa yêu cầu chuẩn bị dữ liệu: chia tập theo
bệnh nhân, tiền xử lý theo bản ghi trên **chuyển đạo MLII mặc định**, phân đoạn
cố định và phân đoạn thích nghi theo khoảng RR, cùng cách lưu trace để truy hồi.

## 1. Chia dữ liệu theo bệnh nhân (DS1 / DS2 / paced)

Mã nguồn: `configs/base.py`, hàm `build_ds_split()`.

| Nhóm | Số bản ghi | Thành phần |
| --- | --- | --- |
| DS1 (train) | 22 | `DS1_RECORDS` |
| DS2 (held-out) | 21 | `val + test` |
| Paced | 4 | `102, 104, 107, 217` |

- 201 và 202 thuộc cùng một bệnh nhân nên **luôn nằm cùng nhóm**. Trong split
  khóa, 202 được chuyển từ DS2 gốc của de Chazal sang DS1 cạnh 201.
- 207 bị loại khỏi split chính vì hình thái không rõ ràng trong dự án; nhờ vậy
  DS1 vẫn đủ 22 bản ghi.
- Các bản ghi paced tách thành trục riêng, không trộn vào so sánh train/test
  chính. 218 không có trong dữ liệu cục bộ nên không nằm trong `PACED_RECORDS`.
- `validate_groups()` kiểm tra trùng bản ghi và rò rỉ bệnh nhân cho bất kỳ cách
  chia nào. `build_dataset_split()` giữ nguyên contract cũ `train/val/test`
  (22/4/17) và bổ sung trường `paced`.
- `save_split_manifest()` ghi `split_manifest.json` gồm ID từng nhóm,
  `sha256` fingerprint của split và hash các file raw `.hea/.dat/.atr` để audit.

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
2. **Chuẩn hóa**: mặc định `zscore` (mean/std toàn bản ghi). Tùy chọn
   `robust_zscore` dùng median và `IQR / 1.34898` (quy đổi IQR sang sigma cho
   phân phối chuẩn). Có thể giới hạn biên bằng `clip_sigma`.
3. Mọi bước tính trên **từng bản ghi** nên không rò rỉ thống kê giữa các tập.

`preprocess_record_traced()` trả về `raw`, `filtered`, `normalized`, thống kê
chuẩn hóa và metadata đầy đủ (tham số lọc, center/scale, công thức nghịch đảo).
`RecordPreprocessResult.denormalize()` phục hồi tín hiệu đã lọc từ tín hiệu đã
chuẩn hóa.

## 3. Phân đoạn

Mã nguồn: `src/data/segmentation/seg_gen.py`,
`src/data/segmentation/windowing/`.

### 3.1 Fixed segment (mặc định: R-peak aligned)

- `FixedWindowConfig(mode="rpeak_aligned")`: cửa sổ dài `seq_len=512`, tâm tại
  `r_peak_offset=256`, bước nhảy `step_beats=2` (dùng `RPeakAlignedWindowing`).
- `mode="hard"` dùng `HardFixedWindowing(seq_len, stride)` khi cần cắt đều.
- Mọi cửa sổ cố định có cùng độ dài `(N, seq_len, leads)`, phù hợp loader tĩnh.

### 3.2 Adaptive segment (RR interval, tham khảo Niroshana 2023)

- `AdaptiveRRIntervalSegmenter` giữ cơ chế `C-bar` của Niroshana và cộng sự
  (2023): trung bình trượt `K` nhịp, khoảng hợp lệ
  `[eta_cmin*C-bar, eta_cmax*C-bar]`, search-back cho RR quá dài.
- Mỗi cửa sổ là **trọn một khoảng RR** cộng biên thích nghi hai đầu:
  `[R_i - ceil(eta_l*C-bar), R_{i+1} + ceil(eta_r*C-bar)]`.
- Biên được kẹp bởi hai R-peak lân cận (`R_{i-1}+1` và `R_{i+2}`) để cửa sổ
  luôn chứa **đúng hai đỉnh** `R_i`, `R_{i+1}`, kể cả khi một RR cục bộ ngắn
  hơn nhiều so với `C-bar`. Đã kiểm tra trên record 100: 2272/2272 cửa sổ chứa
  đúng 2 đỉnh.
- Hai bộ biên: `segments_I` (C-bar sau cập nhật) và `segments_II` (C-bar trước
  cập nhật, mặc định vì ổn định hơn).
- Cửa sổ dài ngắn khác nhau nên lưu dạng object array `(N,)`, mỗi phần tử
  `(T_i, leads)`; loader `ECGDataset` hỗ trợ ragged batch.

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
end_sample, length, lead, lead_name, lead_requested, lead_fallback,
norm_mean, norm_std, norm_method, windowing, rpeak_strategy, anchor_rpeak`.
`lead` là index đã resolve cho record, `lead_name` là tên thực tế (MLII hoặc V5
khi fallback), còn `lead_requested`/`lead_fallback` ghi lại selector ban đầu và
việc đã fallback hay chưa.

Nhờ `cache/*.npz`, có thể dựng lại đúng tín hiệu tại từng bước:
`raw -> filtered -> normalized -> windows`; `spans` cho biết cửa sổ lấy từ đâu
trong bản ghi.

## 5. Lệnh chạy

```bash
# Tiền xử lý toàn bộ split (mặc định zscore, chuyển đạo MLII)
python scripts/01_preprocess.py

# Fixed R-peak aligned
python scripts/02_segment.py --method fixed --output-dir artifacts/data/.../fixed

# Adaptive RR interval
python scripts/02_segment.py --method adaptive --rpeak-strategy ann \
    --output-dir artifacts/data/.../adaptive

# Chọn lead khác theo tên hoặc index (mặc định MLII)
python scripts/02_segment.py --method fixed --lead V1 --no-lead-fallback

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
mặc định z-score và nghịch đảo chuẩn hóa, chọn MLII theo tên với index khác nhau
theo record và fallback khi thiếu MLII, R-peak `ann`/`detector`, cửa sổ adaptive
dài ngắn khác nhau, và artifact fixed/adaptive + cache.
