# Báo cáo rà soát & kỹ thuật triển khai (WP1–WP2 + hạ tầng pipeline)

> **Phạm vi báo cáo**: rà soát lỗi logic/kỹ thuật nghiêm trọng trong mã hiện có, các chỉnh sửa đã áp dụng, và mô tả kỹ thuật triển khai thực tế của pipeline dựa trên mã nguồn trong repository.
> **Ngày rà soát**: 2026-12-15.
> **Nguyên tắc**: chỉ sửa lỗi nghiêm trọng về logic/kỹ thuật; không thay đổi giao thức nghiên cứu, không tạo kết quả giả, không đổi thuật toán/kiến trúc ngoài phạm vi lỗi.

---

## 1. Tóm tắt điều hành

Đã rà soát các thành phần lõi: cấu hình split (`configs/base.py`), tiền xử lý (`src/data/processing/preprocessing.py`), phân đoạn/cửa sổ (`src/data/segmentation/*`), gán nhãn (`src/data/features/beat_labels.py`), R-peak ops/sources (`src/data/features/*`), và CLI pipeline (`scripts/run_pipeline.py`).

**Kết quả**:
- Phát hiện **2 lỗi logic/kỹ thuật nghiêm trọng trong mã** và đã sửa.
- Phát hiện **một số sai lệch tài liệu/kỹ thuật** (đặc biệt mặc định chuẩn hóa) và đã chỉnh để khớp hành vi mã.
- Bổ sung `REFERENCE.md` với các tài liệu chuẩn được dự án thực sự sử dụng/tham chiếu.
- Không chạy thử nghiệm huấn luyện/sinh (tốn tài nguyên, không thuộc yêu cầu). Đã kiểm tra biên dịch tĩnh cho file sửa (`py_compile` PASS).

---

## 2. Phạm vi hệ thống được rà soát

| Thành phần | File chính | Vai trò |
|---|---|---|
| Split/label contract | `configs/base.py` | DS1/DS2/paced, patient map, AAMI mapping, manifest/fingerprint |
| Tiền xử lý | `src/data/processing/preprocessing.py` | Bandpass zero-phase + chuẩn hóa per-record + metadata nghịch đảo |
| Segment orchestration | `src/data/segmentation/segmenter.py` | Load record → preprocess → R-peak → window → label → trace/cache/npz |
| Adaptive RR window | `src/data/segmentation/windowing/adaptive_rr.py` | Cửa sổ 1 nhịp theo RR cục bộ, guard, clamp, FIFO RR reference |
| Fixed window | `src/data/segmentation/windowing/fixed.py` | B1a hard/rpeak-aligned, B1b single-beat edge-padded |
| R-peak/labels | `src/data/features/rpeak_detector.py`, `rpeak_sources.py`, `rpeak_ops.py`, `beat_labels.py` | Hamilton-Tompkins, nguồn ann/detector/cnn, refine RR, ánh xạ nhãn |
| CLI | `scripts/run_pipeline.py` | Lệnh `prepare/train/sample/evaluate/verify` |

Tài liệu đối chiếu: `docs/1_Specification.md`, `docs/2_ImplementationSpecification.md`, `docs/3_DataPreparation.md`.

---

## 3. Các lỗi nghiêm trọng đã sửa

### 3.1. Sai offset R-peak trong preset B1a/B1b (lỗi logic)

- **Vị trí**: `scripts/run_pipeline.py`, hàm `_build_windowing_cfg()`.
- **Biểu hiện**:
  - `b1a_fixed_512` đặt `r_peak_offset=180`.
  - `b1b_single_beat_512` đặt `r_peak_offset=180`.
- **Tại sao nghiêm trọng**:
  - Đặc tả dự án (docs/2, docs/3) quy định cửa sổ 512 mẫu với R ở mẫu 256 (tâm/căn giữa theo hợp đồng). B1b được mô tả là `108 trước + 180 sau = 288`, *edge-pad lên 512 sao cho R nằm tại mẫu 256*.
  - `FixedWindowConfig` mặc định cũng là 256; preset CLI lệch khỏi mặc định và lệch khỏi hợp đồng.
  - Với B1a, offset 180 làm cửa sổ không còn “tâm tại R” (180 mẫu trước, 331 mẫu sau), làm thay đổi ngữ nghĩa baseline.
  - Với B1b, `SingleBeatEdgePaddedWindowing` đặt R theo `r_peak_offset` (`pad_left = r_peak_offset - before`), nên offset 180 sẽ đặt R ở index 180 thay vì 256; trace cũng sẽ ghi sai vị trí R kỳ vọng.
  - Hậu quả: dữ liệu sinh/đánh giá từ CLI preset bị lệch căn chỉnh hình thái, phá tính so sánh với đặc tả và với các run khác.
- **Cách sửa**: đổi cả hai preset sang `r_peak_offset=256`.
- **Vì sao tối ưu trong ngữ cảnh này**:
  - Sửa tối thiểu, đúng hợp đồng đã nêu trong docs và đúng mặc định của `FixedWindowConfig`.
  - Không đổi thuật toán; chỉ khôi phục tham số căn chỉnh đúng.
  - Giữ tương thích với công thức B1b (`before=108, after=180, pad_to=512 => R tại 108+148=256`).

### 3.2. Hard fixed window bị rơi toàn bộ nhãn dưới mặc định `drop_unlabeled` (lỗi logic dữ liệu)

- **Vị trí**: `src/data/segmentation/segmenter.py`, hàm `segment_record()`.
- **Biểu hiện**:
  - Với `FixedWindowConfig(mode='hard')`, `uses_rpeaks=False` nên `_build_rpeak_source()` trả `None` và `rpeaks` rỗng.
  - Nhánh hard không có anchor R; `r_idx_abs` bị đặt `-1`.
  - `nearest_annotation_label()` trả `(None, None)` khi `r_idx < 0`.
  - Mặc định `drop_unlabeled=True` => mọi cửa sổ hard bị loại.
- **Tại sao nghiêm trọng**:
  - Chế độ `hard` trở nên vô dụng trong pipeline chuẩn (xuất dữ liệu rỗng) dù annotations có sẵn.
  - Đây là lỗi logic làm mất toàn bộ dữ liệu ở một mode hợp lệ.
- **Cách sửa**:
  - Khi `not cfg.windowing.uses_rpeaks` và annotation đã load, dựng `r_sorted` từ các vị trí annotation có symbol thuộc `beat_symbols` (bỏ marker non-beat).
  - Giữ nguyên logic chọn anchor trong cửa sổ (`searchsorted` tìm đỉnh/annotation đầu tiên nằm trong cửa sổ) và vẫn dùng `nearest_annotation_label()` + tolerance để gán nhãn chặt.
- **Vì sao tối ưu trong ngữ cảnh này**:
  - Không thay đổi hành vi của B1a/B1b/adaptive (chỉ kích hoạt khi `uses_rpeaks=False`).
  - Tận dụng ground-truth annotation sẵn có, không thêm detector mới hay heuristic phức tạp.
  - Giữ hợp đồng an toàn: cửa sổ không có beat annotation trong tolerance vẫn bị drop; non-beat (`+`, `~`, `|`, ...) không được dùng làm anchor.
  - Sửa nhỏ, có thể kiểm chứng bằng đọc luồng dữ liệu.

### 3.3. Sai lệch kỹ thuật tài liệu về mặc định chuẩn hóa (đã chỉnh tài liệu)

- **Vị trí**: `docs/3_DataPreparation.md`, `docs/2_ImplementationSpecification.md` (trước khi sửa).
- **Biểu hiện**: tài liệu ghi mặc định `robust_zscore` và công thức `(x-median)/(IQR+eps)`; mã thực tế mặc định `zscore`.
- **Mã nguồn thực tế** (`src/data/processing/preprocessing.py`):
  - `PreprocessConfig.norm_method` mặc định là `zscore`.
  - `zscore`: `(x - mean) / (std + eps)`.
  - `robust_zscore`: `(x - median) / (max(IQR / 1.349, 0.5 * std) + eps)`, có floor `0.5*std` để tránh IQR sụp khi nhịp chậm/tín hiệu phẳng.
- **Tại sao nghiêm trọng**:
  - Chuẩn hóa thay đổi thang biên độ vào diffusion/so sánh chỉ số; sai mặc định trong tài liệu gây không tái lập và hiểu sai kết quả.
  - Công thức robust sai mô tả (thiếu hệ số Gaussian-consistency 1.349 và floor 0.5*std) sẽ dẫn đến tái hiện sai.
- **Quyết định**: **không đổi mặc định mã**; cập nhật tài liệu cho khớp mã.
- **Vì sao tối ưu**:
  - Mã đã có rationale rõ trong comment: z-score cho phương sai đơn vị phù hợp giả định nhiễu Gaussian của diffusion và tránh phình biên độ R khi IQR collapse.
  - Đổi default mã sẽ thay đổi hành vi thí nghiệm ngầm; nguy cơ cao hơn sửa tài liệu.
  - Giữ `robust_zscore` như tùy chọn ablation đúng với cấu hình hiện có.

---

## 4. Log quyết định / phân tích tối ưu

| Vấn đề | Phương án cân nhắc | Quyết định | Lý do tối ưu theo ngữ cảnh |
|---|---|---|---|
| Offset 180 ở preset B1a/B1b | (A) Đổi code về 256; (B) đổi docs theo 180; (C) giữ cả hai | **A** | Docs/spec + default config + hình học B1b đều hàm ý 256. 180 không có căn cứ trong tài liệu và làm lệch “tâm R”. A là sửa nhỏ, khôi phục đúng hợp đồng. |
| Hard mode rỗng do drop_unlabeled | (A) Fallback annotation beat positions; (B) tắt drop_unlabeled cho hard; (C) chạy detector cho hard mode | **A** | A giữ nhãn có căn cứ (annotation), không đổi B1a/B1b/adaptive, không thêm phụ thuộc runtime. B sẽ cho phép cửa sổ không nhãn lọt vào pipeline. C thêm chi phí và thay đổi semantics. |
| Mismatch default chuẩn hóa | (A) Đổi code sang robust_zscore; (B) sửa docs theo zscore; (C) ép cấu hình ở CLI nhưng giữ docs | **B** | A làm thay đổi phân phối đầu vào diffusion. B giữ hành vi thực tế và rationale kỹ thuật đã có. C vẫn để tài liệu sai. |
| Tên script trong docs (`01_preprocess.py`, `02_segment.py`) không tồn tại | Đổi code cấu trúc script / đổi docs lớn | **Không đổi mã** | Không phải lỗi logic runtime; nguy cơ phá workflow người dùng. Được ghi nhận trong báo cáo là “documentation drift”. |
| Slice `ds2_no202` trong export | Bỏ slice | **Không đổi** | Không gây sai kết quả chính; chỉ là slice phụ, vô hại khi 202 không thuộc DS2 lock. Tránh sửa hành vi export không cần thiết. |

---

## 5. Kiến trúc triển khai thực tế (theo mã)

### 5.1. Hợp đồng phân chia dữ liệu

Nguồn: `configs/base.py`.

- **DS1 (train+val nội bộ)**: 22 bản ghi, gồm `201` và `202` cùng bệnh nhân `P201_202`.
- **Inner train DS1**: 18 bản ghi. **Inner val DS1**: 4 bản ghi `116, 205, 220, 223`.
- **DS2 test khóa cứng**: 21 bản ghi, có `232` (flag nhạy cảm lớp S).
- **Paced riêng**: `102, 104, 107, 217`.
- **Loại khỏi split chính**: `207`.
- **Kiểm tra rò rỉ**: `check_leakage_data()`/`validate_groups()` đảm bảo không trùng record và không trùng patient group giữa train/val/test.
- **Khóa phục vụ audit**: `save_split_manifest()` lưu record IDs, hash file raw (`.hea/.dat/.atr`), fingerprint split.

Đánh giá: hợp đồng split trong mã phù hợp mục tiêu inter-patient và tránh rò rỉ 201/202.

### 5.2. Tiền xử lý (per-record)

Nguồn: `src/data/processing/preprocessing.py`.

1. Load tín hiệu thô theo record/lead.
2. Butterworth band-pass bậc 2, 0.5–40 Hz, zero-phase (`sosfiltfilt`).
3. Chuẩn hóa theo từng bản ghi:
   - Mặc định `zscore`: `(x-mean)/(std+eps)`.
   - Tùy chọn `robust_zscore`: `(x-median)/(max(IQR/1.349, 0.5*std)+eps)`.
   - Optional clipping `clip_sigma`.
4. Lưu metadata filter/normalization + thống kê raw/filtered/normalized + công thức inverse.

Đặc tính an toàn dữ liệu: không fit thống kê xuyên record/xuyên split.

### 5.3. Phân đoạn

Nguồn: `src/data/segmentation/segmenter.py`, `windowing/fixed.py`, `windowing/adaptive_rr.py`.

#### B1a — Fixed R-peak aligned
- Mode: `rpeak_aligned` (`RPeakAlignedFixedWindowing`).
- Cửa sổ 512 mẫu, `r_peak_offset=256`, `step_beats=2`.
- Chỉ nhận cửa sổ nằm trọn trong tín hiệu.

#### B1b — Single-beat edge-padded
- Mode: `single_beat` (`SingleBeatEdgePaddedWindowing`).
- Cắt `before=108`, `after=180` quanh R (288 mẫu nguồn), edge-pad lên 512.
- R đặt tại `r_peak_offset=256` (sau sửa preset CLI).
- Padding `edge` (tránh tạo biên 0 giả sau chuẩn hóa).

#### B2 — Adaptive RR single-beat
- Mode: `beat_adaptive_rr_guarded` (`AdaptiveRRWindower`/`AdaptiveRRIntervalSegmenter`).
- Nguồn anchor: R-peak từ annotation (`ann`) hoặc detector/cnn theo config.
- Anchor refinement: `argmax|x-median|` trong `±refine_half` (mặc định 18 mẫu).
- RR reference: FIFO trung bình trượt `K=16` khoảng RR hợp lệ; RR được kiểm tra trong `[ratio_low, ratio_high] * mean` (`0.45..1.45`).
- Pause cap: `rr_cap=504` mẫu (1.4s @360Hz).
- Cửa sổ một nhịp, co giãn theo RR trái/phải có cap, có guard lân cận, clamp độ dài `[144, 540]`.
- Xuất ragged windows (object array) + metadata `starts/ends/r_idx/source_peak_indices/stats`.

### 5.4. Gán nhãn và hợp đồng nhãn

Nguồn: `configs/base.py`, `src/data/features/beat_labels.py`, `segmenter.py`.

- Nhãn AAMI strict: N/S/V/F (`0..3`), Q (`/f/Q`) và non-beat bị loại (`None`).
- Nhãn nhị phân: `0=N`, `1=S∪V∪F`, Q/non-beat = `None`.
- Gán nhãn theo annotation gần anchor nhất trong tolerance; ưu tiên symbol có nhãn AAMI hợp lệ khi tie.
- `drop_unlabeled=True` mặc định: chỉ loại sau khi đã tính hình học cửa sổ/RR (giữ tính nhất quán thống kê hình học).
- Trace lưu: `y_bin`, `y_aami`, `r_idx`, `rr_pre/rr_post`, `r_ratio`, `length/source_length`, `record_id/split/is_record_232`, provenance lead/norm/rpeak/windowing.

### 5.5. R-peak provenance

Nguồn: `src/data/features/rpeak_sources.py`, `rpeak_detector.py`.

| Strategy | Nguồn | Ghi chú |
|---|---|---|
| `ann` | WFDB `.atr` MIT-BIH | Ground truth annotation; hỗ trợ `.npz` offline cho smoke test |
| `detector` | Hamilton-Tompkins | Band-pass 5–15 Hz, derivative/square/integration, refractory 200 ms, search-back |
| `cnn` | BeatCNN + candidate detector | Dùng detector tạo candidate, CNN xác nhận; có fallback an toàn khi checkpoint thiếu (theo config source) |

### 5.6. Artefact và traceability

`run_segmentation()` / `segmenter.py` xuất:
- `train.npy/val.npy/test.npy/paced.npy` (+ trace CSV).
- `cache/{split}/{record}.npz|json` (raw/filtered/normalized/rpeaks/spans/per-beat fields).
- `metadata.json` (split fingerprint, preprocess/windowing/rpeak/wp2/flags).
- `split/split_manifest.json`.
- Canonical NPZ cho module sau: `ds1_train/val/full`, `ds2_test`, và slice audit DS2.

`export_splits_to_canonical_npz()` có kiểm tra overlap DS1/DS2 trước khi ghi `ds1_full`.

### 5.7. CLI thực tế

Entry point hiện có: `scripts/run_pipeline.py` (không phải `01_preprocess.py`/`02_segment.py` như một số tài liệu cũ).

Subcommands:
- `prepare`: chạy WP1/WP2 segmentation + export canonical `.npz`.
- `train`: train Masked Conditional TransFusion.
- `sample`: sinh pool U / C-Matched.
- `evaluate`: đánh giá fidelity/utility/retrieval.
- `verify`: smoke end-to-end offline bằng dữ liệu synthetic.

Ví dụ (đúng với CLI hiện tại):
```bash
.venv/bin/python scripts/run_pipeline.py prepare \
  --raw-dir data/raw/mitdb \
  --out-dir artifacts/data/processed/adaptive_rr/mitdb \
  --windowing adaptive_rr --rpeak-strategy ann --norm-method zscore

.venv/bin/python scripts/run_pipeline.py prepare \
  --raw-dir data/raw/mitdb \
  --out-dir artifacts/data/processed/b1a_fixed_512/mitdb \
  --windowing b1a_fixed_512 --rpeak-strategy ann

.venv/bin/python scripts/run_pipeline.py prepare \
  --raw-dir data/raw/mitdb \
  --out-dir artifacts/data/processed/b1b_single_beat_512/mitdb \
  --windowing b1b_single_beat_512 --rpeak-strategy ann
```

---

## 6. Kiểm tra đã thực hiện

| Kiểm tra | Lệnh | Kết quả |
|---|---|---|
| Biên dịch tĩnh file đã sửa | `.venv/bin/python -m py_compile scripts/run_pipeline.py src/data/segmentation/segmenter.py` | PASS |

Chưa chạy: unit/integration/full pipeline (cần data MIT-BIH local và/hoặc môi trường chạy dài).

---

## 7. Rủi ro / điểm cần theo dõi (không sửa ngoài phạm vi)

1. **Documentation drift về tên script**: docs cũ nhắc `scripts/01_preprocess.py`, `02_segment.py`, `06_wp1_wp2_audit.py` nhưng tree hiện tại có `scripts/run_pipeline.py`. Nên cập nhật docs thao tác khi chốt workflow.
2. **Hard mode semantics**: sau sửa, hard mode được gán nhãn theo beat annotation gần nhất trong cửa sổ; đây là lựa chọn thực dụng để mode chạy được. Nếu dùng hard mode làm baseline chính, cần chốt thêm quy tắc anchor (center-nearest vs first-in-window) trong protocol.
3. **Slice `ds2_no202`**: trong split khóa 202 đã thuộc DS1 nên slice này thường đồng nhất/không được tạo; tên slice mang dấu vết split gốc de Chazal. Không ảnh hưởng DS2 locked.
4. **Mặc định `zscore` cho diffusion**: phù hợp cho diffusion hiện tại; khi so sánh với tài liệu dùng robust scaling cần khai báo rõ trong ablation.
5. **Kết quả thực nghiệm**: chưa có số liệu chạy mới trong báo cáo này; mọi nhận định hiệu năng cần dựa trên artefact/run thực tế.

---

## 8. Kết luận

Các lỗi nghiêm trọng đã được xử lý theo nguyên tắc “sửa đúng chỗ, tối thiểu, bảo toàn hợp đồng nghiên cứu”: sửa lệch căn chỉnh R ở preset B1a/B1b, sửa hard mode bị mất toàn bộ nhãn, và đồng bộ tài liệu với hành vi chuẩn hóa thực tế của mã. Pipeline hiện có nền tảng traceability tốt (split manifest/fingerprint, per-record cache, trace CSV, metadata), phù hợp cho giai đoạn WP1/WP2 và làm đầu vào cho module sinh/đánh giá tiếp theo.
