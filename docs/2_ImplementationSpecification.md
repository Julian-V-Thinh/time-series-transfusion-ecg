# AI Implementation Specification

## 1. Task Definition
- **Task:** Thành phần cần hiện thực hóa.
- **Research Reference:** Research Specification liên quan.
- **Objective:** Kết quả kỹ thuật cần đạt được.

## 2. Technical Requirements
### **Input/Output:** Data format, dimensions, types, labels.
Dữ liệu là MIT-BIH (48 bản ghi, 360 Hz), chia liên bệnh nhân theo de Chazal. Tập test chỉ được chạm một lần, sau khi mọi quyết định đã đóng băng.
  **Dữ liệu và phân hoạch
| Tập | Số bản ghi | Bản ghi | Vai trò |
| --- | --- | --- | --- |
| DS1 (train + val nội bộ) | 22 | 101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122, 124, 201, 202, 203, 205, 208, 209, 215, 220, 223, 230 | Huấn luyện CNN (group K-fold bên trong), mô hình sinh, mô hình gán nhãn, evaluator |
| Train nội bộ DS1 | 18 | DS1 trừ val nội bộ | Huấn luyện; không chứa DS2 |
| Validation nội bộ DS1 | 4 | 116, 205, 220, 223 | Chọn checkpoint/siêu tham số; không chứa DS2 |
| Test (DS2 khóa cứng) | 21 | 100, 103, 105, 111, 113, 117, 121, 123, 200, 210, 212, 213, 214, 219, 221, 222, 228, 231, 232*, 233, 234 | Báo cáo cuối, chạm một lần |
| Paced (trục riêng) | 4 | 102, 104, 107, 217 | Chỉ thêm vào train ở kịch bản kiểm tra độ bền |

- 202 được chuyển sang DS1 cạnh 201 (cùng bệnh nhân) và 207 bị loại khỏi split
  khóa, nên DS1 vẫn 22 và DS2 test còn 21.
- DS2 test không được dùng để chọn siêu tham số. Validation được tách bên trong
  DS1 theo cấp bệnh nhân (18 train / 4 val).
- Record 232 nằm trong DS2 test, được gắn cờ `flags.record_232`; báo cáo lớp S
  cần nêu rõ con số có/không có 232.

DS2 gốc của de Chazal gồm 22 bản ghi: 100, 103, 105, 111, 113, 117, 121,
123, 200, 202, 210, 212, 213, 214, 219, 221, 222, 228, 231, 232, 233, 234.
Trong split khóa, 202 được chuyển sang DS1 cạnh 201 (cùng bệnh nhân), 207 bị
loại khỏi split chính, nên DS1 = 22 (18 train + 4 val nội bộ), DS2 test = 21,
paced = 4; tổng vẫn là 47 bản ghi khác 207 (48 bản ghi MIT-BIH trừ 207).
201 và 202 luôn đi cùng nhau vì thuộc cùng một bệnh nhân.


**Ba loại nhãn, không được nhầm:**

| Nhãn | Giá trị | Nguồn | Dùng ở đâu |
| --- | --- | --- | --- |
| Validity | Valid / Non-valid | Vị trí R từ annotation cùng mẫu dịch tâm và cắt cụt kiểu Niroshana, chỉ trên train | Huấn luyện CNN phân đoạn |
| AAMI | N, S, V, F | Annotation (dữ liệu thật); Q và non-beat bị loại; đầu ra mô hình gán nhãn (dữ liệu sinh) | Trung gian |
| Nhị phân | Bình thường (N) / bất thường (S, V, F) | Ánh xạ từ AAMI, **không gồm Q** | Downstream |

**Quy tắc đi kèm:**

- Chia theo bản ghi trước mọi bước có học. K-fold của CNN dùng group K-fold phân tầng và nằm bên trong train.
- Chọn chuyển đạo **MLII theo tên** (không hardcode index 0, vì thứ tự lead thay
  đổi giữa các bản ghi); fallback về lead đầu tiên khi bản ghi không có MLII và
  ghi cờ `lead_fallback` vào trace/metadata.
- Test 21 bản ghi nên phương sai theo bản ghi lớn. Báo cáo khoảng tin cậy bootstrap theo bản ghi và kết quả từng bản ghi.
- Khóa split vào `artifacts/splits/` (ID bản ghi và hash), không sửa sau khi chạy thí nghiệm đầu tiên.

### **Method:** Thuật toán, architecture và mathematical formulation.

#### Phân đoạn thích nghi một nhịp (WP2)

Cửa sổ adaptive là **một nhịp** quanh đỉnh R neo, độ dài bám khoảng RR cục bộ
theo tinh thần Niroshana và cộng sự (2023, Scientific Reports):

```text
[R - round(L * eta_l / (eta_l + eta_r)),  R + round(L * eta_r / (eta_l + eta_r))]
```

với `L` là độ dài mục tiêu lấy từ `C-bar` (trung bình trượt `K = 16` khoảng RR
trước đó, đã chặn pause) rồi kẹp vào `[144, 540]` mẫu. Mặc định
`eta_l = eta_r = 0.5`, nên R nằm giữa cửa sổ.

**Anchor và kiểm tra RR**

- R-peak lấy từ annotation MIT-BIH (`ann`), rồi tinh chỉnh về
  `argmax_t |x(t) - median(x)|` trong ±18 mẫu (≈ ±50 ms) quanh anchor annotation.
- `C-bar` là trung bình nhân quả của `K = 16` RR đã chặn: `RR_eff = min(RR, 504)`.
  Pause `RR > 504` (≈ 1,4 s ở 360 Hz) được chặn trước khi lấy trung bình, nhưng
  `rr_pre`/`rr_post` thô vẫn được lưu.
- Mỗi RR được double-check trong `[0.45, 1.45] * C-bar`; trạng thái
  `seed/valid/short/pause` được ghi vào metadata.
- Cửa sổ bị chặn bởi trung điểm hai R lân cận (guard một nhịp). Nếu guard làm cửa
  sổ ngắn hơn 144 mẫu, cửa sổ được nới quanh R đến đúng 144; nếu vượt 540 thì cắt
  còn 540.
- Mỗi cửa sổ lưu kèm record: `signal` (mảng thô biến độ dài), `length`, `r_idx`,
  `rr_pre`, `rr_post`, `y_bin`, `y_aami`, `record_id`. Trace CSV và cache `.npz`
  đều chứa các trường này.
- Nhãn của cửa sổ là nhãn của **nhịp neo**: `y_bin ∈ {0,1}` (0 = N, 1 = S∪V∪F) và
  `y_aami ∈ {0,1,2,3}` (N/S/V/F). Q và non-beat không có nhãn và bị loại khỏi
  N/S/V/F.

**Baseline cố định (WP2 B1a / B1b)**

- **B1a**: cửa sổ 512 mẫu tâm tại mỗi R-peak (`step_beats = 2`, không chồng lấn
  cho tập tham chiếu), giữ nguyên tín hiệu thô đã chuẩn hóa.
- **B1b**: một nhịp `108` mẫu trước + `180` mẫu sau = `288` mẫu quanh R, edge-pad
  lên 512 sao cho R nằm tại mẫu 256. Dùng edge padding thay vì zero vì sau robust
  z-score, zero là trung bình tín hiệu chứ không phải đường đẳng điện.

**CNN validity**

- Tái hiện kết quả của bài gốc trước khi mở rộng (bài báo cáo 99,08% độ chính xác
  phát hiện nhịp và 99,25% độ chính xác biên). Khi đó sai lệch về sau là do thay
  đổi của bạn, không phải lỗi cài đặt.
- Thử ba kiến trúc. Tiêu chí chọn chính: F1 phát hiện nhịp so với annotation (với
  dung sai thời gian định trước) và độ chính xác biên, đo trên cùng một tập. Độ
  chính xác phân loại cửa sổ chỉ là chỉ số phụ.
- Chọn checkpoint hai tầng: chọn kiến trúc theo trung bình out-of-fold; lấy
  checkpoint tốt nhất mỗi fold; rồi đánh giá thuật toán của tất cả checkpoint fold
  trên cùng một tập (validation) để chọn bản cuối, hoặc huấn luyện lại trên toàn bộ
  train. Không so các fold với nhau bằng validation riêng của từng fold.
- MIT-BIH không có ground truth cho biên đoạn. Dùng quy tắc xấp xỉ (mỗi nhịp có QRS
  trọn vẹn, biên không cắt vào QRS) cộng kiểm tra thủ công một mẫu ngẫu nhiên; ghi
  cỡ mẫu và người chấm.
- Phân đoạn các bản ghi train bằng dự đoán out-of-fold, rồi đo độ khác biệt phân
  phối độ dài đoạn giữa train và test.
- Báo cáo recall của CNN theo từng lớp AAMI. Nếu CNN loại oan nhịp bất thường thì
  dữ liệu sinh sẽ thiếu đúng phần quan trọng nhất.

**Cổng độ dài và batch**

- Không còn bước gom nhóm/co giãn về một độ dài đích: mỗi cửa sổ giữ độ dài gốc
  `L_j ∈ [144, 540]`. Batch được nhóm theo độ dài để giảm padding khi huấn luyện
  (`ECGGroupAwareBatchSampler`).
- Cổng `[144, 540]` và `pause_cap = 504` là hằng số đóng băng của WP2; kiểm tra
  bằng `scripts/06_wp1_wp2_audit.py --strict`.
- Báo cáo phân phối độ dài theo tập (p5/trung vị/p95/p99) và tỉ lệ cửa sổ ngoài
  cổng. Hiện tại cả train/val/test/paced đều 100% trong cổng.

#### Mô hình sinh TransFusion

Mô hình là TransFusion (Sikder, Ramachandranpillai, Heintz, 2025; giấy phép Apache-2.0), gồm `TransEncoder` và `GaussianDiffusion1D`. Mã mã hóa vị trí sinusoidal hỗ trợ tới 5000 vị trí, nên tầng mô hình nhận được độ dài thay đổi: một bộ trọng số, mỗi batch thuộc đúng một nhóm. Trong luận văn gọi đúng tên TransFusion, trích dẫn bài báo, giữ giấy phép và ghi các sửa đổi trong header như đã làm.

| Điểm trong mã | Hệ quả | Xử lý |
| --- | --- | --- |
| `forward` có `assert n == seq_length`, `sample` dùng `seq_length` cố định | Không chạy được nhiều độ dài | Bỏ assert; đặt `seq_length` theo batch hoặc truyền độ dài vào `sample` |
| Không có mặt nạ padding, loss tính trên mọi vị trí | Mô hình học cả đoạn đuôi phẳng | Thêm mặt nạ loss vào `p_losses`, chuẩn hóa theo số vị trí hợp lệ. Không cần mặt nạ attention |
| Dropout 0,1 trong `PositionalEncoding` và Transformer | Quên `eval()` khi lấy mẫu làm chất lượng giảm khó thấy | Gọi `model.eval()` trước khi sinh; thêm vào test hợp đồng |
| 1000 bước lấy mẫu, mỗi mẫu thời gian là một token | Chi phí sinh lớn | Dùng DDIM (`sampling_timesteps`, thử 50), chọn số bước sau thí nghiệm nhỏ |
| `clip_denoised = False`, bỏ chuẩn hóa \[-1, 1\] | Biên độ đỉnh R sau z-score có thể có đuôi nặng | Xem phân phối max\|x\|; nếu đuôi dài, dùng một hằng số co chung cố định cho cả tập, không co theo từng mẫu |
| Chỉ nhận x và t | Khớp với thiết kế không điều kiện theo lớp | Không sửa. Nhóm độ dài thể hiện qua kích thước đầu vào |

**Chi phí và checkpoint:**

- Bậc độ lớn: DS1 có khoảng 50 nghìn nhịp, nên khoảng 50 nghìn đoạn ở bước nhảy 1. Sinh bấy nhiêu mẫu với 1000 bước tốn cỡ vài giờ A100 mỗi lần; DDIM 50 bước giảm khoảng 20 lần. CHỜ: đo thời gian thực trên một batch nhỏ rồi cập nhật ngân sách.
- Siêu tham số CHỜ điền: `latent_dim`, `ff_size`, số lớp, số head, `timesteps`, learning rate, batch, số bước huấn luyện. Mặc định giữ `objective = pred_noise` và lịch beta cosine như mã.
- Lưu checkpoint định kỳ lên Drive và có logic tiếp tục huấn luyện, vì phiên Colab có thể bị ngắt.
- Chọn checkpoint theo một quy tắc đặt trước: chỉ số chính của E1 trên tập validation thật cố định. Các chỉ số khác chỉ để chẩn đoán.



### **Parameters:** Hyperparameters và configuration.
### **Data Pipeline:** Loading, preprocessing, splitting và augmentation.

**Baseline (R1):**

1. Dữ liệu, 
2. Tiền xử lý: lọc Butterworth thông dải 0,5 đến 40 Hz, bậc 2, lọc hai chiều (zero-phase, `sosfiltfilt`); **z-score mặc định** theo bản ghi, `(x - mean) / (std + eps)` (phương sai đơn vị, phù hợp giả định nhiễu Gaussian của diffusion). `robust_zscore` là tùy chọn ablation: `(x - median) / (max(IQR / 1.349, 0.5 * std) + eps)`. 
**Câu hỏi**: 
  - Tính khả nghịch (intertibility) cùa dữ liệu : có khả năng tái tao dữ liệu sau khi chuẩn hóa 
  - padding: 
    - đường đẳng điện
    - hoặc không vượt quá đỉnh gây nhầm lẫn hình thái 
3. Cửa sổ cố định: 512 aligned R-peak samples, 
4. Batch tĩnh, 
5. Huấn luyện, 
6. **Sinh mẫu** (DDIM 50 bước), 
????
<!-- 7. **Lọc hợp lệ** (đúng một đỉnh R neo cho adaptive; đủ số đỉnh khai báo cho fixed),  -->
<!-- 8. Hậu xử lý,  -->
<!-- 9. Wrapper rồi gán nhãn (nhịp neo cho adaptive),  -->
10. Evaluate, 
11. Hiệu quả downstream.

<!-- **Main (R3, R4):** -->
<!---->
<!-- 1. Dữ liệu, 2. Tiền xử lý, 3. Cửa sổ thích nghi một nhịp lấy từ annotation, 4. Batch theo nhóm độ dài, 5. Huấn luyện, 6. **Sinh mẫu theo nhóm độ dài**, 7. **Lọc hợp lệ** (đúng một đỉnh R neo), 8. Wrapper rồi gán nhãn, 9. Chỉ số, 10. Hiệu quả downstream. -->

###  **Interfaces:** Module inputs, outputs và dependencies.

**Module Contract:**

| Module | Vào và ra | Học từ tập nào | Phải lưu |
| --- | --- | --- | --- |
| Preprocess | Bản ghi thô thành bản ghi sạch | Không học | Tham số lọc, mean và std mỗi bản ghi |
| Segment-fixed | Bản ghi sạch thành (N, C, 512) | Không học | Chỉ số bản ghi, vị trí bắt đầu, số đỉnh R mỗi cửa sổ |
| Segment-adaptive | Bản ghi sạch và R-peak annotation thành (N,) mảng biến độ dài + record một nhịp | Không học cụm/co giãn; R-peak từ annotation, anchor tinh chỉnh bằng `argmax|x-median|` | `signal, length, r_idx, rr_pre, rr_post, y_bin, y_aami, record_id` trong trace + cache |
| Validity CNN | Đoạn thành P(valid) | Train (group K-fold) | Ngưỡng, tỉ lệ giữ lại theo lớp AAMI |
| Generator | Nhiễu (và độ dài nhóm) thành mẫu sinh | Train | Checkpoint, seed, số bước lấy mẫu |
| Post-process | Mẫu sinh thành mẫu ở thang gốc, đã bỏ padding | Không học | Phép đảo, độ dài |
| Labeler | Mẫu một nhịp thành soft-label (nhịp neo) | Chỉ dữ liệu thật của train | Tham số hiệu chỉnh (fit trên validation) |
| Evaluator | Mẫu thành AUROC và chỉ số | Train; chọn trên validation | Seed, bảng theo lớp và theo nhóm |

Mỗi module có một test hợp đồng nhỏ: kiểm tra shape, NaN, phạm vi biên độ, cửa sổ adaptive chứa đúng một R neo và `length ∈ [144, 540]`, baseline B1b đúng 288 mẫu nguồn padded lên 512, và phép chuẩn hóa/khử chuẩn hóa khứ hồi xấp xỉ nguyên bản. Khi nhờ AI viết code, đưa kèm bảng này và bản đồ rò rỉ.

## 3. Implementation Scope
- Các module cần xây dựng hoặc chỉnh sửa.
- Cấu trúc thư mục và vị trí lưu artifacts.
- Các thành phần được phép tái sử dụng.
- Các thành phần không được phép thay đổi.

**Bản đồ rò rỉ**

Quy tắc chung: không thành phần nào được fit hoặc chọn trên test, và mọi bước học chỉ thấy các bản ghi được phép theo bảng.

| Thành phần | Fit trên | Chọn hoặc hiệu chỉnh trên | Test |
| --- | --- | --- | --- |
| Tiền xử lý | Không fit chung; tham số tính theo từng bản ghi | Không | Áp dụng cho từng bản ghi |
| CNN validity | Train (group K-fold, dự đoán out-of-fold) | Validation (checkpoint cuối, ngưỡng) | Chỉ suy luận |
| Nhóm độ dài cho batch (bucket theo độ dài) | Không fit; suy ra trực tiếp từ `length` của cửa sổ | Không | Chỉ áp dụng quy tắc đã đóng băng |
| Generator | Train | Validation (chọn checkpoint) | Không dùng |
| Mô hình gán nhãn | Train thật | Validation (hiệu chỉnh) | Chỉ suy luận |
| Bộ mã hóa Context-FID | Train | Validation | Chỉ suy luận |
| Evaluator | Train thật, cộng dữ liệu sinh ở các run có sinh | Validation | Chỉ suy luận |
| Báo cáo cuối | Không | Không | Một lần duy nhất |

**Các quy tắc đi kèm:**

- Các đoạn của cùng một bản ghi không được nằm ở nhiều tập. Dữ liệu sinh chỉ đến từ generator huấn luyện trên train.
- Validation nội bộ DS1 chỉ có 4 bản ghi nhưng phục vụ nhiều mục đích (CNN, generator, hiệu chỉnh, evaluator). Hạn chế số lần chọn trên validation và nêu rủi ro quá khớp validation trong phần hạn chế. DS2 test bị khóa cứng, không được mở trong lúc huấn luyện hay chỉnh siêu tham số.
- Ghi nhật ký mỗi lần truy cập test. Test chỉ được mở sau khi toàn bộ cấu hình, ngưỡng và quy tắc kết luận đã đóng băng.

## 4. Scientific Constraints
- Tuân thủ chính xác experimental protocol.
- Không tự ý thay đổi dataset, labels, data split hoặc evaluation metrics.
- Không gây data leakage giữa các tập dữ liệu.
- Không sử dụng test set để lựa chọn hyperparameters.
- Không tự ý thay thế thuật toán hoặc kiến trúc.
- Phân biệt paper-supported parameters và implementation assumptions.
- Không tạo ra kết quả, citations hoặc experimental evidence giả.

## 5. Verification & Testing
- Unit tests cho từng module.
- Integration tests cho toàn bộ pipeline.
- Data integrity và leakage checks.
- Shape, type và numerical correctness.
- Reproducibility checks.
- Smoke test và full experiment validation.

 **Ma trận thí nghiệm và đối chứng**

Mỗi run chỉ đổi một yếu tố so với run đối chiếu. Trước khi chạy, ghi dự đoán và quy tắc kết luận của run vào sổ thí nghiệm; nếu kết quả khác dự đoán thì đó là thông tin cần phân tích, không phải lý do chỉnh giả thuyết cho khớp.

| Run | Cửa sổ | CNN lọc | Nhãn | Phép so | Tách ra |
| --- | --- | --- | --- | --- | --- |
| R0 | Không có | Không có | Thật | Chỉ dữ liệu thật | Cận dưới |
| R1 | Fixed | Không | Cứng | Baseline sinh | Nền |
| R2 | Fixed | Có | Cứng | R2 trừ R1 | Tác dụng của lọc bằng CNN |
| R3 | Adaptive | Có | Cứng | R3 trừ R2 | Tác dụng của cửa sổ thích nghi |
| R4 | Adaptive | Có | Mềm | R4 trừ R3 | Tác dụng của soft-label |
| R5 | Fixed | Có | Mềm | R5 trừ R2 | Soft-label ở cửa sổ cố định (bỏ nếu thiếu thời gian) |

**Đối chứng bổ sung:**

| Mã | Nội dung | Mục đích |
| --- | --- | --- |
| C-lin | Adaptive với nội suy tuyến tính so với co giãn phi tuyến theo vùng | Kiểm tra phi tuyến có đáng chi phí không |
| C-dist | Gán soft-label bằng cùng mô hình gán nhãn cho dữ liệu thật tăng cường truyền thống (jitter, scaling), so với dữ liệu sinh | Tách tác dụng chưng cất khỏi tác dụng của dữ liệu sinh |
| C-pad | Ba kiểu padding trên đoạn thật của validation, không huấn luyện sinh | Chọn kiểu padding bằng ba số đo |
| C-real | Thay phần dữ liệu sinh bằng lượng dữ liệu thật tương đương | Trần của tăng cường |
| C-paced | Cấu hình tốt nhất, thêm 4 bản ghi paced vào train | Độ bền với nhịp paced |

**Kiểm tra tối thiểu trước khi tin kết quả:**

- Overfit một batch nhỏ: mô hình phải học thuộc được.
- Huấn luyện classifier với nhãn bị xáo trộn: AUROC phải rơi về mức ngẫu nhiên. Nếu vẫn cao thì có rò rỉ.
- Assert shape, NaN, phạm vi biên độ, số đỉnh R trong đoạn.
- Xem bằng mắt vài mẫu ngẫu nhiên ở mỗi giai đoạn.
- Chạy lại cùng seed phải ra cùng kết quả.

**Seed:** mỗi cấu hình một seed huấn luyện mô hình sinh (giới hạn do ngân sách, ghi vào hạn chế); ba seed cho phần rẻ (lấy mẫu, gán nhãn, evaluator). Nếu thiếu thời gian, ưu tiên R0 đến R4.

**Evaluate: chỉ số, giao thức, quy tắc quyết định**
Chỉ số được xếp tầng để không chọn chỉ số theo kết quả. Mọi chỉ số tính trên một biểu diễn chung cho cả hai nhánh, kèm nền "thật so với thật" (chia tập thật làm hai nửa, đo cùng chỉ số) và cùng số mẫu giữa các nhánh.

| Tầng | Chỉ số | Vai trò |
| --- | --- | --- |
| Chính (khai báo trước) | Một chỉ số hai tập cho E1 (Context-FID hoặc MMD) và AUROC của TSTR cho E2, E3 | Quyết định kết luận |
| Phụ | Coverage, density, alpha-precision, beta-recall, discriminative score, TRTS, FED | Giải thích vì sao |
| Chẩn đoán | Spectral entropy, Shannon entropy, FFT MAE, ACF, thống kê KS, sig-W1, DTW, PCA, t-SNE, traces, FFT spectrum | Phát hiện kiểu lỗi, định tính |

**Điều chỉnh vì sinh không điều kiện (không có cặp mẫu):**

- RMSE và DTW tính tới láng giềng gần nhất trong tập thật (trên mẫu con vì DTW đắt). Dùng để đo độ mới và ghi nhớ, không phải độ chính xác.
- FFT MAE và FFT spectrum so phổ công suất trung bình (hoặc trung vị) của hai tập, không so từng cặp.
- KS báo cáo thống kê KS (kích cỡ khác biệt); nếu dùng p-value thì hiệu chỉnh đa kiểm định, vì số mẫu lớn làm p-value luôn nhỏ.
- Chỉ số Fréchet nhạy với cỡ mẫu và số chiều: cân bằng số mẫu giữa các nhánh, cân nhắc thêm KID hoặc MMD không chệch. "FED" hiểu là FID cho ECG; "AFC" hiểu là ACF (hàm tự tương quan).
- Shannon entropy tính trên phân phối biên độ (CHỜ: xác nhận định nghĩa).
- Chỉ số lâm sàng cụ thể: khoảng RR, độ rộng QRS, biên độ R, tỉ lệ đoạn sinh có đúng một đỉnh R neo hợp lệ (adaptive) và phân phối số đỉnh R mỗi cửa sổ (baseline cố định); so phân phối bằng KS và Wasserstein.

**Biểu diễn chung:** đảo co giãn về thang thời gian gốc, rồi resample tuyến tính về 512 mẫu, kèm độ dài gốc làm đặc trưng phụ ở cả hai nhánh. Mô hình gán nhãn dùng bộ chuyển đổi riêng của nó. Kiểm chứng: tỉ lệ nhãn giữ nguyên của mô hình gán nhãn trên dữ liệu thật trước và sau biến đổi phải sát 100%.

**Giao thức downstream:**

- TSTR là chính, TRTS là phụ. Bài toán là phân loại nhị phân N so với bất thường.
- E3 chạy ở 10%, 25%, 50%, 100% dữ liệu thật và 0, 0,25×, 0,5×, 1× dữ liệu sinh so với lượng thật đang dùng.
- Dữ liệu sinh được gán nhãn cứng (argmax) hoặc mềm (soft-label) tùy cấu hình; evaluator khác mô hình gán nhãn.
- Mọi kết luận kèm khoảng tin cậy bootstrap theo bản ghi và kết quả từng bản ghi.
- E2 dùng kiểm định tương đương (TOST) với biên δ khai báo trước (CHỜ). Với test 21 bản ghi, khoảng tin cậy vẫn rộng nên có thể không chứng minh được tương đương dù mô hình tốt; "không loại trừ được tương đương" là kết quả hợp lệ.

**Theo dõi trong huấn luyện (đo trên tập validation thật cố định, tần suất cố định):** PCA và t-SNE (chỉ định tính, fit chung thật và sinh), traces mẫu, FFT spectrum, MMD (bandwidth theo median heuristic, cố định), ACF, spectral entropy, FFT MAE.

**Khi chọn bản tốt nhất hoặc bản cuối:** hiệu quả downstream, độ trung thực, độ đa dạng, thống kê tính hợp lệ lâm sàng. Báo cáo theo lớp và theo nhóm độ dài khi mỗi nhóm đủ mẫu.

**Kiểm tra ghi nhớ:** khoảng cách láng giềng gần nhất giữa mẫu sinh với train và với validation, để phân biệt "sinh" với "chép".


## 6. Deliverables
- Source code.
- Configuration files.
- Unit/integration tests.
- Training and evaluation scripts.
- Logs, checkpoints và experimental outputs.
- Documentation và reproduction instructions.

## 7. Acceptance Criteria
Implementation chỉ được xem là hoàn thành khi:
- Đúng với Research Specification.
- Tất cả critical tests đều đạt.
- Experimental protocol được thực hiện chính xác.
- Có thể tái lập kết quả từ configuration và documented commands.
- Các deviations và assumptions được ghi lại.


**Phương án nhanh cho bảy lỗ hổng**

| # | Lỗ hổng | Phương án nhanh | Rủi ro chấp nhận |
| --- | --- | --- | --- |
| 1 | Thiếu sinh mẫu và lọc | Sinh theo tỉ lệ nhóm độ dài của train, số mẫu bằng 1× train. Lọc bằng find\_peaks: đúng một đỉnh R neo cho nhánh adaptive (hoặc đúng hai đỉnh cho baseline cố định), độ nổi tối thiểu theo z-score (CHỜ: ngưỡng). Báo tỉ lệ nhận theo nhóm và theo lớp | Lọc kéo phân phối về mẫu dễ; ghi vào giới hạn |
| 2 | Wrapper gán nhãn có thể bị vòng tròn | Wrapper chỉ chuyển định dạng tất định (ngược co giãn, resample về độ dài đầu vào của bộ gán nhãn, chuẩn hóa như lúc huấn luyện). Tiêu chí duy nhất: khứ hồi trên 500 đoạn thật của validation (qua cùng chuỗi biến đổi như mẫu sinh, rồi wrapper, rồi bộ gán nhãn) lệch trung bình | Δp |
| 3 | Detector chưa xác định | Bỏ mô hình học. Ranh giới vùng là đỉnh R cộng độ lệch cố định (QRS ±40 ms). Đoạn thật lấy đỉnh từ annotation, đoạn sinh lấy từ find\_peaks. CNN validity thành tùy chọn P2 | Phân đoạn thích nghi dựa vào annotation chuẩn nên chưa chứng minh được tính tự động; ghi rõ. Chạy thử xqrs\_detect trên 3 bản ghi để cho thấy độ dài đoạn gần như trùng |
| 4 | Chưa chứng minh "sinh không phải augmentation" | Dùng C-dist có sẵn (augmentation truyền thống, cùng số mẫu) và thêm biến thể nhãn cứng. Thêm kiểm ghi nhớ C-mem: khoảng cách láng giềng gần nhất trong PCA 64 chiều (đoạn đã resample về 512, z-score) từ mẫu sinh đến train, so với từ validation đến train; báo tỉ lệ mẫu sinh gần hơn phân vị 5% của validation | Khoảng cách PCA thô chỉ bắt được sao chép gần nguyên bản |
| 5 | Downstream thiếu chế độ khan hiếm; retrieval chưa định nghĩa | P0: bổ sung dữ liệu sinh vào 100% train. P1: một chế độ khan hiếm, trong đó cả mô hình sinh lẫn bộ phân loại chỉ thấy một tập con (nếu mô hình sinh đã thấy phần bị giấu thì thiếu dữ liệu là giả). Thiếu hẳn một lớp để P2. Retrieval đưa ra khỏi phạm vi, ghi là hướng mở | Không chứng minh được "bù dữ liệu thiếu" nếu hết thời gian; cần xác nhận tiêu đề với giáo viên hướng dẫn |
| 6 | Sinh không điều kiện, lớp hiếm | Đo tỉ lệ lớp của mẫu sinh (qua bộ gán nhãn) và báo cáo. P0 không lọc theo nhãn. P1: sinh 3× rồi chọn theo nhãn mềm để cân bằng, chạy riêng và gắn nhãn "có chọn lọc" | S (2,8% train) và F (1,6%) có thể gần như vắng trong mẫu sinh |
| 7 | Nhánh baseline chưa có đường gán nhãn | Cửa sổ B1a 512 mẫu tâm R: 47,8% train và 46,7% test chứa đúng một đỉnh R; 52,2% / 53,3% chứa từ hai đỉnh; không có cửa sổ 0 đỉnh. Nếu baseline đòi đúng hai đỉnh thì khoảng 47% cửa sổ train "không gán được"; nếu đòi một đỉnh thì phải bỏ phần nhịp thứ hai trong cửa sổ | Baseline chỉ được đánh giá trên cửa sổ gán nhãn được; phân bố 47,8/52,2 tự nó ủng hộ cửa sổ một nhịp |

**Ma trận chạy và đối chứng sau cắt gọt**

| Mục | Mức | Ghi chú |
| --- | --- | --- |
| R0 (chỉ dữ liệu thật) | P0 | Cận dưới |
| R1 (fixed, nhãn cứng) | P0 | Nền |
| R3 (adaptive từ annotation, nhãn cứng) | P0 | R3 trừ R1 chỉ còn đo tác dụng của cửa sổ thích nghi, vì CNN lọc đã bỏ khỏi bộ so sánh |
| R4 (adaptive, nhãn mềm) | P0 | R4 trừ R3 đo tác dụng của nhãn mềm; dùng chung mẫu sinh với R3 |
| R5 (fixed, nhãn mềm) | P1 | Tách tác dụng cửa sổ khỏi nhãn mềm |
| R2 (fixed, CNN lọc) | P2 | Chỉ khi làm CNN validity |
| C-dist, C-real, C-pad, C-mem | P0 | Không cần huấn luyện mô hình sinh |
| C-lin (đồng nghĩa C-uniform ở khung luận văn) | P0 bản rẻ, P2 bản đầy đủ | Bản rẻ: đo độ dịch xác suất của bộ gán nhãn dưới co giãn đều và co giãn theo vùng trên đoạn thật. Bản đầy đủ cần thêm một lần huấn luyện mô hình sinh |
| C-paced | P1 | Cấu hình tốt nhất cộng 4 bản ghi paced |



## 8. Execution Rules
- Inspect repository trước khi chỉnh sửa.
- Không ghi đè hoặc xóa raw data.
- Không tự quyết định khi yêu cầu mâu thuẫn hoặc thiếu thông tin ảnh hưởng đến tính khoa học.
- Báo cáo rõ các vấn đề chưa giải quyết.
- Không tuyên bố hoàn thành khi chưa thực hiện verification.

## 9. Final Report
Báo cáo:
- Files/modules đã thay đổi.
- Implementation decisions và căn cứ.
- Tests đã chạy và kết quả.
- Experimental configuration.
- Deviations so với specification.
- Limitations và unresolved issues.
- Instructions để tái lập.
