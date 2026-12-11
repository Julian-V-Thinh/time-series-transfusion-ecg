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
| Train (DS1) | 22 | 101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122, 124, 201, 203, 205, 207, 208, 209, 215, 220, 223, 230 | Huấn luyện CNN (group K-fold bên trong), mô hình sinh, mô hình gán nhãn, evaluator |
| Test | 17 | 100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210, 212, 213, 214, 219, 221, 222, 228, 231*, 232, 233, 234 | Báo cáo cuối, chạm một lần |
| Paced (trục riêng) | 4 | 102, 104, 107, 217 | Chỉ thêm vào train ở kịch bản kiểm tra độ bền |

DS2 gốc gồm 22 bản ghi: 100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210, 212, 213, 214, 219, 221, 222, 228, 231, 232, 233, 234. Tổng 22 + 5 + 17 + 4 = 48. Danh sách DS1 ở trên lấy từ bài Mousavi sau khi bỏ bản ghi 101 bị chép trùng, nên cần đối chiếu với bài gốc de Chazal (2004) trước khi khóa. Các con số "22+4" và "22+4+4" bạn nêu trước đó cần ánh xạ lại vào bảng này.
201 và 202 luôn đi cùng nhau vì thuộc cùng 1 bệnh nhân 


**Ba loại nhãn, không được nhầm:**

| Nhãn | Giá trị | Nguồn | Dùng ở đâu |
| --- | --- | --- | --- |
| Validity | Valid / Non-valid | Vị trí R từ annotation cùng mẫu dịch tâm và cắt cụt kiểu Niroshana, chỉ trên train | Huấn luyện CNN phân đoạn |
| AAMI | N, S, V, F, Q | Annotation (dữ liệu thật); đầu ra mô hình gán nhãn (dữ liệu sinh) | Trung gian |
| Nhị phân | Bình thường (N) / bất thường (S, V, F, Q) | Ánh xạ từ AAMI | Downstream |

**Quy tắc đi kèm:**

- Chia theo bản ghi trước mọi bước có học. K-fold của CNN dùng group K-fold phân tầng và nằm bên trong train.
- Chọn kênh đầu tiên
- Test chỉ 17 bản ghi nên phương sai theo bản ghi lớn. Báo cáo khoảng tin cậy bootstrap theo bản ghi và kết quả từng bản ghi.
- Khóa split vào `artifacts/splits/` (ID bản ghi và hash), không sửa sau khi chạy thí nghiệm đầu tiên.

### **Method:** Thuật toán, architecture và mathematical formulation.

#### Phân đoạn thích nghi hai nhịp

Mỗi đoạn gồm left\_i, R\_i, R\_{i+1}, right\_{i+1} nên luôn có đúng hai đỉnh R. CNN phát hiện nhịp dựa trên Niroshana và cộng sự (2023, Scientific Reports), được sửa để phân đoạn quanh khoảng RR thay vì quanh một đỉnh R.

**Đoạn và nhãn**

- Bước nhảy 1 khi huấn luyện. Tập tham chiếu cho các chỉ số hai tập dùng bước nhảy 2 (không chồng lấn) để mẫu gần độc lập.
- Nhãn đoạn: bất thường nếu một trong hai nhịp bất thường; soft-label của đoạn là giá trị lớn hơn trong hai xác suất bất thường. Chỉ chuyển sang nhãn của nhịp neo i nếu mô hình gán nhãn kém rõ rệt trên nhịp thứ hai ở validation.

**CNN validity**

- Tái hiện kết quả của bài gốc trước khi sửa sang hai nhịp (bài báo cáo 99,08% độ chính xác phát hiện nhịp và 99,25% độ chính xác biên). Khi đó sai lệch về sau là do thay đổi của bạn, không phải lỗi cài đặt.
- Thử ba kiến trúc. Tiêu chí chọn chính: F1 phát hiện nhịp so với annotation (với dung sai thời gian định trước) và độ chính xác biên, đo trên cùng một tập. Độ chính xác phân loại cửa sổ chỉ là chỉ số phụ.
- Chọn checkpoint hai tầng: chọn kiến trúc theo trung bình out-of-fold; lấy checkpoint tốt nhất mỗi fold; rồi đánh giá thuật toán của tất cả checkpoint fold trên cùng một tập (validation) để chọn bản cuối, hoặc huấn luyện lại trên toàn bộ train. Không so các fold với nhau bằng validation riêng của từng fold.
- MIT-BIH không có ground truth cho biên đoạn. Dùng quy tắc xấp xỉ (mỗi nhịp có QRS trọn vẹn, biên không cắt vào QRS) cộng kiểm tra thủ công một mẫu ngẫu nhiên; ghi cỡ mẫu và người chấm.
- Phân đoạn các bản ghi train bằng dự đoán out-of-fold, rồi đo độ khác biệt phân phối đoạn giữa train và test.
- Báo cáo recall của CNN theo từng lớp AAMI. Nếu CNN loại oan nhịp bất thường thì dữ liệu sinh sẽ thiếu đúng phần quan trọng nhất.

**Nhóm độ dài và dung sai**

- Gom nhóm theo phân phối độ dài. Dung sai co giãn là ±2,5% (giá trị suy ra từ ràng buộc ở mục "Co giãn theo thành phần" ngay dưới, không phải hằng số cứng). Đã đo trên DS1 (5/12/2026): 53 nhóm ở ±2,5%, trong đó 24 nhóm lớn (từ 100 đoạn) chứa 99,3% đoạn train.
- Mỗi đoạn đi qua ba bước: (1) nếu có nhóm trong ±2,5% thì co giãn về độ dài đích; (2) nếu không, padding lên nhóm dài gần nhất khi lượng padding không quá P\_max; (3) nếu không, loại đoạn.
- P\_max là giá trị nhỏ nhất sao cho tổng tỉ lệ loại không quá 5% và tỉ lệ loại giữa các lớp chênh không quá 1,5 lần (hoặc cả hai dưới 1%) (đã đo: P\_max = 0,10 tại ±2,5% cho tổng loại 0,40% ở train, lớp N 0,29%, lớp bất thường 0,94%, cả hai dưới 1%; ở P\_max = 0 lớp bất thường bị loại 2,2%, gấp 5 lần lớp N). Nếu không đạt, tăng số nhóm hoặc nới dung sai, không tăng padding vô hạn.
- Nhóm quá ít mẫu chỉ được gộp khi vẫn nằm trong dung sai, nếu không thì loại. Báo cáo tỉ lệ loại theo từng lớp.
- Co giãn mặc định là nội suy tuyến tính: ở ±2,5%, một QRS 100 ms chỉ lệch khoảng 2,5 ms, nhỏ hơn một mẫu ở 360 Hz (khoảng 2,8 ms). Co giãn phi tuyến theo vùng (giữ nguyên QRS, co giãn đoạn ST-T) là một cấu hình riêng trong ablation.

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
2. Tiền xử lý: lọc Butterworth thông dải 0,5 đến 40 Hz, bậc 2, lọc hai chiều (zero-phase); z-score theo bản ghi và theo kênh. 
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
<!-- 7. **Lọc hợp lệ** (đúng hai đỉnh R trở lên),  -->
<!-- 8. Hậu xử lý,  -->
<!-- 9. Wrapper rồi gán nhãn (cửa sổ có hai đỉnh R trở lên),  -->
10. Evaluate, 
11. Hiệu quả downstream.

<!-- **Main (R3, R4):** -->
<!---->
<!-- 1. Dữ liệu, 2. Tiền xử lý, 3. Cửa sổ thích nghi lấy từ annotation (đoạn hai nhịp), 4. Gom nhóm độ dài, 5. Co giãn theo vùng với ranh giới từ đỉnh R cộng độ lệch cố định (bỏ mô hình học), 6. Batch tĩnh theo nhóm, 7. Huấn luyện, 8. **Sinh mẫu theo nhóm**, 9. **Lọc hợp lệ**, 10. Ngược co giãn, 11. Wrapper rồi gán nhãn, 12. Chỉ số, 13. Hiệu quả downstream. -->

###  **Interfaces:** Module inputs, outputs và dependencies.

**Module Contract:**

| Module | Vào và ra | Học từ tập nào | Phải lưu |
| --- | --- | --- | --- |
| Preprocess | Bản ghi thô thành bản ghi sạch | Không học | Tham số lọc, mean và std mỗi bản ghi |
| Segment-fixed | Bản ghi sạch thành (N, C, 512) | Không học | Chỉ số bản ghi, vị trí bắt đầu |
| Segment-adaptive | Bản ghi sạch và CNN thành (đoạn, nhóm g, độ dài gốc, độ dài đích L\_g) | Cụm và ngưỡng: train; CNN: dự đoán out-of-fold cho train | Traces trước và sau chuẩn hóa, tham số co giãn, lượng padding, nhãn nhóm |
| Validity CNN | Đoạn thành P(valid) | Train (group K-fold) | Ngưỡng, tỉ lệ giữ lại theo lớp AAMI |
| Generator | Nhiễu (và độ dài nhóm) thành mẫu sinh | Train | Checkpoint, seed, số bước lấy mẫu |
| Post-process | Mẫu sinh thành mẫu ở thang gốc, đã bỏ padding | Không học | Phép đảo, độ dài |
| Labeler | Mẫu hai nhịp thành soft-label | Chỉ dữ liệu thật của train | Tham số hiệu chỉnh (fit trên validation) |
| Evaluator | Mẫu thành AUROC và chỉ số | Train; chọn trên validation | Seed, bảng theo lớp và theo nhóm |

Mỗi module có một test hợp đồng nhỏ: kiểm tra shape, NaN, phạm vi biên độ, số đỉnh R trong đoạn bằng 2, và co giãn rồi đảo xấp xỉ nguyên bản. Khi nhờ AI viết code, đưa kèm bảng này và bản đồ rò rỉ.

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
| Cụm độ dài, dung sai, P\_max | Train | Validation | Chỉ áp dụng quy tắc đã đóng băng |
| Generator | Train | Validation (chọn checkpoint) | Không dùng |
| Mô hình gán nhãn | Train thật | Validation (hiệu chỉnh) | Chỉ suy luận |
| Bộ mã hóa Context-FID | Train | Validation | Chỉ suy luận |
| Evaluator | Train thật, cộng dữ liệu sinh ở các run có sinh | Validation | Chỉ suy luận |
| Báo cáo cuối | Không | Không | Một lần duy nhất |

**Các quy tắc đi kèm:**

- Các đoạn của cùng một bản ghi không được nằm ở nhiều tập. Dữ liệu sinh chỉ đến từ generator huấn luyện trên train.
- Validation chỉ có 5 bản ghi nhưng phục vụ nhiều mục đích (CNN, generator, hiệu chỉnh, evaluator). Hạn chế số lần chọn trên validation và nêu rủi ro quá khớp validation trong phần hạn chế.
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
- Chỉ số lâm sàng cụ thể: khoảng RR, độ rộng QRS, biên độ R, tỉ lệ đoạn có đúng hai đỉnh R hợp lệ; so phân phối bằng KS và Wasserstein.

**Biểu diễn chung:** đảo co giãn về thang thời gian gốc, rồi resample tuyến tính về 512 mẫu, kèm độ dài gốc làm đặc trưng phụ ở cả hai nhánh. Mô hình gán nhãn dùng bộ chuyển đổi riêng của nó. Kiểm chứng: tỉ lệ nhãn giữ nguyên của mô hình gán nhãn trên dữ liệu thật trước và sau biến đổi phải sát 100%.

**Giao thức downstream:**

- TSTR là chính, TRTS là phụ. Bài toán là phân loại nhị phân N so với bất thường.
- E3 chạy ở 10%, 25%, 50%, 100% dữ liệu thật và 0, 0,25×, 0,5×, 1× dữ liệu sinh so với lượng thật đang dùng.
- Dữ liệu sinh được gán nhãn cứng (argmax) hoặc mềm (soft-label) tùy cấu hình; evaluator khác mô hình gán nhãn.
- Mọi kết luận kèm khoảng tin cậy bootstrap theo bản ghi và kết quả từng bản ghi.
- E2 dùng kiểm định tương đương (TOST) với biên δ khai báo trước (CHỜ). Với test 17 bản ghi, khoảng tin cậy rộng nên có thể không chứng minh được tương đương dù mô hình tốt; "không loại trừ được tương đương" là kết quả hợp lệ.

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
| 1 | Thiếu sinh mẫu và lọc | Sinh theo tỉ lệ nhóm của train, số mẫu bằng 1× train. Lọc bằng find\_peaks: đúng hai đỉnh, cách nhau tối thiểu 100 mẫu, độ nổi tối thiểu theo z-score (CHỜ: ngưỡng). Báo tỉ lệ nhận theo nhóm và theo lớp | Lọc kéo phân phối về mẫu dễ; ghi vào giới hạn |
| 2 | Wrapper gán nhãn có thể bị vòng tròn | Wrapper chỉ chuyển định dạng tất định (ngược co giãn, resample về độ dài đầu vào của bộ gán nhãn, chuẩn hóa như lúc huấn luyện). Tiêu chí duy nhất: khứ hồi trên 500 đoạn thật của validation (qua cùng chuỗi biến đổi như mẫu sinh, rồi wrapper, rồi bộ gán nhãn) lệch trung bình | Δp |
| 3 | Detector chưa xác định | Bỏ mô hình học. Ranh giới vùng là đỉnh R cộng độ lệch cố định (QRS ±40 ms). Đoạn thật lấy đỉnh từ annotation, đoạn sinh lấy từ find\_peaks. CNN validity thành tùy chọn P2 | Phân đoạn thích nghi dựa vào annotation chuẩn nên chưa chứng minh được tính tự động; ghi rõ. Chạy thử xqrs\_detect trên 3 bản ghi để cho thấy độ dài đoạn gần như trùng |
| 4 | Chưa chứng minh "sinh không phải augmentation" | Dùng C-dist có sẵn (augmentation truyền thống, cùng số mẫu) và thêm biến thể nhãn cứng. Thêm kiểm ghi nhớ C-mem: khoảng cách láng giềng gần nhất trong PCA 64 chiều (đoạn đã resample về 512, z-score) từ mẫu sinh đến train, so với từ validation đến train; báo tỉ lệ mẫu sinh gần hơn phân vị 5% của validation | Khoảng cách PCA thô chỉ bắt được sao chép gần nguyên bản |
| 5 | Downstream thiếu chế độ khan hiếm; retrieval chưa định nghĩa | P0: bổ sung dữ liệu sinh vào 100% train. P1: một chế độ khan hiếm, trong đó cả mô hình sinh lẫn bộ phân loại chỉ thấy một tập con (nếu mô hình sinh đã thấy phần bị giấu thì thiếu dữ liệu là giả). Thiếu hẳn một lớp để P2. Retrieval đưa ra khỏi phạm vi, ghi là hướng mở | Không chứng minh được "bù dữ liệu thiếu" nếu hết thời gian; cần xác nhận tiêu đề với giáo viên hướng dẫn |
| 6 | Sinh không điều kiện, lớp hiếm | Đo tỉ lệ lớp của mẫu sinh (qua bộ gán nhãn) và báo cáo. P0 không lọc theo nhãn. P1: sinh 3× rồi chọn theo nhãn mềm để cân bằng, chạy riêng và gắn nhãn "có chọn lọc" | S (2,8% train) và F (1,6%) có thể gần như vắng trong mẫu sinh |
| 7 | Nhánh baseline chưa có đường gán nhãn | Cửa sổ 512 qua find\_peaks, lấy mọi cặp đỉnh liên tiếp trọn vẹn, qua wrapper, nhãn cửa sổ là giá trị lớn nhất. Cửa sổ dưới hai đỉnh là "không gán được" và báo tỉ lệ: 26,9% ở train (0,5% không đỉnh, 26,4% một đỉnh) | Baseline chỉ được đánh giá trên cửa sổ gán nhãn được; con số 26,9% tự nó cũng là kết quả ủng hộ cửa sổ thích nghi |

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
