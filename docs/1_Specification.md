# Research Specification

## 1. Problem & Motivation
- **Problem:** Tạo sinh các beat ECG có tính chân thực cao, mang ý nghĩa trong việc hỗ trợ các task downstream 
- **Research Gap:** Họ mô hình Gan thiếu tính ổn định thường được cần xem xét kỹ càng trong việc đánh giá lâm sàn, dễ dàng model colapse. Họ mô hình diffusion thì sinh chậm hơn nhưng được đảm về độ chân thực. Bên cạnh đó các nghiên cứu trước đó đều sử dụng fixed windowing nên sử dụng adaptive RR interval 
- **Motivation:** Lý do và ý nghĩa của nghiên cứu
  Tính bảo mật và nhu cầu không tương xứng nên cần giải pháp sinh dữ liệu tổng hợp

## 2. Research Objectives
- **Aim:** Mục tiêu tổng quát.
- **Research Questions:** Các câu hỏi nghiên cứu.
  1. TransFusion có thể tạo sinh dữ liệu ECG mang tính chân thực hay không
  2. Adaptive RR interval có giúp biểu diễn được nhiều hơn hay không
  3. RR interval có giúp được được gì trong các tác vụ hạ nguồn hay không 

- **Hypotheses:** Giả thuyết cần kiểm chứng (nếu có).
- **Expected Contributions:** Đóng góp dự kiến.

## 3. Methodology
- **Approach:** Phương pháp tiếp cận.
- **Methods:** 
  1. Các thuật toán, 
  2. Mô hình 
  3. Đánh giá
- **Data:** Dataset, đặc điểm dữ liệu và đơn vị phân tích.
- **Preprocessing:** Tiền xử lý và chiến lược phân chia dữ liệu.
- **Experimental Design:** Thiết kế thí nghiệm và các baseline.

## 4. Evaluation Protocol
- **Tasks:** Các nhiệm vụ đánh giá.
- **Metrics:** Chỉ số và lý do lựa chọn.
- **Comparisons:** Các phương pháp cần so sánh.
- **Statistical Analysis:** Phương pháp phân tích thống kê và độ bất định.

## 5. Expected Outcomes
- Kết quả cần thu thập.
- Bảng biểu và hình ảnh cần xây dựng.
- Tiêu chí xác định giả thuyết được ủng hộ hoặc không được ủng hộ.


**quy tắc kết luận**

| Endpoint | Câu hỏi | Chỉ số chính (khai báo trước khi chạy) |
| --- | --- | --- |
| E1 Chân thực | Dữ liệu sinh có giống dữ liệu thật không | Context-FID hoặc MMD (CHỜ: chọn một) và tỉ lệ đoạn sinh có đúng một đỉnh R neo hợp lệ (nhánh adaptive) hoặc số đỉnh R khai báo trước (nhánh fixed) |
| E2 Thay thế | Huấn luyện chỉ bằng dữ liệu sinh có cho kết quả tương đương dữ liệu thật không | AUROC của TSTR trên test thật; kiểm định tương đương (TOST) với biên δ (CHỜ) |
| E3 Bổ trợ khi thiếu dữ liệu | Thêm dữ liệu sinh có giúp khi dữ liệu thật ít không | Đường cong AUROC theo 10%, 25%, 50%, 100% dữ liệu thật, có và không có dữ liệu sinh |

**Quy tắc kết luận (đặt trước khi chạy):**

- Kết luận "adaptive giúp" khi E1 cải thiện và ít nhất một trong E2, E3 cải thiện vượt khoảng tin cậy bootstrap theo bản ghi.
- Nếu không, báo cáo là kết quả hỗn hợp hoặc âm kèm phân tích nguyên nhân. Đây vẫn là kết quả hợp lệ.
- Không so trực tiếp con số E1 giữa hai nhánh, vì hai nhánh sinh ra hai loại đối tượng khác nhau. So mức chênh của mỗi nhánh so với nền "thật so với thật" của chính nó.

**Phạm vi tuyên bố:** phân loại nhị phân bình thường so với bất thường, MIT-BIH, giao thức liên bệnh nhân. Không khái quát ra "các nghiên cứu ECG" nói chung. Tên đề tài đang nhấn mạnh "cải thiện downstream", nên cần trao đổi với GVHD để tên khớp với endpoint chính.



## 6. Validity & Limitations
- Nguy cơ data leakage, bias và các vấn đề về tính hợp lệ.
- Các giả định nghiên cứu.
- Giới hạn của phương pháp và phạm vi kết luận.

## 7. Reproducibility
- Dataset/version.
- Code và configuration.
- Random seeds, dependencies và môi trường thực nghiệm.
- Các tài nguyên cần thiết để tái lập kết quả.

## 8. Thesis Mapping
- Introduction: Problem, Motivation, Research Gap, Objectives.

  - Nếu có thể tóm gọn nghiên cứu trong 1 câu nó sẽ là gì ?
  - Đưa ra 3 endpoint và đóng góp chính 

- Related Work: Scientific Evidence, Existing Methods.
  - ECG: RR interval, feature , diffusion, TransFusion, phân đoạn theo nhịp, đánh giá dữ liệu sinh
  - Bảng so sánh công trình và khoảng trống nghiên cứu: tham khảo từ scoping review
- Methodology: Proposed Approach, Experimental Design.
  - Sơ đồ luồng dữ liệu; bảng hợp đồng module; hình trước và sau chuẩn hóa độ dài cho vài nhóm 
  - Bảng phân hoạch bản ghi; bảng chỉ số theo tầng; bảng cấu hình để tái lập
- Results: Experimental Outcomes, Comparisons.
- Discussion: Interpretation, Contributions, Limitations.
  -
  - Khi nào hiệu quả, khi nào không, ghi nhớ và chưng cất, hạn chế 
- Conclusion: Findings and Future Work.
  - Trả lời câu hỏi nghiên cứu theo quy tắc kết luận đã đặt trước

**Trích dẫn bắt buộc đã biết:** Niroshana, Kuroda, Tanaka, Chen (2023), Scientific Reports (thuật toán cửa sổ thích nghi); Sikder, Ramachandranpillai, Heintz (2025), TransFusion (arXiv 2502.08671, mã Apache-2.0); Mousavi, Afghah, Acharya (2019), seq2seq (arXiv 1812.07421); de Chazal, O'Dwyer, Reilly (2004), giao thức liên bệnh nhân; MIT-BIH (Moody và Mark, 2001). 
 
**Những điều không được làm:**
-
- Bịa hoặc chọn lọc kết quả. Báo cáo cả cấu hình không cải thiện.
- Để rò rỉ dữ liệu test hoặc chọn siêu tham số bằng test.
- Trình bày mã tái sử dụng như của mình. Nêu rõ phần lấy từ TransFusion, phần lấy từ repo seq2seq và phần tự viết, kèm giấy phép.
- Sao chép câu chữ bài báo, kể cả khi dịch. Đọc, hiểu, viết lại bằng lời của mình và trích dẫn.
- Để AI viết phần đóng góp, kết quả hoặc nhận định, và nhận trích dẫn do AI đưa ra mà chưa tự mở bài.
- Nói "tương đương dữ liệu thật" khi chỉ có kết quả không có khác biệt rõ rệt.

**Nên làm:**

- Giữ nhật ký tìm kiếm tài liệu và nhật ký quyết định, đây là bằng chứng cho chương phương pháp.
- Dùng AI cho hàm tiền xử lý, vòng lặp huấn luyện, script vẽ hình, định dạng và soạn nháp từ ý bạn đã quyết, rồi tự kiểm bằng các bài kiểm tra tối thiểu.
- Chỉ dùng bộ dữ liệu mở và tuân thủ điều khoản sử dụng của PhysioNet.


-----

## Một số thống kê (AI run, split khóa 18/4/21)

Phân đoạn **một nhịp** (single-beat adaptive) trên split khóa. Nhãn lấy từ
annotation của nhịp neo; Q và non-beat bị loại khỏi N/S/V/F (cột "Bỏ nhãn").

| Tập (số bản ghi) | Đoạn | N | S | V | F | Bỏ nhãn | Bất thường |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Train nội bộ DS1 (18) | 41.576 | 37.510 | 721 | 2.944 | 391 | 10 | 9,8% |
| Validation nội bộ DS1 (4) | 9.721 | 8.872 | 171 | 653 | 25 | 0 | 8,7% |
| Test DS2 khóa (21) | 47.576 | 42.195 | 1.782 | 3.202 | 387 | 10 | 11,3% |
| Paced (4) | 8.761 | 506 | 0 | 227 | 0 | 8.028 | — (Q) |

- Cửa sổ adaptive một nhịp luôn nằm trong cổng `[144, 540]` mẫu. Train: p5 = 176,
  trung vị = 257, p95 = 391, p99 = 419, max = 448. Test: p5 = 191, trung vị = 257,
  p95 = 416, p99 = 443, max = 504. Trung vị khoảng 257 mẫu, thấp hơn nhiều so với
  512, nên cửa sổ cố định 512 thường chứa hơn một nhịp.
- Guard một nhịp giữ **đúng một R** trong 98,2% cửa sổ train và 97,9% cửa sổ
  test; 1,8–2,1% còn lại chứa 2 R do RR rất ngắn làm cửa sổ bị nới lên 144 mẫu,
  và dưới 0,05% chứa từ 3 R. Không có cửa sổ 0 R.
- **B1a cố định 512 mẫu tâm R** (dùng làm baseline): tỉ lệ cửa sổ chứa đúng 1 đỉnh
  R là 47,8% ở train, 46,7% ở test; chứa 2 đỉnh trở lên là 52,2% / 53,3%; không có
  cửa sổ 0 đỉnh. Paced: 91,2% một đỉnh, 8,8% từ hai đỉnh.
- **B1b một nhịp 108 + 180 = 288 mẫu**, edge-pad lên 512 với R tại mẫu 256: mỗi
  cửa sổ đúng một nhịp nguồn, nhưng đuôi pad là hằng số nên phải đánh dấu rõ khi
  tính các chỉ số phổ/ACF.
- S ở test gấp khoảng 2,5 lần train trong tập cửa sổ (1.782 so với 721). Trong
  1.782 cửa sổ S của test, **1.382 (77,6%) thuộc bản ghi 232**. Kết quả lớp S ở
  test vì vậy phụ thuộc phần lớn vào một bệnh nhân; phải báo cáo kèm khoảng tin
  cậy theo bản ghi và con số có/không có 232.
- Q gần như chỉ xuất hiện ở trục paced: 8.028/8.761 cửa sổ paced bị loại nhãn
  (Q/non-beat). Ở train và test chỉ có 10 cửa sổ mỗi tập bị loại. Q **không** được
  gộp vào lớp bất thường trong hợp đồng nhãn chính; paced giữ làm trục kiểm tra độ
  bền riêng, không trộn vào train chính.
- Vẫn chưa biết: biên an toàn thật của CNN (cần dữ liệu tín hiệu), và liệu hệ số
  0,45/1,45 và `K = 16` có đúng như bài báo trong mọi trường hợp.
