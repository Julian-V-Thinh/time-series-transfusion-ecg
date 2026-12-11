# Research Specification

## 1. Problem & Motivation
- **Problem:** Tạo sinh các beat ECG có tính chân thực cao, mang ý nghĩa trong việc hỗ trợ các task downstream 
- **Research Gap:** Họ mô hình Gan thiếu tính ổn định thường được cần xem xét kỹ càng trong việc đánh giá lâm sàn, dễ dàng model colapse. Họ mô hình diffusion thì sinh chậm hơn nhưng được đảm về độ chân thực. Bên cạnh đó các nghiên cứu trước đó đều sử dụng fixed windowing nên sử dụng adaptive RR interval 
- **Motivation:** Lý do và ý nghĩa của nghiên cứu
  Tính bảo mật và nhu cầu không tương xứng nên cần giải pháp sinh dữ liệu tổng hợp

## 2. Research Objectives
- **Aim:** Mục tiêu tổng quát.
- **Research Questions:** Các câu hỏi nghiên cứu.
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
| E1 Chân thực | Dữ liệu sinh có giống dữ liệu thật không | Context-FID hoặc MMD (CHỜ: chọn một) và tỉ lệ đoạn sinh có đúng hai đỉnh R hợp lệ |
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

## Một số thống kê (AI run): tìm bảng tổng hợp lại

| Tập | Đoạn | N | S | V | F | Q | Bất thường |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Train (DS1, 22 bản ghi) | 50.955 | 42.247 | 1.414 | 6.461 | 819 | 14 | 17,1% |
| DS2 (22 bản ghi) | 49.646 | 40.166 | 2.458 | 6.247 | 763 | 12 | 19,1% |
| Paced (4 bản ghi) | 8.749 | 324 | 0 | 267 | 0 | 8.158 | 96,3% |

**Tỉ lệ cửa sổ cố định 512 mẫu chứa 0, 1, 2 trở lên đỉnh R**

| Tập | 0 đỉnh | 1 đỉnh | 2 đỉnh trở lên |
| --- | --- | --- | --- |
| Train | 0,5% | 26,4% | 73,1% |
| DS2 | 0,9% | 29,8% | 69,3% |
| Paced | 0,0% | 27,7% | 72,3% |

**Gom nhóm theo dung sai (tham chiếu là train)**

| Dung sai | Số nhóm | Nhóm lớn (từ 100 đoạn) | Đoạn train nằm ngoài nhóm lớn | DS2 ngoài nhóm lớn |
| --- | --- | --- | --- | --- |
| ±1,5% | 78 | 35 | 1,5% | 3,1% |
| ±2,5% | 53 | 24 | 0,7% | 2,4% |
| ±5% | 30 | 13 | 0,4% | 2,4% |

- Độ dài đoạn train: p5 = 394, trung vị = 557, p95 = 825, p99 = 914 mẫu. Trung vị đã vượt 512, nên cửa sổ cố định cắt cụt nhiều đoạn hai nhịp; khoảng 1/4 cửa sổ 512 chỉ chứa một đỉnh R.
- Mặc định giữ ±2,5% (24 nhóm lớn, trung bình khoảng 2.100 đoạn, nhóm lớn nhất 7.021); ±5% chỉ là phân tích độ nhạy.
- Mô phỏng padding ở ±2,5%: loại 0,74% train và 2,36% DS2 khi P\_max = 0; P\_max = 0,10 còn 0,40% train. Lớp bất thường bị loại 2,2% so với 0,44% của lớp N khi P\_max = 0, nên cần P\_max = 0,10 để cả hai dưới 1%.
- Padding gần như không cứu được DS2: các đoạn bị loại là ngoại lai dài (S bị loại khoảng 9%), không có nhóm dài hơn để đệm. Việc loại chỉ ảnh hưởng tập huấn luyện sinh; tập đánh giá thật nên giữ đủ và ghi riêng số đoạn không vào nhóm.
- Q không vắng mặt: 14 đoạn train, 12 đoạn DS2; vẫn gom vào lớp bất thường.
- Số S ở DS2 gấp 1,7 lần ở train (2.458 so với 1.414), và 1.655 trong số đó thuộc bản ghi 232: kết quả theo lớp S ở test phụ thuộc gần hết vào một bệnh nhân, cần báo cáo kèm khoảng tin cậy theo bản ghi.
- Paced đẩy tỉ lệ bất thường của train từ 17,1% lên 28,7% và gần như toàn Q; giữ paced làm trục kiểm tra độ bền riêng, không trộn vào train chính.
- Vẫn chưa biết: biên an toàn thật của CNN (cần dữ liệu tín hiệu), và liệu hệ số 0,5, 0,6 có đúng như bài báo.
