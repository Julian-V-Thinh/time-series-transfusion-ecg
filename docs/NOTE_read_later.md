## Metric để lựa chọn labeling model
soft-label để có thể đánh giá hiệu quả cho một mô hình downstream mang tính tổng quát 
Example: ResNet-1D | BiLTSM-CNN
balanced accurancy 
Macro-F1
Cohen’s kappa / MCC 
Confusion matrix 
Per-class sensitivity/recall, specificity, precision — đặc biệt nếu lớp abnormal hiếm. 
  AUROC — threshold-free, phù hợp so sánh tổng quát.
  AUPRC — dùng khi lớp dương hiếm/mất cân bằng.
  Brier score / ECE — nếu labeler có xác suất và bạn dùng ngưỡng; calibration quan trọng khi nhãn cứng được sinh ra từ threshold.


### Co giãn theo thành phần và cơ sở của dung sai

**Vấn đề của co giãn đều.** Nếu nén hoặc giãn cả đoạn cùng một hệ số, QRS, sóng P và ST-T đều bị coi là tỉ lệ với RR. Sinh lý không như vậy, nên đoạn hai nhịp được co giãn theo từng vùng, mỗi vùng có một độ đàn hồi e từ 0 (cứng) đến 1 (co giãn hết).

| Vùng (tính từ đỉnh R) | e | Cơ sở sinh lý | Mức chắc chắn |
| --- | --- | --- | --- |
| QRS: cửa sổ quanh mỗi đỉnh R, mặc định ±40 ms (khoảng ±14 mẫu ở 360 Hz); rộng hơn (khoảng ±70 ms) khi nhịp là V | 0 | Thời gian khử cực thất gần như không đổi theo nhịp tim; rộng ra do bệnh (V, block nhánh), không do RR | Cao |
| Sóng P và đoạn PR | 0,1 | Gần hằng; PR chỉ rút ngắn nhẹ khi nhịp nhanh | Trung bình |
| ST-T | 0,4 (khoảng 0,33 đến 0,5) | QT thay đổi theo RR theo luật lũy thừa QT = k·RR^γ; Fridericia dùng γ = 1/3, Bazett dùng γ = 1/2; giá trị thật phụ thuộc người và có độ trễ | Trung bình, cần kiểm |
| Đoạn nghỉ TP và phần lề | 1 | Phần hấp thụ lượng thay đổi RR còn lại | Cao |

**Công thức co giãn.** Đoạn dài L gồm các vùng độ dài L\_k, độ dài đích là T. Đặt λ = (T − L) / Σ(e\_k·L\_k) và độ dài mới của vùng k là L\_k·(1 + λ·e\_k). Hệ quả có thể kiểm bằng test: QRS giữ nguyên độ dài (sai không quá 1 mẫu); nếu mọi e = 1 thì trở về co giãn đều; phép co giãn đơn điệu, giữ hai đầu, và có phép ngược. Ước lượng sơ bộ: hai cửa sổ QRS chiếm khoảng 10 đến 15% độ dài trung vị 557 mẫu, nên phần đàn hồi thật chịu biến dạng lớn hơn dung sai danh nghĩa một chút.

**Ràng buộc cứng** (vi phạm thì không dùng):

- H1. QRS không bị co giãn (e = 0), vì độ dài QRS là đặc trưng của hình thái và là thứ CNN và bộ gán nhãn dựa vào.
- H2. Dung sai không nhỏ hơn mức nhiễu vị trí đỉnh R: khoảng ±1 mẫu trên độ dài nhóm nhỏ nhất, tức khoảng 0,4% ở 280 mẫu. Dưới mức này việc chia nhóm là đo nhiễu.
- H3. Dung sai không vượt 5% (mốc nhạy cảm đã đo), vì xa hơn thì giả định mô hình đàn hồi tuyến tính theo từng vùng chưa được kiểm.

**Ràng buộc mềm** (chọn bằng dữ liệu, ghi số thật vào nhật ký quyết định):

- S1. Biến thiên tự nhiên: biên co giãn không lớn hơn mức biến thiên RR liên tiếp của chính dữ liệu (trung vị của |RR\_{k+1} − RR\_k| / RR\_k trên lớp N của train). Khi đó đoạn sau co giãn vẫn nằm trong dải mà một người thật có thể có ở nhịp lân cận. Số này đo được từ annotation, chưa đo; hiện chỉ là giả thuyết rằng nó nằm quanh vài phần trăm.
- S2. Bất biến của bộ gán nhãn: co giãn ngẫu nhiên trong ±tol lên đoạn thật, rồi đo mức dịch xác suất của CNN và bộ gán nhãn. Chọn tol lớn nhất mà dịch trung bình không quá ε (khai báo trước, CHỜ), báo riêng từng lớp vì với S và V khoảng nghỉ trước và sau nhịp sớm chính là dấu hiệu của nhãn.
- S3. Chi phí: số nhóm và độ phủ ở bảng số liệu đo; ±2,5% là điểm mà số nhóm lớn (24) đã đủ ít và tỉ lệ loại còn dưới 1%.

**Kết luận hiện tại.** ±2,5% là điểm khởi đầu hợp lý chứ chưa phải kết quả đã chứng minh: nó thỏa H1 đến H3 và S3, còn S1 và S2 chờ đo (xem hàng 5 và 7 của danh sách CHỜ). Nếu S1 hay S2 cho số nhỏ hơn rõ rệt thì hạ xuống ±1,5% và chấp nhận 35 nhóm lớn.

**Giới hạn cần nêu trong luận văn.** Ranh giới vùng chỉ suy ra từ độ lệch cố định (ms) quanh đỉnh R vì MIT-BIH không có nhãn sóng; độ đàn hồi lấy từ văn liệu QT-RR và chỉ đúng cho nhịp xoang ổn định. Có thể kiểm chéo ranh giới trên QT Database của PhysioNet (có nhãn sóng) nếu cần. Với nhịp bất thường, mô hình này là xấp xỉ.

**Tác động đến các quyết định trước.** D3 (biểu diễn chung): phép ngược phải dùng đỉnh R tìm được trên đoạn sinh để xác định ranh giới vùng; đoạn sinh không tìm được đúng hai đỉnh R hợp lệ thì tính là không hợp lệ và đã nằm trong chỉ số chất lượng. Thêm đối chứng C-uniform (co giãn đều) để biết co giãn theo thành phần có thực sự tốt hơn, đo bằng S2 và bằng chất lượng sinh.

**Padding**

- Giữ mức nền kèm đoạn chuyển mượt khi mép đoạn nằm trên đường nền. Nếu mép rơi trên sườn sóng, nối thêm mẫu thật trong phạm vi đoạn đẳng điện hoặc loại đoạn. Không dùng số 0 (sau z-score đó là giá trị trung bình, không phải đường nền) và không dùng phản chiếu.
- Vùng padding được cắt bỏ trước mô hình gán nhãn và trước mọi chỉ số.
- Kiểm tra rẻ, không cần huấn luyện sinh: áp ba kiểu padding lên đoạn thật của validation, đo bước nhảy ở biên, rò rỉ phổ trên 40 Hz và tỉ lệ nhãn giữ nguyên của mô hình gán nhãn; chọn kiểu theo ba số đó.

**Batching**

- Fixed dùng static batching. Adaptive dùng group-aware static batching, mỗi batch thuộc một nhóm; chọn nhóm theo tần suất xuất hiện để nhóm hiếm không bị cập nhật quá mức.
- Báo cáo ma trận nhóm theo lớp. Nhóm độ dài có thể mang thông tin nhãn (ngoại tâm thu thất thường có RR ngắn rồi nghỉ bù dài).

## Mô hình gán nhãn (quyết định D7)

Mô hình gán nhãn được huấn luyện lại trên train của bạn, bằng seq2seq hoặc mô hình tương đương, và phải qua các tiêu chí chấp nhận bên dưới. Không dùng nguyên trọng số có sẵn, vì bài Mousavi (arXiv 1812.07421) lệch pipeline của bạn ở bốn điểm: chỉ dùng lead II, chuẩn hóa tín hiệu về khoảng 0 đến 1 và đưa mỗi nhịp về 280 mẫu, đầu vào là chuỗi nhịp BiLSTM (bài không nêu độ dài chuỗi), và các bảng liên bệnh nhân chỉ có lớp N, S, V, không có F và Q.

**Thứ tự lựa chọn:**

1. Mã seq2seq của Mousavi (địa chỉ trong bài: `github.com/SajadMo/ECG-Heartbeat-Classification-seq2seq-model`; chưa kiểm tra được vì GitHub chặn truy cập tự động), huấn luyện lại với độ dài chuỗi 2, lớp N, S, V, F, đầu vào đúng định dạng pipeline.
2. CNN nhỏ theo nhịp đơn, huấn luyện trên train, nếu phương án 1 tốn quá 1 đến 2 ngày hoặc không đạt tiêu chí.
3. Mô hình tương đương khác có độ tin cậy cao, nếu đạt cùng tiêu chí.

| Tiêu chí | Ngưỡng khởi điểm (chỉnh được) | Cách kiểm |
| --- | --- | --- |
| C1 Không rò rỉ | Chỉ thấy train, không thấy validation và test | Ghi danh sách bản ghi huấn luyện |
| C2 Đầu vào khớp pipeline | Cùng bộ chuyển đổi cho cả hai nhánh và dữ liệu sinh | Test hợp đồng; đo lại hiệu năng trên dữ liệu thật đã qua bộ chuyển đổi |
| C3 Không yếu hơn evaluator | AUROC trên validation không thấp hơn AUROC của evaluator chỉ học từ dữ liệu thật (R0) | So trên validation |
| C4 Xác suất được hiệu chỉnh | ECE không quá 0,05 sau hiệu chỉnh trên validation | Reliability diagram |
| C5 Báo cáo theo lớp | Recall của S, V, F trên validation | Bảng |
| C6 Chi phí | Cài đặt và huấn luyện lại trong 1 đến 2 ngày | Đo thực tế |
| C7 Hành vi trên dữ liệu sinh | Phân phối entropy dự đoán của dữ liệu thật và sinh gần nhau; kiểm tay một mẫu nhỏ | So sánh phân phối |

**Quy tắc dùng:**

- Soft-label của một nhịp là 1 trừ P(N) sau hiệu chỉnh. Soft-label của đoạn hai nhịp là giá trị lớn hơn trong hai nhịp. Q rất hiếm ở kịch bản chính (14 đoạn train, 12 đoạn DS2), chỉ tính là bất thường và quá ít để học riêng.
- Hiệu chỉnh xác suất trên validation thật, vì huấn luyện kiểu SMOTE làm xác suất đầu ra lệch so với tỉ lệ lớp thật.
- Tùy chọn: chạy lại giao thức DS1 sang DS2 của bài (ba lớp N, S, V) để kiểm tra mã. Nếu độ nhạy V thấp hơn nhiều so với 99,94% bài công bố, ghi nhận như tín hiệu về độ tin cậy của kết quả công bố, không phải lỗi của bạn.

**Độc lập giữa các mô hình:**

- Mô hình gán nhãn và evaluator phải khác nhau (khác kiến trúc, khác seed).
- Bộ mã hóa cho Context-FID là một mô hình riêng, huấn luyện chỉ trên train, khác mô hình gán nhãn. Nếu dùng đặc trưng của mô hình gán nhãn để tính FID, chỉ số vẫn báo cáo được nhưng không phải bằng chứng độc lập.
- Gán soft-label cho dữ liệu sinh về bản chất là chưng cất tri thức của mô hình gán nhãn. Vì vậy ma trận thí nghiệm có đối chứng chưng cất.

