## Mục đích

tạo soft-label để có thể đánh giá hiệu quả cho một mô hình downstream mang tính tổng quát 
 
## Metric để lựa chọn labeling model
 
 balanced accurancy 
 Macro-F1
Cohen’s kappa / MCC 
Confusion matrix 
Per-class sensitivity/recall, specificity, precision — đặc biệt nếu lớp abnormal hiếm. 

    AUROC — threshold-free, phù hợp so sánh tổng quát.

    AUPRC — dùng khi lớp dương hiếm/mất cân bằng.

    Brier score / ECE — nếu labeler có xác suất và bạn dùng ngưỡng; calibration quan trọng khi nhãn cứng được sinh ra từ threshold.

 

## Pre-processing

* Tính khả nghịch (intertibility) cùa dữ liệu : có khả năng tái tao dữ liệu sau khi chuẩn hóa 





soft-lbale: ResNet-1D | BiLTSM-CNN 
padding: 
  - đường đẳng điện
  - hoặc không vượt quá đỉnh gây nhầm lẫn hình thái 
