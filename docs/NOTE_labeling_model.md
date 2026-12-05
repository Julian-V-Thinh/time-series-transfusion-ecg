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

 


