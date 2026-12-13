Quy tắc 1: Đặt tên thư mục theo cấu trúc [Mục đích]_[Biến thể]_[Seed]Đừng dùng tên ngẫu nhiên của MLflow/WandB (kiểu run_8f92a1b hay lively-aardvark-12) làm tên thư mục trên ổ cứng. Khi mở terminal ls artifacts/2_training_runs/, mắt người phải đọc được ngay:gen_fiwin250_uncond_s42gen_adwin_rr_cond_s42gen_adwin_rr_cond_s100 (chạy lại với seed khác để tính mean ± std cho paper)
Quy tắc 2: File .npz của Adaptive-Length BẮT BUỘC phải lưu kèm mask và lengthsVì bạn làm Adaptive-Length ECG, độ dài thực tế của mỗi nhịp tim $L_i$ là khác nhau trước khi pad về $L_{\max}$ để đưa vào batch:signals: shape (N, C, L_max) — tín hiệu đã pad (thường pad bằng 0 hoặc giá trị biên).lengths: shape (N,) — độ dài thực tế trước khi pad (ví dụ: 214, 340, 289).masks: shape (N, L_max) — tensor boolean/binary (1 ở vùng tín hiệu thật, 0 ở vùng padding).Lưu ý: Nếu không lưu masks trong 3_synthetic_datasets/, lúc tính metric Context-FID hay FED, phần đuôi padding vô nghĩa sẽ làm sai lệch hoàn toàn vector đặc trưng của encoder!
Quy tắc 3: Cơ chế "Đóng băng cấu hình" (config.yaml tại chỗ)Mỗi thư mục con trong 1_processed_data, 2_training_runs, và 3_synthetic_datasets đều phải có một file config.yaml nằm bên trong.Khi 02_train_generator.py chạy, nó đọc config từ 1_processed_data/.../config.yaml và nối thêm config của model rồi lưu xuống 2_training_runs/.../config.yaml.Nhờ vậy, dù bạn có sửa code hay sửa file config gốc ở thư mục configs/ bao nhiêu lần đi nữa, toàn bộ lịch sử của các thư mục kết quả cũ vẫn nguyên vẹn 100%.
Quy tắc 4: Xuất thẳng bảng LaTeX (summary_table.tex) và hình Vector (.pdf)Ở tầng 4_evaluations/, hãy lập trình để script đánh giá tự động xuất ra:File .csv để bạn mở xem nhanh trên terminal hoặc Excel.File .tex (dùng pandas.DataFrame.to_latex()) đã định dạng sẵn dấu ± (mean ± std qua các seed) và in đậm (bold) giá trị tốt nhất. Khi viết paper trên Overleaf, bạn chỉ cần \input{tables/summary_table.tex}, tuyệt đối không gõ tay từng con số để tránh sai sót đáng tiếc.







 "Mô hình sinh không phụ thuộc nhiệm vụ" (Task-Agnostic Generative Modeling)/ "Sinh dữ liệu tổng hợp định hướng độ trung thực" (Fidelity-Oriented Synthetic Data Generation).
- tương đồng về mặt phân phối 
- tương đồng về hình thái 




| Công trình (năm)              | Tập dữ liệu                 | Nhiệm vụ                              | Mô hình (Generative)         | Huấn luyện (epochs/batch/lr)         | Đánh giá (metric)       | Kết quả chính                                                      |
|------------------------------|-----------------------------|---------------------------------------|------------------------------|-------------------------------------|--------------------------|--------------------------------------------------------------------|
| Papaioannou *et al.* (2024)【71†L366-L375】 | PTB-XL (21k ECG 12-lead)    | Tăng cường dữ liệu: sinh ECG bệnh lý | DeceptionECG GAN (InceptionTime) | Không công bố chi tiết         | ACC (mô hình phân biệt), ACC bác sĩ | Sinh 5k ECG/lô trong 2 phút (~2500 ECG/min)【71†L366-L375】; mô hình CNN bổ sung dữ liệu tăng từ 89.3%→94.6% ACC trên dữ liệu thật; mô hình phân biệt chỉ ~50% (ngẫu nhiên) |
| Adib *et al.* (2025)【75†L225-L229】      | MIT-BIH Arrhythmia (khoảng 100k beats) | Tăng cường tập lệch (bình thường)     | Nhiều GAN (Classic, BiLSTM-DC, WGAN, v.v.) | Không nêu                          | DTW/Fréchet, Độ chính xác biến thể | Sinh được “beat” giống thật; WGAN cho beats chất lượng; tạo mẫu cải thiện ACC phân loại với ResNet34 đáng kể【75†L225-L229】 |
| Sang *et al.* (2025)【93†L329-L337】【95†L1-L5】   | UK Biobank (ECG 12-lead + mô phỏng) | Tạo ECG cá nhân hóa, dự báo rủi ro tim mạch | cVAE điều kiện (metadata bệnh nhân) | Không công bố chi tiết         | C-index (Cox)                      | Sinh ECG tùy theo nhân trắc và cấu trúc tim; mô hình dự báo dùng latent đạt C-index=0.65 cho rủi ro CVD【93†L329-L337】【95†L1-L5】 |
| Pöhl *et al.* (2025)【99†L1-L4】       | N/A (chung)                  | Tạo chuỗi ECG đa nhịp dài (1–3 nhịp)   | DDPM (Diffusion) + Transformer | Không công bố chi tiết         | AUC arrhythmia, DTW              | Sinh được chuỗi ECG nhiều nhịp với liên kết tốt; cải thiện nhận dạng loạn nhịp so với GAN/VAE ngắn hạn【99†L1-L4】; cần cải tiến lọc và chất lượng nhịp đơn cho ứng dụng lâm sàng【99†L1-L4】【99†L13-L16】 |
| **Bảng 1**: So sánh một số công trình sinh dữ liệu ECG【71†L366-L375】【75†L225-L229】【93†L329-L337】【95†L1-L5】【99†L1-L4】. (DSA: một số giá trị *không nêu* trong bài báo – dựa trên báo cáo hoặc repo.) |

dữ liệu tổng hợp giảm nguy cơ lộ thông tin cá nhân (FDA đã xem xét dùng dữ liệu *in silico* để “bổ sung dữ liệu bệnh nhân”
 trong AI y tế【100†L164-L173】), nhưng ESMO cảnh báo rằng dữ liệu giả “đối mặt với rào cản đạo đức, pháp lý và niềm tin lâm sàng”【102†L58-L66】
Việc sử dụng ECG tổng hợp không phải bệnh nhân thật có thể gây sai lệch (*drift*) nếu môi trường thực tế thay đổi. 
Mô hình có thể dễ bị tấn công lọc thành viên (membership inference) vốn đã được chứng minh trên dữ liệu y tế【51†L53-L62】. 

**Nguồn tham khảo:** Papaioannou *et al.*【71†L366-L375】, Adib *et al.*【75†L225-L229】, Sang *et al.*【93†L329-L337】【95†L1-L5】 cùng các hướng dẫn quy định FDA/ESMO【100†L164-L173】【102†L58-L66】【101†L77-L81】. 


| Mô hình     | Phương pháp            | Dữ liệu dùng                         | Tỷ lệ chia train/val | Epochs/B_SIZE/Optimizer/LR | Đánh giá chính            | Kết quả nổi bật (độ tốt nhỏ)                             |
|-------------|------------------------|--------------------------------------|---------------------|---------------------------|---------------------------|----------------------------------------------------------|
| **TimeGAN** (2019)【36†L714-L723】【38†L815-L823】  | GAN + Supervision (RNN) | Stocks, Sines, Energy, Events (tập công khai) | 80/10/10 (theo [59]) | 200 ep, batch=64, lr=0.001, Adam【59†L47-L50】 | Discriminative score, Predictive MAE | Độ phân biệt thấp (0.102 Stocks, 0.093 tổng hợp), MAE thấp bằng với dữ liệu thật; vượt hẳn RCGAN/C-RNN-GAN |
| **C-RNN-GAN** (2016)【22†L275-L284】       | GAN (RNN)             | Dữ liệu chuỗi đa loại                 | không cho biết      | (dựa trên Mogren)         | Mô phỏng âm nhạc (PCA/t-SNE) | Khả năng khởi tạo nhịp tốt, nhưng nhược điểm *mode collapse* trong dữ liệu đa dạng |
| **CoTGAN** (2020)【40†L17-L26】           | GAN với Causal OT      | Sim dữ liệu, ngữ liệu chuỗi        | —                   | (Chi tiết chưa công khai) | Score dựa COT            | Hồi quy văn bản chuỗi với ràng buộc nhân quả (tính ổn định cao hơn, ít collapse) |
| **GT-GAN** (2022)【22†L275-L284】         | GAN tổng quát         | Đa dạng (tài chính, IoT…)           | —                   | (Theo code)              | -precision, -recall         | Khuếch đại chiều dữ liệu, tỏ ra hiệu quả trên tập đa dạng; outperform TimeGAN/CotGAN |
| **QuantGAN** (2019)【22†L275-L284】【61†L49-L57】      | GAN với TCN            | Chuỗi tài chính (S&P, FX…)         | —                   | (dạng TCN, độ sâu lớn)     | KS-distance, DTW         | Phù hợp mô phỏng hậu quả tài chính (độ trễ dài); thể hiện tốt volatility cluster |
| **WaveGAN** (2018)【22†L275-L284】        | GAN (CNN, audio)      | Dữ liệu âm thanh                     | —                   | -                         | Đồ thị PCA, DTW           | Khả năng tạo sóng âm và một phần ECG, nhưng chủ yếu dùng âm thanh |
| **TransFusion** (2023)【22†L275-L284】    | Diffusion + Transformer | Sine, Stocks, Energy, Air (UCI)    | —                   | (hidden=512, batch=32?)【25†L641-L650】 | FID-T (JSD), LDS, LPS | Sinh chuỗi dài (384 bước); FID nhỏ hơn GT-GAN, TimeGAN; nhận dạng và dự đoán gần dữ liệu thật |
| **TSGM** (ICLR 2024)【10†L30-L39】        | Score-based (SGM)     | Đa dạng (có đều & không đều)       | —                   | —                        | Chất lượng đa dạng cao    | Thế hệ chuỗi thống nhất (both regular/irregular) với chất lượng vượt GAN/VAEs |
| **DiffECG** (2023)【46†L87-L96】          | Diffusion (beat-level) | ECG số (PhosCon dataset)           | —                   | —                        | DTW, TSTR                | Tạo nhịp ECG đơn chính xác, duy trì morphology; nhưng chỉ vài giây          |
| **Nhiều mô hình khác (VAE, Autoregressive, Hybrid)** | —      | —                                    | —                   | —                        | MSE, MMD, TSTR           | VAE ổn định nhưng nét xung mờ; AR nhanh nhưng thiếu đa dạng; Transformer đầy hứa hẹn khắc phục nhược điểm. |

Các giá trị trong bảng trên chủ yếu tham khảo từ bài báo gốc và mã nguồn (ví dụ code TimeGAN trên GitHub【24†L650-L658】) hoặc các tổng kết đánh giá hậu thử nghiệm【36†L714-L723】【38†L815-L823】【22†L275-L284】. *Lưu ý:* Các thông số chi tiết như tập huấn luyện chính xác, chia tách train/val, epoch, batch size thường chỉ được nêu trong phụ lục hoặc code chính thức (ví dụ TimeGAN: 200 epochs, lr=0.001, batch=64【59†L47-L50】). Bảng trên chỉ dẫn xuất khái quát hiệu năng và kiến trúc nổi bật để so sánh.  
----

Ghi lại:
- training loss
- validation loss
- learning rate
- gradient norm
- parameter norm nếu cần
- số bước/epoch
- EMA loss nếu dùng EMA
- NaN/Inf
- GPU/memory nếu cần cho reproducibility


# Triển khai
Reference: PhysioNet WFDB convention (raw mV); AHA/ACC/HRS 2007 khuyến nghị giữ biên độ chuẩn 1mV = 10mm
restructrion + wrapper
 per-lead z-score → bắt buộc phải denorm trước khi eval downstream.
post-processing 
cần rõ: denorm, clipping, RR plausibility, QRS detection validation

** Evaluation 
Sensitivity / Recall Khả năng phát hiện bệnh, không bỏ sót ca rối loạn nhịp nguy hiểm. $\ge$ 85% (Đối với các nhóm nguy cơ cao như PVC, AFib cần $\ge$ 90%)
Positive Predictive Value (PPV) / Precision Độ tin cậy của cảnh báo. PPV thấp gây ra hiện tượng "báo động giả", làm kiệt quệ bác sĩ. $\ge$ 80%
F1-Score Chỉ số hài hòa giữa Sensitivity và PPV, thước đo chính cho các lớp dữ liệu hiếm. $\ge$ 83%
Mức 1: Hữu hiệu bổ sung (Augmentation Grade) Kịch bản kiểm thử: Trộn dữ liệu sinh vào dữ liệu thực (tập trung vào các lớp thiểu số bị thiếu hụt) để huấn luyện mô hình.
Mức 2: Hữu hiệu tương đương (Substitution Grade) Kịch bản kiểm thử: Huấn luyện mô hình phân loại 100% bằng dữ liệu sinh, sau đó đem test trên tập dữ liệu thực tế độc lập.
Mức 3: Hữu hiệu vượt trội / Đạt chuẩn lâm sàng (Clinical Grade) Kịch bản kiểm thử: Huấn luyện mô hình 100% bằng dữ liệu sinh, test trên các tập dữ liệu thực tế hoàn toàn mới, chưa từng xuất hiện trong quá trình tối ưu hóa mô hình sinh (Cross-dataset evaluation).


Đánh giá về tính liên tục và độ chuyển biến của chuỗi
Hình thái học và Khoảng cách (Morphological Level)
$120ms < PR < 200ms$ => Dấu hiệu phi sinh học => P và QRS dính sát nhau hoặc quá xa mà không có bệnh lý kèm theo.
Phức bộ QRS < 120ms => QRS quá rộng nhưng hình dạng lại trơn tru (không giống block nhánh).
Đoạn ST thường nằm ngang hoặc dốc nhẹ => Đoạn ST biến thiên răng cưa hoặc có tần số cao.
không thể có 2 nhịp QRS cách nhau 100ms ở người bình thường). Phân tích HRV (Heart Rate Variability) và Poincaré Plot. Dấu hiệu phi sinh học: Khoảng cách R-R bằng nhau tuyệt đối (quá "máy móc") hoặc biến thiên hoàn toàn ngẫu nhiên (trắng - white noise).

hay đổi nhịp tim dẫn đến sự thay đổi khoảng QT (Q-T correction).Công thức Bazett: $QT_c = \frac{QT}{\sqrt{RR}}$.Đánh giá: Trong dữ liệu sinh học thật, khi RR ngắn lại (tim đập nhanh), QT cũng phải ngắn lại. 

STANDARDIZE:
Một chu kỳ ECG (từ đỉnh $R_k$ đến $R_{k+1}$, hoặc từ đầu sóng $P$ đến hết đường đẳng điện $TP$) được chia thành $M = 5$ phân đoạn không chồng lấn $S_i$ với độ dài gốc $d_i$:$$L_{orig} = \sum_{i=1}^{5} d_i = d_P + d_{PR\_seg} + d_{QRS} + d_{ST\_T} + d_{TP}$$Hàm ánh xạ thời gian từng phần biến đổi $L_{orig} \to L_0$ được định nghĩa bởi vector hệ số co giãn $\boldsymbol{\alpha} = [\alpha_1, \alpha_2, \alpha_3, \alpha_4, \alpha_5]^T$, sao cho:$$L_0 = \sum_{i=1}^{5} \alpha_i d_i \quad \text{với } \alpha_i > 0$$Trong thực tế sinh lý học (dựa trên mô hình dao động phi tuyến McSharry et al., 2003 và Clifford et al.), khi nhịp tim thay đổi (tức $L_{orig}$ thay đổi), các pha điện sinh lý không co giãn đồng đều:Phức bộ QRS (khử cực thất) gần như bất biến về thời gian (cứng - stiff).Đoạn TP (thời kỳ tâm trương nghỉ) chịu phần lớn sự co giãn (mềm - elastic).

- CNN 
  - baseline 
  - baseline + batchnorm
  - resnet 
  CNN Shironasa
Cụm từ trong paper	Ý nghĩa trong bối cảnh	Hệ quả khi implement
Valid Beat (VB)	Đoạn có sự kiện cardiac cycle/QRS-like hoàn chỉnh	Positive class
Non-valid Beat (NVB)	Đoạn không chứa đầy đủ sự kiện heartbeat	Negative class
QRS-like pattern	Hình thái QRS điển hình hoặc bất thường	Không đồng nghĩa chỉ nhận diện QRS bình thường
512 samples	Độ dài input cố định sau homogenization	Input length = 512
centralising	Đưa sự kiện chính về gần trung tâm	Có ảnh hưởng trực tiếp đến phân phối input
min-max normalized	Chuẩn hóa từng đoạn về [0,1]

Positive samples
Tác giả mô tả:
- Một đoạn heartbeat chính.
- Các phiên bản dịch trái/phải 4%, 8%, 12% theo chiều dài tương đối \(s\).
- Năm phiên bản bị trimming quanh critical point.
- Tổng cộng 12 phiên bản positive, gồm một bản gốc và 11 bản augmentation.
Negative samples
Các trường hợp được tạo ra gồm:
- QRS-like morphology không hoàn chỉnh.
- Các phiên bản dịch quá xa về trái/phải.
- Các đoạn chứa hai critical points.


- Generator 
  - L2 
  - v-precision
- Labeler: seq2seq 
- Classifier:   
- Decoders
  - ECGFounders
  - TS2Vec


#### Tham khảo để viết phần theoretical background 
"Probability and Statistics" của Morris H. DeGroot & Mark J. Schervish (hoặc bản của Sheldon Ross):
Ứng dụng: Viết phần định nghĩa về phân phối dữ liệu, cách ước lượng tham số từ dữ liệu thật, và lý thuyết cơ bản của việc lấy mẫu (sampling).
"Statistical Learning with Math and Python" của Joe Suzuki:
Ứng dụng: Viết phần lý thuyết về overfitting, generalization bound, và cách đánh giá chất lượng dữ liệu sinh ra so với dữ liệu thật.

**Diffusion and DDPM**
"Measure, Integration & Real Analysis" của Sheldon Axler:
Ứng dụng: Viết phần lý thuyết nền tảng cho Wasserstein Distance (rất quan trọng trong GAN và đánh giá chất lượng synthetic data), và định nghĩa chặt chẽ về các phân phối xác suất liên tục.
"Functional Analysis" của Elias M. Stein & Rami Shakarchi (hoặc bản của Erwin Kreyszig):
Ứng dụng: Viết phần lý thuyết về Reproducing Kernel Hilbert Space (RKHS) nếu bạn dùng các phương pháp đánh giá synthetic data dựa trên kernel (như MMD - Maximum Mean Discrepancy).
"Differential Geometry" của Manfredo P. do Carmo:
Ứng dụng: Viết phần lý thuyết về Manifold Hypothesis (dữ liệu thật nằm trên một manifold có số chiều thấp hơn không gian xung quanh), và cách các mô hình Diffusion học score function trên manifold đó.
"Stochastic Differential Equations" của Bernt Øksendal:
Ứng dụng: Viết phần lý thuyết cốt lõi của Forward SDE (quá trình thêm nhiễu) và Reverse SDE (quá trình sinh dữ liệu) trong Diffusion Models.

---
 Nhóm Toán Tối ưu & Học sâu (Practical Optimization)
"Convex Optimization" của Stephen Boyd & Lieven Vandenberghe:
Ứng dụng: Viết phần lý thuyết về hàm mất mát (Loss functions), đặc biệt là Adversarial Loss trong GAN và Evidence Lower Bound (ELBO) trong VAE.
"Mathematics for Machine Learning" của Marc Peter Deisenroth, A. Aldo Faisal, và Cheng Soon Ong:
Ứng dụng: Viết phần tóm tắt các công cụ toán học cần thiết (ma trận, đạo hàm riêng, phân phối xác suất) trước khi đi vào mô hình sinh.

"Deep Generative Modeling" của Jakub M. Tomczak:
Ứng dụng: Đây là cuốn "kim chỉ nam" để viết phần lý thuyết tổng quan về các mô hình sinh, kèm theo các công thức toán học chặt chẽ (ELBO, KL Divergence, Score Matching).
"Probabilistic Machine Learning: Advanced Topics" của Kevin P. Murphy:
Ứng dụng: Viết phần lý thuyết về Bayesian Inference và các phương pháp biến phân (Variational Inference) nếu luận văn của bạn dùng VAE.

Cấu trúc tổ chức cho phần cơ sở lý thuyết: 

- toán cơ sở : Xác suất, Lý thuyết độ đo (tóm tắt từ Axler), Không gian hàm (từ Stein)Xác suất, Lý thuyết độ đo (tóm tắt từ Axler), Không gian hàm (từ Stein)
- Lý thuyết học máy sinh: Phân phối dữ liệu, Manifold Hypothesis (từ do Carmo), các độ đo khoảng cách phân phối (KL, JS, Wasserstein). 
- mô hình sinh cụ thể: Dùng Tomczak và Murphy để viết công thức toán của GAN/VAE/Diffusion.
- đánh giá Synthetic Data: Dùng thống kê (DeGroot) và MMD (từ Stein/Kreyszig) để giải thích cách đo lường chất lượng dữ liệu sinh.


TẦNG 1: Nền tảng cho DDPM (Xác suất biến phân & Markov Chain)

DDPM bản chất là một Markov Chain hai chiều (forward và reverse), được huấn luyện bằng Variational Inference. Bạn cần toán của ELBO và KL Divergence thật chặt.

    "Pattern Recognition and Machine Learning" của Christopher M. Bishop (Chương 10 & 13):

        Tại sao dùng: Chương 13 (Sequential Data) trình bày cực kỳ rõ về Markov Chain, Hidden Markov Models, và Variational Inference. Chương 10 (Approximate Inference) giải thích ELBO và KL Divergence từ gốc.

        Ứng dụng: Viết phần chứng minh ELBO của DDPM: Eq[log⁡p(x0)]≥Eq[log⁡p(x0∣x1)]−DKL(q(xT∣x0)∥p(xT))−∑t>1DKL(q(xt−1∣xt,x0)∥pθ(xt−1∣xt))Eq​[logp(x0​)]≥Eq​[logp(x0​∣x1​)]−DKL​(q(xT​∣x0​)∥p(xT​))−∑t>1​DKL​(q(xt−1​∣xt​,x0​)∥pθ​(xt−1​∣xt​)). Đây là công thức "xương sống" của DDPM.

    "Probabilistic Machine Learning: Advanced Topics" của Kevin P. Murphy (Chương 20 - Diffusion Models):

        Tại sao dùng: Murphy viết chương này cực kỳ toán học, đi từ Variational Autoencoders đến Diffusion, giải thích mối liên hệ giữa DDPM và VAE (DDPM là một dạng VAE với TT lớp ẩn).

        Ứng dụng: Viết phần lý thuyết về Variational Bound của DDPM, và cách tối ưu hóa nó thực chất là học một tập các "denoising autoencoder" tại mỗi bước tt.

    "Bayesian Reasoning and Machine Learning" của David Barber (Chương 4 & 5):

        Tại sao dùng: Cuốn này miễn phí, viết cực kỳ trong sáng về Markov Chain và Variational Inference. Nó giúp bạn hiểu tại sao reverse process của DDPM lại là một Markov Chain xấp xỉ.

        Ứng dụng: Viết phần lý thuyết về Forward Process q(xt∣xt−1)q(xt​∣xt−1​) và Reverse Process pθ(xt−1∣xt)pθ​(xt−1​∣xt​) dưới góc nhìn Markov.

TẦNG 2: Nền tảng cho Diffusion hiện đại (Score-based & SDE)

Nếu bạn muốn viết chuyên sâu (không chỉ DDPM mà còn kết nối với Score-based), bạn cần toán của Langevin Dynamics và SDE.

    "Stochastic Differential Equations" của Bernt Øksendal (Chương 3, 5, 8):

        Tại sao dùng: Đây là cuốn "gối đầu giường" cho Score-based Models. Chương 3 (Itô Calculus), Chương 5 (SDE), Chương 8 (Diffusion Processes) là đủ để bạn viết phần lý thuyết về Forward SDE dx=f(x,t)dt+g(t)dwdx=f(x,t)dt+g(t)dw và Reverse SDE dx=[f(x,t)−g(t)2∇xlog⁡pt(x)]dt+g(t)dwˉdx=[f(x,t)−g(t)2∇x​logpt​(x)]dt+g(t)dwˉ.

        Ứng dụng: Viết phần lý thuyết nền tảng cho Score Matching và Denoising Score Matching (DSM), là cơ sở toán học để huấn luyện mạng noise predictor (chính là Transformer Decoder của bạn).

    "Deep Generative Modeling" của Jakub M. Tomczak (Chương 8 - Diffusion Models):

        Tại sao dùng: Cuốn này kết nối DDPM với Score-based Models một cách cực kỳ thực dụng, có cả công thức toán và pseudo-code. Nó giải thích rõ tại sao việc dự đoán noise ϵθ(xt,t)ϵθ​(xt​,t) tương đương với việc học score function ∇xlog⁡pt(x)∇x​logpt​(x).

        Ứng dụng: Viết phần lý thuyết về Denoising Score Matching và mối liên hệ giữa DDPM loss (dự đoán noise) và Score Matching loss.

TẦNG 3: Nền tảng cho Transformer Decoder (Attention & Hình học)

Đây là phần "khó nhằn" nhất vì Transformer Decoder không chỉ là toán xác suất mà còn là Đại số tuyến tính và Hình học. Bạn cần hiểu Attention dưới góc nhìn toán học để viết phần lý thuyết về việc dùng Transformer làm noise predictor trong DDPM.

    "Mathematics for Machine Learning" của Deisenroth, Faisal, Ong (Chương 2, 3, 4, 6):

        Tại sao dùng: Chương 2 (Linear Algebra) và Chương 6 (Vector Calculus) là nền tảng để hiểu Query, Key, Value như các phép chiếu tuyến tính, và Softmax như một hàm chuẩn hóa xác suất. Chương 4 (Probability) giúp hiểu Attention như một phân phối xác suất có điều kiện.

        Ứng dụng: Viết phần lý thuyết về Scaled Dot-Product Attention: Attention(Q,K,V)=softmax(QKTdk)VAttention(Q,K,V)=softmax(dk​
        ​QKT​)V. Giải thích tại sao chia cho dkdk​
        ​ (variance của tích vô hướng).

    "Dive into Deep Learning" (D2L) - Chương 11 (Attention Mechanisms and Transformers):

        Tại sao dùng: Đây là tài liệu miễn phí, cực kỳ thực dụng, có cả toán và code. Chương 11 trình bày từ Attention cơ bản đến Multi-Head Attention, Positional Encoding, và Masked Self-Attention (đặc trưng của Decoder).

        Ứng dụng: Viết phần lý thuyết về Masked Multi-Head Attention (cơ chế causal mask trong Decoder) và Positional Encoding (dùng sin/cos hoặc learned embedding). Đặc biệt quan trọng nếu bạn dùng Transformer Decoder để sinh chuỗi (text) trong quá trình reverse diffusion.

    "The Annotated Transformer" (Bài viết của Harvard NLP - Alexander Rush):

        Tại sao dùng: Đây không phải sách nhưng là tài liệu toán học + code hoàn hảo nhất để hiểu Transformer. Nó giải thích từng công thức toán của Attention, LayerNorm, và Residual Connection.

        Ứng dụng: Viết phần lý thuyết về Layer Normalization và Residual Connection trong Transformer Decoder, và tại sao chúng quan trọng khi kết hợp với Diffusion (vì Diffusion cần mạng sâu và ổn định gradient).

TẦNG 4: Kết nối DDPM + Transformer Decoder (Tài liệu chuyên biệt)

Đây là phần "đinh" của luận văn. Bạn cần tài liệu nói về việc dùng Transformer làm backbone cho Diffusion.

    "Diffusion-LM Improves Controllable Text Generation" (Li et al., 2022) - Bài báo gốc:

        Tại sao dùng: Đây là bài báo tiên phong dùng Diffusion cho text, với Transformer Decoder làm noise predictor. Nó trình bày toán của việc áp dụng DDPM lên không gian embedding liên tục của text (thay vì token rời rạc).

        Ứng dụng: Viết phần lý thuyết về Continuous Diffusion for Text và cách Transformer Decoder dự đoán noise trong không gian embedding.

    "Diffusion Models Beat GANs on Image Synthesis" (Dhariwal & Nichol, 2021) - Phần kiến trúc:

        Tại sao dùng: Bài này dùng Transformer (thực ra là U-Net có attention) làm backbone. Nó giải thích toán của việc tích hợp Self-Attention vào kiến trúc Diffusion.

        Ứng dụng: Viết phần lý thuyết về Attention trong Diffusion Backbone và tại sao Attention giúp mô hình nắm bắt phụ thuộc dài hạn (long-range dependencies) tốt hơn CNN.

    "Scalable Diffusion Models with Transformers" (DiT - Peebles & Xie, 2023):

        Tại sao dùng: Đây là bài báo chính xác nhất cho chủ đề của bạn: dùng Transformer Decoder thuần túy (không U-Net) làm backbone cho DDPM. Nó trình bày toán của việc áp dụng Transformer lên các patch của ảnh (hoặc token), và cách conditioning theo timestep tt.

        Ứng dụng: Viết phần lý thuyết về DiT Architecture: cách đưa timestep tt vào Transformer qua AdaLN (Adaptive Layer Norm), và cách Transformer Decoder xử lý chuỗi các patch như một chuỗi token.

Lời khuyên chiến lược cho phần Cơ sở lý thuyết:

    Cấu trúc đề xuất:

        2.1. Xác suất biến phân & Markov Chain: Dùng Bishop (Chương 10, 13) và Barber để viết ELBO của DDPM.

        2.2. Score-based Models & SDE: Dùng Øksendal và Tomczak để viết Forward/Reverse SDE và Denoising Score Matching.

        2.3. Transformer Decoder: Dùng Deisenroth (Chương 2, 6) và D2L (Chương 11) để viết Attention, Masked Attention, Positional Encoding, LayerNorm.

        2.4. Tích hợp DDPM + Transformer Decoder: Dùng DiT (Peebles & Xie) và Diffusion-LM để viết phần kiến trúc kết hợp, cách timestep tt được đưa vào Transformer (AdaLN), và cách Transformer dự đoán noise ϵθ(xt,t)ϵθ​(xt​,t).

    Đừng bỏ qua phần "Conditioning": Khi dùng Transformer Decoder trong DDPM, bạn cần viết về Classifier-Free Guidance (toán của việc kết hợp conditional và unconditional score) và AdaLN (cách đưa tt vào LayerNorm). Đây là phần toán "ăn điểm" trong luận văn.

    Tài liệu miễn phí nên đọc thêm: Ngoài sách, hãy đọc blog "What are Diffusion Models?" của Lilian Weng (có toán cực kỳ chi tiết về DDPM và score matching) và "The Annotated Diffusion Model" của Hugging Face (có code + toán của DDPM).


### WHAT
Cơ chế và nguyen lý của DDPM là gì? thêm nhiễu , vì sao là nhiễu gaussian, học khử nhiều, dự đoán nhiễu $/epsilon$,  
loss là MSE giữa nhiễu thật và nhiễu dự đoán
=> TransFusion là gì? 
ECG cơ bản: sóng P-QRS-T, 12 chuyển đạo, tần số lấy mẫu, RR interval có vai trò gì trong công tác downstream và nó mang các đặc trưng hữu ích cho việc huấn luyện mô hình 



Transformer cho chuỗi thời gian (patching, positional encoding), DiT (Diffusion Transformer).
Lấy mẫu nhanh: DDIM, số bước lấy mẫu.
Classifier-free guidance (cách điều khiển mạnh/yếu theo điều kiện).
Baseline kinh điển: SSSD-ECG, kết hợp diffusion với State Space Augmented Transformer, sinh ECG 12 chuyển đạo có điều kiện trên PTB-XL. Đây là mốc so sánh bắt buộc. 
nih
Các metric chất lượng: fidelity, diversity, và các metric đặc thù ECG.


**Nghe biết (chỉ cần nhận ra tên, không đào sâu)**
GAN/VAE/Flow matching, Score-SDE, latent diffusion, mô hình sinh ECG từ text (DiffuSETS), simulator ODE (SE-Diff), differential privacy.

### Khung tư duy kiến trúc của các nhà nghiên cứu giỏi
Bắt đầu từ downstream, đi ngược về. Câu hỏi đầu tiên là "dữ liệu sinh ra phải giúp bài toán nào, đo bằng gì?", không phải "dùng mô hình nào?".
Baseline đơn giản trước. Train classifier trên dữ liệu thật + augmentation truyền thống (jitter, scaling) và chạy xong trước khi đụng tới mô hình sinh. Đây là cận dưới để mô hình sinh phải vượt qua.
Thay đổi từng biến một. Mỗi thí nghiệm chỉ khác một yếu tố (có/không dữ liệu sinh, tỉ lệ sinh/thật, v.v.).
Dự trù trước khả năng kết quả không đẹp. Đây là điểm quan trọng nhất cho đề tài của bạn. Một nghiên cứu so sánh nhiều mô hình sinh cho thấy khi chỉ đơn giản thêm dữ liệu sinh vào dữ liệu thật, cải thiện phân loại gần như không đáng kể trên từng bộ dữ liệu riêng lẻ. DiffECG cũng ghi nhận tác động hạn chế của ECG sinh lên phân loại bất thường tim ở các công trình trước. Vì vậy hãy thiết kế để luận văn có giá trị dù kết quả dương hay âm (phân tích khi nào tăng cường có ích: lớp hiếm, dữ liệu ít, pretrain rồi fine-tune). 
Đánh giá nhiều chiều, không dựa vào một con số. Chưa có đồng thuận về lược đồ đánh giá chuyên cho ECG sinh. Một benchmark gần đây đề xuất bốn trụ cột: fidelity, cá nhân hóa, bảo vệ riêng tư và tiện ích lâm sàng. 
Đóng băng phạm vi sớm. Một bộ dữ liệu, một đến hai downstream task, một họ mô hình chính. Mở rộng chỉ khi còn thời gian.



##### chuẩn hóa độ dài 
Sampling-rate resampling: Chuyển đổi sampling frequency nhưng cố gắng bảo toàn thời lượng vật lý.
Length normalization: Đưa một segment về một số lượng timestep mục tiêu, có thể làm thay đổi tốc độ biểu diễn thời gian.
Time warping: Kéo giãn hoặc nén các vùng thời gian, thậm chí không đồng đều trên toàn sequence.
có khả năng ảnh hướng tới :
- QRS duration.
- P-wave và T-wave duration.
- RR interval.
- Khoảng cách tương đối giữa các thành phần ECG.


?????? optimizer updates thay cho epoch làm đơn vị kiểm soát chính.
Giả sử:

  \[
  K=10,000,$\qquad B=32$
  \]

  Cả hai nhánh đều có:
  
  \[
  N_{\text{seen}}=K\times B=320,000
  \]

sample presentations.

Tuy nhiên, bạn cần báo cáo thêm số segment thực tế, số segment duy nhất đã được nhìn thấy và số lần sampling lặp lại. Số lượng segment tạo ra từ hai chiến lược segmentation có thể kh

----

"training" sang "post-processing". Giữa hai bước phải có sampling (DDIM, số mẫu theo nhóm) và bộ lọc hợp lệ (tìm lại đúng hai đỉnh R, biên độ hợp lý). Bộ lọc đổi phân phối, nên phải báo tỉ lệ bị loại theo nhóm và theo lớp.


## Future Work

Thiết lập bộ điều kiện chặt chẽ để đảm bảo sinh nhãn hoặc bổ sung cơ chế học giám sát như PTE-Gan ECG để giúp kiểm soát và hậu kiểm với mục tiêu giảm sai lệch

Vì sao ko lựa chọn sinh nhãn kèm theo luôn? Vì ở các bước xử lý có thể kéo theo các sai lệch dẫn tới các nhãn  không còn được xem là chuẩn tuyệt đối. Sử dụng labeling model như biện pháp đơn giản kiểm nghiệm 

Cross Database Learning Framework for ECG Arrhythmia Classification - 2025: nhãn thường được hiệu chuẩn thoe cấp độ bản ghi, riêng với MIT-BIH đặc biệt do nhãn được gắn cho từng nhịp.
Diffusion Model-Báed Annormoly Deception Framework for ECG noise Quantications arrXiv 2506.11815,2025 : việc gắn nhãn có thể gây lỗi nhiễu do tính chủ quan và sai của việc tiền xử lý 
