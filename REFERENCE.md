# References

> Ghi chú: danh sách này gồm các tài liệu được dự án sử dụng/tham chiếu trực tiếp trong mã và tài liệu kỹ thuật.
> Chỉ các trường bibliographic đã được xác nhận trong mã/tài liệu nội bộ hoặc là tài liệu chuẩn phổ biến được trích dẫn rõ ràng mới được ghi chi tiết; không bổ sung DOI/metadata suy đoán.

## Tài liệu chính (đã có trong dự án)

### TransFusion (mô hình sinh chuỗi thời gian)
```bibtex
@article{sikdertransfusion2025,
  title   = {TransFusion: Generating long, high fidelity time series using diffusion models with transformers},
  author  = {Sikder, Md Fahim and Ramachandranpillai, Resmi and Heintz, Fredrik},
  journal = {Machine Learning with Applications},
  volume  = {20},
  pages   = {100652},
  year    = {2025},
  issn    = {2666-8270},
  doi     = {10.1016/j.mlwa.2025.100652},
  url     = {https://www.sciencedirect.com/science/article/pii/S2666827025000350}
}
```

### ECGEN-Eval (đánh giá ECG sinh)
```bibtex
@software{thambawita_ecgen_eval,
  author = {Thambawita, Vajira},
  title  = {{ECGEN-Eval}: Evaluation metrics and interactive reports for synthetic ECG quality assessment},
  url    = {https://github.com/vlbthambawita/ECGEN-Eval}
}
```

### TSGM (framework sinh chuỗi thời gian)
```bibtex
@article{nikitin2023tsgm,
  title   = {TSGM: A Flexible Framework for Generative Modeling of Synthetic Time Series},
  author  = {Nikitin, Alexander and Iannucci, Letizia and Kaski, Samuel},
  journal = {arXiv preprint arXiv:2305.11567},
  year    = {2023},
  url     = {https://arxiv.org/abs/2305.11567}
}
```

## Tài liệu phương pháp / dữ liệu (được trích dẫn trong docs/mã)

- **Niroshana, S. M. I.; Kuroda, K.; Tanaka, K.; Chen, W. (2023)**. *Adaptive window-based beat segmentation for arrhythmia detection* (thuật toán cửa sổ thích nghi theo RR). *Scientific Reports*. (Được trích dẫn trong `docs/1_Specification.md`, `docs/2_ImplementationSpecification.md`, và `src/data/segmentation/windowing/adaptive_rr.py` như tham chiếu thiết kế cửa sổ adaptive một nhịp.)
- **de Chazal, P.; O'Dwyer, M.; Reilly, R. B. (2004)**. Automatic classification of heartbeats using ECG morphology and heartbeat interval features. *IEEE Transactions on Biomedical Engineering*, 51(7), 1196–1206. DOI: `10.1109/TBME.2004.827359`. (Cơ sở giao thức liên bệnh nhân DS1/DS2 trong `configs/base.py`.)
- **Moody, G. B.; Mark, R. G. (2001)**. The impact of the MIT-BIH Arrhythmia Database. *IEEE Engineering in Medicine and Biology Magazine*, 20(3), 45–50. DOI: `10.1109/51.932724`. (Nguồn dữ liệu MIT-BIH; annotation `.atr` dùng làm ground truth R-peak/nhãn.)
- **Goldberger, A. L.; Amaral, L. A. N.; Glass, L.; Hausdorff, J. M.; Ivanov, P. C.; Mark, R. G.; Mietus, J. E.; Moody, G. B.; Peng, C.-K.; Stanley, H. E. (2000)**. PhysioBank, PhysioToolkit, and PhysioNet: Components of a new research resource for complex physiologic signals. *Circulation*, 101(23), e215–e220. DOI: `10.1161/01.CIR.101.23.e215`. (Nền tảng phân phối MIT-BIH/PhysioNet.)
- **Hamilton, P. S.; Tompkins, W. J. (1986)**. Quantitative investigation of QRS detection rules using the MIT/BIH arrhythmia database. *IEEE Transactions on Biomedical Engineering*, BME-33(12), 1157–1165. DOI: `10.1109/TBME.1986.325867`. (Cơ sở detector Hamilton–Tompkins trong `src/data/features/rpeak_detector.py`.)
- **Mousavi, S.; Afghah, F.; Acharya, U. R. (2019)**. Inter- and intra-patient ECG heartbeat classification for arrhythmia detection: a sequence to sequence deep learning approach. arXiv:1812.07421. (Được trích dẫn trong tài liệu đặc tả như tham chiếu seq2seq/baseline.)
- **AAMI (ANSI/AAMI EC57:1998/(R)2008)**. *Testing and reporting performance results of cardiac rhythm and ST segment measurement algorithms*. (Chuẩn ánh xạ nhãn AAMI N/S/V/F/Q dùng trong `configs/base.py`.)
- **Ho, J.; Jain, A.; Abbeel, P. (2020)**. Denoising Diffusion Probabilistic Models. *NeurIPS 2020*. arXiv:2006.11239. (Nền tảng DDPM; code dùng Gaussian diffusion + DDIM sampling.)
- **Song, J.; Meng, C.; Ermon, S. (2021)**. Denoising Diffusion Implicit Models. *ICLR 2021*. arXiv:2010.02502. (Cơ sở DDIM sampling được dùng cho bước sinh nhanh.)
- **Nichol, A. Q.; Dhariwal, P. (2021)**. Improved Denoising Diffusion Probabilistic Models. *ICML 2021*. arXiv:2102.09672. (Cơ sở thực hành cosine schedule phổ biến; mã có tùy chọn cosine beta schedule.)

## Ghi chú về tính trung thực
- Không thêm trích dẫn “được tạo” cho các kết quả chưa chạy.
- Khi metadata bibliographic chưa được xác nhận đầy đủ (ví dụ DOI của một mục), mục đó được ghi chú rõ thay vì suy đoán.
