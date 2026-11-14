"""Cầu nối giữa CNN (model.py) và thuật toán windowing."""
import numpy as np
import torch


class CNNBeatScorer:
    """f^p(): xác suất đoạn x (M,) là nhịp hợp lệ P(B) (lớp 1 = VB)."""

    def __init__(self, model: torch.nn.Module, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device).eval()

    @torch.no_grad()
    def __call__(self, x: np.ndarray) -> float:
        x = np.asarray(x, dtype=np.float32)
        # Đoạn hằng (min-max suy biến thành toàn 0) không chứa nhịp nào; CNN chưa từng thấy mẫu này khi huấn luyện
        # (có thể cho P(B) cao sai) nên trả 0 trực tiếp. Đoạn hợp lệ luôn có max=1, min=0 sau min-max.
        if float(x.max() - x.min()) < 1e-6:
            return 0.0
        t =torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).view(1, 1, -1).to(self.device)
        return float(torch.softmax(self.model(t), dim=1)[0, 1])

    @classmethod
    def from_checkpoint(cls, path: str, device=None):
        from model import load_checkpoint      # dựng lại đúng kiến trúc từ arch/config trong checkpoint
        return cls(load_checkpoint(path), device)
