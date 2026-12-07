from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts._common import DEFAULT_PROCESSED_DIR, DEFAULT_RUN_DIR, ensure_dir, write_json
from src.data.loader.loader_gen import ECGDataset


class TransFusionSkeleton(nn.Module):
    """Shape-contract skeleton for unconditional single-lead ECG generation.

    TODO(stage-2): Replace with real TransFusion encoder + Gaussian diffusion 1D
    (forward diffusion, reverse denoising, conditioning=None for unconditional).
    """

    def __init__(self, seq_len: int = 512, channels: int = 1):
        super().__init__()
        self.seq_len = seq_len
        self.channels = channels
        # Minimal param so optimizer/loss flow is exercisable.
        self.proj = nn.Conv1d(channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, L]
        return self.proj(x)

    @torch.no_grad()
    def sample(self, n: int, device: torch.device) -> torch.Tensor:
        # TODO(stage-2): sample from learned diffusion prior; current stub returns zeros.
        return torch.zeros((n, self.channels, self.seq_len), device=device)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 4: training skeleton (1 batch forward + dummy loss).")
    p.add_argument("--processed-dir", default=str(DEFAULT_PROCESSED_DIR))
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--output-dir", default=str(DEFAULT_RUN_DIR / "train_skeleton"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = ensure_dir(Path(args.output_dir))
    ds = ECGDataset(args.processed_dir, split="train", channel_first=True)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=False)
    batch = next(iter(loader))  # [B, C, L]

    device = torch.device("cpu")
    model = TransFusionSkeleton(seq_len=batch.shape[-1], channels=batch.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)

    model.train()
    pred = model(batch.to(device))
    loss = torch.mean((pred - batch.to(device)) ** 2)  # TODO(stage-2): diffusion noise-prediction loss
    opt.zero_grad()
    loss.backward()
    opt.step()

    model.eval()
    generated = model.sample(n=min(8, batch.shape[0]), device=device)

    report = {
        "stage": "train_skeleton",
        "input_batch_shape": list(batch.shape),
        "pred_shape": list(pred.shape),
        "generated_shape": list(generated.shape),
        "loss": float(loss.item()),
        "contract": {
            "expected_input": "[B, 1, 512]",
            "expected_generated": "[N_gen, 1, 512]",
            "shape_ok": list(pred.shape) == list(batch.shape) and generated.shape[-1] == batch.shape[-1],
        },
    }
    # TODO: generate some samples for report when final training 
    write_json(out_dir / "train_skeleton_report.json", report)
    torch.save({"model_state_dict": model.state_dict(), "note": "skeleton only"}, out_dir / "skeleton_ckpt.pt")
    print(f"[train-skeleton] input={tuple(batch.shape)} pred={tuple(pred.shape)} gen={tuple(generated.shape)} loss={loss.item():.6f}")
    print(f"[train-skeleton] report={out_dir / 'train_skeleton_report.json'}")



if __name__ == "__main__":
    main()
