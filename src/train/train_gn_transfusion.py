from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
import time
import os
import json
import pathlib
from tqdm import tqdm
import seaborn as sb
import argparse

import signal

import warnings
warnings.filterwarnings('ignore')

import wandb 
from wandb_utils import (
    setup_wandb, log_metrics, upload_checkpoint_async, wait_uploads,
    alert, watch_model, check_nan, save_run_state, restore_run_id,
)


import sys
from pathlib import Path


curr_dir = Path(__file__).resolve()
root_dir = curr_dir.parents[2]

if str(root_dir) not in sys.path:
    sys.path.insert(0,str(root_dir))


from src.models.transfusion import (
    TransEncoder,
    GaussianDiffusion1D,
)

from configs.gn_cfgs.data import (
        add_cli_args,
)

# from src.data.segmentation.segment_gn import         
from src.data.datasets.loader_gn import (
        load_data,
    )
    
from utils.utils import (
        load_checkpoint,
    )

class GracefulKiller:
    """
    Bắt tín hiệu SIGTERM (Colab/VM tắt), SIGINT (Ctrl+C), hoặc SIGUSR1 (SLURM báo hết giờ).
    Đặt cờ `stop_requested = True` để vòng lặp lưu xong batch hiện tại rồi mới thoát an toàn.
    """
    def __init__(self):
        self.stop_requested = False
        signal.signal(signal.SIGTERM, self._handler)
        signal.signal(signal.SIGINT, self._handler)
        if hasattr(signal, "SIGUSR1"):
            signal.signal(signal.SIGUSR1, self._handler)

    def _handler(self, signum, frame):
        sig_name = signal.Signals(signum).name
        print(f"\n[signal] Nhận tín hiệu {sig_name}! Sẽ lưu checkpoint và thoát ngay sau bước hiện tại...")
        self.stop_requested = True


def load_configs():
    """"""

#     seq_len = args.seq_len
#     epochs = args.training_epoch
#     timesteps = args.timesteps
#     batch_size = args.batch_size
#     latent_dim = args.hidden_dim
#     num_layers = args.num_of_layers
#     n_heads = args.n_head    
#     dataset_name = args.dataset_name
#     beta_schedule = args.beta_schedule
#     objective = args.objective
# return args

def parse_args():
    """"""
    parser = argparse.ArgumentParser()

    parser.add_argument(
        '--dataset_name',
        choices=['mit-bih', 'ptbxl', 'cinc'],
        default='mit-bih',
        type=str)

    parser.add_argument(
        '--beta_schedule',
        choices=['cosine','linear', 'quadratic', 'sigmoid'],
        default='cosine',
        type=str)

    parser.add_argument(
        '--objective',
        choices=['pred_x0','pred_v', 'pred_noise'],
        default='pred_v',
        type=str)


    parser.add_argument(
        '--batch_size',
        help='batch size for the network',
        default=256,
        type=int)

    parser.add_argument(
        '--n_head',
        help='number of heads for the attention',
        default=8,
        type=int)

    parser.add_argument(
        '--hidden_dim',
        help='number of hidden state',
        default=256,
        type=int)

    parser.add_argument(
        '--num_of_layers',
        help='Number of Layers',
        default=6,
        type=int)

    parser.add_argument(
        '--training_epoch',
        help='Diffusion Training Epoch',
        default=5000,
        type=int)

    parser.add_argument(
        '--timesteps',
        help='Timesteps for Diffusion',
        default=1000,
        type=int)

    args = parser.parse_args() 

    return args


def trainer(cfgs, args):
    """"""
    killer = GracefulKiller()

    segment_method = cfgs.method
    segmenter, path = segment(cfg)
    train_dt, test_dt, samples = load_data(cfgs, path)

    # Folder Structure
    architecture = "transfusion"
    run_id = (
        f"{architecture}-{args.dataset_name}-{segment_method}-"
        f"{args.loss_type}-{args.beta_schedule}-len{args.seq_len}-{args.objective}"
    )

    if args.resume_ckpt and Path(args.resume_ckpt).exists():
        exp_dir = Path(args.resume_ckpt).parent.parent
    else:
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        exp_dir = Path(args.save_dir) / f"{timestamp}_{run_id}"

    ckpt_dir = exp_dir / "checkpoints"
    eval_dir = exp_dir / "eval_outputs"
    synth_dir = exp_dir / "synthetic_samples"
    for d in (ckpt_dir, eval_dir, synth_dir):
        d.mkdir(parents=True, exist_ok=True)

    wandb_run_id = (
        os.environ.get("WANDB_RUN_ID")
        or restore_run_id(exp_dir)
        or run_id
    )
    save_run_state(exp_dir, wandb_run_id)

    params_record = {
        "train_args": vars(args),
        "segment_method": segment_method,
        "sampling_rate": sampling_rate,
        "features": features,
        "wandb_run_id": wandb_run_id,
    }
    with open(exp_dir / "params.json", "w", encoding="utf-8") as f:
        json.dump(params_record, f, indent=2)

    writer = SummaryWriter(log_dir=str(exp_dir / "tb_logs"), comment=run_id, flush_secs=45)

    wb_run = setup_wandb(cfg, args, wandb_run_id, exp_dir, params_record)
        
    # Model
    model = TransEncoder(
        features=args.features,
        latent_dim=args.hidden_dim,
        num_heads=args.n_head,
        num_layers=args.num_of_layers,
    )

    diffusion = GaussianDiffusion1D(
        model,
        seq_length=args.seq_len,
        timesteps=args.timesteps,
        objective=args.objective,
        loss_type=args.loss_type,
        beta_schedule=args.beta_schedule,
    ).to(device)

    # Optimizer
    optimizer = torch.optim.Adam(diffusion.parameters(), lr=args.lr, betas=(0.9, 0.99))

     # Bật watch gradient — nhưng có cờ tắt nếu quá nặng
    if os.environ.get("WANDB_WATCH_GRAD", "0") == "1":
        watch_model(diffusion)

    last_ckpt_path = Path(args.resume_ckpt) if args.resume_ckpt \
                     else (ckpt_dir / "last.pt")
    start_epoch, best_ftd = load_checkpoint(
        last_ckpt_path, diffusion, optimizer, device=device


    # Loop 
    for epoch in tqdm(range(start_epoch, args.training_epoch), initial=start_epoch, total=args.training_epoch):
        diffusion.train()
        epoch_loss = 0.0
        num_batches = 0

        for batch in train_loader:
            data = batch[0] if isinstance(batch, (tuple, list)) else batch
            data = data.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            loss = diffusion(data)
                    # NaN check — alert ngay lập tức
            if check_nan(loss, global_step):
                # forensic dump trước khi chết
                save_checkpoint(ckpt_dir / f"nan_dump_step{global_step}.pt",
                                diffusion, optimizer, epoch,
                                best_metric=best_ftd)
                raise RuntimeError(f"NaN loss at global_step={global_step}")

            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            num_batches += 1
            global_steps +=1
            # log step-level mỗi 50 step (TB + W&B)
            if global_step % 50 == 0:
                writer.add_scalar("train/loss_step", loss.item(), global_step)
                log_metrics(global_step, {"loss_step": loss.item()},
                            prefix="train/")
            # Kiểm tra nếu nhận được tín hiệu dừng từ Colab / SLURM ngay giữa epoch
            if killer.stop_requested:
                save_checkpoint(ckpt_dir / "last.pt", diffusion, optimizer, epoch, best_metric=best_ftd)
                writer.flush()
                writer.close()
                print(f"[signal] Đã lưu trạng thái tại epoch {epoch} vào {ckpt_dir / 'last.pt'}. Thoát an toàn.")
                sys.exit(0)

        # Tính trung bình loss của cả epoch
        mean_loss = epoch_loss / max(1, num_batches)
        current_epoch = epoch + 1
        writer.add_scalar("train/loss", mean_loss, current_epoch)

        if current_epoch % args.log_every == 0 or current_epoch == 1:
             tqdm.write(f"Epoch [{current_epoch}/{args.training_epoch}] | Mean Loss: {mean_loss:.6f}")

        # ── 5. Đánh giá định kỳ & Lưu Best/Last Checkpoint ──────────
        if current_epoch % args.eval_every == 0 or current_epoch == args.training_epoch:
            diffusion.eval()
            with torch.no_grad():
                n_eval = min(len(real_eval_data), 250)
                synth_tensor = diffusion.sample(batch_size=n_eval)
                synth_np = synth_tensor.cpu().numpy()

                # Đảm bảo đầu ra có chiều (N, seq_len, features)
                if synth_np.shape[1] != args.seq_len and synth_np.shape[2] == args.seq_len:
                    synth_np = synth_np.transpose(0, 2, 1)

                # Lưu mẫu sinh ra để phục vụ kiểm tra hậu kỳ
                np.save(synth_dir / f"synth_ep{current_epoch:04d}.npy", synth_np)

            # Gọi hàm đánh giá nhanh từ evaluator.py
            step_metrics = evaluate_training_step(
                real_data=real_eval_data,
                synthetic_data=synth_np,
                output_dir=eval_dir,
                epoch=current_epoch,
                fs=sampling_rate,
                max_samples=n_eval,
                writer=writer,
            )

            log_metrics(current_epoch, step_metrics, prefix="eval/")
            # Cập nhật Best Checkpoint dựa trên Fréchet Distance (FTD)
            current_ftd = step_metrics.get("ftd", float("inf"))
            if current_ftd < best_ftd:
                best_ftd = current_ftd
                save_checkpoint(ckpt_dir / "best.pt", diffusion, optimizer, current_epoch, best_metric=best_ftd)
                tqdm.write(f"  --> [Best Model] Cập nhật FTD mới tốt nhất: {best_ftd:.4f} tại epoch {current_epoch}")

            # Luôn cập nhật last.pt sau mỗi kỳ đánh giá và giải phóng bộ nhớ đệm
            save_checkpoint(ckpt_dir / "last.pt", diffusion, optimizer, current_epoch, best_metric=best_ftd)
            del synth_tensor, synth_np
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


    except Exception as e:
        # ── Crash path — alert Slack/email + vẫn upload checkpoint cuối ──
        alert("Training crashed",
              f"run={wandb_run_id}, exp_dir={exp_dir}, err={repr(e)}",
              level=wandb.AlertLevel.ERROR)
        try:
            if (ckpt_dir / "last.pt").exists():
                upload_checkpoint_async(ckpt_dir / "last.pt",
                                        global_step, alias="crash-last")
        except Exception:
            pass
        wb_run.finish(exit_code=1)
        raise

    # ── 6. Hoàn tất huấn luyện & Đánh giá toàn diện (Final Eval) ────
    save_checkpoint(ckpt_dir / f"{run_id}-final.pt", diffusion, optimizer, args.training_epoch, best_metric=best_ftd)

    # Tải lại trọng số tốt nhất (best.pt) để chạy bộ đánh giá lâm sàng đầy đủ
    if (ckpt_dir / "best.pt").exists():
        load_checkpoint(ckpt_dir / "best.pt", diffusion, device=device)

    diffusion.eval()
    with torch.no_grad():
        final_samples = diffusion.sample(batch_size=len(real_eval_data)).cpu().numpy()
        if final_samples.shape[1] != args.seq_len and final_samples.shape[2] == args.seq_len:
            final_samples = final_samples.transpose(0, 2, 1)
        np.save(exp_dir / "final_best_synthetic.npy", final_samples)

    evaluate_final_checkpoint(
        real_data=real_eval_data,
        synthetic_data=final_samples,
        output_dir=exp_dir / "final_report",
        fs=sampling_rate,
        max_samples=len(real_eval_data),
    )
 # nhiều evaluator trả dict — nếu trả None thì bỏ qua
    if isinstance(final_metrics, dict):
        log_metrics(args.training_epoch, final_metrics, prefix="final/")
        wb_run.summary.update({f"final/{k}": v for k, v in final_metrics.items()})
    writer.close()
    wait_uploads()                       # chờ upload cuối, không để mất
    wb_run.finish(exit_code=0)
    print(f"[Hoàn tất] Toàn bộ kết quả và trọng số được lưu tại: {exp_dir}")



def main():
    """"""
    train_args = parse_args()
    cfg = load_config()

    trainer(cfg,train_args)
"
if __name__ == "__main__":
    main()
