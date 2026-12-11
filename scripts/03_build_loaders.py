from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts._common import DEFAULT_PROCESSED_DIR
from src.data.loader.loader_gen import ECGDataset, ECGGroupAwareBatchSampler, collate_pad


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 3: loader smoke (static + group-aware static batching).")
    p.add_argument("--processed-dir", default=str(DEFAULT_PROCESSED_DIR))
    p.add_argument("--split", default="train", choices=["train", "val", "test"])
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-groups", type=int, default=8)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    ds = ECGDataset(args.processed_dir, split=args.split, channel_first=True)
    print(f"[loader] split={args.split} n={len(ds)} seq_len={ds.seq_len} leads={ds.num_leads} adaptive={ds.is_adaptive}")

    # Static batching (fixed segment). Adaptive windows are ragged, so they go
    # through the padding collate instead of torch's default stack collate.
    if ds.is_adaptive:
        static_loader = DataLoader(
            ds, batch_size=args.batch_size, shuffle=False, drop_last=False, collate_fn=collate_pad
        )
        xb, lengths_batch = next(iter(static_loader))
        print(
            f"[loader/static] adaptive batch shape={tuple(xb.shape)} "
            f"lengths={lengths_batch[:8].tolist()}..."
        )
    else:
        static_loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, drop_last=False)
        xb = next(iter(static_loader))
        print(f"[loader/static] batch shape={tuple(xb.shape)} dtype={xb.dtype}")

    # Group-aware static batching (adaptive segment use-case; works on fixed too)
    lengths = ds.get_lengths()
    groups = ds.get_groups()
    sampler = ECGGroupAwareBatchSampler(
        lengths=lengths,
        batch_size=args.batch_size,
        groups=groups,
        num_groups=args.num_groups,
        shuffle=True,
        seed=2021,
        drop_last=False,
    )
    group_loader = DataLoader(ds, batch_sampler=sampler, collate_fn=collate_pad)
    batch = next(iter(group_loader))
    if isinstance(batch, (tuple, list)):
        xg, lengths_batch = batch
        print(f"[loader/group-aware] batch shape={tuple(xg.shape)} lengths={lengths_batch[:8].tolist()}...")
    else:
        xg = batch
        print(f"[loader/group-aware] batch shape={tuple(xg.shape)}")
    # show group distribution summary
    uniq, counts = np.unique(sampler.groups, return_counts=True)
    dist = {int(k): int(v) for k, v in zip(uniq[:10], counts[:10])}
    print(f"[loader/group-aware] n_groups={len(uniq)} group_dist(head)={dist}")


if __name__ == "__main__":
    main()
