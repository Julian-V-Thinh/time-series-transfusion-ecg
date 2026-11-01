"""Endpoint: chạy toàn bộ pipeline segmentation.

Chỉ cần thay cfg.windowing_cfg, segment() sẽ tự chọn đúng thuật toán.
"""

from configs.gn_cfgs.data import (
    MITBIHDataset,
    BandpassFilterConfig,
    FixedWindowingConfig,
    SegmentationConfig,
    ProcessingPipeline,
)
from src.data.segmentation.segment_gn import run_segmentation


def build_cfg(seq_len: int = 512) -> ProcessingPipeline:
    return ProcessingPipeline(
        dataset_cfg=MITBIHDataset(),
        bandpass_filter_cfg=BandpassFilterConfig(),
        windowing_cfg=FixedWindowingConfig(seq_len=seq_len, stride=seq_len),
        segmentation_cfg=SegmentationConfig(),
    )


def main() -> None:
    cfg = build_cfg()
    train, test, save_dir = run_segmentation(cfg)
    print(f"[MAIN] train={train.shape} test={test.shape}")
    print(f"[MAIN] saved: {save_dir}")


if __name__ == "__main__":
    main()
