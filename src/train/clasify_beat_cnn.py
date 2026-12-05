

# CNN-beat
# def save_config_snapshot(model: BeatNet, path: str | Path) -> Path:
#     """Save the resolved model configuration and param count into ``artifacts/experiments/``."""
#     payload = {
#         "schema": 1,
#         "io_contract": {
#             "input": {
#                 "shape": [1, INPUT_LEN],
#                 "dtype": "float32",
 #                 "note": "centred (edge-padded) and min-max scaled to [0, 1]",
#             },
#             "output": {
#                 "shape": [1, NUM_CLASSES],
#                 "labels": {str(NVB): "NVB", str(VB): "VB"},
#             },
#         },
#         "model": model.describe(),
#     }
#     out = Path(path)
#     out.parent.mkdir(parents=True, exist_ok=True)
#     out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
#     return out
#
#
# def save_checkpoint(model: BeatNet, path: str | Path, **meta: Any) -> Path:
#     """Save checkpoint to ``artifacts/pretrained/`` or ``artifacts/experiments/``."""
#     out = Path(path)
#     out.parent.mkdir(parents=True, exist_ok=True)
#     payload = {
#         "format": 1,
#         "version": model.version,
#         "arch": model.arch,
#         "config": dict(model.config),
#         "state_dict": model.state_dict(),
#         "meta": meta,
#     }
#     torch.save(payload, str(out))
#     return out
#
#
# def load_checkpoint(
#     path: str | Path,
#     map_location: Any = "cpu",
#     fallback_yaml: str | Path | None = None,
#     fallback_arch: str | None = None,
# ) -> BeatNet:
#     """Load a trained BeatCNN checkpoint for segmentation or evaluation."""
#     obj = torch.load(str(path), map_location=map_location, weights_only=True)
#
#     if "state_dict" not in obj:
#         if fallback_yaml is None:
#             raise ValueError(
#                 "Checkpoint has only a raw state_dict; pass 'fallback_yaml' "
#                 "(e.g. 'configs/beatcnn.yaml') to reconstruct the architecture."
#             )
#         model = build_model(fallback_yaml, arch=fallback_arch)
#         model.load_state_dict(obj)
#         return model
#
#     raw_cfg = dict(obj.get("config") or {})
#     if not raw_cfg:
#         if fallback_yaml is None:
#             raise ValueError("Checkpoint metadata is missing 'config'; pass 'fallback_yaml'.")
#         model = build_model(fallback_yaml, arch=fallback_arch)
#     else:
#         raw_cfg.setdefault("version", obj.get("version", "v0"))
#         raw_cfg.setdefault("arch", obj.get("arch", "paper"))
#         cfg = BeatCNNConfig.from_dict(raw_cfg)
#         model = build_model(cfg)
#
#     model.load_state_dict(obj["state_dict"])
#     return model
def train_one_fold(fold, test_recs, train_recs, data, args, device):
    # tách một phần record huấn luyện làm validation để chọn epoch tốt nhất (tránh chọn trên test)
    rng = np.random.RandomState(args.seed + fold)
    train_recs = list(rng.permutation(train_recs))
    n_val = max(1, int(len(train_recs) * args.val_frac))
    val_recs, train_recs = train_recs[:n_val], train_recs[n_val:]

    mk = lambda recs, shuffle: DataLoader(
        BeatAlternativeDataset(data, recs, args.max_beats, args.seed),
        batch_size=args.batch_size, shuffle=shuffle, num_workers=args.workers,
        collate_fn=collate_skip_invalid, pin_memory=device.type == "cuda")
    tr, va, te = mk(train_recs, True), mk(val_recs, False), mk(test_recs, False)

    model = build_model(args.arch).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
    # giảm lr x0.1 ở 50% và 80% số epoch (bài không nêu lịch lr)
    sched = torch.optim.lr_scheduler.MultiStepLR(
        opt, milestones=[max(1, int(args.epochs * 0.5)), max(1, int(args.epochs * 0.8))], gamma=0.1)
    lossf = nn.CrossEntropyLoss()
    best_loss, best_state = float("inf"), None

    for ep in range(1, args.epochs + 1):
        model.train()
        tot, cnt = 0.0, 0
        for x, y in tr:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = lossf(model(x), y)
            loss.backward(); opt.step()
            tot += loss.item() * len(y); cnt += len(y)
        sched.step()
        v = evaluate(model, va, device)
        print(f"[fold {fold}] epoch {ep:2d}  loss={tot / max(cnt, 1):.4f}  val_loss={v['loss']:.4f}  "
              f"val_acc={v['Acc']:.4f}", flush=True)
        # chọn epoch theo val loss (P(B) dùng với ngưỡng 0.9 nên cần xác suất được hiệu chỉnh tốt, không chỉ accuracy)
        if v["loss"] < best_loss:
            best_loss = v["loss"]
            best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}

    model.load_state_dict(best_state)
    metrics = evaluate(model, te, device)
    metrics["test_records"] = test_recs
    return model, metrics



def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/beatcnn.yaml")
    parser.add_argument("--arch", default=None, help="v0 | v1 | v2 (mặc định lấy active_arch trong YAML)")
    parser.add_argument("--dropout", type=float, default=None)

    ap.add_argument("--data_dir", required=True, help="thư mục MIT-BIH (.dat/.hea/.atr)")
    ap.add_argument("--out_dir", default="./runs")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--folds", type=int, nargs="*", help="chỉ chạy các fold này (mặc định: tất cả)")
    ap.add_argument("--epochs", type=int, default=15)          # bài báo: 15 epoch / fold
    ap.add_argument("--batch_size", type=int, default=256)     # bài báo không nêu
    ap.add_argument("--lr", type=float, default=1e-3)          # bài báo không nêu
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--arch", default="paper", choices=["paper", "paper_bn", "resnet"])
    ap.add_argument("--val_frac", type=float, default=0.1)
    ap.add_argument("--max_beats", type=int, default=None, help="giới hạn số nhịp/record để chạy thử")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args = parser.parse_args()


def main():

    # Options1: train 26 test 17
    # Options2L train 26 + 4 paced test 17 
    # đảm bảo rẳng patient có record 201 và 202 phải luôn cùng một tập 
    # loai record 207 vì hình thái không rõ ràng 

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)

    data = load_all(args.data_dir)
    folds = make_folds(MITBIH_RECORDS, args.k, args.seed)
    json.dump(folds, open(f"{args.out_dir}/folds.json", "w"), indent=1)   # windowing dùng lại đúng fold này

    results = {}
    for f in (args.folds if args.folds is not None else range(args.k)):
        test_recs = folds[f]
        train_recs = [r for g, fr in enumerate(folds) if g != f for r in fr]
        model, m = train_one_fold(f, test_recs, train_recs, data, args, device)
        from model import save_checkpoint
        save_checkpoint(model.cpu(), f"{args.out_dir}/cnn_fold{f}.pt", fold=f, epochs=args.epochs)
        results[f] = m
        print(f"[fold {f}] test: " + "  ".join(f"{k}={v:.4f}" for k, v in m.items() if isinstance(v, float)), flush=True)

    json.dump(results, open(f"{args.out_dir}/cnn_metrics.json", "w"), indent=1)
    accs = [m["Acc"] for m in results.values()]
    print(f"Mean accuracy over {len(accs)} fold(s): {np.mean(accs):.4f}")

if __name__ == "__main__"":
    SystemExit()
