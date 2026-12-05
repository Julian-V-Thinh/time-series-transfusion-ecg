





# TODO:  evaluate in training 
# bổ sung thêm AUC/ROC 
@torch.no_grad()
def evaluate(model, loader, device):
    """Trả về confusion matrix + Se, P+, Sp, F1, Acc như Table 2 (VB = lớp dương) và loss (cross-entropy)."""
    model.eval()
    tp = tn = fp = fn = 0
    loss_sum, n = 0.0, 0
    for x, y in loader:
        logits = model(x.to(device)).cpu()
        loss_sum += nn.functional.cross_entropy(logits, y, reduction="sum").item(); n += len(y)
        pred = logits.argmax(1)
        tp += int(((pred == 1) & (y == 1)).sum()); tn += int(((pred == 0) & (y == 0)).sum())
        fp += int(((pred == 1) & (y == 0)).sum()); fn += int(((pred == 0) & (y == 1)).sum())
    se = tp / max(tp + fn, 1); pr = tp / max(tp + fp, 1); sp = tn / max(tn + fp, 1)
    return dict(tp=tp, tn=tn, fp=fp, fn=fn, Se=se, Pplus=pr, Sp=sp, loss=loss_sum / max(n, 1),
                F1=2 * pr * se / max(pr + se, 1e-12), Acc=(tp + tn) / max(tp + tn + fp + fn, 1))

#TODO: evaluate algrothim

