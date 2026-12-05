



class BeatAlternativeDataset(Dataset):
    """Mỗi phần tử = (record, nhịp j, phương án i). Nhịp j dùng bộ ba (cp[j-1], cp[j], cp[j+1])
    nên j chạy 1..n-2 (nhịp đầu/cuối không có đủ láng giềng - "j = 0 undefined" trong bài).

    Tăng cường dữ liệu (dịch / cắt hẹp) được sinh ngay trong __getitem__.
    Nhãn: 1 = valid beat (VB), 0 = non-valid beat (NVB).
    """

    def __init__(self, data: dict, records, max_beats_per_record: int | None = None, seed: int = 0):
        self.sig, self.cps, self.beat_ids = [], [], []
        rng = np.random.RandomState(seed)
        for r in records:
            sig, cps = data[r]
            ids = np.arange(1, len(cps) - 1)
            if max_beats_per_record and len(ids) > max_beats_per_record:
                ids = np.sort(rng.choice(ids, max_beats_per_record, replace=False))
            self.sig.append(sig); self.cps.append(cps); self.beat_ids.append(ids)
        self.counts = np.array([len(i) * N_ALT for i in self.beat_ids])
        self.cum = np.concatenate([[0], np.cumsum(self.counts)])

    def __len__(self):
        return int(self.cum[-1])

    def __getitem__(self, idx):
        r = int(np.searchsorted(self.cum, idx, side="right") - 1)
        local = idx - self.cum[r]
        j, i = self.beat_ids[r][local // N_ALT], local % N_ALT
        cps = self.cps[r]
        start, end = alternative_bounds(cps[j - 1], cps[j], cps[j + 1])[i]
        x = extract_alternative(self.sig[r], start, end)
        if x is None:                       # đoạn nằm ngoài tín hiệu -> mẫu rỗng, bị loại bởi collate
            return torch.zeros(1, M), -1
        label = 1 if i < 12 else 0
        return torch.from_numpy(x).unsqueeze(0), label    # (1, M)


def collate_skip_invalid(batch):
    batch = [b for b in batch if b[1] >= 0]
    xs = torch.stack([b[0] for b in batch])
    ys = torch.tensor([b[1] for b in batch], dtype=torch.long)
    return xs, ys

