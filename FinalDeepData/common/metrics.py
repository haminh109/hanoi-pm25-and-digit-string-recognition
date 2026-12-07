import numpy as np

def sequence_accuracy(true, pred):
    """Tỷ lệ chuỗi đọc đúng hoàn toàn."""
    return float(np.mean([t == p for t, p in zip(true, pred)]))


def _edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(true, pred):
    """Character error rate: tổng số thao tác thêm, xoá, thay / tổng số chữ số đúng."""
    return float(sum(_edit_distance(t, p) for t, p in zip(true, pred)) / sum(len(t) for t in true))


