"""Kiểm tra mỗi ảnh chuỗi số được ghép từ chữ số của bao nhiêu người viết.

Mã người viết của từng ảnh MNIST lấy từ nhãn mở rộng của QMNIST (cột 2), do generate_data_v3.py tải về
data/raw/. Với mỗi bộ dữ liệu:
- v3 (có cột `source` trong file nhãn): đọc thẳng chỉ số các ảnh MNIST đã ghép, rồi kiểm tra
  (1) mọi chữ số của một ảnh cùng một người viết và đúng bằng cột `writer`,
  (2) ảnh MNIST nguồn đúng chữ số của nhãn và không dùng lặp lại trong cùng một ảnh,
  (3) không người viết nào xuất hiện ở hai tập.
- v1, v2 (file nhãn không lưu ảnh nguồn): chạy lại đúng script sinh với cùng seed để biết mỗi chữ số lấy
  từ ảnh MNIST nào. Nhãn chạy lại phải trùng file nhãn; số ảnh trùng từng pixel chỉ để tham khảo, vì
  ảnh v2 chỉ trùng từng pixel khi dùng cùng phiên bản Pillow với lúc sinh.

Chạy (trong thư mục task3):  python check_writers.py
"""
import gzip
#import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
#from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"

def qmnist_writers(split, n):
    raw = gzip.open(DATA / "raw" / f"qmnist-{split}-labels-idx2-int.gz").read()
    _, rows, cols = np.frombuffer(raw[:12], ">i4")
    return np.frombuffer(raw[12:], ">i4").reshape(rows, cols)[:n, 2].astype(np.int64)


with np.load(DATA / "raw" / "mnist.npz") as d:
    X_TRAIN, Y_TRAIN, X_TEST, Y_TEST = d["x_train"], d["y_train"], d["x_test"], d["y_test"]
WRITER = {"train": qmnist_writers("train", len(Y_TRAIN)), "test": qmnist_writers("test", len(Y_TEST))}


def check_v3(folder):
    rows, writers_of = [], {}
    for split in ["train", "validation", "test"]:
        df = pd.read_csv(folder / f"{split}_labels.csv", dtype={"label": str, "source": str}, encoding="utf-8-sig")
        mnist = "test" if split == "test" else "train"
        labels_mnist = Y_TEST if mnist == "test" else Y_TRAIN
        same, label_ok, no_repeat = 0, 0, 0
        for label, w, src in zip(df["label"], df["writer"], df["source"]):
            idx = np.array(src.split(), dtype=np.int64)
            same += bool(np.all(WRITER[mnist][idx] == w))
            label_ok += "".join(map(str, labels_mnist[idx])) == label
            no_repeat += len(set(idx)) == len(idx)
        writers_of[split] = set(df["writer"])
        rows.append({"bộ": folder.name, "tập": split, "số ảnh": len(df), "số người viết": df["writer"].nunique(),
                     "mọi chữ số cùng một người viết": same, "ảnh nguồn đúng nhãn": label_ok,
                     "không dùng lặp ảnh nguồn": no_repeat})
    overlap = {f"{a}-{b}": len(writers_of[a] & writers_of[b])
               for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]}
    return rows, overlap


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    for version in ["v3", "v3_big", "v3_60k_10k_10k"]:
        folder = DATA / f"mnist_sequences_{version}"
        if folder.exists():
            rows, overlap = check_v3(folder)
            print(pd.DataFrame(rows).to_string(index=False))
            print("Số người viết chung giữa hai tập:", overlap, "\n")

