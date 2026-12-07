import argparse
import csv
import gzip
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

parser = argparse.ArgumentParser()
parser.add_argument("--out", default=None)  
parser.add_argument("--train", type=int, default=60000)  
parser.add_argument("--validation", type=int, default=10000)
parser.add_argument("--test", type=int, default=10000)
args = parser.parse_args()

root = Path(__file__).resolve().parent
raw_dir = root / "data" / "raw"
out = Path(args.out) if args.out else root / "data" / "mnist_sequences_v3"
SEEDS = {"train": 2031, "validation": 2032, "test": 2033}  
QMNIST_URL = "https://raw.githubusercontent.com/facebookresearch/qmnist/master/"

# 1. Load MNIST and the writer of each digit (QMNIST)
raw_dir.mkdir(parents=True, exist_ok=True)
files = {"mnist.npz": "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz",
         "qmnist-train-labels-idx2-int.gz": QMNIST_URL + "qmnist-train-labels-idx2-int.gz",
         "qmnist-test-labels-idx2-int.gz": QMNIST_URL + "qmnist-test-labels-idx2-int.gz"}
for name, url in files.items():
    if not (raw_dir / name).exists():
        urllib.request.urlretrieve(url, raw_dir / name)
with np.load(raw_dir / "mnist.npz") as d:
    images, labels = {"train": d["x_train"], "test": d["x_test"]}, {"train": d["y_train"], "test": d["y_test"]}
writer, form = {}, {}  # mã người viết và nhóm tờ mẫu NIST của từng ảnh MNIST
for s in ("train", "test"):
    raw = gzip.open(raw_dir / f"qmnist-{s}-labels-idx2-int.gz").read()
    _, rows, cols = np.frombuffer(raw[:12], ">i4")
    ext = np.frombuffer(raw[12:], ">i4").reshape(rows, cols)[:len(labels[s])]  # QMNIST-test: 10.000 dòng đầu là MNIST-test
    assert np.array_equal(ext[:, 0], labels[s])  # cột 0 là chữ số: QMNIST khớp từng ảnh với MNIST
    writer[s], form[s] = ext[:, 2].astype(np.int64), ext[:, 1].astype(np.int64)  # cột 2: người viết, cột 1: nhóm tờ mẫu

# 2. Split the writers
assert not set(writer["train"]) & set(writer["test"])  
rng = np.random.default_rng(2030)
val_writers = []
for series in np.unique(form["train"]):  # 20% validation
    ws = np.unique(writer["train"][form["train"] == series])
    val_writers += rng.permutation(ws)[:round(len(ws) * 0.2)].tolist()
is_val = np.isin(writer["train"], val_writers)
split_ids = {"train": np.flatnonzero(~is_val), "validation": np.flatnonzero(is_val),
             "test": np.arange(len(labels["test"]))}

# chỉ số các ảnh MNIST của một tập, nhóm theo (người viết, chữ số)
def make_pool(ids, w, y):  
    writers = np.unique(w[ids])
    groups = {(int(k), c): [] for k in writers for c in range(10)}
    for i in ids:
        groups[int(w[i]), int(y[i])].append(int(i))
    counts = np.array([[len(groups[int(k), c]) for c in range(10)] for k in writers])
    return writers, groups, counts

# một người viết có đủ mẫu cho các chữ số; chữ số lặp lại lấy mẫu khác nhau
def pick_writer(digits, pool, rng):  
    writers, groups, counts = pool
    need = np.bincount(digits, minlength=10)
    w = int(writers[int(rng.choice(np.flatnonzero((counts >= need).all(axis=1))))])
    picks = {c: rng.choice(groups[w, c], size=int(need[c]), replace=False).tolist() for c in range(10) if need[c] > 0}
    return w, [picks[int(d)].pop() for d in digits]


# 3. Writing style: một chuỗi áp dụng một style, từng chữ số chỉ dao động nhẹ
def make_style(rng):
    r = rng.random()  # nét chữ: 25% đậm hơn, 20% mảnh hơn, còn lại giữ nguyên
    return {"stroke": "thicker" if r < 0.25 else "thinner" if r < 0.45 else "normal",
            "thin_level": int(rng.integers(60, 121)), "height": int(rng.integers(19, 28)),
            "rotation": float(rng.uniform(-7, 7)), "shear": float(rng.uniform(-0.3, 0.3)),
            "gap": int(rng.integers(-2, 6))}

# xoay, nghiêng, đổi cỡ một chữ số MNIST 28x28 rồi cắt sát nét
def make_digit(img28, style, rng):  
    rotation = style["rotation"] + float(rng.uniform(-3, 3))
    shear = style["shear"] + float(rng.uniform(-0.05, 0.05))
    height = style["height"] + int(rng.integers(-1, 2))
    piece = None
    for stroke in (style["stroke"], "normal"):  # dùng nét gốc khi mất nét
        im = Image.fromarray(img28)
        if stroke == "thicker":
            im = im.filter(ImageFilter.MaxFilter(3))
        elif stroke == "thinner":
            lo = style["thin_level"]
            im = im.point([0 if p <= lo else int((p - lo) * 255 / (255 - lo)) for p in range(256)])
        canvas = Image.new("L", (56, 56), 0)  
        canvas.paste(im, (14, 14))
        canvas = canvas.rotate(rotation, resample=Image.Resampling.BICUBIC, fillcolor=0)
        canvas = canvas.transform((56, 56), Image.Transform.AFFINE, (1, shear, -shear * 28, 0, 1, 0),
                                  resample=Image.Resampling.BICUBIC, fillcolor=0)
        a = np.asarray(canvas)
        ys, xs = np.nonzero(a > 40)
        if len(xs) == 0:
            continue
        a = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        width = max(3, round(a.shape[1] * height / a.shape[0]))
        piece = np.asarray(Image.fromarray(a).resize((width, height), Image.Resampling.LANCZOS))
        if piece.sum() > 255 * 15:  # đủ nét để nhìn thấy
            return piece
    return piece


# 4. Ảnh chuỗi cao 32 pixel, rộng tối đa 256
def make_image(digit_images, rng):
    style = make_style(rng)
    pieces = [make_digit(img, style, rng) for img in digit_images]
    gaps = []
    for a, b in zip(pieces, pieces[1:]):  # khe -3 đến +6 pixel; chồng nhau không quá 1/3 chữ số hẹp hơn
        g = style["gap"] + int(rng.integers(-2, 3))
        gaps.append(min(max(g, -3, -min(a.shape[1] // 3, b.shape[1] // 3)), 6))
    canvas = np.zeros((32, 4 + sum(p.shape[1] for p in pieces) + sum(gaps) + 4), np.uint8)
    x = 4
    for p, gap in zip(pieces, gaps + [0]):
        h, w = p.shape
        y = min(max((32 - h) // 2 + int(rng.integers(-2, 3)), 0), 32 - h)  # lệch lên xuống tối đa 2 pixel
        region = canvas[y:y + h, x:x + w]
        np.maximum(region, p, out=region)
        x += w + gap
    img = Image.fromarray(canvas)
    # làm mờ nhẹ một nửa số ảnh
    if rng.random() < 0.5:  
        img = img.filter(ImageFilter.GaussianBlur(float(rng.uniform(0.3, 0.8))))
    # độ đậm của mực
    peak = float(rng.uniform(0.7, 1.0))  
    img = Image.fromarray(np.round(np.asarray(img, dtype=np.float32) * peak).astype(np.uint8))
    if img.width > 256:  # thu nhỏ ảnh cho vừa 256 pixel
        small = img.resize((256, max(1, round(32 * 256 / img.width))), Image.Resampling.LANCZOS)
        img = Image.new("L", (256, 32), 0)
        img.paste(small, (0, (32 - small.height) // 2))
    return img


# 5. Generate the three sets: ảnh PNG và file nhãn 
for split, count in [("train", args.train), ("validation", args.validation), ("test", args.test)]:
    src = "test" if split == "test" else "train"  # tập validation từ MNIST-train
    pool = make_pool(split_ids[split], writer[src], labels[src])
    rng = np.random.default_rng(SEEDS[split])
    (out / split).mkdir(parents=True)
    with open(out / f"{split}_labels.csv", "w", newline="", encoding="utf-8-sig") as f:
        table = csv.writer(f)
        table.writerow(["image_path", "label", "length", "writer", "source"])
        for i in range(count):
            length = int(rng.integers(3, 9))  # độ dài 3-8 và các chữ số chọn ngẫu nhiên đều
            digits = rng.integers(0, 10, size=length)
            w, source = pick_writer(digits, pool, rng)
            path = f"{split}/{i:06d}.png"
            make_image([images[src][k] for k in source], rng).save(out / path)
            table.writerow([path, "".join(map(str, digits)), length, w, " ".join(map(str, source))])
    print(f"{split}: {count} ảnh, chọn từ {len(pool[0])} người viết")
print("Xong, dữ liệu lưu tại", out)
