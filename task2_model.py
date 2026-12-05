import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "torch")  # kết quả trong báo cáo: Keras 3 + PyTorch, chạy trên CPU
if os.environ["KERAS_BACKEND"] == "torch":
    import torch
    torch.backends.mps.is_available = lambda: False  # ép chạy CPU như notebook (MPS không lặp lại kết quả y hệt)
    sys.modules.setdefault("tensorflow", None)  # backend torch không cần TensorFlow (trên Mac của nhóm nạp TF bị treo)
import keras
import numpy as np
import pandas as pd
from keras import layers, ops

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="s2s_att", choices=["repeat", "s2s", "s2s_att"])  # 3 kiểu decoder
parser.add_argument("--inputs", default="f14", choices=["f14", "f45"])  # bộ biến đầu vào
parser.add_argument("--sampling", type=float, default=0.0)  # scheduled sampling: 0.25 hoặc 0.5 (0: teacher forcing)
parser.add_argument("--seed", type=int, default=0)  # báo cáo: 5 lần chạy, seed 0-4
parser.add_argument("--epochs", type=int, default=100)
args = parser.parse_args()
keras.utils.set_random_seed(args.seed)

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root / "FinalDeepData" / "common"))  # metrics.py dùng chung của nhóm
import metrics
data_file = root / "task1_2" / "data" / "hanoi_1h.csv"  # dữ liệu theo giờ (repo của Lam)
ss_tag = f"_ss{round(args.sampling * 100)}" if args.sampling else ""
config = f"task2_model_{args.model}{ss_tag}_{args.inputs}"
save_path = root / "checkpoints" / f"{config}_seed{args.seed}"
save_path.parent.mkdir(exist_ok=True)
HORIZONS = (1, 2, 3, 4, 5)  # Task 2: dự báo PM2.5 lúc t+1 ... t+5
EVAL = ["val", "test", "test2026"]

# 1. Load the dataset
GLITCH = ("2022-12-13 19:00", "2022-12-16 06:00")  # 60 giờ CAMS lỗi (PM2.5 chỉ 0,3-2 µg/m³, NO2 = 0)
CAMS_COLS = ["pm2_5", "pm10", "carbon_monoxide", "nitrogen_dioxide", "sulphur_dioxide", "ozone", "dust",
             "aerosol_optical_depth", "uv_index", "uv_index_clear_sky"]
TIME = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "doy_sin", "doy_cos"]
INPUTS = {
    "f14": ["pm2_5", "pm10", "temperature_2m", "relative_humidity_2m", "surface_pressure",
            "wind_speed_10m", "wind_speed_100m", "precipitation"] + TIME,  # bộ chính (bỏ NO2: nội suy từ tương lai)
    "f45": ["pm2_5", "pm10", "ozone", "aerosol_optical_depth", "temperature_2m", "dew_point_2m",
            "relative_humidity_2m", "cloud_cover", "precipitation", "surface_pressure", "shortwave_radiation",
            "wind_u", "wind_v", "uv_index", "uv_index_clear_sky", "apparent_temperature", "wet_bulb_temperature_2m",
            "vapour_pressure_deficit", "pressure_msl", "rain", "cloud_cover_low", "cloud_cover_mid",
            "cloud_cover_high", "direct_radiation", "direct_normal_irradiance", "diffuse_radiation",
            "sunshine_duration", "et0_fao_evapotranspiration", "wind_speed_10m", "wind_speed_100m",
            "wind_gusts_10m", "soil_temperature_0_to_7cm", "soil_temperature_7_to_28cm",
            "soil_temperature_28_to_100cm", "soil_temperature_100_to_255cm", "soil_moisture_0_to_7cm",
            "soil_moisture_7_to_28cm", "soil_moisture_28_to_100cm", "soil_moisture_100_to_255cm"] + TIME,
}
SPLITS = {"train": ("2022-08-01", "2024-12-31 23:00"), "val": ("2025-01-01", "2025-06-30 23:00"),
          "test": ("2025-07-01", "2025-12-31 23:00"), "test2026": ("2026-01-01", "2026-10-31 23:00")}

df = pd.read_csv(data_file, index_col="time_utc", parse_dates=True)
df.index = df.index.tz_convert("Asia/Ho_Chi_Minh").tz_localize(None)  # giờ Hà Nội
df.loc[GLITCH[0]:GLITCH[1], [c for c in CAMS_COLS if c in df.columns]] = np.nan  # đoạn lỗi -> thiếu
feat = df.copy()
feat["pm2_5"] = np.log1p(df["pm2_5"])  # log(1 + PM2.5): bớt lệch phải, cùng thang với đích
theta = np.deg2rad(df["wind_direction_10m"])
feat["wind_u"], feat["wind_v"] = -df["wind_speed_10m"] * np.sin(theta), -df["wind_speed_10m"] * np.cos(theta)
for name, value, period in [("hour", feat.index.hour, 24), ("dow", feat.index.day_of_week, 7),
                            ("doy", feat.index.day_of_year - 1, 365.25)]:
    feat[f"{name}_sin"] = np.sin(2 * np.pi * value / period)
    feat[f"{name}_cos"] = np.cos(2 * np.pi * value / period)
cols = INPUTS[args.inputs]
train_rows = feat.loc[:SPLITS["train"][1], cols]
mean, std = train_rows.mean(), train_rows.std()  # chuẩn hoá chỉ bằng số liệu train
norm = (feat[cols] - mean) / std
pm_raw = df["pm2_5"].to_numpy(np.float32)
calendar = feat[TIME].to_numpy(np.float32)  # sin, cos thời gian: biết trước cho cả giờ tương lai
mean_pm, std_pm = float(mean["pm2_5"]), float(std["pm2_5"])


# 2. Sliding windows and decoder inputs
def make_windows(split, lookback=24, horizons=HORIZONS):
    """Cửa sổ trượt như split_sequence trong code mẫu của môn: X = giờ t-23 ... t, y = PM2.5 lúc t+1 ... t+5.
    Giữ mẫu có mốc t thuộc tập `split`, cả 5 giờ cần dự báo cũng thuộc tập đó và không chạm giờ thiếu."""
    start, end = (pd.Timestamp(s) for s in SPLITS[split])
    times = norm.index
    values = norm[cols].to_numpy(np.float32)
    target = norm["pm2_5"].to_numpy(np.float32)  # đích: log(1 + PM2.5) đã chuẩn hoá
    ok = ~np.isnan(values).any(axis=1)
    H, hz = max(horizons), np.array(horizons)
    t = np.arange(max(lookback - 1, 24 - min(horizons)), len(norm) - H)
    t = t[(times[t] >= start) & (times[t] <= end) & (times[t + H] <= end)]
    window_ok = np.lib.stride_tricks.sliding_window_view(ok, lookback)[t - lookback + 1].all(axis=1)
    target_ok = np.all([ok[t + h] & ok[t + h - 24] for h in horizons], axis=0)
    t = t[window_ok & target_ok]
    X = np.lib.stride_tricks.sliding_window_view(values, lookback, axis=0)[t - lookback + 1].transpose(0, 2, 1)
    return {"X": np.ascontiguousarray(X), "y": target[t[:, None] + hz], "y_ugm3": pm_raw[t[:, None] + hz],
            "pm_now": target[t][:, None], "time_future": calendar[t[:, None] + hz], "origin": times[t]}


def seq2seq_inputs(d, teacher=True):  # y_teacher chỉ được đọc khi train; lúc dự báo truyền số 0
    y_teacher = d["y"] if teacher else np.zeros_like(d["y"])
    return {"X": d["X"], "time_future": d["time_future"], "pm_now": d["pm_now"], "y_teacher": y_teacher}


data = {s: make_windows(s) for s in SPLITS}
print("Train {}, validation {}, test {}, 2026 {}".format(*(data[s]["X"].shape for s in SPLITS)))


# 3. Build Encoder-Decoder (+ Attention) Model
class BahdanauAttention(layers.Layer):  # e_i = v^T tanh(W1 h_i + W2 q), alpha = softmax(e), c = sum alpha_i h_i
    def __init__(self, units, **kwargs):
        super().__init__(**kwargs)
        self.W1, self.W2, self.v = layers.Dense(units), layers.Dense(units), layers.Dense(1)

    def call(self, query, values):
        score = self.v(ops.tanh(self.W1(values) + self.W2(ops.expand_dims(query, 1))))  # (N, 24, 1)
        alpha = ops.softmax(score, axis=1)  # trọng số của từng giờ
        context = ops.sum(alpha * values, axis=1)  # vector ngữ cảnh c_k
        return context, alpha[..., 0]


def build_repeat_vector(input_shape, units=64, n_steps=5):  # decoder của code mẫu của môn
    inp = keras.Input(shape=input_shape)
    c, h = layers.GRU(units, return_state=True)(inp)  # encoder nén 24 giờ thành một vector
    dec = layers.GRU(units, return_sequences=True)(layers.RepeatVector(n_steps)(c), initial_state=h)
    out = layers.TimeDistributed(layers.Dense(1))(layers.Dropout(0.2)(dec))
    return keras.Model(inp, layers.Reshape((n_steps,))(out))


class Seq2Seq(keras.Model):  # encoder GRU 24 giờ, decoder GRUCell 5 bước: s_k = g(y_{k-1}, c_k, s_{k-1}) (chương 8)
    def __init__(self, units=64, n_steps=5, attention=True, sampling=0.0, **kwargs):
        super().__init__(**kwargs)
        self.n_steps, self.use_attention, self.sampling = n_steps, attention, sampling
        self.encoder = layers.GRU(units, return_sequences=True, return_state=True)
        self.attention = BahdanauAttention(units) if attention else None
        self.decoder = layers.GRUCell(units)
        self.drop = layers.Dropout(0.2)
        self.out = layers.Dense(1)
        self.coin = keras.random.SeedGenerator(1)

    def call(self, inputs, training=False, return_attention=False):
        H, s = self.encoder(inputs["X"])  # H: (N, 24, units); s = h_T là trạng thái đầu của decoder
        h_T, prev = s, inputs["pm_now"]  # bước đầu nhận PM2.5 lúc t
        outputs, alphas = [], []
        for k in range(self.n_steps):
            if self.use_attention:
                c, alpha = self.attention(s, H)  # câu hỏi = trạng thái decoder ở bước trước
                alphas.append(alpha)
            else:
                c = h_T  # không có attention: ngữ cảnh cố định c = h_T
            x = ops.concatenate([prev, inputs["time_future"][:, k, :], c], axis=-1)
            s, _ = self.decoder(x, s, training=training)
            y_k = self.out(self.drop(ops.concatenate([s, c], axis=-1), training=training))
            outputs.append(y_k)
            if training:
                prev = inputs["y_teacher"][:, k:k + 1]  # teacher forcing: giá trị thật của bước trước
                if self.sampling > 0:  # scheduled sampling: đôi khi dùng dự báo của chính mô hình
                    use_own = keras.random.uniform(ops.shape(prev), seed=self.coin) < self.sampling
                    prev = ops.where(use_own, y_k, prev)
            else:
                prev = y_k  # khi dự báo: dùng dự báo của bước này cho bước sau
        y = ops.concatenate(outputs, axis=-1)  # (N, 5)
        return (y, ops.stack(alphas, axis=1)) if return_attention else y


if args.model == "repeat":
    model = build_repeat_vector(data["train"]["X"].shape[1:])
    make_inputs = lambda d, teacher=True: d["X"]
else:
    model = Seq2Seq(attention=args.model == "s2s_att", sampling=args.sampling)
    make_inputs = seq2seq_inputs

# 4. Train
model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3), loss="mse")  # MSE trên log(1 + PM2.5) chuẩn hoá
checkpoint = keras.callbacks.ModelCheckpoint(
    f"{save_path}.weights.h5", monitor="val_loss", save_best_only=True, save_weights_only=True)
early_stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=10)
start = time.time()
history = model.fit(make_inputs(data["train"]), data["train"]["y"],  # validation chạy ở chế độ dự báo (training=False)
                    validation_data=(make_inputs(data["val"]), data["val"]["y"]),
                    epochs=args.epochs, batch_size=64, callbacks=[checkpoint, early_stop], verbose=2).history
train_minutes = (time.time() - start) / 60
model.load_weights(f"{save_path}.weights.h5")


# 5. Evaluate test set
def predict(s):
    return model.predict(make_inputs(data[s], teacher=False), batch_size=512, verbose=0).reshape(len(data[s]["y"]), -1)


smear = np.exp((data["train"]["y"] - predict("train")) * std_pm).mean(axis=0)  # hệ số smearing (Duan) cho từng bước
preds = {s: smear * np.exp(predict(s) * std_pm + mean_pm) - 1 for s in EVAL}  # đổi ngược về µg/m³
np.savez(f"{save_path}_predictions.npz", **preds)
report = {s: metrics.seq2seq_report(data[s]["y_ugm3"], preds[s]) for s in EVAL}  # theo từng bước và gộp 5 bước
val_loss = history["val_loss"]
results = {"model": args.model, "inputs": args.inputs, "sampling": args.sampling, "seed": args.seed,
           "n_params": model.count_params(), **{f"n_{s}": len(data[s]["y"]) for s in SPLITS},
           "train_minutes": train_minutes, "epochs": len(val_loss), "best_epoch": int(np.argmin(val_loss)) + 1,
           "smearing": smear.tolist(), **{f"{s}_{k}": v for s in EVAL for k, v in report[s]["pooled"].items()},
           "test_per_step": report["test"]["per_step"], "history": history}
Path(f"{save_path}.json").write_text(json.dumps(results, indent=1, default=float))
print("Test (gộp 5 bước): R2 {test_R2:.3f}, NSE {test_NSE:.3f}, MAE {test_MAE:.2f}, RMSE {test_RMSE:.2f} µg/m³ | "
      "validation NSE {val_NSE:.3f} | 2026: NSE {test2026_NSE:.3f}".format(**results))
print("NSE test theo bước t+1 ... t+5:", ", ".join(f"{r['NSE']:.3f}" for r in results["test_per_step"]))

# 6. Final model: average of the five seeds (khi đã chạy đủ seed 0-4 của cùng cấu hình)
runs = [root / "checkpoints" / f"{config}_seed{seed}_predictions.npz" for seed in range(5)]
if all(p.exists() for p in runs):
    final = {s: np.mean([np.load(p)[s] for p in runs], axis=0) for s in EVAL}  # trung bình dự báo của 5 seed
    final_report = {s: metrics.seq2seq_report(data[s]["y_ugm3"], final[s]) for s in EVAL}
    Path(root / "checkpoints" / f"{config}_final.json").write_text(json.dumps(final_report, indent=1, default=float))
    print("Trung bình 5 seed, test gộp 5 bước: R2 {R2:.3f}, NSE {NSE:.3f}, MAE {MAE:.2f}, RMSE {RMSE:.2f} µg/m³".format(
        **final_report["test"]["pooled"]))
    print("NSE test theo bước:", ", ".join(f"{r['NSE']:.3f}" for r in final_report["test"]["per_step"]))
