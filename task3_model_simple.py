import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "torch")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # khởi tạo orthogonal của LSTM cần QR, MPS chưa có
sys.modules.setdefault("tensorflow", None)  # backend torch không cần TensorFlow (trên Mac của nhóm nạp TF bị treo)
import keras
import numpy as np
from keras import layers, ops

parser = argparse.ArgumentParser()
parser.add_argument("--data", default="v3")  # FinalDeepData/task3/data/mnist_sequences_<data>
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--epochs", type=int, default=30)
args = parser.parse_args()
keras.utils.set_random_seed(args.seed)

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root / "FinalDeepData" / "common"))  # data_utils.py, metrics.py dùng chung của nhóm
import metrics
from data_utils import BOS, PAD, VOCAB_SIZE, augment, decode_tokens, encode_labels, load_task3
data_dir = root / "FinalDeepData" / "task3" / "data" / f"mnist_sequences_{args.data}"
save_path = root / "checkpoints" / f"task3_simple_{args.data}_seed{args.seed}"
save_path.parent.mkdir(exist_ok=True)

# 1. Load the dataset
X_train, y_train = load_task3(data_dir, "train")  # ảnh uint8 (N, 32, 256), nhãn là chuỗi chữ số
X_val, y_val = load_task3(data_dir, "validation")
X_test, y_test = load_task3(data_dir, "test")
dec_in_train, dec_out_train = encode_labels(y_train)  # <bos> d1..dn <pad>..  và  d1..dn <eos> <pad>..
dec_in_val, dec_out_val = encode_labels(y_val)


def to_float(X):  # uint8 (N, 32, 256) -> float32 (N, 32, 256, 1) trong [0, 1]
    return (X.astype("float32") / 255.0)[..., None]


X_val, X_test = to_float(X_val), to_float(X_test)


# 2. Data Augmentation
class Augmented(keras.utils.PyDataset):  # mỗi epoch xáo trộn lại; mỗi batch đổi độ sáng và thêm nhiễu Gauss
    def __init__(self, batch_size=64):
        super().__init__()
        self.batch_size, self.rng = batch_size, np.random.default_rng(args.seed)
        self.order = np.arange(len(X_train))
        self.rng.shuffle(self.order)

    def __len__(self):
        return int(np.ceil(len(X_train) / self.batch_size))

    def __getitem__(self, i):
        idx = self.order[i * self.batch_size:(i + 1) * self.batch_size]
        return (to_float(augment(X_train[idx], self.rng)), dec_in_train[idx]), dec_out_train[idx]

    def on_epoch_end(self):
        self.rng.shuffle(self.order)


# 3. Build CNN + BiLSTM + LSTM decoder + Attention Model
image = keras.Input(shape=(32, 256, 1), name="image")
x = image
for num_convs, channels, pool in ((1, 32, (2, 2)), (1, 64, (2, 2)), (2, 128, (2, 1)), (2, 256, (2, 1))):
    for _ in range(num_convs):  # khối VGG: conv 3x3 -> BatchNorm -> ReLU, rồi MaxPool
        x = layers.Conv2D(channels, (3, 3), padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D(pool)(x)  # sau 4 khối: (2, 64, 256)
x = layers.Reshape((64, 2 * 256))(layers.Permute((2, 1, 3))(x))  # 64 cột từ trái sang phải, mỗi cột 512 số
x = layers.Dropout(0.2)(layers.Dense(256, activation="relu")(x))
H, h_fw, c_fw, h_bw, c_bw = layers.Bidirectional(layers.LSTM(128, return_sequences=True, return_state=True))(x)
encoder = keras.Model(image, [H, layers.Concatenate()([h_fw, h_bw]), layers.Concatenate()([c_fw, c_bw])],
                    name="encoder")  # trạng thái đầu của decoder: ghép trạng thái cuối hai chiều

# e_i = v^T tanh(W h_i + U s), alpha = softmax(e), c = sum alpha_i h_i
class BahdanauAttention(layers.Layer):  
    def __init__(self, units):
        super().__init__()
        self.W, self.U, self.v = layers.Dense(units, use_bias=False), layers.Dense(units), layers.Dense(1, use_bias=False)

    def call(self, s, H, WH):
        e = self.v(ops.tanh(WH + ops.expand_dims(self.U(s), 1)))  # điểm của 64 cột
        return ops.sum(ops.softmax(e, axis=1) * H, axis=1)  # vector ngữ cảnh c_t

 # decoder LSTM có attention: tối đa 9 bước (8 chữ số + <eos>)
class Img2Seq(keras.Model): 
    def __init__(self):
        super().__init__()
        self.encoder = encoder
        self.embedding = layers.Embedding(VOCAB_SIZE, 64)
        self.attention = BahdanauAttention(128)
        self.cell = layers.LSTMCell(256)
        self.dropout = layers.Dropout(0.3)
        self.fc = layers.Dense(VOCAB_SIZE, activation="softmax")

    # fit: (ảnh, dec_in) -> teacher forcing; predict: ảnh -> greedy
    def call(self, inputs, training=False):  
        images, dec_in = inputs if isinstance(inputs, (tuple, list)) else (inputs, None)
        H, h0, c0 = self.encoder(images, training=training)
        WH, state = self.attention.W(H), [h0, c0]
        y = ops.full((ops.shape(images)[0],), BOS, dtype="int32")  # bước đầu: <bos>
        outputs = []
        for t in range(9):
            if dec_in is not None:
                y = dec_in[:, t]  # teacher forcing: token đúng của bước trước
            context = self.attention(state[0], H, WH)
            s, state = self.cell(ops.concatenate([self.embedding(y), context], axis=-1), state, training=training)
            probs = self.fc(self.dropout(ops.concatenate([s, context], axis=-1), training=training))
            outputs.append(probs)
            y = ops.cast(ops.argmax(probs, axis=-1), "int32")  # greedy: token có xác suất cao nhất
        return ops.stack(outputs, axis=1)  # (N, 9, 13)


model = Img2Seq()
model((X_val[:2], dec_in_val[:2]))  # tạo trọng số trước khi train


# 4. Train
def masked_loss(y_true, y_pred):  # cross-entropy trên các token thật, bỏ qua <pad>
    y_true = ops.cast(y_true, "int32")
    loss = keras.losses.sparse_categorical_crossentropy(y_true, y_pred)
    mask = ops.cast(ops.not_equal(y_true, PAD), loss.dtype)
    return ops.sum(loss * mask) / ops.sum(mask)


def seq_acc(y_true, y_pred):  # 1 nếu đọc đúng cả chuỗi
    y_true, pred = ops.cast(y_true, "int32"), ops.cast(ops.argmax(y_pred, axis=-1), "int32")
    return ops.cast(ops.all(ops.logical_or(ops.equal(pred, y_true), ops.equal(y_true, PAD)), axis=1), "float32")


model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3, clipnorm=1.0), loss=masked_loss, metrics=[seq_acc])
callbacks = [keras.callbacks.ModelCheckpoint(f"{save_path}.weights.h5", monitor="val_seq_acc", mode="max",
                                             save_best_only=True, save_weights_only=True),
             keras.callbacks.EarlyStopping(monitor="val_seq_acc", mode="max", patience=5),
             keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5)]
history = model.fit(Augmented(), validation_data=((X_val, dec_in_val), dec_out_val), epochs=args.epochs,
                    callbacks=callbacks, verbose=2).history
model.load_weights(f"{save_path}.weights.h5")

# 5. Evaluate test set
probs = model.predict(X_test, batch_size=250, verbose=0)  # greedy search
y_pred = [decode_tokens(tokens) for tokens in probs.argmax(axis=-1)]  # token -> chuỗi chữ số, dừng ở <eos>
lengths = np.array([len(t) for t in y_test])
correct = np.array([t == p for t, p in zip(y_test, y_pred)])
results = {"data": args.data, "seed": args.seed, "test_seq_acc": metrics.sequence_accuracy(y_test, y_pred),
           "test_cer": metrics.cer(y_test, y_pred), "test_len_acc": float(np.mean([len(p) for p in y_pred] == lengths)),
           "test_seq_acc_by_length": {int(n): float(correct[lengths == n].mean()) for n in np.unique(lengths)},
           "best_epoch": int(np.argmax(history["val_seq_acc"])) + 1, "history": history}
Path(f"{save_path}.json").write_text(json.dumps(results, indent=1, default=float))
print("Test: đọc đúng cả chuỗi {test_seq_acc:.4f}, CER {test_cer:.4f}, đúng số chữ số {test_len_acc:.4f}".format(**results))
