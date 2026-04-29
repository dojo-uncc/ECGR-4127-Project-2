


from __future__ import annotations

import csv
import os
import random
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import librosa
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from scipy.io import wavfile
from scipy.io.wavfile import write
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix


# GPU memory growth

gpus = tf.config.list_physical_devices("GPU")
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError as exc:
        print(exc)


# Paths

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
SPEECH_DIR = DATA_DIR / "speech_commands_v0.02"
CUSTOM_DIR = DATA_DIR / "Germany"
ZIP_PATH = DATA_DIR / "Wav.zip"
OUTPUT_DIR = BASE_DIR / "outputs"
FINAL_MODEL_DIR = BASE_DIR.parent / "final_model"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FINAL_MODEL_DIR.mkdir(parents=True, exist_ok=True)
CUSTOM_DIR.mkdir(parents=True, exist_ok=True)

RESULTS_CSV = OUTPUT_DIR / "gru_seed_sweep_fixed_unroll_results.csv"
TOP5_TXT = OUTPUT_DIR / "gru_seed_sweep_fixed_unroll_top5.txt"
BEST_MODEL_PATH = FINAL_MODEL_DIR / "best_gru_seed_model_fixed_unroll.h5"
BEST_INFO_PATH = FINAL_MODEL_DIR / "best_gru_seed_model_fixed_unroll_info.txt"

SEED1_ACC_PLOT = OUTPUT_DIR / "seed1_gru_accuracy_curves.png"
SEED1_LOSS_PLOT = OUTPUT_DIR / "seed1_gru_loss_curves.png"
SEED1_CM_PLOT = OUTPUT_DIR / "seed1_gru_confusion_matrix.png"

if not SPEECH_DIR.exists():
    raise FileNotFoundError(
        f"Could not find Speech Commands dataset at:\n{SPEECH_DIR}\n"
        
    )


# Fixed settings

TARGET_WORDS = ["left", "Germany"]
CLASS_NAMES = ["_silence", "_unknown", "left", "Germany"]
CLASS_TO_ID = {name: idx for idx, name in enumerate(CLASS_NAMES)}

SEED_START = 1
SEED_END = 100
DATASET_SEED = 42

SAMPLE_RATE = 16000
CLIP_SAMPLES = 16000
BATCH_SIZE = 16
EPOCHS = 35
LEARNING_RATE = 1e-3

UNKNOWN_TO_KNOWN_RATIO = 1.0
SILENCE_TO_KNOWN_RATIO = 0.10

FRAME_LENGTH = 640
FRAME_STEP = 320
FFT_LENGTH = 1024
NUM_MEL_BINS = 40
TIME_STEPS = 49
LOWER_EDGE_HZ = 20.0
UPPER_EDGE_HZ = 4000.0

RUN_AUGMENTATION = True
AUG_PREFIX = "Aug_"
NOISE_LVL_MIN = -200
NOISE_LVL_MAX = 200
SYNTH_NOISE_MIN = -400
SYNTH_NOISE_MAX = 400
PITCH_SHIFT_AMOUNT = 0.25


# Seeding

def set_all_seeds(global_seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(global_seed)
    random.seed(global_seed)
    np.random.seed(global_seed)
    tf.random.set_seed(global_seed)


# Custom Germany file handling + augmentation

def collect_wavs_recursively(folder: Path) -> List[Path]:
    return sorted(list(folder.rglob("*.wav")))


def normalize_to_int16(wave: np.ndarray) -> np.ndarray:
    if wave.ndim > 1:
        wave = np.mean(wave, axis=1)

    if np.issubdtype(wave.dtype, np.floating):
        wave = np.clip(wave, -1.0, 1.0)
        wave = (wave * 32767).astype(np.int16)
    else:
        wave = np.clip(wave, -32768, 32767).astype(np.int16)

    return wave


def force_1_second(wave: np.ndarray, target_len: int = CLIP_SAMPLES) -> np.ndarray:
    wave = normalize_to_int16(wave)

    if len(wave) > target_len:
        wave = wave[:target_len]
    elif len(wave) < target_len:
        pad = np.zeros(target_len - len(wave), dtype=np.int16)
        wave = np.concatenate([wave, pad])

    return wave.astype(np.int16)


def resample_if_needed(wave: np.ndarray, original_sr: int, target_sr: int = SAMPLE_RATE) -> np.ndarray:
    wave = normalize_to_int16(wave)

    if original_sr == target_sr:
        return force_1_second(wave)

    wave_float = wave.astype(np.float32) / 32768.0
    resampled = librosa.resample(wave_float, orig_sr=original_sr, target_sr=target_sr)
    resampled_int16 = np.clip(resampled * 32767, -32768, 32767).astype(np.int16)
    return force_1_second(resampled_int16)


def ensure_germany_files() -> List[str]:
    existing_wavs = collect_wavs_recursively(CUSTOM_DIR)
    if existing_wavs:
        return [str(p) for p in existing_wavs]

    if ZIP_PATH.exists():
        print(f"Extracting custom Germany wav files from: {ZIP_PATH}")
        with zipfile.ZipFile(ZIP_PATH, "r") as zf:
            zf.extractall(CUSTOM_DIR)

        wavs = collect_wavs_recursively(CUSTOM_DIR)
        if wavs:
            return [str(p) for p in wavs]

    raise FileNotFoundError(
        "Could not find Germany recordings.\n"
        "Place extracted wav files in training/data/Germany/ or put Wav.zip in training/data/"
    )


def augment_germany_data(data_dir: Path) -> None:
    filenames = [
        p for p in data_dir.rglob("*.wav")
        if p.is_file() and AUG_PREFIX not in p.name
    ]

    print(f"Found {len(filenames)} original Germany files to augment.")

    if not filenames:
        return

    one_eighth = int(SAMPLE_RATE / 8)
 # debug messages
    print("Applying Time Shifts...")
    for file_path in filenames:
        fs, test_wav = wavfile.read(file_path)
        test_wav = resample_if_needed(test_wav, fs, SAMPLE_RATE)
        base_name = file_path.stem

        test_wav_left = np.copy(test_wav)
        test_wav_right = np.copy(test_wav)

        for j in range(1, 4):
            noise_padding = np.random.randint(
                NOISE_LVL_MIN, NOISE_LVL_MAX + 1, one_eighth
            ).astype(np.int16)

            test_wav_left = np.delete(test_wav_left, np.s_[:one_eighth])
            test_wav_left = np.concatenate((test_wav_left, noise_padding), axis=0)
            test_wav_left = force_1_second(test_wav_left)

            out_name = data_dir / f"{AUG_PREFIX}LShift_{j}_{base_name}.wav"
            if not out_name.exists():
                write(out_name, SAMPLE_RATE, test_wav_left)

        for k in range(1, 4):
            noise_padding = np.random.randint(
                NOISE_LVL_MIN, NOISE_LVL_MAX + 1, one_eighth
            ).astype(np.int16)

            test_wav_right = np.concatenate((noise_padding, test_wav_right), axis=0)
            test_wav_right = np.delete(test_wav_right, np.s_[-one_eighth:])
            test_wav_right = force_1_second(test_wav_right)

            out_name = data_dir / f"{AUG_PREFIX}RShift_{k}_{base_name}.wav"
            if not out_name.exists():
                write(out_name, SAMPLE_RATE, test_wav_right)

    print("Applying Pitch Shifts...")
    for file_path in filenames:
        fs, test_wav = wavfile.read(file_path)
        test_wav = resample_if_needed(test_wav, fs, SAMPLE_RATE)
        base_name = file_path.stem
        test_wav_float = test_wav.astype(np.float32)

        for step in [-2, -1, 1, 2]:
            shifted = librosa.effects.pitch_shift(
                test_wav_float,
                sr=SAMPLE_RATE,
                n_steps=PITCH_SHIFT_AMOUNT * step
            )
            shifted_int = force_1_second(shifted)

            out_name = data_dir / f"{AUG_PREFIX}Pitch_{step}_{base_name}.wav"
            if not out_name.exists():
                write(out_name, SAMPLE_RATE, shifted_int)

    print("Applying Volume/Noise Adjustments...")
    for file_path in filenames:
        fs, test_wav = wavfile.read(file_path)
        test_wav = resample_if_needed(test_wav, fs, SAMPLE_RATE)
        base_name = file_path.stem

        noise_padding = np.random.randint(
            SYNTH_NOISE_MIN,
            SYNTH_NOISE_MAX,
            len(test_wav)
        ).astype(np.int16)

        test_wave_with_noise = np.add(test_wav.astype(np.int32), noise_padding.astype(np.int32))
        test_wave_with_noise = np.clip(test_wave_with_noise, -32768, 32767).astype(np.int16)

        out_name = data_dir / f"{AUG_PREFIX}Noise_{base_name}.wav"
        if not out_name.exists():
            write(out_name, SAMPLE_RATE, test_wave_with_noise)

    final_files = [f for f in data_dir.rglob("*.wav")]
    print(f"Augmentation complete. Germany directory contains {len(final_files)} wav files.")


# Prepare Germany data once before seed loop
ensure_germany_files()
if RUN_AUGMENTATION:
    augment_germany_data(CUSTOM_DIR)

germany_files_all = [str(p) for p in collect_wavs_recursively(CUSTOM_DIR)]
print(f"Using {len(germany_files_all)} total Germany wav files after augmentation check.")


# Speech Commands loading

val_list_path = SPEECH_DIR / "validation_list.txt"
test_list_path = SPEECH_DIR / "testing_list.txt"

if not val_list_path.exists() or not test_list_path.exists():
    raise FileNotFoundError("Speech Commands validation_list.txt/testing_list.txt not found.")


def read_split_file(path: Path) -> set[str]:
    with open(path, "r", encoding="utf-8") as f:
        return set(line.strip().replace("/", os.sep) for line in f if line.strip())


val_rel = read_split_file(val_list_path)
test_rel = read_split_file(test_list_path)

all_speech_wavs = []
for word_dir in SPEECH_DIR.iterdir():
    if not word_dir.is_dir():
        continue
    if word_dir.name.startswith("_"):
        continue
    all_speech_wavs.extend(word_dir.glob("*.wav"))

train_files_sc, val_files_sc, test_files_sc = [], [], []
for wav_path in all_speech_wavs:
    rel_path = str(wav_path.relative_to(SPEECH_DIR))
    if rel_path in val_rel:
        val_files_sc.append(str(wav_path))
    elif rel_path in test_rel:
        test_files_sc.append(str(wav_path))
    else:
        train_files_sc.append(str(wav_path))


def word_from_path(path_str: str) -> str:
    return Path(path_str).parent.name


left_train_all = [f for f in train_files_sc if word_from_path(f) == "left"]
left_val_all = [f for f in val_files_sc if word_from_path(f) == "left"]
left_test_all = [f for f in test_files_sc if word_from_path(f) == "left"]

unknown_train_pool = [f for f in train_files_sc if word_from_path(f) != "left"]
unknown_val_pool = [f for f in val_files_sc if word_from_path(f) != "left"]
unknown_test_pool = [f for f in test_files_sc if word_from_path(f) != "left"]


# Dataset helpers

def split_germany_fixed() -> Tuple[List[str], List[str], List[str]]:
    split_rng = random.Random(DATASET_SEED)
    files = germany_files_all.copy()
    split_rng.shuffle(files)

    n_total = len(files)
    n_train = max(1, int(0.70 * n_total))
    n_val = max(1, int(0.15 * n_total))
    n_test = n_total - n_train - n_val
    if n_test < 1:
        n_test = 1
        n_train = max(1, n_train - 1)

    germany_train = files[:n_train]
    germany_val = files[n_train:n_train + n_val]
    germany_test = files[n_train + n_val:]
    return germany_train, germany_val, germany_test


def sample_unknown_fixed(pool: List[str], known_count: int, tag_seed_offset: int) -> List[str]:
    split_rng = random.Random(DATASET_SEED + tag_seed_offset)
    n = max(1, int(known_count * UNKNOWN_TO_KNOWN_RATIO))
    n = min(n, len(pool))
    return split_rng.sample(pool, n)


def decode_wav(path: tf.Tensor) -> tf.Tensor:
    audio_binary = tf.io.read_file(path)
    waveform, _ = tf.audio.decode_wav(audio_binary, desired_channels=1)
    waveform = tf.squeeze(waveform, axis=-1)
    waveform = waveform[:CLIP_SAMPLES]
    pad_len = CLIP_SAMPLES - tf.shape(waveform)[0]
    waveform = tf.pad(waveform, paddings=[[0, pad_len]])
    return waveform


def label_from_path(path: tf.Tensor) -> tf.Tensor:
    parts = tf.strings.split(path, os.sep)
    parent = parts[-2]
    is_left = tf.equal(parent, "left")

    lower_path = tf.strings.lower(path)
    path_has_germany = tf.strings.regex_full_match(lower_path, ".*germany.*\\.wav")

    return tf.case(
        [
            (is_left, lambda: tf.constant("left")),
            (path_has_germany, lambda: tf.constant("Germany")),
        ],
        default=lambda: tf.constant("_unknown"),
        exclusive=True,
    )


def path_to_wave_and_label(path: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
    waveform = decode_wav(path)
    label = label_from_path(path)
    return waveform, label


def make_silence_dataset(num_samples: int, seed: int) -> tf.data.Dataset:
    local_rng = np.random.default_rng(seed)
    noise = local_rng.normal(
        loc=0.0,
        scale=0.003,
        size=(num_samples, CLIP_SAMPLES)
    ).astype(np.float32)
    labels = np.array(["_silence"] * num_samples)
    return tf.data.Dataset.from_tensor_slices((noise, labels))


def waveform_to_log_mel_sequence(waveform: tf.Tensor) -> tf.Tensor:
    stft = tf.signal.stft(
        waveform,
        frame_length=FRAME_LENGTH,
        frame_step=FRAME_STEP,
        fft_length=FFT_LENGTH
    )
    spectrogram = tf.abs(stft) ** 2

    mel_matrix = tf.signal.linear_to_mel_weight_matrix(
        num_mel_bins=NUM_MEL_BINS,
        num_spectrogram_bins=FFT_LENGTH // 2 + 1,
        sample_rate=SAMPLE_RATE,
        lower_edge_hertz=LOWER_EDGE_HZ,
        upper_edge_hertz=UPPER_EDGE_HZ
    )
    mel_spectrogram = tf.matmul(spectrogram, mel_matrix)
    log_mel = tf.math.log(mel_spectrogram + 1e-6)

    log_mel = log_mel[:TIME_STEPS, :]
    log_mel = tf.ensure_shape(log_mel, (TIME_STEPS, NUM_MEL_BINS))
    return log_mel


def label_to_id(label):
    if isinstance(label, bytes):
        label = label.decode("utf-8")
    return np.int32(CLASS_TO_ID[label])


def preprocess(waveform: tf.Tensor, label: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
    features = waveform_to_log_mel_sequence(waveform)
    label_id = tf.numpy_function(label_to_id, [label], tf.int32)
    label_id.set_shape(())
    features.set_shape((TIME_STEPS, NUM_MEL_BINS))
    return features, label_id


def build_dataset(file_list: List[str], seed: int, add_silence: bool = True, training: bool = False) -> tf.data.Dataset:
    files_ds = tf.data.Dataset.from_tensor_slices(file_list)
    ds = files_ds.map(path_to_wave_and_label, num_parallel_calls=tf.data.AUTOTUNE)

    if add_silence:
        silence_count = max(1, int(len(file_list) * SILENCE_TO_KNOWN_RATIO))
        ds = ds.concatenate(make_silence_dataset(silence_count, seed=seed + 999))

    ds = ds.map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)

    if training:
        ds = ds.shuffle(4000, seed=seed, reshuffle_each_iteration=True)

    ds = ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    return ds


def build_datasets_for_seed(global_seed: int):
    germany_train, germany_val, germany_test = split_germany_fixed()

    train_known = left_train_all + germany_train
    val_known = left_val_all + germany_val
    test_known = left_test_all + germany_test

    train_unknown = sample_unknown_fixed(unknown_train_pool, len(train_known), tag_seed_offset=100)
    val_unknown = sample_unknown_fixed(unknown_val_pool, len(val_known), tag_seed_offset=200)
    test_unknown = sample_unknown_fixed(unknown_test_pool, len(test_known), tag_seed_offset=300)

    train_all = train_known + train_unknown
    val_all = val_known + val_unknown
    test_all = test_known + test_unknown

    train_ds = build_dataset(train_all, seed=global_seed, add_silence=True, training=True)
    val_ds = build_dataset(val_all, seed=global_seed, add_silence=True, training=False)
    test_ds = build_dataset(test_all, seed=global_seed, add_silence=True, training=False)
    train_eval_ds = build_dataset(train_all, seed=global_seed, add_silence=True, training=False)

    return train_ds, val_ds, test_ds, train_eval_ds, {
        "germany_train": len(germany_train),
        "germany_val": len(germany_val),
        "germany_test": len(germany_test),
        "train_known": len(train_known),
        "val_known": len(val_known),
        "test_known": len(test_known),
        "train_unknown": len(train_unknown),
        "val_unknown": len(val_unknown),
        "test_unknown": len(test_unknown),
    }

  
# Model + metrics

def build_gru_model(input_shape: Tuple[int, int], num_classes: int) -> tf.keras.Model:
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=input_shape),

        tf.keras.layers.GRU(
            64,
            return_sequences=True,
            dropout=0.20,
            unroll=True
        ),

        tf.keras.layers.GRU(
            64,
            return_sequences=False,
            dropout=0.20,
            unroll=True
        ),

        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dropout(0.25),
        tf.keras.layers.Dense(num_classes),
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"],
    )
    return model


def collect_predictions(model: tf.keras.Model, dataset: tf.data.Dataset) -> Tuple[np.ndarray, np.ndarray]:
    all_preds = []
    all_labels = []

    for features, labels in dataset:
        logits = model.predict(features, verbose=0)
        preds = np.argmax(logits, axis=1)
        all_preds.extend(preds)
        all_labels.extend(labels.numpy())

    return np.array(all_preds), np.array(all_labels).astype(int)


def binary_fpr_fnr_tpr(y_true: np.ndarray, y_pred: np.ndarray, target_id: int) -> Tuple[float, float, float]:
    positive_true = (y_true == target_id)
    positive_pred = (y_pred == target_id)

    tp = np.sum(positive_true & positive_pred)
    fn = np.sum(positive_true & ~positive_pred)
    fp = np.sum(~positive_true & positive_pred)
    tn = np.sum(~positive_true & ~positive_pred)

    fnr = fn / (tp + fn) if (tp + fn) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return fpr, fnr, tpr


class TestMetricsCallback(tf.keras.callbacks.Callback):
    def __init__(self, test_ds: tf.data.Dataset):
        super().__init__()
        self.test_ds = test_ds
        self.test_loss_history = []
        self.test_acc_history = []

    def on_epoch_end(self, epoch, logs=None):
        test_loss, test_acc = self.model.evaluate(self.test_ds, verbose=0)
        self.test_loss_history.append(test_loss)
        self.test_acc_history.append(test_acc)


def save_seed1_plots(history_dict: Dict, y_true: np.ndarray, y_pred: np.ndarray) -> None:
    plt.figure(figsize=(8, 5))
    plt.plot(history_dict["accuracy"], label="train_accuracy")
    plt.plot(history_dict["val_accuracy"], label="val_accuracy")
    plt.plot(history_dict["test_accuracy"], label="test_accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Seed 1 GRU Accuracy Curves")
    plt.legend()
    plt.tight_layout()
    plt.savefig(SEED1_ACC_PLOT, dpi=150)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(history_dict["loss"], label="train_loss")
    plt.plot(history_dict["val_loss"], label="val_loss")
    plt.plot(history_dict["test_loss"], label="test_loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Seed 1 GRU Loss Curves")
    plt.legend()
    plt.tight_layout()
    plt.savefig(SEED1_LOSS_PLOT, dpi=150)
    plt.close()

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASS_NAMES))))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASS_NAMES)
    fig, ax = plt.subplots(figsize=(7, 7))
    disp.plot(ax=ax, cmap="Blues", values_format="d", colorbar=False)
    plt.title("Seed 1 GRU Confusion Matrix")
    plt.tight_layout()
    plt.savefig(SEED1_CM_PLOT, dpi=150)
    plt.close()


def run_one_seed(global_seed: int):
    tf.keras.backend.clear_session()
    set_all_seeds(global_seed)

    train_ds, val_ds, test_ds, train_eval_ds, counts = build_datasets_for_seed(global_seed)
    input_shape = (TIME_STEPS, NUM_MEL_BINS)
    model = build_gru_model(input_shape, len(CLASS_NAMES))

    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=8,
        restore_best_weights=True
    )
    test_cb = TestMetricsCallback(test_ds)

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=[test_cb, early_stop],
        verbose=0
    )

    history.history["test_loss"] = test_cb.test_loss_history
    history.history["test_accuracy"] = test_cb.test_acc_history

    train_loss, train_acc = model.evaluate(train_eval_ds, verbose=0)
    val_loss, val_acc = model.evaluate(val_ds, verbose=0)
    test_loss, test_acc = model.evaluate(test_ds, verbose=0)

    val_preds, val_labels = collect_predictions(model, val_ds)
    test_preds, test_labels = collect_predictions(model, test_ds)

    val_cm = confusion_matrix(val_labels, val_preds, labels=list(range(len(CLASS_NAMES))))
    test_cm = confusion_matrix(test_labels, test_preds, labels=list(range(len(CLASS_NAMES))))

    if global_seed == 1:
        save_seed1_plots(history.history, test_labels, test_preds)

    target_metrics = {}
    for word in TARGET_WORDS:
        target_id = CLASS_TO_ID[word]
        fpr, fnr, tpr = binary_fpr_fnr_tpr(test_labels, test_preds, target_id)
        target_metrics[word] = {
            "fpr": float(fpr),
            "fnr": float(fnr),
            "tpr": float(tpr),
        }

    result = {
        "global_seed": global_seed,
        "epochs_ran": len(history.history["loss"]),
        "train_loss": float(train_loss),
        "train_acc": float(train_acc),
        "val_loss": float(val_loss),
        "val_acc": float(val_acc),
        "test_loss": float(test_loss),
        "test_acc": float(test_acc),
        "best_train_acc_history": float(max(history.history["accuracy"])),
        "best_val_acc_history": float(max(history.history["val_accuracy"])),
        "final_train_loss_history": float(history.history["loss"][-1]),
        "final_val_loss_history": float(history.history["val_loss"][-1]),
        "train_val_gap": float(train_acc - val_acc),
        "train_test_gap": float(train_acc - test_acc),

        "left_fpr": target_metrics["left"]["fpr"],
        "left_fnr": target_metrics["left"]["fnr"],
        "left_tpr": target_metrics["left"]["tpr"],

        "germany_fpr": target_metrics["Germany"]["fpr"],
        "germany_fnr": target_metrics["Germany"]["fnr"],
        "germany_tpr": target_metrics["Germany"]["tpr"],

        "val_confusion_matrix": val_cm.tolist(),
        "test_confusion_matrix": test_cm.tolist(),

        **counts,
    }

    return result, model


# Main sweep

def result_is_better(candidate: Dict, current_best: Dict | None) -> bool:
    if current_best is None:
        return True

    if candidate["val_acc"] > current_best["val_acc"]:
        return True
    if candidate["val_acc"] < current_best["val_acc"]:
        return False

    if candidate["val_loss"] < current_best["val_loss"]:
        return True
    if candidate["val_loss"] > current_best["val_loss"]:
        return False

    return candidate["test_acc"] > current_best["test_acc"]


def print_result(result: Dict) -> None:
    print(
        f"Seed {result['global_seed']:2d} | "
        f"Epochs {result['epochs_ran']:2d} | "
        f"Train Acc {result['train_acc']:.4f} | "
        f"Val Acc {result['val_acc']:.4f} | "
        f"Test Acc {result['test_acc']:.4f} | "
        f"Val Loss {result['val_loss']:.4f} | "
        f"Test Loss {result['test_loss']:.4f}"
    )
    print(
        f"  left:    FPR={result['left_fpr']:.4f}, FNR={result['left_fnr']:.4f}, TPR={result['left_tpr']:.4f}"
    )
    print(
        f"  Germany: FPR={result['germany_fpr']:.4f}, FNR={result['germany_fnr']:.4f}, TPR={result['germany_tpr']:.4f}"
    )
    print("  Test confusion matrix rows=true, cols=pred:")
    print(np.array(result["test_confusion_matrix"]))
    print()


def main():
    results = []
    best_result = None

    print(f"Running fixed-timestep unrolled GRU seed sweep for seeds {SEED_START}-{SEED_END}")
    print(f"Fixed DATASET_SEED = {DATASET_SEED}")
    print(f"Input shape = ({TIME_STEPS}, {NUM_MEL_BINS})")
    print(f"Classes: {CLASS_NAMES}\n")

    for global_seed in range(SEED_START, SEED_END + 1):
        result, model = run_one_seed(global_seed)
        results.append(result)

        print_result(result)

        if result_is_better(result, best_result):
            best_result = result
            model.save(BEST_MODEL_PATH)

            with open(BEST_INFO_PATH, "w", encoding="utf-8") as f:
                f.write("BEST FIXED-UNROLL GRU SEED MODEL\n")
                f.write("=" * 80 + "\n")
                for key, value in best_result.items():
                    f.write(f"{key}: {value}\n")

            print(f"Saved new best model from seed {global_seed} to {BEST_MODEL_PATH}\n")

        del model
        tf.keras.backend.clear_session()

    sorted_by_val = sorted(
        results,
        key=lambda r: (r["val_acc"], -r["val_loss"], r["test_acc"]),
        reverse=True
    )

    sorted_by_test = sorted(
        results,
        key=lambda r: (r["test_acc"], r["val_acc"], -r["test_loss"]),
        reverse=True
    )

    for i, r in enumerate(sorted_by_val, start=1):
        r["rank_val_acc"] = i

    for i, r in enumerate(sorted_by_test, start=1):
        r["rank_test_acc"] = i

    fieldnames = [
        "global_seed",
        "epochs_ran",
        "train_loss",
        "train_acc",
        "val_loss",
        "val_acc",
        "test_loss",
        "test_acc",
        "best_train_acc_history",
        "best_val_acc_history",
        "final_train_loss_history",
        "final_val_loss_history",
        "train_val_gap",
        "train_test_gap",
        "left_fpr",
        "left_fnr",
        "left_tpr",
        "germany_fpr",
        "germany_fnr",
        "germany_tpr",
        "rank_val_acc",
        "rank_test_acc",
        "train_known",
        "train_unknown",
        "val_known",
        "val_unknown",
        "test_known",
        "test_unknown",
        "germany_train",
        "germany_val",
        "germany_test",
        "val_confusion_matrix",
        "test_confusion_matrix",
    ]

    with open(RESULTS_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    top5_by_val = sorted_by_val[:5]
    top5_by_test = sorted_by_test[:5]

    print("\n===== SUMMARY =====")
    print(f"Total seeds tested: {len(results)}")
    print(f"Best saved model seed: {best_result['global_seed']}")
    print(f"Best model saved to: {BEST_MODEL_PATH}")
    print(f"Best model info saved to: {BEST_INFO_PATH}")
    print(f"All results saved to: {RESULTS_CSV}")
    print(f"Seed 1 accuracy plot: {SEED1_ACC_PLOT}")
    print(f"Seed 1 loss plot:     {SEED1_LOSS_PLOT}")
    print(f"Seed 1 confusion:     {SEED1_CM_PLOT}")

    print("\nTop 5 by validation accuracy:")
    for r in top5_by_val:
        print_result(r)

    print("\nTop 5 by test accuracy:")
    for r in top5_by_test:
        print_result(r)

    with open(TOP5_TXT, "w", encoding="utf-8") as f:
        f.write("FIXED-UNROLL GRU SEED SWEEP TOP 5 RESULTS\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Total seeds tested: {len(results)}\n")
        f.write(f"Best saved model seed: {best_result['global_seed']}\n")
        f.write(f"Best model saved to: {BEST_MODEL_PATH}\n")
        f.write(f"All results saved to: {RESULTS_CSV}\n")
        f.write(f"Seed 1 accuracy plot: {SEED1_ACC_PLOT}\n")
        f.write(f"Seed 1 loss plot: {SEED1_LOSS_PLOT}\n")
        f.write(f"Seed 1 confusion matrix: {SEED1_CM_PLOT}\n\n")

        f.write("Top 5 by validation accuracy\n")
        f.write("-" * 80 + "\n")
        for r in top5_by_val:
            f.write(
                f"Seed {r['global_seed']} | Epochs {r['epochs_ran']} | "
                f"Train Acc {r['train_acc']:.4f} | Val Acc {r['val_acc']:.4f} | "
                f"Test Acc {r['test_acc']:.4f} | Val Loss {r['val_loss']:.4f} | "
                f"Test Loss {r['test_loss']:.4f}\n"
            )
            f.write(
                f"left FPR={r['left_fpr']:.4f}, FNR={r['left_fnr']:.4f}, TPR={r['left_tpr']:.4f}\n"
            )
            f.write(
                f"Germany FPR={r['germany_fpr']:.4f}, FNR={r['germany_fnr']:.4f}, TPR={r['germany_tpr']:.4f}\n"
            )
            f.write(f"Validation CM: {r['val_confusion_matrix']}\n")
            f.write(f"Test CM: {r['test_confusion_matrix']}\n\n")

        f.write("\nTop 5 by test accuracy\n")
        f.write("-" * 80 + "\n")
        for r in top5_by_test:
            f.write(
                f"Seed {r['global_seed']} | Epochs {r['epochs_ran']} | "
                f"Train Acc {r['train_acc']:.4f} | Val Acc {r['val_acc']:.4f} | "
                f"Test Acc {r['test_acc']:.4f} | Val Loss {r['val_loss']:.4f} | "
                f"Test Loss {r['test_loss']:.4f}\n"
            )
            f.write(
                f"left FPR={r['left_fpr']:.4f}, FNR={r['left_fnr']:.4f}, TPR={r['left_tpr']:.4f}\n"
            )
            f.write(
                f"Germany FPR={r['germany_fpr']:.4f}, FNR={r['germany_fnr']:.4f}, TPR={r['germany_tpr']:.4f}\n"
            )
            f.write(f"Validation CM: {r['val_confusion_matrix']}\n")
            f.write(f"Test CM: {r['test_confusion_matrix']}\n\n")

    print(f"Top 5 report saved to: {TOP5_TXT}")


if __name__ == "__main__":
    main()
