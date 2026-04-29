

from __future__ import annotations

import argparse
import os
import random
from pathlib import Path
from typing import List, Tuple

import numpy as np
import tensorflow as tf

#  
# GPU memory growth
#  
gpus = tf.config.list_physical_devices("GPU")
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError as exc:
        print(exc)

SEED = 42
DATASET_SEED = 42

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

TARGET_WORDS = ["left", "Germany"]
CLASS_NAMES = ["_silence", "_unknown", "left", "Germany"]
CLASS_TO_ID = {name: idx for idx, name in enumerate(CLASS_NAMES)}

SAMPLE_RATE = 16000
CLIP_SAMPLES = 16000

FRAME_LENGTH = 640
FRAME_STEP = 320
FFT_LENGTH = 1024
NUM_MEL_BINS = 40
TIME_STEPS = 49

LOWER_EDGE_HZ = 20.0
UPPER_EDGE_HZ = 4000.0

BATCH_SIZE = 16
UNKNOWN_TO_KNOWN_RATIO = 1.0
SILENCE_TO_KNOWN_RATIO = 0.10

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
SPEECH_DIR = DATA_DIR / "speech_commands_v0.02"
CUSTOM_DIR = DATA_DIR / "Germany"
OUTPUT_DIR = BASE_DIR / "outputs"
FINAL_MODEL_DIR = BASE_DIR.parent / "final_model"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_MODEL = FINAL_MODEL_DIR / "best_gru_seed_model_fixed_unroll.h5"
if not DEFAULT_MODEL.exists():
    DEFAULT_MODEL = FINAL_MODEL_DIR / "best_gru_seed_model.h5"


def collect_wavs_recursively(folder: Path) -> List[str]:
    return [str(p) for p in sorted(folder.rglob("*.wav"))]


def read_split_file(path: Path) -> set[str]:
    with open(path, "r", encoding="utf-8") as f:
        return set(line.strip().replace("/", os.sep) for line in f if line.strip())


def word_from_path(path_str: str) -> str:
    return Path(path_str).parent.name


def split_germany_fixed(germany_files: List[str]) -> Tuple[List[str], List[str], List[str]]:
    split_rng = random.Random(DATASET_SEED)
    files = germany_files.copy()
    split_rng.shuffle(files)

    n_total = len(files)
    n_train = max(1, int(0.70 * n_total))
    n_val = max(1, int(0.15 * n_total))
    n_test = n_total - n_train - n_val

    if n_test < 1:
        n_test = 1
        n_train = max(1, n_train - 1)

    return files[:n_train], files[n_train:n_train + n_val], files[n_train + n_val:]


def sample_unknown_fixed(pool: List[str], known_count: int, tag_seed_offset: int) -> List[str]:
    split_rng = random.Random(DATASET_SEED + tag_seed_offset)
    n = max(1, int(known_count * UNKNOWN_TO_KNOWN_RATIO))
    n = min(n, len(pool))
    return split_rng.sample(pool, n)


def load_test_file_lists() -> Tuple[List[str], dict]:
    if not SPEECH_DIR.exists():
        raise FileNotFoundError(f"Speech folder not found: {SPEECH_DIR}")

    if not CUSTOM_DIR.exists():
        raise FileNotFoundError(f"Germany folder not found: {CUSTOM_DIR}")

    val_list_path = SPEECH_DIR / "validation_list.txt"
    test_list_path = SPEECH_DIR / "testing_list.txt"

    if not val_list_path.exists() or not test_list_path.exists():
        raise FileNotFoundError("validation_list.txt and/or testing_list.txt not found.")

    val_rel = read_split_file(val_list_path)
    test_rel = read_split_file(test_list_path)

    all_speech_wavs = []
    for word_dir in SPEECH_DIR.iterdir():
        if not word_dir.is_dir():
            continue
        if word_dir.name.startswith("_"):
            continue
        all_speech_wavs.extend(word_dir.glob("*.wav"))

    test_files_sc = []
    for wav_path in all_speech_wavs:
        rel_path = str(wav_path.relative_to(SPEECH_DIR))
        if rel_path in test_rel:
            test_files_sc.append(str(wav_path))

    left_test = [f for f in test_files_sc if word_from_path(f) == "left"]
    unknown_test_pool = [f for f in test_files_sc if word_from_path(f) != "left"]

    germany_files = collect_wavs_recursively(CUSTOM_DIR)
    if not germany_files:
        raise FileNotFoundError(f"No Germany wav files found in {CUSTOM_DIR}")

    _, _, germany_test = split_germany_fixed(germany_files)

    test_known = left_test + germany_test
    test_unknown = sample_unknown_fixed(unknown_test_pool, len(test_known), tag_seed_offset=300)

    test_all = test_known + test_unknown

    counts = {
        "left_test": len(left_test),
        "germany_test": len(germany_test),
        "test_known": len(test_known),
        "test_unknown": len(test_unknown),
        "test_total_without_silence": len(test_all),
    }

    return test_all, counts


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
    return decode_wav(path), label_from_path(path)


def make_silence_dataset(num_samples: int, seed: int = 999) -> tf.data.Dataset:
    local_rng = np.random.default_rng(seed)
    noise = local_rng.normal(loc=0.0, scale=0.003, size=(num_samples, CLIP_SAMPLES)).astype(np.float32)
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


def build_test_dataset(file_list: List[str]) -> tf.data.Dataset:
    files_ds = tf.data.Dataset.from_tensor_slices(file_list)
    ds = files_ds.map(path_to_wave_and_label, num_parallel_calls=tf.data.AUTOTUNE)

    silence_count = max(1, int(len(file_list) * SILENCE_TO_KNOWN_RATIO))
    ds = ds.concatenate(make_silence_dataset(silence_count))

    ds = ds.map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    return ds


def collect_predictions(model: tf.keras.Model, dataset: tf.data.Dataset) -> Tuple[np.ndarray, np.ndarray]:
    all_preds = []
    all_labels = []

    for features, labels in dataset:
        logits = model.predict(features, verbose=0)
        preds = np.argmax(logits, axis=1)
        all_preds.extend(preds)
        all_labels.extend(labels.numpy())

    return np.array(all_preds), np.array(all_labels).astype(int)


def binary_rates(y_true: np.ndarray, y_pred: np.ndarray, target_id: int) -> dict:
    positive_true = (y_true == target_id)
    positive_pred = (y_pred == target_id)

    tp = np.sum(positive_true & positive_pred)
    fn = np.sum(positive_true & ~positive_pred)
    fp = np.sum(~positive_true & positive_pred)
    tn = np.sum(~positive_true & ~positive_pred)

    frr = fn / (tp + fn) if (tp + fn) > 0 else 0.0
    fa_rate = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    return {
        "tp": int(tp),
        "fn": int(fn),
        "fp": int(fp),
        "tn": int(tn),
        "frr": float(frr),
        "fa_rate": float(fa_rate),
        "tpr": float(tpr),
    }


def estimate_gru_macs(model: tf.keras.Model, time_steps: int = TIME_STEPS) -> int:
    total_macs = 0
    current_dim = NUM_MEL_BINS
    current_time_steps = time_steps

    for layer in model.layers:
        if isinstance(layer, tf.keras.layers.GRU):
            units = layer.units
            macs_per_step = 3 * ((current_dim * units) + (units * units))
            total_macs += current_time_steps * macs_per_step

            current_dim = units
            if not layer.return_sequences:
                current_time_steps = 1

        elif isinstance(layer, tf.keras.layers.Dense):
            units = layer.units
            total_macs += current_dim * units
            current_dim = units

    return int(total_macs)


def format_float(value):
    if value is None:
        return "N/A"
    return f"{value:.4f}"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=str(DEFAULT_MODEL), help="Path to .h5 model.")
    parser.add_argument("--mcu-frame-rate", type=float, default=None, help="Measured MCU frame rate.")
    parser.add_argument("--mcu-fa-rate", type=float, default=None, help="Measured false alarm rate on MCU.")
    return parser.parse_args()


def main():
    args = parse_args()

    model_path = Path(args.model).resolve()
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    print(f"Loading model: {model_path}")
    model = tf.keras.models.load_model(model_path)

    test_files, counts = load_test_file_lists()
    test_ds = build_test_dataset(test_files)

    test_loss, test_acc = model.evaluate(test_ds, verbose=0)
    y_pred, y_true = collect_predictions(model, test_ds)

    left_rates = binary_rates(y_true, y_pred, CLASS_TO_ID["left"])
    germany_rates = binary_rates(y_true, y_pred, CLASS_TO_ID["Germany"])

    target_frr_average = (left_rates["frr"] + germany_rates["frr"]) / 2.0
    target_fa_average = (left_rates["fa_rate"] + germany_rates["fa_rate"]) / 2.0

    num_params = model.count_params()
    estimated_macs = estimate_gru_macs(model)

    table_rows = [
        ("Model", model_path.name),
        ("SW Accuracy", format_float(float(test_acc))),
        ("SW Loss", format_float(float(test_loss))),
        ("FRR left", format_float(left_rates["frr"])),
        ("FRR Germany", format_float(germany_rates["frr"])),
        ("Average target FRR", format_float(target_frr_average)),
        ("Python FA rate left", format_float(left_rates["fa_rate"])),
        ("Python FA rate Germany", format_float(germany_rates["fa_rate"])),
        ("Average Python FA rate", format_float(target_fa_average)),
        ("Number of parameters", str(num_params)),
        ("Estimated neural-network MACs", str(estimated_macs)),
        ("MCU frame rate", format_float(args.mcu_frame_rate)),
        ("MCU FA rate", format_float(args.mcu_fa_rate)),
    ]

    txt_path = OUTPUT_DIR / "gru_report_summary_table.txt"
    csv_path = OUTPUT_DIR / "gru_report_summary_table.csv"

    print("\nSummary Table Complete: SW acc and FRR; num params; num MACs; frame rate; FA rate on MCU")
    print("=" * 90)
    for metric, value in table_rows:
        print(f"{metric:35s} {value}")

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("Summary Table Complete: SW acc and FRR; num params; num MACs; frame rate; FA rate on MCU\n")
        f.write("=" * 90 + "\n")
        for metric, value in table_rows:
            f.write(f"{metric:35s} {value}\n")

    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("metric,value\n")
        for metric, value in table_rows:
            f.write(f"{metric},{value}\n")

    print(f"\nSaved TXT summary to: {txt_path}")
    print(f"Saved CSV summary to: {csv_path}")

    print("\nNote:")
    print(f"- Test set counts: {counts}")


if __name__ == "__main__":
    main()
