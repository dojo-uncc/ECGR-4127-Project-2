


from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import tensorflow as tf

THIS_FILE = Path(__file__).resolve()
TRAINING_DIR = THIS_FILE.parent
REPO_ROOT = TRAINING_DIR.parent
FINAL_MODEL_DIR = REPO_ROOT / "final_model"
OUTPUT_DIR = FINAL_MODEL_DIR / "converted_tflite"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Must match the GRU training script feature shape.
NUM_MEL_BINS = 40
TIME_STEPS = 49
REPRESENTATIVE_SAMPLES = 100


def representative_data_gen() -> Iterable[list[np.ndarray]]:

    rng = np.random.default_rng(42)
    for _ in range(REPRESENTATIVE_SAMPLES):
        sample = rng.normal(
            loc=-3.0,
            scale=2.0,
            size=(1, TIME_STEPS, NUM_MEL_BINS)
        ).astype(np.float32)
        yield [sample]


def safe_output_name(h5_path: Path, suffix: str) -> Path:
    return OUTPUT_DIR / f"{h5_path.stem}{suffix}.tflite"


def load_h5_model(h5_path: Path) -> tf.keras.Model:
    return tf.keras.models.load_model(h5_path)


def convert_float32(h5_path: Path) -> Optional[Path]:
    print(f"\n[Float32] Converting {h5_path.name}")
    try:
        model = load_h5_model(h5_path)
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        tflite_model = converter.convert()

        out_path = safe_output_name(h5_path, "_float32")
        out_path.write_bytes(tflite_model)

        print(f"  Saved: {out_path}")
        print(f"  Size:  {out_path.stat().st_size / 1024:.2f} KB")
        return out_path
    except Exception as exc:
        print(f"  Float32 conversion failed: {exc}")
        return None


def convert_dynamic_range(h5_path: Path) -> Optional[Path]:
    print(f"\n[Dynamic Range] Converting {h5_path.name}")
    try:
        model = load_h5_model(h5_path)
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        tflite_model = converter.convert()

        out_path = safe_output_name(h5_path, "_dynamic_range")
        out_path.write_bytes(tflite_model)

        print(f"  Saved: {out_path}")
        print(f"  Size:  {out_path.stat().st_size / 1024:.2f} KB")
        return out_path
    except Exception as exc:
        print(f"  Dynamic-range conversion failed: {exc}")
        return None


def convert_int8_float_io(h5_path: Path) -> Optional[Path]:
    print(f"\n[INT8 weights + float IO] Converting {h5_path.name}")
    try:
        model = load_h5_model(h5_path)
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.representative_dataset = representative_data_gen
        converter.target_spec.supported_ops = [
            tf.lite.OpsSet.TFLITE_BUILTINS_INT8,
            tf.lite.OpsSet.TFLITE_BUILTINS,
        ]
        converter.inference_input_type = tf.float32
        converter.inference_output_type = tf.float32

        tflite_model = converter.convert()

        out_path = safe_output_name(h5_path, "_int8_float_io")
        out_path.write_bytes(tflite_model)

        print(f"  Saved: {out_path}")
        print(f"  Size:  {out_path.stat().st_size / 1024:.2f} KB")
        return out_path
    except Exception as exc:
        print(f"  INT8 weights + float IO conversion failed: {exc}")
        return None


def convert_full_int8(h5_path: Path) -> Optional[Path]:
    print(f"\n[Full INT8] Converting {h5_path.name}")
    try:
        model = load_h5_model(h5_path)
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.representative_dataset = representative_data_gen
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type = tf.int8
        converter.inference_output_type = tf.int8

        tflite_model = converter.convert()

        out_path = safe_output_name(h5_path, "_int8")
        out_path.write_bytes(tflite_model)

        print(f"  Saved: {out_path}")
        print(f"  Size:  {out_path.stat().st_size / 1024:.2f} KB")
        return out_path
    except Exception as exc:
        print(f"  Full INT8 conversion failed: {exc}")
        return None


def convert_one_model(h5_path: Path, float_only: bool = False, dynamic_range_only: bool = False) -> list[Path]:
    print("\n" + "=" * 80)
    print(f"Converting model: {h5_path}")
    print("=" * 80)

    if not h5_path.exists():
        raise FileNotFoundError(f"Could not find model: {h5_path}")

    outputs: list[Path] = []

    if float_only:
        out = convert_float32(h5_path)
        return [out] if out else []

    if dynamic_range_only:
        out = convert_dynamic_range(h5_path)
        return [out] if out else []

    for converter_fn in [
        convert_full_int8,
        convert_int8_float_io,
        convert_dynamic_range,
        convert_float32,
    ]:
        out = converter_fn(h5_path)
        if out:
            outputs.append(out)

    return outputs


def write_xxd_instructions(tflite_paths: list[Path]) -> None:
    instructions_path = OUTPUT_DIR / "arduino_conversion_instructions.txt"

    with open(instructions_path, "w", encoding="utf-8") as f:
        f.write("Arduino / TFLite Micro conversion notes\n")
        f.write("=" * 80 + "\n\n")
        f.write("After choosing the .tflite file you want to deploy, convert it to a C array.\n\n")
        f.write("Example commands from final_model/converted_tflite:\n\n")

        for path in tflite_paths:
            cc_name = f"{path.stem}_model_data.cc"
            f.write(f"xxd -i {path.name} > {cc_name}\n")

        f.write("\nThen copy the generated array into your Arduino model_data.cc/.cpp file.\n")
        f.write("Make sure the Arduino feature extractor and input shape match the training script.\n")

    print(f"\nWrote Arduino conversion instructions to: {instructions_path}")


def find_h5_models() -> list[Path]:
    return sorted(FINAL_MODEL_DIR.glob("*.h5"))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=None, help="Specific .h5 model path to convert.")
    parser.add_argument("--all", action="store_true", help="Convert all .h5 models in final_model/.")
    parser.add_argument("--float-only", action="store_true", help="Only produce float32 .tflite.")
    parser.add_argument("--dynamic-range", action="store_true", help="Only produce dynamic-range quantized .tflite.")
    return parser.parse_args()


def main():
    args = parse_args()

    if args.model:
        models_to_convert = [Path(args.model).resolve()]
    elif args.all:
        models_to_convert = find_h5_models()
    else:
        preferred = FINAL_MODEL_DIR / "best_gru_seed_model_fixed_unroll.h5"
        if preferred.exists():
            models_to_convert = [preferred]
        else:
            models_to_convert = find_h5_models()

    if not models_to_convert:
        raise FileNotFoundError(
            f"No .h5 models found in {FINAL_MODEL_DIR}. Train a model first or pass --model path/to/model.h5"
        )

    print("Models selected for conversion:")
    for model_path in models_to_convert:
        print(f"  {model_path}")

    all_outputs: list[Path] = []
    for h5_path in models_to_convert:
        outputs = convert_one_model(
            h5_path,
            float_only=args.float_only,
            dynamic_range_only=args.dynamic_range,
        )
        all_outputs.extend(outputs)

    print("\n" + "=" * 80)
    print("CONVERSION SUMMARY")
    print("=" * 80)

    if all_outputs:
        for out in all_outputs:
            print(f"{out.name:45s} {out.stat().st_size / 1024:.2f} KB")
        write_xxd_instructions(all_outputs)
    else:
        print("No TFLite models were created.")


if __name__ == "__main__":
    main()
