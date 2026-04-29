

from pathlib import Path
import re


model_path = Path("../final_model/converted_tflite/best_gru_seed_model_select_tf_ops_dynamic_range.tflite")

# Output .cc file
out_path = model_path.with_suffix(".cc")

def make_c_name(filename_stem):
    name = re.sub(r"[^a-zA-Z0-9_]", "_", filename_stem)
    if name[0].isdigit():
        name = "_" + name
    return name

var_name = make_c_name(model_path.stem)

with open(model_path, "rb") as f:
    data = f.read()

with open(out_path, "w", encoding="utf-8") as f:
    f.write("// Auto-generated from TFLite model\n")
    f.write(f"// Source: {model_path.name}\n\n")
    f.write("#include <cstdint>\n\n")

    f.write(f"alignas(16) const unsigned char {var_name}[] = {{\n")

    for i, b in enumerate(data):
        if i % 12 == 0:
            f.write("  ")
        f.write(f"0x{b:02x}, ")
        if i % 12 == 11:
            f.write("\n")

    if len(data) % 12 != 0:
        f.write("\n")

    f.write("};\n\n")
    f.write(f"const int {var_name}_len = {len(data)};\n")

print(f"Converted: {model_path}")
print(f"Saved to:  {out_path}")
print(f"Array:     {var_name}")
print(f"Length:    {len(data)} bytes")