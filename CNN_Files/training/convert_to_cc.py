model_path = "keyword_left_germany_int8.tflite"
out_path = "model_data.cc"

with open(model_path, "rb") as f:
    data = f.read()

with open(out_path, "w") as f:
    f.write("const unsigned char g_model[] = {\n")
    for i, b in enumerate(data):
        if i % 12 == 0:
            f.write("\n")
        f.write(f"0x{b:02x}, ")
    f.write("\n};\n")
    f.write(f"const int g_model_len = {len(data)};\n")