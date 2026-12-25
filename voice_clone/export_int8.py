"""
Export TinyVoice to ONNX and quantize to INT8 (~5 MB).
"""
import argparse
from pathlib import Path
import torch
from onnxruntime.quantization import quantize_dynamic, QuantType
from model import TinyVoice


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, default=Path("checkpoints/tiny_voice.pt"))
    p.add_argument("--out_dir", type=Path, default=Path("dist"))
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    model = TinyVoice()
    if args.ckpt.exists():
        model.load_state_dict(torch.load(args.ckpt, map_location="cpu"))
    model.eval()

    fp32_path = args.out_dir / "tiny_voice_fp32.onnx"
    int8_path = args.out_dir / "tiny_voice_int8.onnx"
    dummy = torch.randint(0, 256, (1, 64))

    torch.onnx.export(
        model,
        dummy,
        str(fp32_path),
        input_names=["tokens"],
        output_names=["mel"],
        dynamic_axes={"tokens": {1: "seq_len"}, "mel": {2: "mel_len"}},
        opset_version=17,
    )
    quantize_dynamic(str(fp32_path), str(int8_path), weight_type=QuantType.QInt8)
    fp32_mb = fp32_path.stat().st_size / (1024 * 1024)
    int8_mb = int8_path.stat().st_size / (1024 * 1024)
    print(f"Exported FP32: {fp32_mb:.2f} MB | INT8: {int8_mb:.2f} MB -> {int8_path}")


if __name__ == "__main__":
    main()
