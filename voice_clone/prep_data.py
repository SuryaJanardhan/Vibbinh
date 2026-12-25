"""
Prepare single-speaker audio dataset (en / tel / en+tel) for TinyVoice.
Usage:
  python voice_clone/prep_data.py --audio_dir data/raw --out_dir data/processed
"""
import argparse
import csv
from pathlib import Path
import numpy as np
import soundfile as sf


def normalize_audio(wav: np.ndarray, sr: int, target_sr: int = 22050) -> np.ndarray:
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != target_sr:
        ratio = target_sr / sr
        idx = np.round(np.arange(0, len(wav) * ratio) / ratio).astype(int)
        idx = np.clip(idx, 0, len(wav) - 1)
        wav = wav[idx]
    peak = np.max(np.abs(wav)) + 1e-8
    return (wav / peak * 0.95).astype(np.float32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--audio_dir", type=Path, default=Path("data/raw"))
    p.add_argument("--out_dir", type=Path, default=Path("data/processed"))
    p.add_argument("--sr", type=int, default=22050)
    args = p.parse_args()

    wav_out = args.out_dir / "wavs"
    wav_out.mkdir(parents=True, exist_ok=True)
    rows = []

    for wav_path in sorted(args.audio_dir.glob("*.wav")):
        txt_path = wav_path.with_suffix(".txt")
        if not txt_path.exists():
            continue
        wav, sr = sf.read(wav_path)
        wav = normalize_audio(wav, sr, args.sr)
        out_file = wav_out / wav_path.name
        sf.write(out_file, wav, args.sr)
        text = txt_path.read_text(encoding="utf-8").strip()
        rows.append([wav_path.name, text])

    meta_path = args.out_dir / "metadata.csv"
    with meta_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter="|")
        writer.writerows(rows)

    print(f"Prepared {len(rows)} clips -> {meta_path}")


if __name__ == "__main__":
    main()
