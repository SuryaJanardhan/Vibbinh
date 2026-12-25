"""
Infer TinyVoice FP32: Text -> Mel -> Audio (.wav via Griffin-Lim) + performance report.
"""
import argparse
import time
import wave
from pathlib import Path
import numpy as np
import torch
from model import TinyVoice


def mel_to_wav(log_mel: torch.Tensor, n_fft: int = 1024, hop: int = 256, iters: int = 32) -> np.ndarray:
    mel = torch.exp(log_mel.squeeze(0))  # (n_mels, T_mel)
    n_freqs = n_fft // 2 + 1
    fb = torch.linspace(0, 1, n_freqs).unsqueeze(0).repeat(mel.shape[0], 1)
    mag = torch.linalg.lstsq(fb, mel * n_freqs).solution.clamp(min=1e-5)
    window = torch.hann_window(n_fft)
    angles = torch.rand_like(mag) * 2 * np.pi - np.pi
    spec = mag * torch.exp(1j * angles)
    wav = torch.istft(spec, n_fft=n_fft, hop_length=hop, window=window)
    for _ in range(iters):
        stft = torch.stft(wav, n_fft=n_fft, hop_length=hop, window=window, return_complex=True)
        spec = mag * torch.exp(1j * torch.angle(stft))
        wav = torch.istft(spec, n_fft=n_fft, hop_length=hop, window=window)
    wav_np = wav.detach().cpu().numpy()
    wav_np = wav_np / (np.max(np.abs(wav_np)) + 1e-8) * 0.9
    return (wav_np * 32767).astype(np.int16)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, default=Path("checkpoints/tiny_voice_fp32.pt"))
    p.add_argument("--text", type=str, default="[calm] Hey, eeroju weather chala bagundi... let's go for a walk.")
    p.add_argument("--out", type=Path, default=Path("dist/test_output.wav"))
    args = p.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    model = TinyVoice(d_model=256, n_mels=80)
    model.load_state_dict(torch.load(args.ckpt, map_location="cpu"))
    model.eval()

    tokens = torch.tensor([list(args.text.encode("utf-8"))], dtype=torch.long)
    t0 = time.time()
    with torch.no_grad():
        mel = model(tokens)
    t_model = time.time() - t0

    wav_i16 = mel_to_wav(mel)
    t_total = time.time() - t0
    sr = 22050
    dur = len(wav_i16) / sr

    with wave.open(str(args.out), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(wav_i16.tobytes())

    ckpt_mb = args.ckpt.stat().st_size / (1024 * 1024)
    print(f"Checkpoint: {ckpt_mb:.2f} MB | Params: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Model time: {t_model*1000:.1f} ms | Total (+Griffin-Lim): {t_total*1000:.1f} ms")
    print(f"Audio: {dur:.2f}s @ {sr} Hz | RTF: {t_total/max(dur, 1e-6):.2f}x -> {args.out}")


if __name__ == "__main__":
    main()
