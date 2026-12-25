"""
Train TinyVoice on real log-mel spectrograms from data/processed/metadata.csv.
"""
import argparse
import csv
import wave
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from model import TinyVoice


def load_wav(path: Path) -> torch.Tensor:
    with wave.open(str(path), "rb") as wf:
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    return torch.from_numpy(pcm)


def wav_to_mel(wav: torch.Tensor, n_fft: int = 1024, hop: int = 256, n_mels: int = 80) -> torch.Tensor:
    window = torch.hann_window(n_fft)
    stft = torch.stft(wav, n_fft=n_fft, hop_length=hop, window=window, return_complex=True)
    mag = stft.abs() + 1e-6
    # Simple linear-to-mel projection
    fb = torch.linspace(0, 1, mag.shape[0]).unsqueeze(0).repeat(n_mels, 1)
    mel = torch.matmul(fb, mag) / mag.shape[0]
    return torch.log(mel.clamp(min=1e-5))  # (n_mels, T_mel)


def encode_text(text: str) -> torch.Tensor:
    return torch.tensor(list(text.encode("utf-8")), dtype=torch.long)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", type=Path, default=Path("data/processed"))
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--out", type=Path, default=Path("checkpoints/tiny_voice_fp32.pt"))
    args = p.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    model = TinyVoice(d_model=256, n_mels=80)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    meta = args.data_dir / "metadata.csv"
    with meta.open(encoding="utf-8") as f:
        rows = [r for r in csv.reader(f, delimiter="|") if len(r) == 2]

    dataset = []
    for fname, text in rows:
        wav_path = args.data_dir / "wavs" / fname
        if wav_path.exists():
            mel = wav_to_mel(load_wav(wav_path))
            toks = encode_text(text)
            dataset.append((toks, mel))

    print(f"Loaded {len(dataset)} real audio-text pairs.")
    for epoch in range(1, args.epochs + 1):
        total_loss = 0.0
        for toks, mel in dataset:
            pred = model(toks.unsqueeze(0))  # (1, 80, 2*T_tok)
            target = F.interpolate(mel.unsqueeze(0), size=pred.shape[-1], mode="linear", align_corners=False)
            loss = F.l1_loss(pred, target)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.item()
        if epoch in (1, 10, 30, 60) or epoch == args.epochs:
            print(f"Epoch {epoch:02d}/{args.epochs} | L1 loss = {total_loss / len(dataset):.4f}")

    torch.save(model.state_dict(), args.out)
    print(f"Saved FP32 checkpoint -> {args.out}")


if __name__ == "__main__":
    main()
