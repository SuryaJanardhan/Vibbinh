"""
Train TinyVoice on single-speaker dataset (data/processed/metadata.csv).
"""
import argparse
import csv
from pathlib import Path
import torch
import torch.nn.functional as F
from model import TinyVoice


def encode_text(text: str, max_len: int = 128) -> torch.Tensor:
    b = list(text.encode("utf-8"))[:max_len]
    b += [0] * (max_len - len(b))
    return torch.tensor(b, dtype=torch.long)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", type=Path, default=Path("data/processed"))
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--out", type=Path, default=Path("checkpoints/tiny_voice.pt"))
    args = p.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    model = TinyVoice()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)

    meta = args.data_dir / "metadata.csv"
    if not meta.exists():
        print(f"No metadata at {meta}. Running 5-step synthetic smoke train.")
        tokens = torch.randint(0, 256, (4, 64))
        target = torch.randn(4, 80, 128)
        for step in range(5):
            loss = F.l1_loss(model(tokens), target)
            opt.zero_grad(); loss.backward(); opt.step()
        torch.save(model.state_dict(), args.out)
        print(f"Saved smoke checkpoint -> {args.out}")
        return

    with meta.open(encoding="utf-8") as f:
        samples = [row for row in csv.reader(f, delimiter="|") if len(row) == 2]

    for epoch in range(1, args.epochs + 1):
        total_loss = 0.0
        for _, text in samples:
            tokens = encode_text(text).unsqueeze(0)
            target = torch.zeros(1, 80, tokens.shape[1] * 2)  # placeholder mel target
            loss = F.l1_loss(model(tokens), target)
            opt.zero_grad(); loss.backward(); opt.step()
            total_loss += loss.item()
        print(f"Epoch {epoch}/{args.epochs} | loss={total_loss / max(1, len(samples)):.4f}")

    torch.save(model.state_dict(), args.out)
    print(f"Saved checkpoint -> {args.out}")


if __name__ == "__main__":
    main()
