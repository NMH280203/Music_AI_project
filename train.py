from __future__ import annotations

import argparse

from app.model import train_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the AI melody LSTM model")
    parser.add_argument("--data-dir", type=str, default="data", help="Path to MIDI dataset folder")
    parser.add_argument("--model-dir", type=str, default="models", help="Path to save model files")
    parser.add_argument("--seq-len", type=int, default=32, help="Sequence length")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--epochs", type=int, default=20, help="Training epochs")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--embedding-dim", type=int, default=64, help="Embedding dimension")
    parser.add_argument("--hidden-dim", type=int, default=128, help="LSTM hidden dimension")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_model(
        data_dir=args.data_dir,
        model_dir=args.model_dir,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        embedding_dim=args.embedding_dim,
        hidden_dim=args.hidden_dim,
    )


if __name__ == "__main__":
    main()
