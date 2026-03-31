from __future__ import annotations

import argparse
from pathlib import Path

import uvicorn

from app.model import train_model
from app.sample_data import create_sample_dataset


def has_midi_files(data_dir: str) -> bool:
    path = Path(data_dir)
    return any(path.glob("*.mid")) or any(path.glob("*.midi"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="One command: prepare data, train model, and start FastAPI server"
    )
    parser.add_argument("--data-dir", type=str, default="data", help="Path to MIDI dataset folder")
    parser.add_argument("--model-dir", type=str, default="models", help="Path to save model files")
    parser.add_argument("--epochs", type=int, default=10, help="Training epochs")
    parser.add_argument("--seq-len", type=int, default=32, help="Sequence length")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--embedding-dim", type=int, default=64, help="Embedding dimension")
    parser.add_argument("--hidden-dim", type=int, default=128, help="Hidden dimension")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="API host")
    parser.add_argument("--port", type=int, default=8000, help="API port")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not has_midi_files(args.data_dir):
        print("No MIDI files found. Creating sample dataset...")
        create_sample_dataset(args.data_dir)

    print("Training model...")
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

    print(f"Starting API at http://{args.host}:{args.port}")
    uvicorn.run("app.main:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
