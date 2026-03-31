from __future__ import annotations

import json
from pathlib import Path
from typing import Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from app.utils import NoteSequenceDataset, build_vocab, encode_items, load_all_midi_note_duration_tokens


class MelodyLSTM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 64,
        hidden_dim: int = 128,
        num_layers: int = 1,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(x)
        out, _ = self.lstm(emb)
        logits = self.fc(out[:, -1, :])
        return logits


def train_model(
    data_dir: str = "data",
    model_dir: str = "models",
    seq_len: int = 32,
    batch_size: int = 32,
    epochs: int = 20,
    lr: float = 0.001,
    embedding_dim: int = 64,
    hidden_dim: int = 128,
) -> Tuple[Path, Path]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Duration-aware training tokens: "pitch:dur_bin"
    tokens = load_all_midi_note_duration_tokens(data_dir)
    token_to_id, id_to_token = build_vocab(tokens)
    token_ids = encode_items(tokens, token_to_id)

    dataset = NoteSequenceDataset(token_ids=token_ids, seq_len=seq_len)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = MelodyLSTM(
        vocab_size=len(token_to_id),
        embedding_dim=embedding_dim,
        hidden_dim=hidden_dim,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    model.train()
    for epoch in range(epochs):
        total_loss = 0.0

        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / max(len(loader), 1)
        print(f"Epoch {epoch + 1}/{epochs} - loss: {avg_loss:.4f}")

    model_path = Path(model_dir) / "melody_lstm.pt"
    vocab_path = Path(model_dir) / "vocab.json"
    Path(model_dir).mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "state_dict": model.state_dict(),
            "vocab_size": len(token_to_id),
            "embedding_dim": embedding_dim,
            "hidden_dim": hidden_dim,
            "seq_len": seq_len,
            "token_mode": "pitch_duration",
        },
        model_path,
    )

    with open(vocab_path, "w", encoding="utf-8") as f:
        json.dump({"note_to_id": token_to_id, "id_to_note": id_to_token}, f)

    print(f"Saved model to {model_path}")
    print(f"Saved vocab to {vocab_path}")
    return model_path, vocab_path


if __name__ == "__main__":
    train_model()
