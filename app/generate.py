from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F

from app.model import MelodyLSTM
from app.utils import (
    DURATION_BINS,
    build_quick_duration_pattern,
    decode_ids,
    notes_to_midi,
    notes_to_wav,
    sanitize_notes,
    wav_to_mp3,
)

MUSIC_SCALES = {
    "C_major": {0, 2, 4, 5, 7, 9, 11},
    "A_minor": {9, 11, 0, 2, 4, 5, 7},
    "G_major": {7, 9, 11, 0, 2, 4, 6},
    "E_minor": {4, 6, 7, 9, 11, 0, 2},
    "F_major": {5, 7, 9, 10, 0, 2, 4},
    "D_minor": {2, 4, 5, 7, 9, 10, 0},
    "Pentatonic": {0, 2, 4, 7, 9},
    "A_pentatonic_minor": {9, 0, 2, 4, 7},
}

GENRE_PRESETS = {
    "pop": {"scale": "C_major", "mood": "happy", "temperature": 1.0, "top_k": 12},
    "jazz": {"scale": None, "mood": "calm", "temperature": 1.2, "top_k": 20},
    "classical": {"scale": "A_minor", "mood": "sad", "temperature": 0.8, "top_k": 8},
    "edm": {"scale": "E_minor", "mood": "happy", "temperature": 0.9, "top_k": 10},
    "lofi": {"scale": "Pentatonic", "mood": "calm", "temperature": 1.1, "top_k": 16},
}


def _apply_scale_mask(logits: torch.Tensor, id_to_note: dict[int, str], scale_pitches: set[int]) -> None:
    for token_id, token_str in id_to_note.items():
        if ":" in token_str:
            pitch_str = token_str.split(":", 1)[0]
        else:
            pitch_str = token_str
        try:
            pitch = int(float(pitch_str))
            if pitch % 12 not in scale_pitches:
                logits[token_id] = -1e9
        except ValueError:
            pass



def load_model_and_vocab(
    model_path: str = "models/melody_lstm.pt", vocab_path: str = "models/vocab.json"
) -> Tuple[MelodyLSTM, dict[str, int], dict[int, str], int, torch.device]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(model_path, map_location=device)
    model = MelodyLSTM(
        vocab_size=checkpoint["vocab_size"],
        embedding_dim=checkpoint["embedding_dim"],
        hidden_dim=checkpoint["hidden_dim"],
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    with open(vocab_path, "r", encoding="utf-8") as f:
        vocab_data = json.load(f)

    note_to_id = {str(k): int(v) for k, v in vocab_data["note_to_id"].items()}
    id_to_note = {int(k): str(v) for k, v in vocab_data["id_to_note"].items()}
    seq_len = int(checkpoint["seq_len"])
    return model, note_to_id, id_to_note, seq_len, device


def _mood_to_seed(mood: str) -> List[int]:
    mood = mood.lower().strip()
    if mood == "happy":
        return [60, 62, 64, 67, 69, 67, 64, 62]
    if mood == "sad":
        return [60, 62, 63, 65, 67, 65, 63, 62]
    if mood == "calm":
        return [60, 64, 67, 72, 67, 64, 60, 64]
    return [60, 62, 64, 65, 67, 69, 71, 72]


def _sample_with_top_k(logits: torch.Tensor, top_k: int) -> int:
    if top_k <= 0 or top_k >= logits.shape[-1]:
        probs = F.softmax(logits, dim=-1)
        return torch.multinomial(probs, num_samples=1).item()

    top_values, top_indices = torch.topk(logits, k=top_k)
    top_probs = F.softmax(top_values, dim=-1)
    sampled_idx = torch.multinomial(top_probs, num_samples=1).item()
    return top_indices[sampled_idx].item()


def _apply_anti_repetition(
    next_id: int,
    generated: List[int],
    max_same_note_run: int,
    fallback_logits: torch.Tensor,
    top_k: int,
) -> int:
    if max_same_note_run <= 0 or len(generated) < max_same_note_run:
        return next_id

    recent = generated[-max_same_note_run:]
    if all(n == recent[0] for n in recent) and next_id == recent[0]:
        adjusted_logits = fallback_logits.clone()
        adjusted_logits[recent[0]] = -1e9
        return _sample_with_top_k(adjusted_logits, top_k=top_k)
    return next_id


def _parse_token(token: str) -> Tuple[int, Optional[int]]:
    if ":" in token:
        pitch_str, dur_str = token.split(":", 1)
        return int(float(pitch_str)), int(float(dur_str))
    return int(float(token)), None


def generate_note_ids(
    model: MelodyLSTM,
    seed_ids: List[int],
    generate_len: int,
    seq_len: int,
    device: torch.device,
    temperature: float = 1.0,
    top_k: int = 0,
    max_same_note_run: int = 4,
    scale_pitches: Optional[set[int]] = None,
    id_to_note: Optional[dict[int, str]] = None,
) -> List[int]:
    generated = list(seed_ids)

    for _ in range(generate_len):
        input_ids = generated[-seq_len:]
        if len(input_ids) < seq_len:
            pad_val = input_ids[0] if input_ids else 0
            input_ids = [pad_val] * (seq_len - len(input_ids)) + input_ids

        x = torch.tensor([input_ids], dtype=torch.long, device=device)
        with torch.no_grad():
            logits = model(x)[0] / max(temperature, 1e-6)
            
            if scale_pitches is not None and id_to_note is not None:
                _apply_scale_mask(logits, id_to_note, scale_pitches)

            next_id = _sample_with_top_k(logits, top_k=top_k)
            next_id = _apply_anti_repetition(
                next_id=next_id,
                generated=generated,
                max_same_note_run=max_same_note_run,
                fallback_logits=logits,
                top_k=top_k,
            )
        generated.append(next_id)

    return generated


def generate_notes(
    seed_notes: Optional[List[int]] = None,
    mood: Optional[str] = None,
    genre: Optional[str] = None,
    scale: Optional[str] = None,
    generate_len: int = 64,
    temperature: float = 1.0,
    min_valid_notes: int = 16,
    top_k: int = 0,
    max_same_note_run: int = 4,
) -> Tuple[List[int], List[float]]:
    if genre and genre.lower() in GENRE_PRESETS:
        preset = GENRE_PRESETS[genre.lower()]
        scale = scale or preset.get("scale")
        mood = mood or preset.get("mood")
        temperature = preset.get("temperature", temperature)
        top_k = preset.get("top_k", top_k)

    model, note_to_id, id_to_note, seq_len, device = load_model_and_vocab()

    if seed_notes:
        base_seed = seed_notes
    elif mood:
        base_seed = _mood_to_seed(mood)
    else:
        base_seed = [60, 62, 64, 65, 67, 69, 71, 72]

    seed_duration_tokens = [f"{n}:1" for n in base_seed]
    seed_ids = [note_to_id[t] for t in seed_duration_tokens if t in note_to_id]
    if not seed_ids:
        seed_ids = [note_to_id[str(n)] for n in base_seed if str(n) in note_to_id]
    if not seed_ids:
        seed_ids = [next(iter(id_to_note.keys()))]

    scale_pitches = MUSIC_SCALES[scale] if scale and scale in MUSIC_SCALES else None

    generated_ids = generate_note_ids(
        model=model,
        seed_ids=seed_ids,
        generate_len=generate_len,
        seq_len=seq_len,
        device=device,
        temperature=temperature,
        top_k=top_k,
        max_same_note_run=max_same_note_run,
        scale_pitches=scale_pitches,
        id_to_note=id_to_note,
    )

    decoded_tokens = decode_ids(generated_ids, id_to_note)

    notes: List[int] = []
    durations: List[float] = []
    has_token_duration = False

    for token in decoded_tokens:
        pitch, dur_idx = _parse_token(str(token))
        notes.append(pitch)
        if dur_idx is not None and 0 <= dur_idx < len(DURATION_BINS):
            durations.append(DURATION_BINS[dur_idx])
            has_token_duration = True

    notes = sanitize_notes(notes, min_notes=min_valid_notes)

    if has_token_duration:
        if len(durations) < len(notes):
            durations.extend([0.3] * (len(notes) - len(durations)))
        durations = durations[: len(notes)]
    else:
        durations = build_quick_duration_pattern(len(notes), style="expressive")

    return notes, durations


def generate_melody_file(
    seed_notes: Optional[List[int]] = None,
    mood: Optional[str] = None,
    genre: Optional[str] = None,
    scale: Optional[str] = None,
    output_path: str = "models/generated.mid",
    generate_len: int = 64,
    temperature: float = 1.0,
    min_valid_notes: int = 16,
    top_k: int = 0,
    max_same_note_run: int = 4,
) -> str:
    notes, durations = generate_notes(
        seed_notes=seed_notes,
        mood=mood,
        genre=genre,
        scale=scale,
        generate_len=generate_len,
        temperature=temperature,
        min_valid_notes=min_valid_notes,
        top_k=top_k,
        max_same_note_run=max_same_note_run,
    )
    out_path = notes_to_midi(notes, output_path=output_path, durations=durations)
    return str(Path(out_path).resolve())


def generate_wav_file(
    seed_notes: Optional[List[int]] = None,
    mood: Optional[str] = None,
    genre: Optional[str] = None,
    scale: Optional[str] = None,
    output_path: str = "models/generated.wav",
    generate_len: int = 64,
    temperature: float = 1.0,
    min_valid_notes: int = 16,
    top_k: int = 0,
    max_same_note_run: int = 4,
) -> str:
    notes, durations = generate_notes(
        seed_notes=seed_notes,
        mood=mood,
        genre=genre,
        scale=scale,
        generate_len=generate_len,
        temperature=temperature,
        min_valid_notes=min_valid_notes,
        top_k=top_k,
        max_same_note_run=max_same_note_run,
    )
    out_path = notes_to_wav(notes, output_path=output_path, durations=durations, genre=genre)
    return str(Path(out_path).resolve())


def generate_mp3_file(
    seed_notes: Optional[List[int]] = None,
    mood: Optional[str] = None,
    genre: Optional[str] = None,
    scale: Optional[str] = None,
    output_path: str = "models/generated.mp3",
    generate_len: int = 64,
    temperature: float = 1.0,
    min_valid_notes: int = 16,
    top_k: int = 0,
    max_same_note_run: int = 4,
) -> str:
    notes, durations = generate_notes(
        seed_notes=seed_notes,
        mood=mood,
        genre=genre,
        scale=scale,
        generate_len=generate_len,
        temperature=temperature,
        min_valid_notes=min_valid_notes,
        top_k=top_k,
        max_same_note_run=max_same_note_run,
    )
    temp_wav = Path("models/generated_tmp.wav")
    notes_to_wav(notes, output_path=temp_wav, durations=durations, genre=genre)
    out_path = wav_to_mp3(temp_wav, output_path)
    if temp_wav.exists():
        temp_wav.unlink()
    return str(Path(out_path).resolve())
