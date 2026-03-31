from __future__ import annotations

import math
import wave
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pretty_midi
import torch
from pydub import AudioSegment
from torch.utils.data import Dataset

DURATION_BINS: List[float] = [0.15, 0.30, 0.45, 0.60]


class NoteSequenceDataset(Dataset):
    """Dataset for next-token prediction."""

    def __init__(self, token_ids: Sequence[int], seq_len: int = 32):
        if len(token_ids) <= seq_len:
            raise ValueError(
                f"Need more tokens than seq_len. Got tokens={len(token_ids)}, seq_len={seq_len}"
            )
        self.token_ids = list(token_ids)
        self.seq_len = seq_len

    def __len__(self) -> int:
        return len(self.token_ids) - self.seq_len

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.token_ids[idx : idx + self.seq_len]
        y = self.token_ids[idx + self.seq_len]
        return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)


def quantize_duration(seconds: float) -> int:
    diffs = [abs(seconds - b) for b in DURATION_BINS]
    return int(np.argmin(diffs))


def midi_to_note_sequence(midi_path: str | Path) -> List[int]:
    midi = pretty_midi.PrettyMIDI(str(midi_path))
    pitches: List[int] = []

    for inst in midi.instruments:
        if inst.is_drum:
            continue
        for n in sorted(inst.notes, key=lambda x: x.start):
            pitches.append(int(n.pitch))

    return pitches


def midi_to_note_duration_tokens(midi_path: str | Path) -> List[str]:
    midi = pretty_midi.PrettyMIDI(str(midi_path))
    tokens: List[str] = []

    for inst in midi.instruments:
        if inst.is_drum:
            continue
        for n in sorted(inst.notes, key=lambda x: x.start):
            pitch = int(n.pitch)
            dur_idx = quantize_duration(max(0.05, float(n.end - n.start)))
            tokens.append(f"{pitch}:{dur_idx}")

    return tokens


def _list_midi_files(data_dir: str | Path) -> List[Path]:
    p = Path(data_dir)
    files = sorted(list(p.glob("*.mid")) + list(p.glob("*.midi")))
    if not files:
        raise FileNotFoundError(f"No MIDI files found in {p.resolve()}")
    return files


def load_all_midi_notes(data_dir: str | Path) -> List[int]:
    all_notes: List[int] = []
    for f in _list_midi_files(data_dir):
        all_notes.extend(midi_to_note_sequence(f))
    if not all_notes:
        raise ValueError("No notes found in MIDI files.")
    return all_notes


def load_all_midi_note_duration_tokens(data_dir: str | Path) -> List[str]:
    all_tokens: List[str] = []
    for f in _list_midi_files(data_dir):
        all_tokens.extend(midi_to_note_duration_tokens(f))
    if not all_tokens:
        raise ValueError("No note-duration tokens found in MIDI files.")
    return all_tokens


def build_vocab(items: Sequence[int | str]) -> Tuple[Dict[int | str, int], Dict[int, int | str]]:
    unique = sorted(set(items))
    item_to_id = {x: i for i, x in enumerate(unique)}
    id_to_item = {i: x for x, i in item_to_id.items()}
    return item_to_id, id_to_item


def encode_items(items: Sequence[int | str], item_to_id: Dict[int | str, int]) -> List[int]:
    return [item_to_id[x] for x in items if x in item_to_id]


def decode_ids(ids: Sequence[int], id_to_item: Dict[int, int | str]) -> List[int | str]:
    return [id_to_item[i] for i in ids if i in id_to_item]


def sanitize_notes(notes: Sequence[int], min_notes: int = 16) -> List[int]:
    cleaned = [max(21, min(108, int(n))) for n in notes if isinstance(n, (int, float))]
    if not cleaned:
        cleaned = [60, 62, 64, 65, 67, 69, 71, 72]
    while len(cleaned) < min_notes:
        cleaned.extend(cleaned)
    return cleaned[: max(min_notes, len(cleaned))]


def build_quick_duration_pattern(length: int, style: str = "expressive") -> List[float]:
    if style == "flat":
        return [0.30] * length

    base = [0.30, 0.28, 0.24, 0.34, 0.30, 0.26, 0.30, 0.52]
    out = [base[i % len(base)] for i in range(length)]
    for i in range(7, length, 8):
        out[i] = min(0.85, out[i] * 1.4)
    return out


def _normalize_durations(durations: Sequence[float] | None, n: int, default_dur: float) -> List[float]:
    if durations is None:
        out = [default_dur] * n
    else:
        out = [max(0.08, float(d)) for d in durations]
        if len(out) < n:
            out.extend([default_dur] * (n - len(out)))
        out = out[:n]
    return out


def notes_to_midi(
    notes: Sequence[int],
    output_path: str | Path,
    note_duration: float = 0.30,
    velocity: int = 90,
    durations: Sequence[float] | None = None,
) -> Path:
    valid_notes = sanitize_notes(notes, min_notes=16)
    use_durations = _normalize_durations(durations, len(valid_notes), note_duration)

    midi = pretty_midi.PrettyMIDI()
    instrument = pretty_midi.Instrument(program=0)

    t = 0.0
    for i, pitch in enumerate(valid_notes):
        d = use_durations[i]
        instrument.notes.append(
            pretty_midi.Note(
                velocity=velocity,
                pitch=int(pitch),
                start=t,
                end=t + d,
            )
        )
        t += d

    midi.instruments.append(instrument)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    midi.write(str(output))
    return output


def notes_to_wav(
    notes: Sequence[int],
    output_path: str | Path,
    note_duration: float = 0.30,
    sample_rate: int = 44100,
    durations: Sequence[float] | None = None,
    genre: str | None = None,
) -> Path:
    valid_notes = sanitize_notes(notes, min_notes=16)
    use_durations = _normalize_durations(durations, len(valid_notes), note_duration)

    total_time = sum(use_durations)
    total_samples = int(math.ceil(total_time * sample_rate))
    audio = np.zeros(total_samples, dtype=np.float32)

    current_sample = 0
    for i, note in enumerate(valid_notes):
        d = use_durations[i]
        freq = 440.0 * (2 ** ((int(note) - 69) / 12.0))
        t = np.linspace(0, d, int(sample_rate * d), endpoint=False)
        
        # Create a richer sound by adding harmonics
        wave_data = (
            0.40 * np.sin(2 * math.pi * freq * t) +
            0.20 * np.sin(4 * math.pi * freq * t) +
            0.10 * np.sin(6 * math.pi * freq * t) +
            0.05 * np.sin(8 * math.pi * freq * t)
        )
        
        # Apply exponential decay envelope to simulate plucked string / piano
        envelope = np.exp(-3.5 * t)
        wave_data *= envelope

        fade_len = max(1, int(0.01 * sample_rate))
        wave_data[:fade_len] *= np.linspace(0, 1, fade_len)
        wave_data[-fade_len:] *= np.linspace(1, 0, fade_len)
        
        chunk_len = len(wave_data)
        if current_sample + chunk_len > total_samples:
            chunk_len = total_samples - current_sample
            
        audio[current_sample : current_sample + chunk_len] += wave_data[:chunk_len]
        current_sample += len(wave_data)

    # ADD REMIX BASS TRACK
    if genre and (genre.lower() == 'edm' or genre.lower() == 'pop' or genre.lower() == 'remix'):
        bpm = 120.0 if genre.lower() == 'pop' else 128.0
        beat_dur = 60.0 / bpm
        beat_samples = int(beat_dur * sample_rate)
        
        # Synthesize Heavy Kick Drum
        k_t = np.linspace(0, beat_dur, beat_samples, endpoint=False)
        kick_env = np.exp(-8.0 * k_t)
        k_freq = 40 + 110 * np.exp(-15.0 * k_t) # frequency sweep drop
        k_phase = 2 * math.pi * np.cumsum(k_freq) / sample_rate
        kick_wave = 0.8 * np.sin(k_phase) * kick_env
        
        # Synthesize Bouncy Off-beat Bass parameters
        b_dur = beat_dur / 2
        b_samples = int(b_dur * sample_rate)
        b_t = np.linspace(0, b_dur, b_samples, endpoint=False)
        
        for b in range(int(total_time / beat_dur) + 1):
            # Kick on the beat
            start = b * beat_samples
            k_end = start + beat_samples
            if k_end > total_samples:
                k_end = total_samples
            k_len = k_end - start
            if k_len > 0:
                audio[start : k_end] += kick_wave[:k_len]
            
            # Bass on the off-beat (+ half beat offset)
            off_start = start + int(beat_samples / 2)
            if off_start < total_samples:
                b_end = off_start + b_samples
                if b_end > total_samples:
                    b_end = total_samples
                b_len = b_end - off_start
                if b_len > 0:
                    # Dynamically find the melody note playing at this timestamp
                    current_t = off_start / sample_rate
                    note_at_t = valid_notes[0]
                    accum_t = 0.0
                    for idx, d in enumerate(use_durations):
                        accum_t += d
                        if accum_t >= current_t:
                            note_at_t = valid_notes[idx]
                            break
                            
                    # Drop note by 2 octaves for bass (24 semitones)
                    bass_note = max(20, note_at_t - 24)
                    bass_freq = 440.0 * (2 ** ((bass_note - 69) / 12.0))
                    
                    # Deep dynamic bass synth
                    fm_mod = 1.2 * np.sin(2 * math.pi * bass_freq * b_t)
                    bass_wave = 0.6 * np.sin(2 * math.pi * bass_freq * b_t + fm_mod)
                    bass_wave *= np.exp(-4.0 * b_t) # Bouncy envelope
                    
                    audio[off_start : b_end] += bass_wave[:b_len]

    # Simple limiter to prevent audio clipping
    audio = np.clip(audio, -1.0, 1.0)
    pcm = np.int16(audio * 32767)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    with wave.open(str(output), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())

    return output


def wav_to_mp3(wav_path: str | Path, mp3_path: str | Path) -> Path:
    wav = Path(wav_path)
    mp3 = Path(mp3_path)
    mp3.parent.mkdir(parents=True, exist_ok=True)
    audio = AudioSegment.from_wav(str(wav))
    audio.export(str(mp3), format="mp3")
    return mp3
