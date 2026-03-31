from __future__ import annotations

from pathlib import Path
from typing import List
import random

import pretty_midi


def _write_midi_from_notes(notes: List[int], output_path: Path, note_duration: float = 0.28) -> None:
    midi = pretty_midi.PrettyMIDI()
    instrument = pretty_midi.Instrument(program=0)

    t = 0.0
    for pitch in notes:
        instrument.notes.append(
            pretty_midi.Note(
                velocity=90,
                pitch=int(pitch),
                start=t,
                end=t + note_duration,
            )
        )
        t += note_duration

    midi.instruments.append(instrument)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    midi.write(str(output_path))


def _transpose(notes: List[int], semitones: int) -> List[int]:
    return [max(36, min(96, n + semitones)) for n in notes]


def _variation(base: List[int], bars: int = 8) -> List[int]:
    out: List[int] = []
    for _ in range(bars):
        part = list(base)
        if random.random() < 0.35 and len(part) > 4:
            i = random.randint(1, len(part) - 2)
            part[i] = max(36, min(96, part[i] + random.choice([-2, -1, 1, 2])))
        if random.random() < 0.25:
            part = part[::-1]
        out.extend(part)
    return out


def create_sample_dataset(data_dir: str = "data", files_per_family: int = 10) -> None:
    """Create richer synthetic MIDI dataset with many files and note diversity."""
    random.seed(42)
    out = Path(data_dir)
    out.mkdir(parents=True, exist_ok=True)

    families = {
        "major_scale": [60, 62, 64, 65, 67, 69, 71, 72, 71, 69, 67, 65, 64, 62],
        "minor_scale": [57, 59, 60, 62, 64, 65, 67, 69, 67, 65, 64, 62, 60, 59],
        "major_arpeggio": [60, 64, 67, 72, 67, 64],
        "minor_arpeggio": [57, 60, 64, 69, 64, 60],
        "cadence": [60, 64, 67, 65, 69, 72, 67, 71, 74, 60, 64, 67],
        "jump_pattern": [60, 67, 62, 69, 64, 71, 65, 72],
    }

    created = 0
    for family_name, base in families.items():
        for i in range(files_per_family):
            transpose = random.choice([-5, -3, -2, 0, 2, 3, 5, 7])
            notes = _transpose(_variation(base, bars=random.randint(6, 14)), transpose)
            duration = random.choice([0.22, 0.25, 0.28, 0.32, 0.35])
            file_name = f"sample_{family_name}_{i + 1}.mid"
            _write_midi_from_notes(notes, out / file_name, note_duration=duration)
            created += 1

    print(f"Sample MIDI dataset created in: {out.resolve()}")
    print(f"Created files: {created}")


if __name__ == "__main__":
    create_sample_dataset()
