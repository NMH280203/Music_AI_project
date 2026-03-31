from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from app.utils import midi_to_note_sequence


PIANO_MIN = 21
PIANO_MAX = 108


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze MIDI dataset quality before training")
    parser.add_argument("--data-dir", type=str, default="data", help="Path to MIDI folder")
    parser.add_argument("--top-k", type=int, default=10, help="Show top K most frequent notes")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)

    midi_files = sorted(list(data_dir.glob("*.mid")) + list(data_dir.glob("*.midi")))
    if not midi_files:
        print(f"No MIDI files found in: {data_dir.resolve()}")
        return

    all_notes: list[int] = []
    per_file_counts: list[tuple[str, int]] = []

    for midi_file in midi_files:
        notes = midi_to_note_sequence(midi_file)
        per_file_counts.append((midi_file.name, len(notes)))
        all_notes.extend(notes)

    if not all_notes:
        print("MIDI files found, but no playable notes extracted.")
        return

    counter = Counter(all_notes)
    total_notes = len(all_notes)
    unique_notes = len(counter)
    min_note = min(all_notes)
    max_note = max(all_notes)
    in_piano_range = sum(1 for n in all_notes if PIANO_MIN <= n <= PIANO_MAX)
    ratio_in_range = in_piano_range / total_notes

    print("=" * 60)
    print("DATASET QUALITY REPORT")
    print("=" * 60)
    print(f"Data directory         : {data_dir.resolve()}")
    print(f"MIDI files             : {len(midi_files)}")
    print(f"Total notes extracted  : {total_notes}")
    print(f"Unique note values     : {unique_notes}")
    print(f"Pitch range            : {min_note} -> {max_note}")
    print(f"In piano range (21-108): {ratio_in_range:.2%}")

    print("\nNotes per file:")
    for file_name, count in per_file_counts:
        print(f"  - {file_name}: {count}")

    print(f"\nTop {args.top_k} most frequent notes:")
    for note, count in counter.most_common(args.top_k):
        print(f"  - note {note}: {count}")

    print("\nQuick recommendation:")
    if total_notes < 2000:
        print("  * Dataset is small. Add more MIDI files for better melody quality.")
    else:
        print("  * Note count looks okay for this small LSTM baseline.")

    if unique_notes < 12:
        print("  * Low note diversity. Model may repeat patterns too much.")
    else:
        print("  * Note diversity looks reasonable.")

    if ratio_in_range < 0.9:
        print("  * Many notes are outside normal piano range. Consider cleaning data.")
    else:
        print("  * Pitch range looks healthy.")


if __name__ == "__main__":
    main()
