"""
Export Audio + Lyrics Pairs
============================
Bundles every collected song with its matching lyrics into one zip, renamed
from internal ids to "Artist - Song.wav" / "Artist - Song.txt".

Usage:
    python -m training.export_pairs
    python -m training.export_pairs --out ~/Desktop/songs.zip
"""

import argparse
import csv
import io
import json
import re
import zipfile
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "training_data"
MANIFEST_PATH = DATA_DIR / "manifest.json"
DEFAULT_OUT = Path.home() / "Downloads" / "rap-songs-with-lyrics.zip"


def song_name(sample: dict) -> str:
    """Artist/song live at the top level or under metadata, depending on age."""
    meta = sample.get("metadata") or {}
    artist = sample.get("artist") or meta.get("artist") or "Unknown"
    song = sample.get("song") or meta.get("song") or sample["id"]
    name = re.sub(r'[/\\:*?"<>|]', "_", f"{artist} - {song}")
    return " ".join(name.split())


def collect_pairs() -> list:
    """Return (name, id, audio_path, lyrics_path) for every complete pair."""
    samples = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))["samples"]
    names = [song_name(s) for s in samples]
    counts = Counter(n.lower() for n in names)

    pairs = []
    for sample, name in zip(samples, names):
        audio = DATA_DIR / sample["audio_file"]
        lyrics = DATA_DIR / sample["transcript_file"]
        if not audio.exists() or not lyrics.exists():
            print(f"  SKIPPED (missing file): {name} [{sample['id']}]")
            continue
        if counts[name.lower()] > 1:
            name = f"{name} [{sample['id']}]"
        pairs.append((name, sample["id"], audio, lyrics))

    # Pairs on disk that the manifest doesn't list
    listed = {p[2].resolve() for p in pairs}
    for audio in sorted((DATA_DIR / "audio").glob("*.wav")):
        lyrics = DATA_DIR / "transcripts" / f"{audio.stem}.txt"
        if audio.resolve() not in listed and lyrics.exists():
            pairs.append((f"_not in manifest/{audio.stem}", audio.stem, audio, lyrics))
    return pairs


def export(out: Path):
    if out.exists():
        print(f"ERROR: {out} already exists. Move it or pass --out.")
        raise SystemExit(1)

    pairs = collect_pairs()
    index = io.StringIO()
    writer = csv.writer(index)
    writer.writerow(["name", "id", "audio", "lyrics"])

    # Write to a temp name so an interrupted export never looks complete
    partial = out.with_name(out.name + ".partial")
    with zipfile.ZipFile(partial, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
        for name, sample_id, audio, lyrics in pairs:
            zf.write(audio, f"{out.stem}/{name}.wav")
            zf.write(lyrics, f"{out.stem}/{name}.txt")
            writer.writerow([name, sample_id, f"{name}.wav", f"{name}.txt"])
        zf.writestr(f"{out.stem}/index.csv", index.getvalue())
    partial.rename(out)

    print(f"  Exported {len(pairs)} songs with lyrics")
    print(f"  {out} ({out.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Zip all songs with their matching lyrics")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output zip path")
    export(parser.parse_args().out.expanduser())
