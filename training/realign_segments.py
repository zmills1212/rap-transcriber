"""
Re-label 30s segments with exact lyric boundaries.

segment_audio gives each chunk a fixed-length window of lyrics, so labels often
start or stop in the wrong place. Here each chunk is transcribed with untuned
Whisper, and the label becomes the stretch of lyrics needing the fewest word
edits to match, with both ends free to move.

Usage:
    python -m training.realign_segments --transcribe   # ~20 min, resumable
    python -m training.realign_segments --retry        # second pass on problem clips, resumable
    python -m training.realign_segments                # align, filter, write manifest
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

from training.model_filter import detect_repetition

DATA_DIR = Path(__file__).resolve().parent.parent / "training_data"
SOURCE = DATA_DIR / "segment_manifest_v2_full.json"
TRANSCRIPTS = DATA_DIR / "segment_transcripts.json"
RETRIES = DATA_DIR / "segment_transcripts_retry.json"
OUTPUT = DATA_DIR / "segment_manifest.json"
ALL_ROWS = DATA_DIR / "segment_manifest_realigned_all.json"  # includes dropped segments

MIN_MATCH = 0.5       # share of words that agree; unrelated lyrics score far lower
MIN_WORDS = 8
MAX_WORDS_PER_SEC = 6.5
MIN_RATE = 0.4        # below this share of the song's usual pace, Whisper stopped early
MAX_GAP = 5           # lyric words allowed to fall between two overlapping chunks


def transcribe(paths: list, saved_to: Path, batch_size: int, timestamps: bool):
    """Transcribe with untuned Whisper. Timestamp mode is slower but rarely stops early."""
    import librosa
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    from training.fine_tune import MODEL_MAP, get_device

    done = json.loads(saved_to.read_text()) if saved_to.exists() else {}
    todo = [p for p in paths if p not in done]
    mode = {"return_timestamps": True, "max_new_tokens": 230} if timestamps else {"max_length": 440}
    print(f"{len(done)} already transcribed, {len(todo)} to go", flush=True)
    if not todo:
        return

    device = get_device()
    processor = WhisperProcessor.from_pretrained(MODEL_MAP["small"])
    model = WhisperForConditionalGeneration.from_pretrained(
        MODEL_MAP["small"], torch_dtype=torch.float32).to(device).eval()

    for i in range(0, len(todo), batch_size):
        batch = todo[i:i + batch_size]
        audio = [librosa.load(p, sr=16000, mono=True)[0] for p in batch]
        features = processor.feature_extractor(
            audio, sampling_rate=16000, return_tensors="pt").input_features.to(device)
        with torch.no_grad():
            ids = model.generate(features, **mode)
        texts = processor.batch_decode(ids, skip_special_tokens=True)
        done.update((p, t.strip()) for p, t in zip(batch, texts))
        if device.type == "mps":
            torch.mps.empty_cache()
        partial = saved_to.with_suffix(".partial")
        partial.write_text(json.dumps(done, indent=0))
        partial.replace(saved_to)
        if (i // batch_size) % 10 == 0:
            print(f"  {i + len(batch)}/{len(todo)}", flush=True)


def word_key(word: str) -> str:
    return re.sub(r"[^a-z0-9]", "", word.lower())


def lyric_tokens(text: str) -> list:
    """(word as written, comparison key) pairs. Brackets go: Whisper never outputs them."""
    words = re.sub(r"[()\[\]{}]", " ", text).split()
    return [(w, word_key(w)) for w in words if word_key(w)]


def best_span(heard: list, lyrics: list, earliest: int = 0) -> tuple:
    """
    Stretch lyrics[a:b] needing the fewest word edits to become `heard`.

    Among near-ties, prefers one starting at or after `earliest`, so a repeated
    chorus resolves to the occurrence that keeps the song in order.
    Returns (a, b, match) with match = share of words that agree, 0 to 1.
    """
    n = len(lyrics)
    cost, start = [0] * (n + 1), list(range(n + 1))
    for i, word in enumerate(heard, 1):
        new_cost, new_start = [i] + [0] * n, [0] * (n + 1)
        for j in range(1, n + 1):
            c, a = cost[j - 1] + (word != lyrics[j - 1]), start[j - 1]
            if cost[j] + 1 < c:
                c, a = cost[j] + 1, start[j]
            if new_cost[j - 1] + 1 < c:
                c, a = new_cost[j - 1] + 1, new_start[j - 1]
            new_cost[j], new_start[j] = c, a
        cost, start = new_cost, new_start

    limit = min(cost) + max(1, len(heard) // 50)
    ends = [j for j in range(n + 1) if cost[j] <= limit]
    in_order = [j for j in ends if start[j] >= earliest]
    b = min(in_order or ends, key=lambda j: (cost[j], j))
    a = start[b]
    return a, b, 1 - cost[b] / max(len(heard), b - a, 1)


def label_chunk(chunk: dict, heard_text: str, tokens: list, keys: list, earliest: int) -> dict:
    row = {**chunk, "text": "", "alignment_score": 0.0, "reject": None, "span": None}
    heard = [k for _, k in lyric_tokens(heard_text)]
    if len(heard) < MIN_WORDS or not keys:
        return {**row, "reject": "too few words heard"}
    a, b, match = best_span(heard, keys, earliest)
    row["text"] = " ".join(w for w, _ in tokens[a:b])
    row["alignment_score"] = round(match, 4)
    if match < MIN_MATCH:
        row["reject"] = "doesn't match lyrics"
    elif b - a < MIN_WORDS:
        row["reject"] = "label too short"
    elif (b - a) / max(1e-6, chunk["end"] - chunk["start"]) > MAX_WORDS_PER_SEC:
        row["reject"] = "impossibly fast"
    elif detect_repetition(heard_text) and not detect_repetition(row["text"]):
        row["reject"] = "Whisper looped"
    else:
        row["span"] = (a, b)
    return row


def realign_song(chunks: list, lyrics_text: str, *transcript_sets: dict) -> list:
    """Label one song's chunks. Each gets 'reject': None or why it was dropped."""
    tokens = lyric_tokens(lyrics_text)
    keys = [k for _, k in tokens]
    rows, earliest = [], 0
    for chunk in sorted(chunks, key=lambda c: c["chunk_index"]):
        options = [label_chunk(chunk, t[chunk["audio_path"]], tokens, keys, earliest)
                   for t in transcript_sets if chunk["audio_path"] in t]
        # Of the usable transcripts, take the one with the most correctly heard words
        row = max(options, key=lambda r: (r["span"] is not None,
                                          r["alignment_score"] * len(r["text"].split())))
        rows.append(row)
        if row["span"]:
            earliest = row["span"][0]

    pace = lambda r: (r["span"][1] - r["span"][0]) / max(1e-6, r["end"] - r["start"])
    usual = float(np.median([pace(r) for r in rows if r["span"]] or [0]))
    for row in rows:
        if row["span"] and pace(row) < MIN_RATE * usual:
            row["reject"], row["span"] = "Whisper stopped early", None

    # Neighbours share 5s of audio, so their labels should touch. A gap means
    # words were sung that neither transcript caught: both edges are suspect.
    for left, right in zip(rows, rows[1:]):
        if (left["span"] and right["span"] and right["chunk_index"] == left["chunk_index"] + 1
                and right["span"][0] - left["span"][1] > MAX_GAP):
            left["reject"] = right["reject"] = "words missing between neighbours"
    return rows


def realign_all():
    segments = json.loads(SOURCE.read_text())["segments"]
    transcripts = json.loads(TRANSCRIPTS.read_text())
    retries = json.loads(RETRIES.read_text()) if RETRIES.exists() else {}
    missing = sum(s["audio_path"] not in transcripts for s in segments)
    if missing:
        raise SystemExit(f"{missing} segments not transcribed yet. Run with --transcribe first.")

    samples = {s["id"]: s for s in json.loads((DATA_DIR / "manifest.json").read_text())["samples"]}
    songs = {}
    for seg in segments:
        songs.setdefault(seg["original_sample_id"], []).append(seg)

    rows = []
    for sid, chunks in songs.items():
        lyrics = (DATA_DIR / samples[sid]["transcript_file"]).read_text(errors="replace")
        rows += realign_song(chunks, lyrics, transcripts, retries)

    kept = [{k: v for k, v in r.items() if k not in ("reject", "span")} for r in rows if not r["reject"]]
    OUTPUT.write_text(json.dumps({
        "total_segments": len(kept),
        "mean_alignment_score": round(float(np.mean([r["alignment_score"] for r in kept])), 4),
        "segments": kept,
    }, indent=2))
    ALL_ROWS.write_text(json.dumps(rows, indent=1))

    print(f"Kept {len(kept)} of {len(rows)} segments, "
          f"{len({r['original_sample_id'] for r in kept})} of {len(songs)} songs")
    for reason, count in Counter(r["reject"] for r in rows if r["reject"]).most_common():
        print(f"  dropped {count:4}  {reason}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Re-label segments with exact lyric boundaries")
    parser.add_argument("--transcribe", action="store_true")
    parser.add_argument("--retry", action="store_true")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if args.transcribe:
        paths = [s["audio_path"] for s in json.loads(SOURCE.read_text())["segments"]]
        transcribe(paths, TRANSCRIPTS, args.batch_size, timestamps=False)
    elif args.retry:
        problems = [r["audio_path"] for r in json.loads(ALL_ROWS.read_text()) if r["reject"]]
        transcribe(problems, RETRIES, args.batch_size, timestamps=True)
    else:
        realign_all()
