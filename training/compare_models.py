"""
Compare untuned Whisper with one or more LoRA adapters on the validation set.

Every model sees the same segments and decoding settings. Differences from
untuned Whisper come with a 95% interval from resampling whole songs.

Usage:
    python -m training.compare_models
    python -m training.compare_models --adapters training/fine_tuned/checkpoint-425
"""

import argparse
import gc
import json
import re
import time
from pathlib import Path

import librosa
import numpy as np
import torch
from datasets import load_from_disk
from peft import PeftModel
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from training.fine_tune import ADAPTER_DIR, DATASET_DIR, MODEL_MAP, PROJECT_ROOT, get_device
from training.metrics import corpus_wer, word_errors
from training.model_filter import detect_repetition

REPORT = PROJECT_ROOT / "training_data" / "model_comparison_report.json"


def load_audio(field):
    if isinstance(field, dict):
        return np.array(field["array"], dtype=np.float32)
    return librosa.load(field, sr=16000, mono=True)[0]


def song_id(field, index: int) -> str:
    path = field.get("path") if isinstance(field, dict) else field
    match = re.search(r"train_[0-9a-f]{6}", path or "")
    return match.group(0) if match else f"segment_{index}"


def transcribe(model, processor, features, batch_size: int) -> list:
    texts = []
    for i in range(0, len(features), batch_size):
        with torch.no_grad():
            ids = model.generate(features[i:i + batch_size].to(model.device), max_length=225)
        texts += processor.batch_decode(ids, skip_special_tokens=True)
        if model.device.type == "mps":
            torch.mps.empty_cache()  # otherwise the cache grows until the Mac swaps
    return [t.strip() for t in texts]


def wer_gap(refs, base, other, songs, n=2000) -> tuple:
    """95% interval for WER(other) - WER(base), resampling songs with replacement."""
    def by_song(preds):
        totals = {}
        for r, p, s in zip(refs, preds, songs):
            e = word_errors(r, p)
            t = totals.setdefault(s, np.zeros(2))
            t += (e["sub"] + e["del"] + e["ins"], e["words"])
        return np.array([totals[s] for s in sorted(totals)])

    a, b = by_song(base), by_song(other)
    pick = np.random.default_rng(0).integers(0, len(a), (n, len(a)))
    wer = lambda x: x[pick, 0].sum(1) / x[pick, 1].sum(1)
    return tuple(np.percentile(wer(b) - wer(a), [2.5, 97.5]))


def cache_key(name: str, model_size: str) -> str:
    """Changes when an adapter is retrained, so stale results aren't reused."""
    if name == "untuned":
        return f"{model_size}:untuned"
    weights = Path(name) / "adapter_model.safetensors"
    return f"{model_size}:{name}:{weights.stat().st_mtime_ns}"


def main(adapters, model_size, batch_size, fresh=False):
    device = get_device()
    val = load_from_disk(str(DATASET_DIR))["validation"]
    refs = list(val["text"])
    songs = [song_id(a, i) for i, a in enumerate(val["audio"])]
    processor = WhisperProcessor.from_pretrained(MODEL_MAP[model_size])
    features = torch.cat([
        processor.feature_extractor(load_audio(a), sampling_rate=16000,
                                    return_tensors="pt").input_features
        for a in val["audio"]
    ])
    print(f"{len(refs)} segments from {len(set(songs))} songs\n")

    cache = {}
    if REPORT.exists() and not fresh:
        old = json.loads(REPORT.read_text())
        if old["references"] == refs:
            cache = old["predictions"]

    untuned = None
    for name in ["untuned"] + adapters:
        start = time.time()
        key = cache_key(name, model_size)
        if key not in cache:
            model = WhisperForConditionalGeneration.from_pretrained(
                MODEL_MAP[model_size], torch_dtype=torch.float32)
            if name != "untuned":
                model = PeftModel.from_pretrained(model, name).merge_and_unload()
            cache[key] = transcribe(model.to(device).eval(), processor, features, batch_size)
            del model
            gc.collect()
            REPORT.write_text(json.dumps(
                {"songs": songs, "references": refs, "predictions": cache}, indent=1))
        preds = cache[key]
        score = corpus_wer(refs, preds)
        loops = sum(detect_repetition(p) for p in preds)
        line = (f"{Path(name).name:16} WER {score['wer']:.1%}  (wrong {score['sub']:.1%}, "
                f"missed {score['del']:.1%}, added {score['ins']:.1%})  loops {loops}")
        if name == "untuned":
            untuned = preds
        else:
            low, high = wer_gap(refs, untuned, preds, songs)
            line += f"  vs untuned {low:+.1%} to {high:+.1%}"
        print(f"{line}  [{time.time() - start:.0f}s]", flush=True)
    print(f"\nPer-segment output: {REPORT}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare untuned Whisper with LoRA adapters")
    parser.add_argument("--adapters", nargs="*", default=[str(ADAPTER_DIR)])
    parser.add_argument("--model", default="small", choices=MODEL_MAP.keys())
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--fresh", action="store_true", help="Ignore saved transcriptions")
    args = parser.parse_args()
    main(args.adapters, args.model, args.batch_size, args.fresh)
