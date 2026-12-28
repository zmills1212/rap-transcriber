"""
Word error rate for rap transcription.

Case, punctuation, number style and common contractions are normalized first,
so the score counts wrong words rather than formatting differences.
"""

import re

import jiwer
from transformers.models.whisper.english_normalizer import EnglishTextNormalizer

# {} = no British->American spelling table; lyrics don't need one
_whisper_normalize = EnglishTextNormalizer({})


def normalize_lyrics(text: str) -> str:
    # Whisper's normalizer deletes anything in brackets. In lyrics those are
    # ad-libs that are really in the audio, so keep the words.
    text = re.sub(r"[()\[\]{}<>]", " ", text)
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    return " ".join(_whisper_normalize(text).split())


def word_errors(reference: str, prediction: str) -> dict:
    """Error counts for one segment. Sum these across segments for corpus WER."""
    ref, hyp = normalize_lyrics(reference), normalize_lyrics(prediction)
    if not ref:
        return {"sub": 0, "del": 0, "ins": len(hyp.split()), "words": 0}
    if not hyp:
        return {"sub": 0, "del": len(ref.split()), "ins": 0, "words": len(ref.split())}
    out = jiwer.process_words(ref, hyp)
    return {"sub": out.substitutions, "del": out.deletions,
            "ins": out.insertions, "words": len(ref.split())}


def corpus_wer(references: list, predictions: list) -> dict:
    """Corpus WER, plus each error type as a share of reference words."""
    rows = [word_errors(r, p) for r, p in zip(references, predictions)]
    words = max(1, sum(r["words"] for r in rows))
    parts = {k: sum(r[k] for r in rows) / words for k in ("sub", "del", "ins")}
    return {"wer": sum(parts.values()), **parts}
