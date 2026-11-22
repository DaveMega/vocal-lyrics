"""Precise word + character timings for the isolated vocal.

Method (the same one WhisperX uses for these languages): CTC forced alignment of the
Whisper transcript against a wav2vec2 acoustic model, via torchaudio.
  en -> WAV2VEC2_ASR_BASE_960H, fr/it/es -> VOXPOPULI_ASR_BASE_10K_<LANG>
If the language has no model, or alignment fails for a line, Whisper's own word
timestamps are kept for that line. Models download once (~360 MB each).

"""
import os
import sys
import unicodedata

import numpy as np

BUNDLES = {"en": "WAV2VEC2_ASR_BASE_960H", "fr": "VOXPOPULI_ASR_BASE_10K_FR",
           "it": "VOXPOPULI_ASR_BASE_10K_IT", "es": "VOXPOPULI_ASR_BASE_10K_ES"}
_models = {}


def _load(lang):
    import torch
    import torchaudio
    if lang not in _models:
        bundle = getattr(torchaudio.pipelines, BUNDLES[lang])
        model = bundle.get_model().eval()
        labels = bundle.get_labels()
        _models[lang] = (model, labels, bundle.sample_rate)
    return _models[lang]


def _normalise(word, labels):
    """Map a word onto the model's alphabet; returns list of (orig_char_index, label_index)."""
    upper = labels[2].isupper()  # the English model uses capitals
    lut = {c: i for i, c in enumerate(labels)}
    out = []
    for i, ch in enumerate(word):
        c = ch.upper() if upper else ch.lower()
        if c == "’":
            c = "'"
        if c not in lut:
            base = "".join(x for x in unicodedata.normalize("NFKD", c) if not unicodedata.combining(x))
            c = base if base in lut else None
        if c and c not in ("|", "-"):
            out.append((i, lut[c]))
    return out


def align(audio16k, segments, lang):
    """audio16k: mono float32 @16 kHz. segments: [{start,end,text,words:[{s,e,w}]}].
    Returns (segments_with_chars, method). Each word gains 'chars': [{c,s,e}] when aligned."""
    if lang not in BUNDLES:
        return segments, "whisper word timestamps (no aligner for this language)"
    try:
        import torch
        import torchaudio.functional as F
        model, labels, sr = _load(lang)
    except Exception as e:  # torchaudio missing / no download
        print(f"[align] unavailable: {e}", file=sys.stderr)
        return segments, "whisper word timestamps"
    sep = labels.index("|")
    total = len(audio16k) / 16000
    n_ok = 0
    out_segments = []
    for seg in segments:
        words = [dict(w) for w in seg.get("words", [])]
        seg = dict(seg, words=words)
        out_segments.append(seg)
        if not words:
            continue
        a = max(0.0, words[0]["s"] - 0.4)
        b = min(total, words[-1]["e"] + 0.4)
        clip = audio16k[int(a * 16000):int(b * 16000)]
        if len(clip) < 1600:
            continue
        tokens, owners = [], []
        for wi, w in enumerate(words):
            norm = _normalise(w["w"].strip(), labels)
            if tokens and norm:
                tokens.append(sep); owners.append(None)
            for ci, li in norm:
                tokens.append(li); owners.append((wi, ci))
        if not tokens:
            continue
        try:
            with torch.inference_mode():
                em, _ = model(torch.from_numpy(clip.astype(np.float32))[None])
                em = torch.log_softmax(em, dim=-1)
            frames = em.shape[1]
            if frames < len(tokens) * 2:
                continue
            ali, scores = F.forced_align(em, torch.tensor([tokens], dtype=torch.int32), blank=0)
            spans = F.merge_tokens(ali[0], scores[0].exp())
        except Exception as e:
            print(f"[align] line failed ({e}); keeping whisper times", file=sys.stderr)
            continue
        if len(spans) != len(tokens):
            continue
        fsec = (len(clip) / 16000) / frames
        chars = {}
        for sp, own in zip(spans, owners):
            if own is None:
                continue
            wi, ci = own
            chars.setdefault(wi, []).append({"c": words[wi]["w"].strip()[ci], "s": round(a + sp.start * fsec, 3),
                                             "e": round(a + sp.end * fsec, 3)})
        for wi, w in enumerate(words):
            cs = chars.get(wi)
            if cs:
                w["chars"] = cs
                w["s"] = cs[0]["s"]
                # CTC marks only a short peak for the last letter; keep Whisper's end if later (vowel tail)
                w["e"] = round(max(cs[-1]["e"], min(w["e"], cs[-1]["e"] + 0.6)), 3)
        # enforce monotonic, non-overlapping words
        for i in range(1, len(words)):
            if words[i]["s"] < words[i - 1]["e"]:
                mid = (words[i]["s"] + words[i - 1]["e"]) / 2
                words[i - 1]["e"] = round(max(words[i - 1]["s"] + 0.02, mid), 3)
                words[i]["s"] = round(max(words[i]["s"], words[i - 1]["e"]), 3)
        seg["start"], seg["end"] = words[0]["s"], words[-1]["e"]
        n_ok += 1
    if n_ok == 0:
        return out_segments, "whisper word timestamps"
    return out_segments, f"wav2vec2 forced alignment ({BUNDLES[lang]}, {n_ok}/{len(segments)} lines)"
