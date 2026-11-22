"""Offline reading voice (Piper) for 'Read, then sung', Punctuation pacing and Dictation.

The online voice (Microsoft Edge neural voices via edge-tts) stays the default whenever there is
internet; this module is the fallback when there is none (Reading voice: Auto), or when the user
picks 'Offline (Piper)'.  Everything runs on this computer (onnxruntime, CPU, ~50x real time).

Voices (models/tts/piper/, downloaded by scripts/prepare_offline.sh or on first online use):
  fr  male: fr_FR-tom-medium   female: fr_FR-siwis-medium   (Siwis = best measured offline French
      voice: WER 0.076 / CER 0.041 / UTMOS 3.54, see docs/DECISIONS.md; Tom WER 0.110 / CER 0.045)
  en  male: en_GB-alan-medium  female: en_GB-cori-medium
  it  paola-medium, es  davefx-medium (one voice for both choices)
If the preferred gender's model is missing, the other installed voice of the language is used.

Punctuation pacing with Piper (measured 2026-11-21, fr_FR-siwis-medium, the same 12-word
French test line as punct_pacing.py, a lyric line from a personal test song, not reproduced here):
  * a mark after every word changes the prosody exactly as with the online voice (each word rises
    with , : ;  and every word lengthens: 2.8 s plain -> 5.0 s with commas), but Piper's own pauses
    are short: the punctuation phoneme lasts 0.02-0.13 s (comma), 0.05-0.09 s (colon).
  * "word. word." with a lower-case word after the full stop is read by espeak as an abbreviation
    (no sentence break, 2.45 s for 11 words), so for Full stop every piece is capitalised: each word
    then becomes its own sentence with a falling, finished tone.
  * To match the pauses Ahmad liked with the online voice (Short/comma ~0.28 s, Medium ~0.52 s,
    Long/full stop ~0.96 s; average of Henri/Denise), silence is added *inside the voice's own pause* at each mark:
    at the quietest 5 ms of the pause (it must be below -40 dB, otherwise nothing is added, so a
    word is never cut), snapped to a zero crossing.  No sample of speech is stretched or removed.
Word timings come from Piper's phoneme alignments (the model is patched in memory; needs the
`onnx` package from piper-tts[alignment]), shifted by the inserted silence.
"""
import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np
import soundfile as sf

import offline_env

BASE = Path(__file__).resolve().parent
PIPER_DIR = BASE / "models" / "tts" / "piper"
HF_PIPER = "https://huggingface.co/rhasspy/piper-voices/resolve/main/"
VERSION = 1

VOICES = {  # lang -> (male, female)
    "fr": ("fr_FR-tom-medium", "fr_FR-siwis-medium"),
    "en": ("en_GB-alan-medium", "en_GB-cori-medium"),
    "it": ("it_IT-paola-medium", "it_IT-paola-medium"),
    "es": ("es_ES-davefx-medium", "es_ES-davefx-medium"),
}
LICENSES = {
    "fr_FR-siwis-medium": "SIWIS dataset CC BY 4.0 (fine-tuned from hifi_tts_92, CC BY 4.0)",
    "fr_FR-tom-medium": "dataset AGPLv3 (check the MODEL_CARD before redistributing)",
    "en_GB-alan-medium": "see MODEL_CARD (Alan, Piper voice)",
    "en_GB-cori-medium": "see MODEL_CARD (Cori, LibriVox public domain recordings)",
    "it_IT-paola-medium": "see MODEL_CARD",
    "es_ES-davefx-medium": "see MODEL_CARD",
}
# target pause between words (s): the online voice's measured pauses (Henri / Denise average)
PAUSE_TARGET = {"comma": 0.28, "medium": 0.52, "stop": 0.96}  # colon (removed) maps to medium
BASE_LENGTH = 1.0 / 0.9   # the online voice reads at -10 %; Piper at length_scale 1.11 is the same pace
SIL_DB = -40.0            # a pause must be at least this quiet (relative to the line's peak) to be lengthened
PUNCT = set(",.;:!?…")
SKIP = set("^$_ˈˌ")


def hf_path(key):
    lang_region, name, quality = key.split("-", 2)
    return f"{lang_region.split('_')[0]}/{lang_region}/{name}/{quality}/{key}"


def model_path(key):
    return PIPER_DIR / f"{key}.onnx"


def have_model(key):
    p = model_path(key)
    return p.is_file() and p.stat().st_size > 10000 and Path(str(p) + ".json").is_file()


def have_engine():
    try:
        import piper  # noqa: F401
        return True
    except ImportError:
        return False


def ensure(key):
    """Model path, downloading it first (online only)."""
    if have_model(key):
        return model_path(key)
    offline_env.guard_download(f"The offline voice {key}")
    import reading
    url = HF_PIPER + hf_path(key)
    reading._download(url + ".onnx", model_path(key))
    reading._download(url + ".onnx.json", Path(str(model_path(key)) + ".json"))
    try:
        reading._download(HF_PIPER + hf_path(key).rsplit("/", 1)[0] + "/MODEL_CARD", PIPER_DIR / f"{key}.MODEL_CARD")
    except Exception:
        pass
    return model_path(key)


def voice_for(lang, gender="male", allow_download=True):
    """Piper voice key for a language: the preferred gender, else whichever voice is installed."""
    base = (lang or "fr").split("-")[0]
    if base not in VOICES:
        raise RuntimeError(f"no offline reading voice for '{base}' yet (offline voices: {', '.join(VOICES)})")
    pref = VOICES[base][1 if gender == "female" else 0]
    other = VOICES[base][0 if gender == "female" else 1]
    for k in (pref, other):
        if have_model(k):
            return k
    if allow_download and not offline_env.OFFLINE:
        return pref
    raise RuntimeError(f"the offline {base} voice is not downloaded yet: run scripts/prepare_offline.sh once while online")


def usable(lang):
    """True if the offline voice can be used for this language right now."""
    if not have_engine():
        return False
    try:
        voice_for(lang, allow_download=offline_env.online())
        return True
    except RuntimeError:
        return False


_LOADED = {}


def _load(key):
    if key not in _LOADED:
        from piper import PiperVoice
        path = str(ensure(key))
        try:
            v = PiperVoice.load(path, include_alignments=True)
        except TypeError:  # older piper-tts: no in-memory alignment patch
            v = PiperVoice.load(path)
        _LOADED[key] = v
    return _LOADED[key]


def _synth(key, text, length_scale):
    """[(audio float32, alignments or None)], sample rate.  One chunk per sentence."""
    from piper.config import SynthesisConfig
    v = _load(key)
    kw = dict(length_scale=float(length_scale), normalize_audio=False)
    if getattr(v.config, "num_speakers", 1) > 1:
        kw["speaker_id"] = 0
    cfg = SynthesisConfig(**kw)
    try:
        chunks = list(v.synthesize(text, syn_config=cfg, include_alignments=True))
    except TypeError:
        chunks = list(v.synthesize(text, syn_config=cfg))
    sr = v.config.sample_rate
    return [(np.asarray(c.audio_float_array, np.float32), getattr(c, "phoneme_alignments", None)) for c in chunks], sr


def _phoneme_spans(alignments, offset):
    """[(phoneme, start_sample, end_sample)] with a global offset."""
    out, t = [], offset
    for a in alignments or []:
        n = int(a.num_samples)
        out.append((a.phoneme, t, t + n))
        t += n
    return out


def _words_from_spans(spans):
    """Word groups (start, end, phonemes) from phoneme spans; a space or a mark ends a word, and the
    word ends where its last sound ends (the pause belongs to no word)."""
    groups, cur, a, b = [], [], None, None
    for ph, s, e in spans:
        if ph in SKIP:
            continue
        if ph == " " or ph in PUNCT:
            if cur:
                groups.append((a, b, "".join(cur)))
            cur, a, b = [], None, None
            continue
        if a is None:
            a = s
        cur.append(ph); b = e
    if cur:
        groups.append((a, b, "".join(cur)))
    return groups


def _db_frames(y, sr, hop=0.005):
    h = max(1, int(hop * sr))
    n = max(1, len(y) // h)
    e = (y[:n * h].reshape(n, h) ** 2).mean(1)
    db = 10 * np.log10(e + 1e-12)
    return db - db.max(), h


def _loop_silence(y, c, n, sr):
    """n samples of the existing pause around c, looped, so the floor matches the voice (no clicks).
    Only quiet samples are used, so a cut near a word never loops speech."""
    if n <= 0:
        return np.zeros(0, np.float32)
    c = int(np.clip(c, 0, max(0, len(y) - 1)))
    thr = max(1e-4, 0.01 * (float(np.max(np.abs(y))) + 1e-12))
    a = b = c
    while a > 0 and abs(y[a - 1]) <= thr:
        a -= 1
    while b < len(y) and abs(y[b]) <= thr:
        b += 1
    src = y[a:b]
    if len(src) < 8:
        return np.zeros(n, np.float32)
    zc = np.where(np.diff(np.signbit(src)))[0]
    if len(zc) >= 2:
        src = src[zc[0] + 1:zc[-1] + 1]
    if len(src) < 8:
        # truly quiet (digital zero) has no zero crossing: just use the quiet run
        src = y[a:b]
    if len(src) < 8:
        return np.zeros(n, np.float32)
    out = np.tile(src, int(np.ceil(n / len(src))))[:n].astype(np.float32)
    k = min(int(0.002 * sr), max(1, n // 8))
    if k >= 2:
        r = np.linspace(0, 1, k, dtype=np.float32)
        out[:k] *= r
        out[-k:] *= r[::-1]
    return out


def _lengthen_pauses(y, sr, cands, target, pad=None):
    """Insert silence at each candidate pause (sample range) so the silent run is `target` seconds.
    `pad(c, n)` returns n samples to insert at c (default: zeros).  Never touches speech.
    Returns (new audio, [(pos, n_inserted)], [measured natural pause s], skipped count)."""
    db, h = _db_frames(y, sr)
    ins, natural, skipped, runs = [], [], 0, []
    look = int(0.03 * sr)  # the alignment is frame-accurate (~12 ms); look a little around the mark
    for a, b in sorted(cands):
        a0, b0 = a, b
        a, b = max(0, a - look), b + look
        fa, fb = max(0, a // h), min(len(db) - 1, max(a // h, b // h))
        if fb < fa:
            continue
        k = fa + int(np.argmin(db[fa:fb + 1]))
        if db[k] > SIL_DB:          # no real pause here: never cut into a sound
            skipped += 1
            continue
        i = k
        while i > 0 and db[i - 1] <= SIL_DB:
            i -= 1
        j = k
        while j < len(db) - 1 and db[j + 1] <= SIL_DB:
            j += 1
        if any(i <= rj and j >= ri for ri, rj in runs):   # same pause as a mark already handled
            continue
        runs.append((i, j))
        sil = (j - i + 1) * h / sr
        # Medium (pad set): the official pause is the WordBoundary gap, which is a little
        # longer than the tight energy run.  Comma/stop (zeros) keep the old energy length.
        if pad is not None and b0 > a0:
            sil = max(sil, (b0 - a0) / sr)
        natural.append(sil)
        add = int(round((target - sil) * sr))
        if add <= 0:
            continue
        # zeros (comma/stop, pad is None): keep the old cut (quietest frame) so their cache stays valid.
        # looped room tone (Medium): cut in the middle of the silent run, never next to a word.
        c = ((i + j + 1) * h) // 2 if pad is not None else (k * h + h // 2)
        w = max(1, int(0.002 * sr))   # snap to the zero crossing nearest the centre (+-2 ms)
        seg = y[max(0, c - w):c + w]
        zc = np.where(np.diff(np.signbit(seg)))[0]
        if len(zc):
            c = max(0, c - w) + int(zc[np.argmin(np.abs(zc - (c - max(0, c - w))))]) + 1
        ins.append((c, add))
    if not ins:
        return y, [], natural, skipped
    parts, last = [], 0
    for c, n in sorted(ins):
        chunk = pad(c, n) if pad else np.zeros(n, np.float32)
        if chunk is None or len(chunk) != n:
            chunk = np.zeros(n, np.float32)
        parts += [y[last:c], np.asarray(chunk, np.float32)]
        last = c
    parts.append(y[last:])
    return np.concatenate(parts), sorted(ins), natural, skipped


def _shift(t_samples, ins):
    return t_samples + sum(n for c, n in ins if c <= t_samples)


def _written_words(text):
    out = []
    for w in text.split():
        w = w.strip("".join(PUNCT) + "«»\"()—–-")
        if w:
            out.append(w)
    return out


def render(key, text, length_scale=BASE_LENGTH, pause=None, loop_silence=False):
    """Synthesise `text` -> (audio, sr, word boundaries [{w,s,e}], stats).
    pause: target seconds between words at every mark (Punctuation pacing) or None.
    loop_silence: for Medium, fill the added gap with the existing pause (not digital zero)."""
    import reading
    chunks, sr = _synth(key, text, length_scale)
    ys, spans, joins, pos = [], [], [], 0
    for y, al in chunks:
        if ys:
            joins.append(pos)
        ys.append(y)
        spans += _phoneme_spans(al, pos) if al else []
        pos += len(y)
    y = np.concatenate(ys) if ys else np.zeros(1, np.float32)
    stats = {"aligned": bool(spans), "sentences": len(chunks)}
    ins = []
    if pause:
        cands = [(s, e) for ph, s, e in spans if ph in PUNCT and e < len(y) - int(0.05 * sr)]
        cands += [(max(0, j - int(0.25 * sr)), j + int(0.25 * sr)) for j in joins]
        pad = (lambda c, n, y=y, sr=sr: _loop_silence(y, c, n, sr)) if loop_silence else None
        y, ins, natural, skipped = _lengthen_pauses(y, sr, cands, pause, pad=pad)
        stats.update(pauses=len(cands), lengthened=len(ins), skipped=skipped,
                     natural_pause_median=round(float(np.median(natural)), 3) if natural else None,
                     target_pause=pause)
    wb = []
    if spans:
        groups = [(_shift(a, ins) / sr, _shift(b, ins) / sr, p) for a, b, p in _words_from_spans(spans)]
        written = _written_words(text)
        mapped = reading._map_groups_to_words(written, groups, len(y) / sr)
        wb = [{"w": m["w"], "s": float(m["s"]), "e": float(m["e"])} for m in mapped]
    return np.clip(y, -1, 1).astype(np.float32), sr, wb, stats


def paced_text(text, level):
    """The online voice's punctuated text, adapted for Piper: for Full stop every piece starts with a
    capital (espeak reads 'word. word' as an abbreviation)."""
    if level != "stop":
        return text
    return re.sub(r"(^|\.\s+)(\w)", lambda m: m.group(1) + m.group(2).upper(), text)


def synth_boundaries(texts, key, cache_dir, length_scale=BASE_LENGTH, pause=None, tag="pip", loop_silence=False):
    """[(wav path, boundaries)] for each text, cached as tts_<tag>_<hash>.wav / .wb.json."""
    out = []
    for text in texts:
        # loop_silence is in the hash so Medium does not reuse a zeros-filled file at the same target
        h = hashlib.sha1(
            (f"{tag}|v{VERSION}|{key}|{length_scale:.4f}|{pause}|loop2|{text}" if loop_silence
             else f"{tag}|v{VERSION}|{key}|{length_scale:.4f}|{pause}|{text}")
        .encode()).hexdigest()[:12]
        p = os.path.join(cache_dir, f"tts_{tag}_{h}.wav")
        j = os.path.join(cache_dir, f"tts_{tag}_{h}.wb.json")
        if not (os.path.isfile(p) and os.path.isfile(j)):
            y, sr, wb, stats = render(key, text, length_scale, pause, loop_silence=loop_silence)
            sf.write(p, y, sr, subtype="FLOAT")
            with open(j, "w") as f:
                json.dump({"wb": wb, "stats": stats}, f, ensure_ascii=False)
        try:
            d = json.load(open(j))
            wb = d.get("wb") if isinstance(d, dict) else d
        except (OSError, ValueError):
            wb = None
        out.append((p, wb or None))
    return out


def synth_lines(lines, key, cache_dir, length_scale=BASE_LENGTH):
    """Plain reading of each line (Read, then sung) -> wav paths."""
    return [p for p, _ in synth_boundaries([ln["text"] for ln in lines], key, cache_dir, length_scale)]


def label(key):
    return f"Piper {key} (offline)"
