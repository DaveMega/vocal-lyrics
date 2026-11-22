"""Experimental Reading view: song lyrics as plain readable text, offline TTS, zoom-speed.

This module is additive. Existing modes (Slow whole song, Vocals only, Spoken / Reading,
Read-then-sung, etc.) do not import or call it. The first use of a voice downloads its
model into models/tts/ (not shipped in the zip).
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unicodedata
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf

import pronounce
import vocal_tools

BASE = Path(__file__).resolve().parent
MODELS = BASE / "models" / "tts"
READING_VERSION = 1
HF_PIPER = "https://huggingface.co/rhasspy/piper-voices/resolve/main/"
KOKORO_REL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/"

# Default chosen after the objective eval in /workspace/demos/tts/EVALUATION.md
# (updated once scores are in; siwis is the safe starting default: CC-BY chain, 22 kHz, word timings).
DEFAULT_VOICE = "piper:fr_FR-siwis-medium"

PIPER_VOICES = {
    "fr_FR-siwis-medium": {
        "label": "Piper Siwis (female, medium)",
        "hf": "fr/fr_FR/siwis/medium/fr_FR-siwis-medium",
        "license": "Dataset CC BY 4.0 (SIWIS); fine-tuned from hifi_tts_92 (CC BY 4.0)",
        "sr": 22050, "speakers": 1,
    },
    "fr_FR-tom-medium": {
        "label": "Piper Tom (male, medium)",
        "hf": "fr/fr_FR/tom/medium/fr_FR-tom-medium",
        "license": "Dataset AGPLv3; check the MODEL_CARD before redistributing",
        "sr": 44100, "speakers": 1,
    },
    "fr_FR-upmc-medium": {
        "label": "Piper UPMC (medium, speaker 0)",
        "hf": "fr/fr_FR/upmc/medium/fr_FR-upmc-medium",
        "license": "Dataset CC BY-SA 4.0; fine-tuned from lessac (research-only corpus — see Piper LICENSING.md)",
        "sr": 22050, "speakers": 2,
    },
    "fr_FR-mls-medium": {
        "label": "Piper MLS (medium, 125 speakers, speaker 0)",
        "hf": "fr/fr_FR/mls/medium/fr_FR-mls-medium",
        "license": "Dataset CC BY 4.0; trained from scratch",
        "sr": 22050, "speakers": 125,
    },
    "fr_FR-gilles-low": {
        "label": "Piper Gilles (male, low, 16 kHz)",
        "hf": "fr/fr_FR/gilles/low/fr_FR-gilles-low",
        "license": "Dataset CC0; fine-tuned from Ryan low",
        "sr": 16000, "speakers": 1,
    },
}

# Ad-lib / backing-vocal lines that are not useful as reading text
_FILL = re.compile(
    r"^(?:oh+|ah+|eh+|uh+|huh|mm+|hmm+|mhm|hey+|yo|yeah|yeh|yé|hou+|wah+|wo+|wow|ooh+|aaa+|ooo+|"
    r"na+|nan+|la+|lalala|tra+|tchin|do+|hum+|ho+|ha+)$",
    re.I,
)
_WORD = re.compile(r"\S+", re.UNICODE)


# ---------------------------------------------------------------- prose from lyrics
def _is_adlib(line: str) -> bool:
    s = unicodedata.normalize("NFC", line).strip().lower()
    s = re.sub(r"[«»\"“”'’(),.!?…:;–—\-]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    if not s:
        return True
    words = s.split()
    return bool(words) and all(_FILL.match(w) for w in words)


def _norm_key(line: str) -> str:
    s = unicodedata.normalize("NFC", line).lower()
    s = s.replace("’", "'")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _lower_initial(s: str) -> str:
    if not s:
        return s
    # Keep all-caps acronyms (2+ letters) and obvious names aren't perfectly detectable;
    # lyrics almost always capitalise every line, so mid-sentence joins lowercase the start.
    return s[0].lower() + s[1:]


def _cap_sentences(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    text = re.sub(r"([,.;:!?])(\S)", r"\1 \2", text)
    text = re.sub(r"\s{2,}", " ", text).strip()
    if not text:
        return text
    out = []
    cap = True
    for ch in text:
        if cap and ch.isalpha():
            out.append(ch.upper())
            cap = False
        else:
            out.append(ch)
            if ch in ".!?…":
                cap = True
    text = "".join(out)
    if text[-1] not in ".!?…":
        text += "."
    return text


def prose_from_lines(lines, lang="fr") -> str:
    """Turn lyric lines into a readable paragraph: drop ad-libs and repeated lines,
    merge mid-sentence line breaks, normalise punctuation and capitalisation."""
    raw = []
    for ln in lines or []:
        ln = unicodedata.normalize("NFC", str(ln or "")).replace("\r", "").strip()
        ln = re.sub(r"\s+", " ", ln)
        # strip leftover timestamp prefixes if a pasted .txt is used
        ln = re.sub(r"^\[?\d{1,2}:\d{2}(?:\.\d+)?\]?\s*", "", ln)
        if ln and not _is_adlib(ln):
            raw.append(ln)
    # drop consecutive duplicates, then later exact chorus repeats (keep the first)
    kept, seen = [], set()
    for ln in raw:
        key = _norm_key(ln)
        if not key or key in seen:
            continue
        if kept and key == _norm_key(kept[-1]):
            continue
        seen.add(key)
        kept.append(ln)
    if not kept:
        return ""
    buf = kept[0]
    for ln in kept[1:]:
        prev = buf.rstrip()
        if prev.endswith((".", "!", "?", "…")):
            buf = prev + " " + ln
        elif prev.endswith((",", ";", ":", "—", "–")):
            buf = prev + " " + _lower_initial(ln)
        else:
            buf = prev + " " + _lower_initial(ln)
    return _cap_sentences(buf)


def prose_from_segments(segments, lang="fr") -> str:
    return prose_from_lines([s.get("text", "") for s in (segments or [])], lang)


# ---------------------------------------------------------------- voices / download
def _macos_voices():
    if platform.system() != "Darwin" or not shutil.which("say"):
        return []
    try:
        r = subprocess.run(["say", "-v", "?"], capture_output=True, text=True, timeout=10)
    except Exception:
        return []
    out = []
    for line in (r.stdout or "").splitlines():
        # "Thomas              fr_FR    # comment"
        m = re.match(r"^(.+?)\s+(fr[_-](?:FR|CA|fr|ca))\s+", line)
        if not m:
            continue
        name = m.group(1).strip()
        loc = m.group(2).replace("-", "_")
        kind = "compact"
        low = name.lower()
        if "(premium)" in low or "premium" in low:
            kind = "premium"
        elif "(enhanced)" in low or "enhanced" in low:
            kind = "enhanced"
        elif "siri" in low:
            kind = "siri"
        out.append({"id": "macos:" + name, "name": name, "locale": loc, "kind": kind,
                    "label": f"macOS {name}", "engine": "macos"})
    # preferred first
    rank = {"premium": 0, "enhanced": 1, "siri": 2, "compact": 3}
    out.sort(key=lambda v: (rank.get(v["kind"], 9), v["name"].lower()))
    return out


def list_voices():
    voices = []
    for vid, meta in PIPER_VOICES.items():
        voices.append({
            "id": "piper:" + vid,
            "engine": "piper",
            "label": meta["label"],
            "license": meta["license"],
            "offline": True,
            "default": ("piper:" + vid) == DEFAULT_VOICE,
        })
    voices.append({
        "id": "kokoro:ff_siwis",
        "engine": "kokoro",
        "label": "Kokoro Siwis (female)",
        "license": "Model Apache 2.0; ff_siwis trained on SIWIS (CC BY 4.0). Engine (kokoro-onnx) MIT.",
        "offline": True,
        "default": DEFAULT_VOICE == "kokoro:ff_siwis",
    })
    mac = _macos_voices()
    if platform.system() == "Darwin":
        voices.append({
            "id": "macos:auto",
            "engine": "macos",
            "label": "macOS French voice (best installed Premium/Enhanced, else default)",
            "license": "Apple system voices; free with macOS, offline. Premium/Enhanced are optional downloads in System Settings → Accessibility → Spoken Content.",
            "offline": True,
            "default": False,
            "available": bool(mac or shutil.which("say")),
        })
        voices.extend([{**v, "offline": True, "available": True, "license": "Apple system voice"} for v in mac])
    return {"default": DEFAULT_VOICE, "voices": voices,
            "macos": platform.system() == "Darwin",
            "stretcher": vocal_tools.stretcher_info()[1]}


def _download(url: str, dest: Path, timeout=600):
    import offline_env
    offline_env.guard_download(f"{dest.name}")  # offline mode: never touch the network
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "vocal-lyrics-reading/1"})
    with urllib.request.urlopen(req, timeout=timeout) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f)
    tmp.replace(dest)


def ensure_piper(voice_key: str) -> Path:
    meta = PIPER_VOICES[voice_key]
    folder = MODELS / "piper"
    onnx = folder / f"{voice_key}.onnx"
    cfg = folder / f"{voice_key}.onnx.json"
    card = folder / f"{voice_key}.MODEL_CARD"
    if not onnx.is_file() or onnx.stat().st_size < 10000:
        _download(HF_PIPER + meta["hf"] + ".onnx", onnx)
    if not cfg.is_file():
        _download(HF_PIPER + meta["hf"] + ".onnx.json", cfg)
    # Keep the MODEL_CARD next to the weights (Piper licensing guidance)
    if not card.is_file():
        card_url = HF_PIPER + meta["hf"].rsplit("/", 1)[0] + "/MODEL_CARD"
        try:
            _download(card_url, card)
        except Exception:
            pass
    return onnx


def ensure_kokoro():
    folder = MODELS / "kokoro"
    model = folder / "kokoro-v1.0.fp16.onnx"
    voices = folder / "voices-v1.0.bin"
    if not model.is_file() or model.stat().st_size < 10000:
        _download(KOKORO_REL + "kokoro-v1.0.fp16.onnx", model)
    if not voices.is_file() or voices.stat().st_size < 1000:
        _download(KOKORO_REL + "voices-v1.0.bin", voices)
    return model, voices


# ---------------------------------------------------------------- TTS
_piper_cache = {}
_kokoro = None


def _piper(voice_key: str):
    from piper import PiperVoice
    path = ensure_piper(voice_key)
    key = str(path)
    if key not in _piper_cache:
        _piper_cache[key] = PiperVoice.load(key, include_alignments=True)
    return _piper_cache[key]


def _get_kokoro():
    global _kokoro
    if _kokoro is None:
        from kokoro_onnx import Kokoro
        m, v = ensure_kokoro()
        _kokoro = Kokoro(str(m), str(v))
    return _kokoro


def _macos_pick(name: str | None) -> str:
    voices = _macos_voices()
    if name and name not in ("auto", ""):
        return name
    for pref in ("premium", "enhanced", "siri", "compact"):
        for v in voices:
            if v["kind"] == pref:
                return v["name"]
    return "Thomas"  # compact male, ships with macOS; may be missing on some systems


def _synth_macos(text: str, voice: str, wav: Path):
    vname = _macos_pick(voice)
    aiff = wav.with_suffix(".aiff")
    cmd = ["say", "-v", vname, "-o", str(aiff), "--data-format=LEI16@22050", text]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not aiff.is_file():
        # fallback without data-format
        r = subprocess.run(["say", "-v", vname, "-o", str(aiff), text], capture_output=True, text=True)
        if r.returncode != 0 or not aiff.is_file():
            raise RuntimeError((r.stderr or r.stdout or "say failed").strip()[:400])
    y, sr = sf.read(str(aiff), dtype="float32", always_2d=True)
    sf.write(str(wav), y, sr, subtype="PCM_16")
    aiff.unlink(missing_ok=True)
    return sr, vname


def _sentences(text: str):
    parts = re.split(r"(?<=[.!?…])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def _piper_word_times(alignments, sr, text):
    """Group Piper phoneme alignments (space = word break) onto written words."""
    written = _WORD.findall(text)
    groups, cur, start, t = [], [], None, 0.0
    skip = set("^$ˈˌ")
    for a in alignments or []:
        dur = int(a.num_samples) / float(sr)
        ph = a.phoneme
        if ph in skip:
            t += dur
            continue
        if ph == " ":
            if start is not None:
                groups.append((start, t, "".join(cur)))
            cur, start = [], None
            t += dur
            continue
        if start is None:
            start = t
        if ph not in ",.!?;:…-":
            cur.append(ph)
        t += dur
    if start is not None:
        groups.append((start, t, "".join(cur)))
    # drop empty/punctuation-only groups
    groups = [g for g in groups if g[2]]
    return _map_groups_to_words(written, groups, t or 0.01)


def _kokoro_word_times(timings, text, duration):
    written = _WORD.findall(text)
    # Kokoro timings are phonemes; a space phoneme, if present, is a word break.
    groups, cur, start = [], [], None
    for tm in timings or []:
        ph = tm.phoneme
        if ph in (" ",):
            if start is not None:
                groups.append((start, tm.start, "".join(cur)))
            cur, start = [], None
            continue
        if ph in ("ˈ", "ˌ", ".", ",", "!", "?", "…", ";", ":"):
            continue
        if start is None:
            start = tm.start
        cur.append(ph)
        end = tm.end
    if start is not None and timings:
        groups.append((start, timings[-1].end, "".join(cur)))
    groups = [g for g in groups if g[2]]
    return _map_groups_to_words(written, groups, duration)


def _map_groups_to_words(written, groups, duration):
    n, m = len(written), len(groups)
    if n == 0:
        return []
    if m == n:
        return [{"w": w, "s": round(s, 3), "e": round(e, 3)} for w, (s, e, _) in zip(written, groups)]
    # proportional mapping when counts differ (liaisons, elisions, hyphenation)
    out = []
    for i, w in enumerate(written):
        a = int(round(i * m / n)) if m else 0
        b = int(round((i + 1) * m / n)) if m else 0
        a = min(max(a, 0), max(0, m - 1)) if m else 0
        b = min(max(b, a + 1), m) if m else 0
        if m:
            s, e = groups[a][0], groups[b - 1][1]
        else:
            s, e = i * duration / n, (i + 1) * duration / n
        out.append({"w": w, "s": round(s, 3), "e": round(max(e, s + 0.04), 3)})
    for i in range(1, len(out)):
        if out[i]["s"] < out[i - 1]["e"]:
            mid = (out[i]["s"] + out[i - 1]["e"]) / 2
            out[i - 1]["e"] = round(mid, 3)
            out[i]["s"] = round(mid, 3)
    return out


def _even_word_times(text, duration):
    written = _WORD.findall(text)
    if not written:
        return []
    # weight by character length, leave 8% as trailing silence
    speak = duration * 0.92
    weights = [max(1, len(re.sub(r"\W+", "", w))) for w in written]
    total = sum(weights) or 1
    t, out = 0.0, []
    for w, wt in zip(written, weights):
        d = speak * wt / total
        out.append({"w": w, "s": round(t, 3), "e": round(t + d, 3)})
        t += d
    return out


def _concat(pieces, sr, pause=0.22):
    """pieces: list of (y_mono_or_2d, word_times). Returns y, words with offset times."""
    gap = np.zeros((int(round(pause * sr)),), np.float32)
    chunks, words, t = [], [], 0.0
    for i, (y, ws) in enumerate(pieces):
        if y.ndim > 1:
            y = y.mean(axis=1) if y.shape[1] > 1 else y[:, 0]
        y = np.asarray(y, np.float32)
        chunks.append(y)
        for w in ws:
            words.append({**w, "s": round(w["s"] + t, 3), "e": round(w["e"] + t, 3)})
        t += len(y) / sr
        if i < len(pieces) - 1:
            chunks.append(gap)
            t += pause
    y = np.concatenate(chunks) if chunks else np.zeros(1, np.float32)
    return y, words, t


def _synth_piper_text(voice_key: str, text: str):
    import wave
    from piper.config import SynthesisConfig
    voice = _piper(voice_key)
    sr = voice.config.sample_rate
    cfg = None
    if getattr(voice.config, "num_speakers", 1) > 1:
        cfg = SynthesisConfig(speaker_id=0)
    pieces = []
    for sent in _sentences(text) or [text]:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            path = Path(tmp.name)
        try:
            with wave.open(str(path), "wb") as wf:
                al = voice.synthesize_wav(sent, wf, syn_config=cfg, include_alignments=True)
            y, file_sr = sf.read(str(path), dtype="float32", always_2d=False)
            if file_sr != sr:
                sr = file_sr
            dur = (len(y) if y.ndim == 1 else len(y)) / sr
            words = _piper_word_times(al, sr, sent) if al else _even_word_times(sent, dur)
            pieces.append((y, words))
        finally:
            path.unlink(missing_ok=True)
    return _concat(pieces, sr) + (sr, "piper phoneme alignments")


def _synth_kokoro_text(text: str):
    k = _get_kokoro()
    sr = 24000
    pieces = []
    for sent in _sentences(text) or [text]:
        audio, sr, times = k.create_timed(sent, voice="ff_siwis", lang="fr-fr")
        dur = len(audio) / sr
        words = _kokoro_word_times(times, sent, dur) if times else _even_word_times(sent, dur)
        method = "kokoro phoneme timings" if times else "even split"
        pieces.append((audio, words))
    y, words, dur = _concat(pieces, sr)
    return y, words, dur, sr, "kokoro phoneme timings"


def _synth_macos_text(text: str, voice: str):
    pieces = []
    sr = 22050
    used = voice
    for sent in _sentences(text) or [text]:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            path = Path(tmp.name)
        try:
            sr, used = _synth_macos(sent, voice, path)
            y, _ = sf.read(str(path), dtype="float32", always_2d=False)
            dur = (len(y) if y.ndim == 1 else y.shape[0]) / sr
            pieces.append((y, _even_word_times(sent, dur)))
        finally:
            path.unlink(missing_ok=True)
    y, words, dur = _concat(pieces, sr)
    return y, words, dur, sr, f"macOS say ({used}); times refined if aligner is available", used


def _to_16k_mono(y, sr):
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr == 16000:
        return y.astype(np.float32)
    n = int(round(len(y) * 16000 / sr))
    if n <= 1:
        return y.astype(np.float32)
    x = np.linspace(0, len(y) - 1, n)
    return np.interp(x, np.arange(len(y)), y.astype(np.float64)).astype(np.float32)


def _refine_align(y, sr, words, lang):
    """Optional wav2vec2 pass to tighten word (and letter) times. Never required."""
    lang = (lang or "fr")[:2]
    if not words:
        return words, "no words"
    try:
        import align
        segs = [{"start": words[0]["s"], "end": words[-1]["e"], "text": " ".join(w["w"] for w in words),
                 "words": [{"w": w["w"], "s": w["s"], "e": w["e"]} for w in words]}]
        a16 = _to_16k_mono(y, sr)
        aligned, method = align.align(a16, segs, lang)
        out = []
        for w in (aligned[0].get("words") or []):
            rec = {"w": w["w"], "s": float(w["s"]), "e": float(w["e"])}
            if w.get("chars"):
                rec["chars"] = w["chars"]
            out.append(rec)
        return out or words, method
    except Exception as e:
        return words, f"native timings (aligner skipped: {type(e).__name__})"


def _annotate(words, lang):
    marks = pronounce.analyze_line([w["w"] for w in words], lang)
    out = []
    for w, m in zip(words, marks):
        rec = {**w, "spans": m.get("s") or [[w["w"], "p"]], "ipa": m.get("ipa") or "", "link": bool(m.get("link"))}
        out.append(rec)
    return out


def _encode_mp3(wav: Path, mp3: Path):
    r = subprocess.run(["ffmpeg", "-y", "-nostdin", "-v", "error", "-i", str(wav),
                        "-codec:a", "libmp3lame", "-b:a", "192k", "-ar", "44100", str(mp3)],
                       capture_output=True, text=True)
    if r.returncode != 0 or not mp3.is_file():
        raise RuntimeError((r.stderr or "ffmpeg mp3 failed")[:400])


# ---------------------------------------------------------------- job persistence
def _job_dir(outdir: Path) -> Path:
    d = outdir / "reading"
    d.mkdir(exist_ok=True)
    return d


def _meta_path(outdir: Path) -> Path:
    return _job_dir(outdir) / "reading.json"


def load_or_create(outdir: Path, job: dict, lang: str | None = None) -> dict:
    lang = lang or job.get("detected_language") or (job.get("language") if job.get("language") != "auto" else "fr") or "fr"
    meta_p = _meta_path(outdir)
    text_p = _job_dir(outdir) / "reading.txt"
    if text_p.is_file():
        text = text_p.read_text(encoding="utf-8")
        meta = json.loads(meta_p.read_text()) if meta_p.is_file() else {}
        return {"text": text, "lang": meta.get("lang", lang), "edited": bool(meta.get("edited")),
                "from_lyrics": bool(meta.get("from_lyrics", True)), "voices": list_voices()}
    text = prose_from_segments(job.get("segments") or [], lang)
    text_p.write_text(text, encoding="utf-8")
    meta = {"lang": lang, "edited": False, "from_lyrics": True, "created": time.time(), "version": READING_VERSION}
    meta_p.write_text(json.dumps(meta, indent=2))
    return {"text": text, "lang": lang, "edited": False, "from_lyrics": True, "voices": list_voices()}


def save_text(outdir: Path, text: str, lang: str | None = None, edited=True):
    text = unicodedata.normalize("NFC", text or "").strip()
    if not text:
        raise ValueError("no reading text given")
    _job_dir(outdir)
    (_job_dir(outdir) / "reading.txt").write_text(text, encoding="utf-8")
    meta_p = _meta_path(outdir)
    meta = json.loads(meta_p.read_text()) if meta_p.is_file() else {}
    meta.update(edited=bool(edited), lang=lang or meta.get("lang") or "fr", saved=time.time())
    meta_p.write_text(json.dumps(meta, indent=2))
    return {"text": text, "lang": meta["lang"], "edited": meta["edited"]}


def rebuild_from_lyrics(outdir: Path, job: dict):
    lang = job.get("detected_language") or (job.get("language") if job.get("language") != "auto" else "fr") or "fr"
    text = prose_from_segments(job.get("segments") or [], lang)
    return save_text(outdir, text, lang, edited=False)


def _voice_ready(voice_id: str) -> bool:
    if voice_id.startswith("piper:"):
        key = voice_id.split(":", 1)[1]
        p = MODELS / "piper" / f"{key}.onnx"
        return p.is_file() and p.stat().st_size > 10000
    if voice_id.startswith("kokoro:"):
        m = MODELS / "kokoro" / "kokoro-v1.0.fp16.onnx"
        v = MODELS / "kokoro" / "voices-v1.0.bin"
        return m.is_file() and v.is_file()
    if voice_id.startswith("macos:"):
        return platform.system() == "Darwin" and bool(shutil.which("say"))
    return False


def speak(outdir: Path, job: dict, text: str, voice_id: str | None, speed: float):
    """Synthesize at 1.0, cache, then stretch the whole timeline by 1/speed and scale times."""
    lang = job.get("detected_language") or (job.get("language") if job.get("language") != "auto" else "fr") or "fr"
    text = unicodedata.normalize("NFC", (text or "").strip())
    if not text:
        raise ValueError("no reading text given")
    voice_id = voice_id or DEFAULT_VOICE
    speed = float(speed)
    if not (0.24 <= speed <= 2.01):
        raise ValueError("speed must be between 0.25 and 2.0")
    # snap slightly-off 1.0
    if abs(speed - 1.0) < 0.01:
        speed = 1.0
    needed = not _voice_ready(voice_id)
    t0 = time.time()
    message = None
    if needed:
        message = "Downloading the voice the first time (Piper ~60–75 MB, Kokoro ~180 MB)…"

    key = hashlib.sha1(f"{READING_VERSION}|{voice_id}|{text}".encode("utf-8")).hexdigest()[:12]
    rdir = _job_dir(outdir)
    base_wav = rdir / f"r_{key}.wav"
    times_p = rdir / f"r_{key}.json"

    if not (base_wav.is_file() and times_p.is_file()):
        if voice_id.startswith("piper:"):
            vk = voice_id.split(":", 1)[1]
            if vk not in PIPER_VOICES:
                raise ValueError(f"unknown Piper voice: {vk}")
            y, words, dur, sr, method = _synth_piper_text(vk, text)
            used = voice_id
        elif voice_id.startswith("kokoro:"):
            y, words, dur, sr, method = _synth_kokoro_text(text)
            used = "kokoro:ff_siwis"
        elif voice_id.startswith("macos:"):
            if platform.system() != "Darwin":
                raise RuntimeError("The macOS voice only works on a Mac.")
            y, words, dur, sr, method, used_name = _synth_macos_text(text, voice_id.split(":", 1)[1])
            used = "macos:" + used_name
        else:
            raise ValueError(f"unknown voice: {voice_id}")
        # Use the model's own phoneme/word times when we have them. wav2vec2 is
        # only a fallback (macOS `say` has no file-export timestamps).
        if "macOS" in method or not words:
            words, method2 = _refine_align(y, sr, words, lang)
            if method2:
                method = method2
        if y.ndim == 1:
            y = y.reshape(-1, 1)
        sf.write(str(base_wav), y, sr, subtype="PCM_16")
        times_p.write_text(json.dumps({"words": words, "duration": dur, "sr": sr, "method": method,
                                       "voice": used, "version": READING_VERSION}, ensure_ascii=False))
        cached = False
    else:
        info = json.loads(times_p.read_text())
        words, dur, sr, method, used = info["words"], info["duration"], info["sr"], info["method"], info.get("voice", voice_id)
        y, file_sr = sf.read(str(base_wav), dtype="float32", always_2d=True)
        sr = file_sr or sr
        cached = True

    stretcher = vocal_tools.stretcher_info()[1]
    out_speed = speed
    if speed != 1.0:
        sp_key = f"{key}_{int(round(speed * 1000)):04d}"
        out_wav = rdir / f"r_{sp_key}.wav"
        out_mp3 = rdir / f"r_{sp_key}.mp3"
        already = out_mp3.is_file() and out_wav.is_file()
        if not already:
            ys = vocal_tools.stretch_uniform(y, sr, speed)
            sf.write(str(out_wav), ys, sr, subtype="PCM_16")
            _encode_mp3(out_wav, out_mp3)
        cached = already
        scale = 1.0 / speed
        words = [{**w, "s": round(w["s"] * scale, 3), "e": round(w["e"] * scale, 3),
                  "chars": ([{"c": c["c"], "s": round(c["s"] * scale, 3), "e": round(c["e"] * scale, 3)}
                             for c in w["chars"]] if w.get("chars") else w.get("chars"))}
                 for w in words]
        dur = dur / speed
        file_name = out_mp3.name
        lossless = out_wav.name
        stretched = True
    else:
        out_mp3 = rdir / f"r_{key}.mp3"
        if not out_mp3.is_file():
            _encode_mp3(base_wav, out_mp3)
        file_name = out_mp3.name
        lossless = base_wav.name
        stretched = False

    words = _annotate(words, lang)
    return {
        "file": file_name,
        "lossless": lossless,
        "duration": round(dur, 3),
        "speed": out_speed,
        "voice": used,
        "timing": method,
        "stretcher": stretcher if stretched else "none (native speed)",
        "cached": cached and (speed == 1.0 or (rdir / f"r_{key}_{int(round(speed*1000)):04d}.mp3").is_file()),
        "first_download": needed,
        "message": message,
        "words": words,
        "lang": lang[:2],
        "supported": lang[:2] in pronounce.SUPPORTED,
        "seconds": round(time.time() - t0, 2),
        "version": READING_VERSION,
    }
