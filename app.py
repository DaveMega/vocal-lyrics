"""Vocal & Lyrics Extractor - a local web app (runs on your own machine).

Upload a song (or film audio) -> Demucs htdemucs splits voice / background ->
optional "voice forward" remix with clarity DSP -> Whisper transcribes the voice.
Open http://localhost:5050 after `python app.py`.
"""
import offline_env  # first: points model caches into models/ and switches hubs offline (before torch/HF load)
offline_env.setup()
import hashlib
import json
import os
import platform
import re

# Let PyTorch run ops that Apple's MPS backend lacks on the CPU instead of crashing.
# Must be set before torch is imported.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
import shutil
import subprocess
import sys
import threading
import time
import traceback
import uuid
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory, abort

from languages import LANGUAGES
from dsp import render_forward, render_poem_mix
import vocal_tools
import read_aloud
import pronounce
import reading
try:  # word-level translation (opt-in, off by default); the app runs the same without it
    import word_translate
except Exception:  # pragma: no cover
    word_translate = None

BASE = Path(__file__).resolve().parent
JOBS_DIR = BASE / "jobs"
JOBS_DIR.mkdir(exist_ok=True)
PORT = int(os.environ.get("PORT", "5050"))
HOST = os.environ.get("HOST", "127.0.0.1")
CHUNK_SECONDS = int(os.environ.get("CHUNK_SECONDS", "600"))  # long files (films) are separated in 10-min pieces to bound RAM

ALLOWED_EXT = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".oga", ".opus", ".aac", ".wma", ".aiff", ".aif",
               ".mp4", ".m4v", ".mkv", ".mov", ".webm", ".avi"}
LANG_CODES = {code for code, _ in LANGUAGES}
MODELS = ["base", "small", "medium", "large-v3"]
MODES = {
    "whole":         "Slow whole song",
    "vocals":        "Vocals only",
    "spoken":        "Spoken / Reading",
    "instrumental":  "Instrumental",
    "voice_forward": "Voice forward",
    "dialogue":      "Film dialogue (beta)",
}
FILES = {"mix.mp3", "vocals.mp3", "instrumental.mp3", "vocals.wav", "instrumental.wav", "forward.mp3", "clear_voice.mp3",
         "mix.wav", "forward.wav", "lyrics.txt", "lyrics.srt", "original.mp3", "original_mix.mp3"}
INPUT_AUDIO_RE = re.compile(r"^input\.(mp3|wav|m4a|flac|ogg|oga|opus|aac|wma|aiff|aif)$")

RENDER_RE = re.compile(r"^r_[0-9a-f]{12}\.(mp3|flac)$")
# Bump when the render chain changes: renders cached under an older version are made again once
# (and the old files are removed).  v3: 320 kbps MP3, FLAC copy, float intermediates, -1 dB limiter,
# mode-aware whole-song source.
RENDER_VERSION = 6
RENDER_LOCK = threading.Lock()
SPOKEN_DEFAULTS = {"kind": "spoken", "speed": 0.75, "gap_ms": 120, "pause_ms": 500, "intonation": 0.0, "bed": False}
# Separation quality presets: (demucs model, shifts, overlap).  "best" chosen by measurement (README).
SEP_PRESETS = {"fast": ("htdemucs", 1, 0.25), "best": ("mdx_extra", 2, 0.5)}

app = Flask(__name__, static_folder=str(BASE / "static"), static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = 4 * 1024 * 1024 * 1024  # 4 GB (films)

JOBS = {}
JOBS_LOCK = threading.Lock()
WORK_LOCK = threading.Lock()  # one heavy job at a time (keeps RAM sane)
_demucs_models = {}
_whisper_cache = {}


def update(job_id, **kw):
    with JOBS_LOCK:
        JOBS[job_id].update(kw)
        snap = dict(JOBS[job_id])
    (JOBS_DIR / job_id / "status.json").write_text(json.dumps(snap, indent=2))


def get_job(job_id):
    with JOBS_LOCK:
        if job_id in JOBS:
            return JOBS[job_id]
    p = JOBS_DIR / job_id / "status.json"
    if job_id.isalnum() and p.is_file():
        job = json.loads(p.read_text())
        if job.get("stage") not in FINAL_STAGES:
            # it was mid-run when the server stopped: nothing is working on it any more
            job.update(interrupted_at=job.get("stage"), stage="interrupted",
                       message="Interrupted: the app was closed while this song was being prepared. "
                               "Press Re-run to start it again (or upload the song again).")
            try:
                p.write_text(json.dumps(job, indent=2))
            except OSError:
                pass
        with JOBS_LOCK:
            JOBS[job_id] = job
        return job
    return None


FINAL_STAGES = ("done", "error", "interrupted")
JOB_ID_RE = re.compile(r"^[0-9a-f]{12}$")


def _input_file(d):
    return next((x for x in sorted(d.glob("input.*")) if x.suffix.lower() in ALLOWED_EXT), None)


IS_APPLE_SILICON = platform.system() == "Darwin" and platform.machine() == "arm64"
DEVICE_LABELS = {"cuda": "NVIDIA GPU (CUDA)", "mps": "Apple GPU (MPS)", "cpu": "CPU"}
_mps_broken = False  # set True if Demucs ever fails on MPS; then we stay on CPU


def device():
    """Torch device for Demucs: cuda -> mps -> cpu. Override with DEMUCS_DEVICE=cpu|mps|cuda."""
    forced = os.environ.get("DEMUCS_DEVICE")
    if forced in DEVICE_LABELS and not (forced == "mps" and _mps_broken):
        return forced
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        mps = getattr(torch.backends, "mps", None)
        if not _mps_broken and mps is not None and mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def whisper_backend():
    """Pick the transcription engine. Override with WHISPER_BACKEND=mlx|faster|openai.
    Returns (backend, device_label)."""
    forced = os.environ.get("WHISPER_BACKEND")
    order = ([forced] if forced else []) + (["mlx"] if IS_APPLE_SILICON else []) + ["faster", "openai"]
    for b in order:
        try:
            if b == "mlx":
                import mlx_whisper  # noqa: F401  (Apple Silicon only)
                return "mlx-whisper", ("Apple GPU (MLX)" if IS_APPLE_SILICON else "MLX (CPU)")
            if b == "faster":
                import faster_whisper  # noqa: F401
                cuda = False
                try:
                    import ctranslate2
                    cuda = ctranslate2.get_cuda_device_count() > 0
                except Exception:
                    pass
                return "faster-whisper", ("NVIDIA GPU (CUDA)" if cuda else "CPU (int8)")
            if b == "openai":
                import whisper  # noqa: F401
                return "openai-whisper", ("NVIDIA GPU (CUDA)" if device() == "cuda" else "CPU")
        except ImportError:
            continue
    return None, None


# mlx-community converted weights matching each size
MLX_REPOS = {"base": "mlx-community/whisper-base-mlx", "small": "mlx-community/whisper-small-mlx",
             "medium": "mlx-community/whisper-medium-mlx", "large-v3": "mlx-community/whisper-large-v3-mlx"}


# ---------------------------------------------------------------- audio IO
def probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
                          "stream=channels,sample_rate:format=duration", "-of", "json", str(path)],
                         capture_output=True, text=True)
    try:
        d = json.loads(out.stdout)
        ch = int(d["streams"][0]["channels"])
        dur = float(d["format"]["duration"])
        return ch, dur
    except Exception:
        raise RuntimeError("Could not read the audio in this file (is it a valid audio/video file?).")


def native_rate(path):
    """The file's own sample rate (44.1 or 48 kHz usually), so the full mix is never resampled."""
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=sample_rate",
                          "-of", "csv=p=0", str(path)], capture_output=True, text=True)
    try:
        sr = int(out.stdout.strip().split()[0])
        return sr if 8000 <= sr <= 192000 else 44100
    except (ValueError, IndexError):
        return 44100


def decode_audio(path, sr, start=None, length=None, pan=None, mono=False):
    """Decode with ffmpeg to float32 numpy (channels, samples). `pan` = ffmpeg pan filter."""
    import numpy as np
    ch = 1 if mono else 2
    cmd = ["ffmpeg", "-nostdin", "-v", "error"]
    if start is not None:
        cmd += ["-ss", str(start)]
    if length is not None:
        cmd += ["-t", str(length)]
    cmd += ["-i", str(path), "-vn"]
    if pan:
        cmd += ["-af", pan]
    cmd += ["-f", "f32le", "-acodec", "pcm_f32le", "-ac", str(ch), "-ar", str(sr), "-"]
    out = subprocess.run(cmd, capture_output=True)
    if out.returncode != 0:
        raise RuntimeError("ffmpeg could not decode the file: " + out.stderr.decode(errors="ignore")[-500:])
    data = np.frombuffer(out.stdout, dtype=np.float32).reshape(-1, ch).T.copy()
    return data


MP3_ARGS = ["-codec:a", "libmp3lame", "-b:a", "320k"]  # 320 kbps CBR (was VBR -q:a 2, ~160-190 kbps)
# Gentle safety limiter for slowed renders: only touches peaks above -1 dBFS (the stretcher can
# overshoot a little), so the level and character of the song stay as they were.
LIMITER = "alimiter=limit=0.891:attack=5:release=60:level=false"


def to_mp3(wav_path, mp3_path, limit=False):
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(wav_path)]
    if limit:
        cmd += ["-af", LIMITER]
    subprocess.run(cmd + MP3_ARGS + [str(mp3_path)], check=False)


def encode_render(wav_path, mp3_path, flac_path):
    """One float WAV -> the 320 kbps MP3 for playback + a lossless 16-bit FLAC for download (one pass)."""
    fc = f"[0:a]{LIMITER},asplit=2[a][b]"
    r = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(wav_path), "-filter_complex", fc,
                        "-map", "[a]", *MP3_ARGS, str(mp3_path),
                        "-map", "[b]", "-c:a", "flac", "-sample_fmt", "s16", "-compression_level", "5", str(flac_path)],
                       capture_output=True)
    if r.returncode != 0:
        raise RuntimeError("ffmpeg encode failed: " + r.stderr.decode(errors="ignore")[-400:])


# 5.1 layout order is FL FR FC LFE SL/BL SR/BR -> dialogue lives mostly in FC (c2)
PAN_CENTER = "pan=stereo|c0=c2|c1=c2"
PAN_SURROUND_NO_CENTER = "pan=stereo|c0=c0+0.7*c4+0.5*c3|c1=c1+0.7*c5+0.5*c3"


# ---------------------------------------------------------------- separation
def separate(job_id, src, outdir, mode, quality="fast"):
    """Writes vocals.wav + instrumental.wav (and mp3s). Processes in chunks."""
    import numpy as np
    import soundfile as sf
    import torch
    from demucs.pretrained import get_model
    from demucs.apply import apply_model

    global _mps_broken
    dev = device()
    update(job_id, separation_device=DEVICE_LABELS[dev])
    model_name, shifts, overlap = SEP_PRESETS.get(quality, SEP_PRESETS["fast"])
    update(job_id, separation_quality=quality, separation_model=f"{model_name} (shifts {shifts}, overlap {overlap})")
    if model_name not in _demucs_models:
        update(job_id, stage="separating", message=f"Loading Demucs {model_name} model (first run downloads it)...")
        _demucs_models.clear()
        m = get_model(model_name)
        m.eval()
        _demucs_models[model_name] = m
    model = _demucs_models[model_name]
    sr = model.samplerate
    channels, duration = probe(src)
    update(job_id, duration=round(duration, 2), channels=channels)

    use_center = mode == "dialogue" and channels >= 6
    if use_center:
        update(job_id, note="5.1 audio detected: separating the centre (dialogue) channel; "
                            "surround channels are kept as background.")
    names = list(model.sources)
    vi = names.index("vocals")
    n_chunks = max(1, int(np.ceil(duration / CHUNK_SECONDS)))
    with sf.SoundFile(str(outdir / "vocals.wav"), "w", sr, 2, "PCM_24") as fv, \
         sf.SoundFile(str(outdir / "instrumental.wav"), "w", sr, 2, "PCM_24") as fi:
        for k in range(n_chunks):
            start = k * CHUNK_SECONDS
            update(job_id, stage="separating", progress=5 + int(45 * k / n_chunks),
                   message=f"Separating voice on {DEVICE_LABELS[dev]} - part {k + 1}/{n_chunks} "
                           f"({duration:.0f}s total; CPU takes roughly 0.3-1x the length)...")
            wav = decode_audio(src, sr, start=start, length=CHUNK_SECONDS,
                               pan=PAN_CENTER if use_center else None)
            if wav.shape[1] == 0:
                break
            t = torch.from_numpy(wav)
            ref = t.mean(0)
            mean, std = ref.mean(), ref.std() + 1e-8
            def run(d):
                with torch.no_grad():
                    out = apply_model(model, ((t - mean) / std)[None], device=d, shifts=shifts, split=True,
                                      overlap=overlap, progress=False, num_workers=0)[0]
                out = out.cpu()
                if not torch.isfinite(out).all():
                    raise RuntimeError("non-finite output")
                return out
            try:
                s = run(dev)
            except Exception as e:
                if dev == "cpu":
                    raise
                # e.g. an op MPS does not support, or GPU out of memory: redo this part on the CPU
                print(f"[demucs] {dev} failed ({type(e).__name__}: {e}); retrying on CPU", file=sys.stderr)
                if dev == "mps":
                    _mps_broken = True
                dev = "cpu"
                update(job_id, separation_device="CPU (fallback after GPU error)",
                       note=f"GPU separation failed ({type(e).__name__}); finished on the CPU.")
                s = run("cpu")
            s = s * std + mean
            voc = s[vi]
            inst = s.sum(0) - voc  # drums+bass+other == demucs --two-stems=vocals
            inst = inst.numpy().T
            if use_center:
                rest = decode_audio(src, sr, start=start, length=CHUNK_SECONDS, pan=PAN_SURROUND_NO_CENTER).T
                n = min(len(rest), len(inst))
                inst = inst[:n] * 0.7 + rest[:n] * 0.7
            fv.write(np.clip(voc.numpy().T, -1, 1))
            fi.write(np.clip(inst, -1, 1))
    update(job_id, progress=50, message="Encoding stems...")
    to_mp3(outdir / "vocals.wav", outdir / "vocals.mp3")
    to_mp3(outdir / "instrumental.wav", outdir / "instrumental.mp3")


# ---------------------------------------------------------------- transcription
def fmt_ts(s, srt=True):
    ms = int(round(s * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    sec, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{sec:02d},{ms:03d}" if srt else f"{h:02d}:{m:02d}:{sec:02d}"


def _seg_list(raw_segments):
    """Normalise openai-whisper / mlx-whisper dict segments."""
    out = []
    for s in raw_segments:
        text = s["text"].strip()
        if text:
            words = [{"s": round(float(w["start"]), 2), "e": round(float(w["end"]), 2), "w": w["word"]}
                     for w in s.get("words", [])]
            out.append({"start": round(float(s["start"]), 2), "end": round(float(s["end"]), 2),
                        "text": text, "words": words})
    return out


def transcribe(job_id, vocal_path, lang, model_size, duration, vad=True):
    backend, dev_label = whisper_backend()
    if backend is None:
        raise RuntimeError("No Whisper engine installed: pip install faster-whisper")
    update(job_id, stage="transcribing", progress=62, backend=backend, transcription_device=dev_label,
           message=f"Loading Whisper '{model_size}' ({backend} on {dev_label}; first run downloads the model)...")
    # Decode with ffmpeg ourselves (avoids PyAV version issues; all engines accept a 16 kHz float array)
    audio16k = decode_audio(vocal_path, 16000, mono=True)[0]

    if backend == "mlx-whisper":
        try:
            import mlx_whisper
            update(job_id, message=f"Transcribing lyrics on {dev_label}...")
            # fp16 is the normal fast path on the Apple GPU; MLX's CPU backend (non-Mac test runs) needs fp32
            res = mlx_whisper.transcribe(audio16k, path_or_hf_repo=MLX_REPOS[model_size], language=lang,
                                         word_timestamps=True, condition_on_previous_text=False,
                                         fp16=IS_APPLE_SILICON)
            return _seg_list(res["segments"]), res.get("language")
        except Exception as e:
            # fall through to faster-whisper on CPU
            print(f"[whisper] mlx-whisper failed ({type(e).__name__}: {e}); falling back", file=sys.stderr)
            try:
                import faster_whisper  # noqa: F401
                backend, dev_label = "faster-whisper", "CPU (int8)"
            except ImportError:
                raise
            update(job_id, backend=backend, transcription_device=dev_label + " (fallback after MLX error)")

    if backend == "faster-whisper":
        from faster_whisper import WhisperModel
        fw_dev = "cuda" if dev_label.startswith("NVIDIA") else "cpu"
        key = ("fw", model_size, fw_dev)
        if key not in _whisper_cache:
            _whisper_cache.clear()
            _whisper_cache[key] = WhisperModel(model_size, device=fw_dev,
                                               compute_type="float16" if fw_dev == "cuda" else "int8")
        model = _whisper_cache[key]
        update(job_id, message=f"Transcribing lyrics on {dev_label}...")
        segs, info = model.transcribe(audio16k, language=lang, beam_size=5, word_timestamps=True,
                                      vad_filter=vad, condition_on_previous_text=False)
        segments = []
        for s in segs:
            text = s.text.strip()
            if text:
                words = [{"s": round(w.start, 2), "e": round(w.end, 2), "w": w.word} for w in (s.words or [])]
                segments.append({"start": round(s.start, 2), "end": round(s.end, 2), "text": text, "words": words})
            if duration:
                update(job_id, progress=min(98, 62 + int(36 * s.end / duration)))
        return segments, info.language

    # openai-whisper
    import whisper
    ow_dev = "cuda" if dev_label.startswith("NVIDIA") else "cpu"
    key = ("ow", model_size, ow_dev)
    if key not in _whisper_cache:
        _whisper_cache.clear()
        _whisper_cache[key] = whisper.load_model(model_size, device=ow_dev)
    model = _whisper_cache[key]
    update(job_id, message=f"Transcribing lyrics on {dev_label}...")
    res = model.transcribe(audio16k, language=lang, fp16=(ow_dev == "cuda"),
                           word_timestamps=True, condition_on_previous_text=False)
    return _seg_list(res["segments"]), res.get("language")


def merge_transcripts(stem_segs, mix_segs, vocal_path, min_db=-45.0):
    """Whisper sometimes skips whole sung passages on the separated vocal but hears them on the
    full mix (measured on a Spanish chorus).  Keep the stem transcript and add every mix segment
    that the stem transcript does not cover, if the vocal stem really has a voice there (this
    rejects Whisper's 'subtitles by...' hallucinations over instrumental parts)."""
    import numpy as np
    if not mix_segs:
        return stem_segs, 0
    v, sr = decode_audio(vocal_path, 16000, mono=True)[0], 16000
    peak = 20 * np.log10(np.percentile(np.abs(v), 99.9) + 1e-9)
    def covered(s):
        ov = sum(max(0.0, min(s["end"], t["end"]) - max(s["start"], t["start"])) for t in stem_segs)
        return ov / max(1e-3, s["end"] - s["start"]) > 0.3
    added = []
    for s in mix_segs:
        if covered(s) or not s.get("words"):
            continue
        a, b = int(s["start"] * sr), int(s["end"] * sr)
        lvl = 20 * np.log10(np.sqrt(np.mean(v[a:b] ** 2)) + 1e-9) - peak if b > a else -200
        if lvl > min_db:
            added.append(dict(s, source="mix"))
    out = sorted(stem_segs + added, key=lambda s: s["start"])
    return out, len(added)


def write_lyrics(outdir, segments):
    txt = "\n".join(f"[{fmt_ts(s['start'], False)}] {s['text']}" for s in segments)
    (outdir / "lyrics.txt").write_text(txt + "\n", encoding="utf-8")
    srt = [f"{i}\n{fmt_ts(s['start'])} --> {fmt_ts(s['end'])}\n{s['text']}\n" for i, s in enumerate(segments, 1)]
    (outdir / "lyrics.srt").write_text("\n".join(srt), encoding="utf-8")


def do_forward(job_id, music_db):
    outdir = JOBS_DIR / job_id
    job = get_job(job_id)
    update(job_id, message=f"Mixing voice forward (music {music_db:+.0f} dB, clarity EQ, de-ess, compression)...")
    render_forward(outdir / "vocals.wav", outdir / "instrumental.wav", outdir / "forward.mp3",
                   outdir / "clear_voice.mp3", music_db=music_db, dialogue=(job.get("mode") == "dialogue"),
                   out_forward_wav=outdir / "forward.wav")
    update(job_id, music_db=music_db, forward_wav_db=music_db, forward_version=int(time.time()))


HALLUCINATIONS = re.compile(r"(sous-titr|amara\.org|subtitles by|thank you for watching|thanks for watching|"
                            r"merci d'avoir regard|sottotitoli|subt[ií]tulos|untertitel)", re.I)


def split_long_lines(segments, max_words=12):
    """Whisper's no-VAD pass on a full mix returns long run-on segments; split them where the
    singer breathes (largest word gap, punctuation preferred, near the middle) so a karaoke line
    stays readable."""
    out = []
    for seg in segments:
        ws = seg.get("words") or []
        if len(ws) <= max_words:
            out.append(seg)
            continue
        best, bk = None, None
        for k in range(4, len(ws) - 3):
            gap = ws[k]["s"] - ws[k - 1]["e"]
            punct = 0.25 if ws[k - 1]["w"].strip()[-1:] in ",.;:!?" else 0.0
            cap = 0.1 if ws[k]["w"].strip()[:1].isupper() else 0.0
            score = gap + punct + cap - 0.4 * abs(k / len(ws) - 0.5)
            if best is None or score > best:
                best, bk = score, k
        for part in (ws[:bk], ws[bk:]):
            sub = {"start": part[0]["s"], "end": part[-1]["e"],
                   "text": "".join(w["w"] for w in part).strip(), "words": part}
            out.extend(split_long_lines([sub], max_words))
    return out


def run_job(job_id, src, mode, lang, model_size, do_transcribe, music_db, quality="fast", separate_stems=True):
    outdir = JOBS_DIR / job_id
    t0 = time.time()
    try:
        update(job_id, stage="queued", message="Waiting for the previous job to finish...")
        with WORK_LOCK:
            outputs = []
            if mode == "whole":
                # the full mix as a standard 44.1 kHz stereo WAV (+ MP3 for playback)
                update(job_id, stage="preparing", progress=2, message="Reading the song...")
                ch, dur = probe(src)
                update(job_id, duration=round(dur, 2), channels=ch)
                import soundfile as sf
                nsr = native_rate(src)
                sf.write(str(outdir / "mix.wav"), decode_audio(src, nsr).T, nsr, subtype="PCM_24")
                to_mp3(outdir / "mix.wav", outdir / "mix.mp3")
                outputs = ["mix"]
                update(job_id, outputs=list(outputs), progress=5)
            sep_s = 0.0
            if mode != "whole" or separate_stems:
                update(job_id, stage="separating", message="Starting separation...", progress=6)
                t1 = time.time()
                separate(job_id, src, outdir, mode, quality)
                outputs += ["vocals", "instrumental"]
                if mode in ("voice_forward", "dialogue"):
                    update(job_id, stage="mixing", progress=55)
                    do_forward(job_id, music_db)
                    outputs += ["forward", "clear_voice"]
                sep_s = round(time.time() - t1, 1)
            update(job_id, progress=60, separation_seconds=sep_s, outputs=outputs,
                   message=f"Audio ready ({sep_s}s).")
            if do_transcribe:
                t2 = time.time()
                has_stem = (outdir / "vocals.wav").is_file()
                lang_arg = None if lang == "auto" else lang
                if has_stem:
                    segments, detected = transcribe(job_id, outdir / "vocals.wav", lang_arg, model_size,
                                                    get_job(job_id).get("duration"))
                else:  # whole song without separation: transcribe the mix itself
                    segments, detected = transcribe(job_id, outdir / "mix.wav", lang_arg, model_size,
                                                    get_job(job_id).get("duration"), vad=False)
                if has_stem and mode in ("vocals", "spoken", "whole"):
                    # second pass on the full mix, merged in where the stem pass missed lines
                    update(job_id, message="Checking the full mix for lines the vocal pass missed...")
                    try:
                        mix_segs, _ = transcribe(job_id, src, detected or lang_arg, model_size, None, vad=False)
                        segments, n_added = merge_transcripts(segments, mix_segs, outdir / "vocals.wav")
                        update(job_id, lines_from_mix=n_added)
                    except Exception as e:
                        print(f"[whisper] mix pass failed: {e}", file=sys.stderr)
                segments = [s for s in segments if not HALLUCINATIONS.search(s["text"])]
                write_lyrics(outdir, segments)
                update(job_id, segments=segments, detected_language=detected,
                       transcription_seconds=round(time.time() - t2, 1))
                if mode in ("vocals", "spoken", "whole"):
                    update(job_id, stage="aligning", progress=96,
                           message="Aligning every word and letter (first run downloads a ~360 MB model)...")
                    al = ensure_alignment(job_id)
                    split = split_long_lines(al["segments"])
                    if len(split) != len(al["segments"]):  # long run-on lines: re-cut at the breaths
                        al["segments"] = split
                        (outdir / "alignment.json").write_text(json.dumps(al))
                        plain = [{"start": x["start"], "end": x["end"], "text": x["text"],
                                  "words": [{"s": w["s"], "e": w["e"], "w": w["w"]} for w in x["words"]]}
                                 for x in split]
                        write_lyrics(outdir, plain)
                        update(job_id, segments=plain)
            if mode == "whole":
                update(job_id, stage="rendering", progress=98, message="Slowing the whole song to 75%...")
                info = render_vocals(job_id, {"kind": "whole", "speed": 0.75, "source": default_source(get_job(job_id))})
                update(job_id, initial_render=info)
            if mode == "spoken":
                update(job_id, stage="rendering", progress=98, message="Rendering Spoken / Reading version...")
                info = render_vocals(job_id, dict(SPOKEN_DEFAULTS))
                update(job_id, initial_render=info)
        update(job_id, stage="done", progress=100, total_seconds=round(time.time() - t0, 1), message="Done.")
    except Exception as e:
        traceback.print_exc()
        update(job_id, stage="error", message=f"{type(e).__name__}: {e}")

# ---------------------------------------------------------------- vocal study renders
def _align_audio(outdir):
    """The vocal stem if there is one, else the full mix (Slow whole song without separation)."""
    return outdir / "vocals.wav" if (outdir / "vocals.wav").is_file() else outdir / "mix.wav"


def ensure_alignment(job_id):
    """Word + letter timings for the vocal stem, cached in alignment.json."""
    outdir = JOBS_DIR / job_id
    p = outdir / "alignment.json"
    if p.is_file():
        return json.loads(p.read_text())
    job = get_job(job_id)
    segments = job.get("segments") or []
    if not segments:  # no lyrics in this job: slowing still works, there is just nothing to light up
        return {"method": "no lyrics", "segments": [], "seconds": 0}
    lang = job.get("detected_language") or (job.get("language") if job.get("language") != "auto" else None)
    t = time.time()
    try:
        import align
        a16 = decode_audio(_align_audio(outdir), 16000, mono=True)[0]
        aligned, method = align.align(a16, segments, lang)
    except Exception as e:
        traceback.print_exc()
        aligned, method = segments, f"whisper word timestamps (aligner error: {type(e).__name__})"
    data = {"method": method, "segments": aligned, "seconds": round(time.time() - t, 1)}
    p.write_text(json.dumps(data))
    update(job_id, align_method=method)
    return data


def _norm_params(p):
    kind = p.get("kind", "slow")
    if kind not in ("slow", "words", "spoken", "read", "whole"):
        raise ValueError("kind must be slow, words, spoken, read or whole")
    q = {"kind": kind, "speed": round(min(1.0, max(0.2, float(p.get("speed", 1.0)))), 2), "v": RENDER_VERSION}
    if kind in ("words", "spoken"):
        q.update(gap_ms=int(min(300, max(20, float(p.get("gap_ms", 120))))),
                 pause_ms=int(min(1200, max(100, float(p.get("pause_ms", 500))))))
    if kind == "whole":
        # what is slowed: the plain song, the song with the voice a little forward, the voice-forward
        # mix the Voice forward / Film modes play, or the instrumental.  Old clients send forward=bool.
        src = p.get("source")
        if src not in WHOLE_SOURCES:
            src = "poem" if p.get("forward", True) else "mix"
        q.update(source=src)
    if kind == "read":
        q.update(gender="female" if p.get("gender") == "female" else "male",
                 read_only=bool(p.get("read_only", False)))
        pace = {"colon": "medium"}.get(p.get("pacing"), p.get("pacing"))  # old 'colon' settings -> Medium
        if pace in ("comma", "medium", "stop"):  # Punctuation pacing (reading only, no stretching;
            # the speed does not change the reading, so it is not part of the cache key)
            q.update(read_only=True, pacing=pace, liaison=bool(p.get("liaison", True)), speed=1.0)
            if pace == "medium":
                # only Medium is new; comma and full-stop renders keep their existing keys
                import punct_pacing as pp
                q["pv"] = pp.PACING_VERSION
        elif p.get("dictation"):  # word by word, natural words + gaps (reading only); absent = old behaviour
            q.update(read_only=True, dictation=True, liaison=bool(p.get("liaison", True)))
        elif p.get("slow_voice") and q["speed"] < 0.995:  # Natural slow voice; absent = old behaviour
            q.update(slow_voice=True)
        if p.get("voice_engine") == "piper":  # offline Piper voice; edge (online) adds nothing to the key,
            q.update(engine="piper")          # so renders made before this option keep their cache
    if kind == "spoken":
        q.update(intonation=round(min(1.0, max(0.0, float(p.get("intonation", 0.0)))), 2),
                 bed=bool(p.get("bed", False)))
    return q


WHOLE_SOURCES = ("mix", "poem", "forward", "instrumental")


def default_source(job):
    """The sound each mode plays at 100 %, so slowing never switches to a different mix."""
    m = job.get("mode")
    if m in ("voice_forward", "dialogue"):
        return "forward"
    if m == "instrumental":
        return "instrumental"
    return "poem" if (job.get("opts") or {}).get("separate", True) else "mix"


def _drop_old_renders(outdir):
    """Remove renders cached by an older render chain (they are made again, once, on request)."""
    for m in outdir.glob("r_*.json"):
        try:
            v = (json.loads(m.read_text()).get("params") or {}).get("v", 0)
        except (OSError, ValueError):
            v = 0
        if v != RENDER_VERSION:
            for ext in (".json", ".mp3", ".flac"):
                m.with_suffix(ext).unlink(missing_ok=True)


def render_vocals(job_id, params):
    """Slowed or Spoken/Reading render from the cached stem + alignment (no re-separation).
    Read, then sung: voice_engine auto (default) | edge | piper.  Auto uses the online voice (its
    cached lines work offline too) and, when a line would need the network and there is none, the
    offline Piper voice instead."""
    q = _norm_params(params)
    req = params.get("voice_engine") if params.get("voice_engine") in ("auto", "edge", "piper") else "auto"
    if q["kind"] != "read" or req != "auto" or q.get("engine") == "piper":
        return _render_q(job_id, q)
    try:
        return _render_q(job_id, q)
    except read_aloud.VoiceOffline as e:
        import offline_voice
        job = get_job(job_id)
        lang = job.get("detected_language") or job.get("language")
        if not offline_voice.usable(lang):
            raise RuntimeError(f"{e}. The offline voice is not installed for this language either "
                               "(run scripts/prepare_offline.sh once while online).") from e
        info = _render_q(job_id, dict(q, engine="piper"))
        info["voice_engine_note"] = "No internet: read by the offline Piper voice"
        return info



def _render_key(job_id, q):
    """The r_<key> cache key `_render_q` writes: sha1 of the normalised params (incl. music_db)."""
    if q.get("kind") == "whole" and q.get("source") == "forward":
        q = dict(q, music_db=float(get_job(job_id).get("music_db", -15)))
    return hashlib.sha1(json.dumps(q, sort_keys=True).encode()).hexdigest()[:12], q


def _render_q(job_id, q):
    import soundfile as sf
    outdir = JOBS_DIR / job_id
    key, q = _render_key(job_id, q)
    name = f"r_{key}.mp3"
    meta_p = outdir / f"r_{key}.json"
    if meta_p.is_file() and (outdir / name).is_file():
        info = dict(json.loads(meta_p.read_text()), cached=True)
        # refresh the label if a later rename happened (e.g. Comma -> Short (comma)); audio is reused
        pace = (info.get("params") or q).get("pacing") or info.get("pacing")
        if pace:
            import punct_pacing as pp
            try:
                pace = pp.norm_level(pace)
                info["pacing"] = pace
                info["pacing_label"] = pp.LEVELS[pace][0]
            except ValueError:
                pass
        return info
    _drop_old_renders(outdir)
    al = ensure_alignment(job_id)
    segs = al["segments"]
    t = time.time()
    with RENDER_LOCK:
        if q["kind"] == "whole":
            name, new_segs, extra = _render_whole(outdir, segs, q, key, name)
        elif q["kind"] == "slow" and q["speed"] >= 0.995:
            new_segs = vocal_tools.map_segments(segs, [(0, 0), (1e6, 1e6)])
            name, extra = "vocals.mp3", {"duration": get_job(job_id).get("duration"), "lossless": "vocals.wav"}
        else:
            voc, sr = sf.read(str(outdir / "vocals.wav"), dtype="float32", always_2d=True)
            if q["kind"] == "slow":
                y, new_segs = vocal_tools.slow_down(voc, sr, segs, q["speed"])
                extra = {}
            elif q["kind"] == "read":
                job = get_job(job_id)
                lang = job.get("detected_language") or job.get("language")
                y, new_segs, extra = read_aloud.read_then_sung(voc, sr, segs, lang, str(outdir), speed=q["speed"],
                                                               gender=q["gender"], read_only=q["read_only"],
                                                               dictation=q.get("dictation", False),
                                                               liaison=q.get("liaison", True),
                                                               slow_voice=q.get("slow_voice", False),
                                                               pacing=q.get("pacing"), engine=q.get("engine", "edge"))
            elif q["kind"] == "words":
                y, new_segs, extra = vocal_tools.word_separated(voc, sr, segs, speed=q["speed"],
                                                                gap_ms=q["gap_ms"], pause_ms=q["pause_ms"])
            else:
                bed = None
                if q["bed"]:
                    bed, _ = sf.read(str(outdir / "instrumental.wav"), dtype="float32", always_2d=True)
                y, new_segs, extra = vocal_tools.spoken_reading(voc, sr, segs, speed=q["speed"], gap_ms=q["gap_ms"],
                                                                pause_ms=q["pause_ms"], intonation=q["intonation"],
                                                                bed=bed)
            extra["duration"] = round(len(y) / sr, 2)
            tmp = outdir / f"r_{key}.wav"
            sf.write(str(tmp), y, sr, subtype="FLOAT")
            encode_render(tmp, outdir / name, outdir / f"r_{key}.flac")
            tmp.unlink(missing_ok=True)
            extra["lossless"] = f"r_{key}.flac"
    info = {"file": name, "params": q, "segments": new_segs, "align_method": al["method"], "rendered_at": int(time.time()),
            "stretcher": vocal_tools.stretcher_info()[1], "render_seconds": round(time.time() - t, 1),
            **extra}
    meta_p.write_text(json.dumps(info))
    return dict(info, cached=False)


def _ensure_mix(outdir):
    """mix.wav (stereo, at the upload's own sample rate) for jobs made in other modes (decoded from the upload once)."""
    import soundfile as sf
    p = outdir / "mix.wav"
    if not p.is_file():
        src = next(iter(sorted(outdir.glob("input.*"))), None)
        if src is None:
            raise RuntimeError("the original upload is missing")
        nsr = native_rate(src)
        sf.write(str(p), decode_audio(src, nsr).T, nsr, subtype="PCM_24")
    return p


def _ensure_forward_wav(outdir, job):
    """forward.wav at the job's current music level (older jobs only have forward.mp3)."""
    p = outdir / "forward.wav"
    db = float(job.get("music_db", -15))
    if not p.is_file() or job.get("forward_wav_db") != db:
        tmp_mp3, tmp_clear = outdir / "_fw_tmp.mp3", outdir / "_fw_tmp_clear.mp3"
        render_forward(outdir / "vocals.wav", outdir / "instrumental.wav", tmp_mp3, tmp_clear, music_db=db,
                       dialogue=(job.get("mode") == "dialogue"), out_forward_wav=p)
        tmp_mp3.unlink(missing_ok=True); tmp_clear.unlink(missing_ok=True)
        update(outdir.name, forward_wav_db=db)
    return p


def _render_whole(outdir, segs, q, key, name):
    """Slow a whole track (music + voice together) with Rubber Band R3 --fine --centre-focus in one
    pass (no chunks, so no seams), always from a WAV (never from an MP3).  What is slowed follows
    q["source"]: mix = the song as uploaded, poem = the voice lightly clarified and +4.5 dB over the
    music, forward = the Voice forward / Film mix, instrumental = the music only."""
    import numpy as np
    import soundfile as sf
    job = get_job(outdir.name)
    have_stems = (outdir / "vocals.wav").is_file() and (outdir / "instrumental.wav").is_file()
    source, note = q["source"], None
    if source != "mix" and not have_stems:
        note = "no separated voice in this job, so the plain song is used"
        source = "mix"
    if source == "poem":
        src = outdir / "poem_mix.wav"
        if not src.is_file():
            render_poem_mix(outdir / "vocals.wav", outdir / "instrumental.wav", src)
        mp3_100 = None
    elif source == "forward":
        src, mp3_100 = _ensure_forward_wav(outdir, job), "forward.mp3"
    elif source == "instrumental":
        src, mp3_100 = outdir / "instrumental.wav", "instrumental.mp3"
    else:
        src, mp3_100 = _ensure_mix(outdir), "mix.mp3"
    anchors = [(0.0, 0.0), (1e6, 1e6 / q["speed"])]
    extra = {"source": source, "voice_forward": source in ("poem", "forward"), "voice_forward_note": note}
    if q["speed"] >= 0.995 and mp3_100 and (outdir / mp3_100).is_file():
        # 100 %: play the file the mode already made; the WAV it was made from is the lossless copy
        return mp3_100, vocal_tools.map_segments(segs, anchors), \
            dict(extra, duration=job.get("duration"), lossless=src.name)
    y, sr = sf.read(str(src), dtype="float32", always_2d=True)
    T = len(y) / sr
    if q["speed"] < 0.995:
        y = vocal_tools.stretch_uniform(y, sr, q["speed"])
    y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)  # float WAV: no clipping; the limiter handles peaks
    tmp = outdir / f"r_{key}.wav"
    sf.write(str(tmp), y, sr, subtype="FLOAT")
    del y
    encode_render(tmp, outdir / name, outdir / f"r_{key}.flac")
    tmp.unlink(missing_ok=True)
    extra.update(duration=round(T / q["speed"], 2), lossless=f"r_{key}.flac", sample_rate=sr)
    return name, vocal_tools.map_segments(segs, anchors), extra


def _mp3_of(src, outdir, key, name):
    to_mp3(src, outdir / name)
    return name


def _interp_words(tokens, a, b):
    """Spread words over [a, b] by character count (fallback timing for edited lines)."""
    n = [max(1, len(t)) for t in tokens]
    tot, acc, out = float(sum(n)), 0, []
    for t, k in zip(tokens, n):
        out.append({"w": " " + t, "s": round(a + (b - a) * acc / tot, 3), "e": round(a + (b - a) * (acc + k) / tot, 3)})
        acc += k
    return out


def save_lyrics(job_id, text):
    """Corrected lyrics (one line per lyric line) -> re-aligned word timings, new .txt/.srt,
    cached renders dropped (they depend on the text)."""
    outdir = JOBS_DIR / job_id
    job = get_job(job_id)
    lines = [ln.strip() for ln in text.replace("\r", "").split("\n") if ln.strip()]
    if not lines:
        raise ValueError("no lyrics given")
    old = ensure_alignment(job_id)["segments"]
    old = [s for s in old if s.get("words")]
    old_w = [w for s in old for w in s["words"]]
    if not old_w:
        raise ValueError("this job has no word timings to start from")
    segs = []
    toks_all = [ln.split() for ln in lines]
    if len(lines) == len(old):
        for ln, toks, o in zip(lines, toks_all, old):
            if len(toks) == len(o["words"]):  # same word count: keep the old times as the fallback
                ws = [{"w": " " + t, "s": w["s"], "e": w["e"]} for t, w in zip(toks, o["words"])]
            else:
                ws = _interp_words(toks, o["words"][0]["s"], o["words"][-1]["e"])
            segs.append({"start": ws[0]["s"], "end": ws[-1]["e"], "text": ln, "words": ws})
    else:  # lines added / removed: map words by position over the old timeline
        N, M = sum(len(t) for t in toks_all), len(old_w)
        k = 0
        for ln, toks in zip(lines, toks_all):
            j0 = int(round(k * (M - 1) / max(1, N - 1)))
            j1 = int(round((k + len(toks) - 1) * (M - 1) / max(1, N - 1)))
            a, b = old_w[j0]["s"], max(old_w[j1]["e"], old_w[j0]["s"] + 0.3 * len(toks))
            ws = _interp_words(toks, a, b)
            segs.append({"start": ws[0]["s"], "end": ws[-1]["e"], "text": ln, "words": ws})
            k += len(toks)
    lang = job.get("detected_language") or (job.get("language") if job.get("language") != "auto" else None)
    t = time.time()
    try:
        import align
        a16 = decode_audio(_align_audio(outdir), 16000, mono=True)[0]
        aligned, method = align.align(a16, segs, lang)
    except Exception as e:
        traceback.print_exc()
        aligned, method = segs, f"interpolated word timings (aligner error: {type(e).__name__})"
    n_ok = sum(1 for s in aligned if s["words"] and all("chars" in w for w in s["words"]))
    data = {"method": method, "segments": aligned, "seconds": round(time.time() - t, 1), "edited": True}
    (outdir / "alignment.json").write_text(json.dumps(data))
    plain = [{"start": s["start"], "end": s["end"], "text": s["text"],
              "words": [{"s": w["s"], "e": w["e"], "w": w["w"]} for w in s["words"]]} for s in aligned]
    write_lyrics(outdir, plain)
    for p in list(outdir.glob("r_*.mp3")) + list(outdir.glob("r_*.json")) + list(outdir.glob("r_*.flac")):
        p.unlink(missing_ok=True)
    update(job_id, segments=plain, align_method=method, lyrics_edited=True, initial_render=None)
    return {"method": method, "lines": len(aligned), "aligned_lines": n_ok, "segments": plain,
            "seconds": data["seconds"]}


@app.get("/api/lyrics/<job_id>")
def api_get_lyrics(job_id):
    job = get_job(job_id)
    if not job:
        return jsonify(error="unknown job"), 404
    return jsonify(text="\n".join(s["text"] for s in job.get("segments") or []), edited=bool(job.get("lyrics_edited")))


@app.post("/api/lyrics/<job_id>")
def api_save_lyrics(job_id):
    job = get_job(job_id)
    if not job or job.get("stage") != "done":
        return jsonify(error="unknown job or job still running"), 404
    text = (request.get_json(silent=True) or {}).get("text", "")
    try:
        with RENDER_LOCK:
            return jsonify(save_lyrics(job_id, text))
    except ValueError as e:
        return jsonify(error=str(e)), 400
    except Exception as e:
        traceback.print_exc()
        return jsonify(error=f"{type(e).__name__}: {e}"), 500


@app.post("/api/render/<job_id>")
def api_render(job_id):
    job = get_job(job_id)
    d = JOBS_DIR / job_id
    if not job or not ((d / "vocals.wav").is_file() or (d / "mix.wav").is_file()):
        return jsonify(error="unknown job or audio not ready"), 404
    kind = (request.get_json(silent=True) or {}).get("kind", "slow")
    if kind in ("words", "spoken", "read") and not job.get("segments"):  # these follow the words
        return jsonify(error="this view needs the lyrics; re-run the song with 'Write out the lyrics' on"), 409
    if kind != "whole" and not (d / "vocals.wav").is_file():
        return jsonify(error="this view needs the separated voice; this job skipped separation"), 409
    try:
        return jsonify(render_vocals(job_id, request.get_json(silent=True) or {}))
    except ValueError as e:
        return jsonify(error=str(e)), 400
    except RuntimeError as e:  # e.g. Read aloud offline / edge-tts missing
        return jsonify(error=str(e)), 503
    except Exception as e:
        traceback.print_exc()
        return jsonify(error=f"{type(e).__name__}: {e}"), 500


# ---------------------------------------------------------------- prepare all versions (Read, then sung)
# One click queues Off + Short + Medium + Long (Reading only, current voice / Voice source)
# as ordinary /api/render jobs, so the files land in the same r_<key> cache a normal click uses.
PREPARE_LEVELS = (  # id, label, pacing value (empty = Off)
    ("off", "Off", ""),
    ("comma", "Short (comma)", "comma"),
    ("medium", "Medium", "medium"),
    ("stop", "Long (full stop)", "stop"),
)
_PREPARE = {}  # job_id -> {"thread": Thread, "data": dict, "sig": tuple}
_PREPARE_LOCK = threading.Lock()


def _render_q_for(params):
    """The normalised param dict a POST /api/render would pass to `_render_q`."""
    q = _norm_params(params)
    if params.get("voice_engine") == "piper":
        q = dict(q, engine="piper")
    return q


def _render_cached(job_id, params):
    """Whether this request would be served from the existing render cache."""
    q = _render_q_for(params)
    key, q = _render_key(job_id, q)
    outdir = JOBS_DIR / job_id
    ok = (outdir / f"r_{key}.json").is_file() and (outdir / f"r_{key}.mp3").is_file()
    return key, ok, q


def prepare_requests(gender="male", voice_engine="auto", liaison=True, speed=1.0):
    """The four /api/render bodies 'Prepare all versions' queues (current voice, Reading only)."""
    speed = round(min(1.0, max(0.2, float(speed))), 2)
    eng = voice_engine if voice_engine in ("auto", "edge", "piper") else "auto"
    gender = "female" if gender == "female" else "male"
    out = []
    for pid, label, pace in PREPARE_LEVELS:
        p = {"kind": "read", "speed": speed, "gender": gender, "read_only": True, "voice_engine": eng}
        if pace:
            p.update(pacing=pace, liaison=bool(liaison))
        out.append({"id": pid, "label": label, "params": p})
    return out


def _prepare_opts(data):
    data = data or {}
    liaison = data.get("liaison", True)
    if isinstance(liaison, str):
        liaison = liaison.strip().lower() not in ("0", "false", "no", "off")
    try:
        speed = float(data.get("speed", 1.0))
    except (TypeError, ValueError):
        speed = 1.0
    return (
        "female" if data.get("gender") == "female" else "male",
        data.get("voice_engine") if data.get("voice_engine") in ("auto", "edge", "piper") else "auto",
        bool(liaison),
        round(min(1.0, max(0.2, speed)), 2),
    )


def _prepare_sig(gender, voice_engine, liaison, speed):
    return (gender, voice_engine, bool(liaison), round(float(speed), 2))


def _prepare_path(job_id):
    return JOBS_DIR / job_id / "prepare.json"


def _prepare_load(job_id):
    p = _prepare_path(job_id)
    try:
        if p.is_file():
            return json.loads(p.read_text())
    except (OSError, ValueError):
        pass
    return None


def _prepare_save(job_id, data):
    p = _prepare_path(job_id)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(p)


def _scan_prepare(job_id, gender, voice_engine, liaison, speed):
    items = []
    for spec in prepare_requests(gender, voice_engine, liaison, speed):
        key, cached, _q = _render_cached(job_id, spec["params"])
        items.append({"id": spec["id"], "label": spec["label"], "ready": cached,
                      "file": f"r_{key}.mp3" if cached else None})
    ready = sum(1 for x in items if x["ready"])
    total = len(items)
    return {
        "items": items, "ready": ready, "total": total,
        "gender": gender, "voice_engine": voice_engine, "liaison": liaison, "speed": speed,
        "state": "done" if ready == total else "idle",
        "message": (f"✓ All {total} ready" if ready == total else
                    (f"{ready}/{total} ready" if ready else "")),
    }


def _live(job_id):
    with _PREPARE_LOCK:
        rec = _PREPARE.get(job_id)
        if rec and rec["thread"].is_alive():
            return rec
    return None


def _client_view(data):
    out = json.loads(json.dumps(data))
    for it in out.get("items") or []:
        it.pop("params", None)
        if it.get("status") == "ready":
            it["ready"] = True
    items = out.get("items") or []
    out["ready"] = sum(1 for x in items if x.get("ready"))
    out["total"] = out.get("total") or len(items)
    return out


def _public_prepare(job_id, gender, voice_engine, liaison, speed):
    """Filesystem ticks for the current settings, plus live progress if it matches."""
    scan = _scan_prepare(job_id, gender, voice_engine, liaison, speed)
    sig = _prepare_sig(gender, voice_engine, liaison, speed)
    rec = _live(job_id)
    if rec and rec["sig"] == sig:
        with _PREPARE_LOCK:
            view = _client_view(rec["data"])
        ready_ids = {x["id"] for x in scan["items"] if x["ready"]}
        for it in view.get("items") or []:
            if it["id"] in ready_ids:
                it["ready"] = True
                it["status"] = "ready"
        view["ready"] = sum(1 for x in view["items"] if x.get("ready"))
        return view
    saved = _prepare_load(job_id)
    saved_sig = tuple(saved.get("sig") or ()) if saved else ()
    if saved and saved_sig == sig and saved.get("state") in ("done", "error"):
        scan["state"] = saved["state"]
        scan["message"] = saved.get("message") or scan["message"]
        if saved["state"] == "error":
            scan["error"] = saved.get("error")
            err = {it["id"]: it for it in saved.get("items") or []}
            for it in scan["items"]:
                if err.get(it["id"], {}).get("status") == "error":
                    it["error"] = err[it["id"]].get("error")
                    it["status"] = "error"
    return scan


def _prepare_work(job_id, data):
    try:
        total = data["total"]
        for it in data["items"]:
            if it.get("status") == "ready" or it.get("ready"):
                it["status"] = "ready"
                it["ready"] = True
                continue
            it["status"] = "running"
            done = sum(1 for x in data["items"] if x.get("status") == "ready")
            data["current"] = it["id"]
            data["done"] = done
            data["ready"] = done
            data["message"] = f"Preparing {done + 1}/{total}…"
            data["state"] = "running"
            _prepare_save(job_id, data)
            key, cached, _q = _render_cached(job_id, it["params"])
            if not cached:
                info = render_vocals(job_id, it["params"])
                it["file"] = info.get("file") or f"r_{key}.mp3"
            else:
                it["file"] = f"r_{key}.mp3"
            it["status"] = "ready"
            it["ready"] = True
            data["done"] = sum(1 for x in data["items"] if x.get("status") == "ready")
            data["ready"] = data["done"]
            data["current"] = None
            data["message"] = f"Preparing {data['done']}/{total}…"
            _prepare_save(job_id, data)
        data["state"] = "done"
        data["current"] = None
        data["message"] = f"✓ All {total} ready"
        data["finished_at"] = int(time.time())
        _prepare_save(job_id, data)
    except Exception as e:
        traceback.print_exc()
        data["state"] = "error"
        data["error"] = f"{type(e).__name__}: {e}"
        data["message"] = f"Failed: {data['error']}"
        cur = data.get("current")
        for it in data["items"]:
            if it["id"] == cur and it.get("status") == "running":
                it["status"] = "error"
                it["error"] = data["error"]
        _prepare_save(job_id, data)


def _start_prepare(job_id, gender, voice_engine, liaison, speed, resume=None):
    rec = _live(job_id)
    if rec:
        return rec["data"], False
    sig = _prepare_sig(gender, voice_engine, liaison, speed)
    if resume is None:
        items = []
        for spec in prepare_requests(gender, voice_engine, liaison, speed):
            key, cached, _q = _render_cached(job_id, spec["params"])
            items.append({
                "id": spec["id"], "label": spec["label"], "params": spec["params"],
                "status": "ready" if cached else "pending",
                "ready": cached, "file": f"r_{key}.mp3" if cached else None,
            })
        ready = sum(1 for x in items if x["ready"])
        total = len(items)
        data = {
            "state": "done" if ready == total else "running",
            "items": items, "total": total, "done": ready, "ready": ready,
            "gender": gender, "voice_engine": voice_engine, "liaison": liaison, "speed": speed,
            "sig": list(sig), "started_at": int(time.time()),
            "message": (f"✓ All {total} ready" if ready == total
                        else f"Preparing {ready + 1}/{total}…"),
        }
        if ready == total:
            _prepare_save(job_id, data)
            return data, False
    else:
        data = resume
        data["state"] = "running"
        data["error"] = None
        for it in data["items"]:
            if it.get("status") != "ready":
                it["status"] = "pending"
                it["ready"] = False
        ready = sum(1 for x in data["items"] if x.get("status") == "ready")
        data["done"] = data["ready"] = ready
        data["message"] = f"Preparing {ready + 1}/{data['total']}…"
    _prepare_save(job_id, data)
    t = threading.Thread(target=_prepare_work, args=(job_id, data), daemon=True, name=f"prepare-{job_id}")
    with _PREPARE_LOCK:
        rec = _PREPARE.get(job_id)
        if rec and rec["thread"].is_alive():
            return rec["data"], False
        _PREPARE[job_id] = {"thread": t, "data": data, "sig": sig}
    t.start()
    return data, True


def _prepare_job_ok(job_id):
    job = get_job(job_id)
    d = JOBS_DIR / job_id
    if not job or not (d / "vocals.wav").is_file():
        return None, (jsonify(error="unknown job or audio not ready"), 404)
    if not job.get("segments"):
        return None, (jsonify(error="this view needs the lyrics; re-run the song with 'Write out the lyrics' on"), 409)
    return job, None


@app.get("/api/prepare/<job_id>")
def api_prepare_get(job_id):
    job, err = _prepare_job_ok(job_id)
    if err:
        return err
    gender, eng, liaison, speed = _prepare_opts(request.args)
    rec = _live(job_id)
    saved = _prepare_load(job_id)
    if saved and saved.get("state") == "running" and not rec:
        sig = tuple(saved.get("sig") or ())
        if sig == _prepare_sig(gender, eng, liaison, speed):
            data, _started = _start_prepare(job_id, gender, eng, liaison, speed, resume=saved)
            return jsonify(_client_view(data))
    return jsonify(_public_prepare(job_id, gender, eng, liaison, speed))


@app.post("/api/prepare/<job_id>")
def api_prepare_post(job_id):
    job, err = _prepare_job_ok(job_id)
    if err:
        return err
    gender, eng, liaison, speed = _prepare_opts(request.get_json(silent=True) or {})
    rec = _live(job_id)
    if rec:
        with _PREPARE_LOCK:
            return jsonify(_client_view(rec["data"]))
    saved = _prepare_load(job_id)
    resume = None
    if (saved and saved.get("state") == "running"
            and tuple(saved.get("sig") or ()) == _prepare_sig(gender, eng, liaison, speed)):
        resume = saved
    data, _started = _start_prepare(job_id, gender, eng, liaison, speed, resume=resume)
    return jsonify(_client_view(data))



@app.post("/api/pron")
def api_pron():
    """Silent letters / liaisons for the lyrics window: {lang, lines:[[word,...],...]} -> spans per word.
    Pure text work (no audio), so it follows every view and speed and any edited lyrics."""
    data = request.get_json(silent=True) or {}
    lang = str(data.get("lang") or "")[:5]
    lines = data.get("lines") or []
    if not isinstance(lines, list) or len(lines) > 5000:
        return jsonify(error="lines must be a list of word lists"), 400
    try:
        out = pronounce.analyze_lines([[str(w) for w in (ln or [])][:200] for ln in lines], lang)
    except Exception as e:
        traceback.print_exc()
        return jsonify(error=f"{type(e).__name__}: {e}"), 500
    return jsonify(lang=lang[:2], supported=lang[:2] in pronounce.SUPPORTED, lines=out, version=pronounce.PRON_VERSION,
                   dictionary=pronounce.cmu_available() if lang[:2] == "en" else None)


# ---------------------------------------------------------------- routes
@app.get("/")
def index():
    return send_from_directory(BASE / "static", "index.html")


def _offline_voice_info():
    try:
        import offline_voice as ov
        return {"engine": ov.have_engine(),
                "voices": {lang: [k for k in dict.fromkeys(v) if ov.have_model(k)] for lang, v in ov.VOICES.items()}}
    except Exception as e:  # pragma: no cover
        return {"engine": False, "error": str(e)}


@app.get("/api/info")
def info():
    backend, wdev = whisper_backend()
    dev = device()
    return jsonify(device=dev, device_label=DEVICE_LABELS[dev], whisper_backend=backend, whisper_device=wdev,
                   platform=f"{platform.system()} {platform.machine()}", apple_silicon=IS_APPLE_SILICON,
                   ffmpeg=bool(shutil.which("ffmpeg")), stretcher=vocal_tools.stretcher_info()[1],
                   intonation_engine=vocal_tools.intonation_info()[1],
                   read_aloud=read_aloud.available(), pron_languages=sorted(pronounce.SUPPORTED),
                   offline=offline_env.OFFLINE, local_models=offline_env.LOCAL, offline_voice=_offline_voice_info(),
                   languages=[{"code": c, "name": n} for c, n in LANGUAGES],
                   modes=[{"code": c, "name": n} for c, n in MODES.items()], models=MODELS)


@app.post("/api/upload")
def upload():
    f = request.files.get("file")
    if not f or not f.filename:
        return jsonify(error="No file uploaded (form field 'file')."), 400
    ext = Path(f.filename).suffix.lower()
    if ext not in ALLOWED_EXT:
        return jsonify(error=f"Unsupported file type {ext}."), 400
    mode = request.form.get("mode", "vocals")
    if mode not in MODES:
        return jsonify(error=f"mode must be one of {list(MODES)}"), 400
    lang = request.form.get("language", "auto")
    if lang not in LANG_CODES:
        return jsonify(error=f"language must be one of {sorted(LANG_CODES)}"), 400
    model_size = request.form.get("model", "small")
    if model_size not in MODELS:
        return jsonify(error=f"model must be one of {MODELS}"), 400
    try:
        music_db = float(request.form.get("music_db", "-15"))
    except ValueError:
        return jsonify(error="music_db must be a number like -15"), 400
    separate_stems = request.form.get("separate", "1") not in ("0", "false", "no")
    quality = request.form.get("quality", "fast")
    if quality not in SEP_PRESETS:
        return jsonify(error=f"quality must be one of {list(SEP_PRESETS)}"), 400
    do_tr = request.form.get("transcribe", "1") not in ("0", "false", "no") or mode in ("spoken", "whole")
    job_id = uuid.uuid4().hex[:12]
    outdir = JOBS_DIR / job_id
    outdir.mkdir(parents=True)
    src = outdir / f"input{ext}"
    f.save(src)
    with JOBS_LOCK:
        JOBS[job_id] = {"id": job_id, "filename": f.filename, "mode": mode, "language": lang, "model": model_size,
                        "quality": quality, "stage": "queued", "progress": 0, "message": "Queued",
                        "created": time.time(),
                        "opts": {"transcribe": do_tr, "music_db": music_db, "separate": separate_stems}}
    threading.Thread(target=run_job, args=(job_id, src, mode, lang, model_size, do_tr, music_db, quality, separate_stems),
                     daemon=True).start()
    return jsonify(job_id=job_id)


@app.post("/api/remix/<job_id>")
def remix(job_id):
    """Re-render the voice-forward mix with a new music level (fast, no re-separation)."""
    job = get_job(job_id)
    if not job or not (JOBS_DIR / job_id / "vocals.wav").is_file():
        return jsonify(error="unknown job or stems not ready"), 404
    try:
        music_db = float((request.get_json(silent=True) or request.form).get("music_db", -15))
    except (TypeError, ValueError):
        return jsonify(error="music_db must be a number"), 400
    if job.get("stage") not in ("done", "error"):
        return jsonify(error="job still running; try again when it is done"), 409
    try:
        with WORK_LOCK:
            do_forward(job_id, music_db)
        update(job_id, message=f"Done. Voice forward re-mixed with music at {music_db:+.0f} dB.")
        outs = job.get("outputs", ["vocals", "instrumental"])
        if "forward" not in outs:
            update(job_id, outputs=outs + ["forward", "clear_voice"])
    except Exception as e:
        return jsonify(error=str(e)), 500
    return jsonify(get_job(job_id))


@app.get("/api/status/<job_id>")
def status(job_id):
    job = get_job(job_id)
    if not job:
        return jsonify(error="unknown job"), 404
    with JOBS_LOCK:
        return jsonify(dict(job))


# ---------------------------------------------------------------- saved sessions ("My songs")
@app.get("/api/jobs")
def list_jobs():
    """Every job saved under jobs/, newest first, so a restart can pick up where it left off."""
    out = []
    for d in JOBS_DIR.iterdir():
        p = d / "status.json"
        if not (d.is_dir() and JOB_ID_RE.match(d.name) and p.is_file()):
            continue
        with JOBS_LOCK:
            mem = JOBS.get(d.name)
            mem = dict(mem) if mem else None
        try:
            j = mem or json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        stage = j.get("stage")
        if mem is None and stage not in FINAL_STAGES:
            stage = "interrupted"
        created = j.get("created") or p.stat().st_mtime
        out.append({"id": d.name, "filename": j.get("filename") or "(unnamed)", "language": j.get("language"),
                    "detected_language": j.get("detected_language"), "mode": j.get("mode"),
                    "mode_name": MODES.get(j.get("mode"), j.get("mode")), "created": created,
                    "status": stage, "progress": j.get("progress", 0), "duration": j.get("duration"),
                    "has_vocals": (d / "vocals.wav").is_file(),
                    "has_lyrics": (d / "lyrics.txt").is_file() or bool(j.get("segments")),
                    "can_rerun": _input_file(d) is not None,
                    "running": stage not in FINAL_STAGES})
    out.sort(key=lambda x: x["created"], reverse=True)
    return jsonify(jobs=out)


@app.delete("/api/jobs/<job_id>")
def delete_job(job_id):
    if not JOB_ID_RE.match(job_id):
        return jsonify(error="bad job id"), 400
    d = (JOBS_DIR / job_id).resolve()
    if d.parent != JOBS_DIR.resolve() or not d.is_dir():
        return jsonify(error="unknown job"), 404
    with JOBS_LOCK:
        mem = JOBS.get(job_id)
        if mem and mem.get("stage") not in FINAL_STAGES:
            return jsonify(error="this song is still being prepared; wait until it finishes"), 409
        JOBS.pop(job_id, None)
    shutil.rmtree(d)
    return jsonify(deleted=job_id)


@app.post("/api/rerun/<job_id>")
def rerun_job(job_id):
    """Start an interrupted (or failed) job again from the song file it saved."""
    if not JOB_ID_RE.match(job_id):
        return jsonify(error="bad job id"), 400
    job = get_job(job_id)
    d = JOBS_DIR / job_id
    if not job:
        return jsonify(error="unknown job"), 404
    if job.get("stage") not in ("interrupted", "error"):
        return jsonify(error="only interrupted or failed songs can be re-run"), 409
    src = _input_file(d)
    if not src:
        return jsonify(error="the original song file is gone; please upload it again"), 410
    for x in d.iterdir():  # clear partial outputs so nothing stale is reused
        if x != src and x.name != "status.json":
            shutil.rmtree(x) if x.is_dir() else x.unlink(missing_ok=True)
    opts = job.get("opts") or {}
    mode = job.get("mode") if job.get("mode") in MODES else "vocals"
    lang = job.get("language") if job.get("language") in LANG_CODES else "auto"
    model_size = job.get("model") if job.get("model") in MODELS else "small"
    quality = job.get("quality") if job.get("quality") in SEP_PRESETS else "fast"
    do_tr = bool(opts.get("transcribe", True)) or mode in ("spoken", "whole")
    music_db = float(opts.get("music_db", -15))
    separate_stems = bool(opts.get("separate", True))
    with JOBS_LOCK:
        JOBS[job_id] = {"id": job_id, "filename": job.get("filename"), "mode": mode, "language": lang,
                        "model": model_size, "quality": quality, "stage": "queued", "progress": 0,
                        "message": "Queued (re-run)", "created": job.get("created") or time.time(),
                        "opts": {"transcribe": do_tr, "music_db": music_db, "separate": separate_stems}}
    threading.Thread(target=run_job, args=(job_id, src, mode, lang, model_size, do_tr, music_db, quality, separate_stems),
                     daemon=True).start()
    return jsonify(job_id=job_id)



# ---------------------------------------------------------------- experimental Reading view (additive; existing modes unchanged)
READING_FILE_RE = re.compile(r"^r_[0-9a-f]{12}(?:_[0-9]{4})?\.(mp3|wav|flac)$")


@app.get("/api/reading/voices")
def api_reading_voices():
    return jsonify(reading.list_voices())


@app.get("/api/reading/<job_id>")
def api_reading_get(job_id):
    job = get_job(job_id)
    if not job:
        return jsonify(error="unknown job"), 404
    if not job.get("segments"):
        return jsonify(error="this song has no lyrics yet; re-run it with 'Write out the lyrics' on"), 409
    try:
        data = reading.load_or_create(JOBS_DIR / job_id, job)
    except Exception as e:
        traceback.print_exc()
        return jsonify(error=f"{type(e).__name__}: {e}"), 500
    return jsonify(data)


@app.post("/api/reading/<job_id>")
def api_reading_save(job_id):
    job = get_job(job_id)
    if not job or job.get("stage") != "done":
        return jsonify(error="unknown job or job still running"), 404
    text = (request.get_json(silent=True) or {}).get("text", "")
    try:
        return jsonify(reading.save_text(JOBS_DIR / job_id, text))
    except ValueError as e:
        return jsonify(error=str(e)), 400
    except Exception as e:
        traceback.print_exc()
        return jsonify(error=f"{type(e).__name__}: {e}"), 500


@app.post("/api/reading/<job_id>/from-lyrics")
def api_reading_rebuild(job_id):
    job = get_job(job_id)
    if not job or job.get("stage") != "done":
        return jsonify(error="unknown job or job still running"), 404
    if not job.get("segments"):
        return jsonify(error="this song has no lyrics yet"), 409
    try:
        return jsonify(reading.rebuild_from_lyrics(JOBS_DIR / job_id, job))
    except Exception as e:
        traceback.print_exc()
        return jsonify(error=f"{type(e).__name__}: {e}"), 500


@app.post("/api/reading/<job_id>/speak")
def api_reading_speak(job_id):
    job = get_job(job_id)
    if not job or job.get("stage") != "done":
        return jsonify(error="unknown job or job still running"), 404
    data = request.get_json(silent=True) or {}
    text = data.get("text")
    if not (text and str(text).strip()):
        rdir = JOBS_DIR / job_id / "reading" / "reading.txt"
        text = rdir.read_text(encoding="utf-8") if rdir.is_file() else ""
        if not text.strip():
            built = reading.load_or_create(JOBS_DIR / job_id, job)
            text = built.get("text") or ""
    voice = data.get("voice") or reading.DEFAULT_VOICE
    try:
        speed = float(data.get("speed", 1.0))
    except (TypeError, ValueError):
        return jsonify(error="speed must be a number"), 400
    try:
        return jsonify(reading.speak(JOBS_DIR / job_id, job, text, voice, speed))
    except ValueError as e:
        return jsonify(error=str(e)), 400
    except RuntimeError as e:
        return jsonify(error=str(e)), 503
    except Exception as e:
        traceback.print_exc()
        return jsonify(error=f"{type(e).__name__}: {e}"), 500


@app.get("/api/reading/<job_id>/file/<name>")
def api_reading_file(job_id, name):
    if not job_id.isalnum() or not READING_FILE_RE.match(name):
        abort(404)
    folder = JOBS_DIR / job_id / "reading"
    if not (folder / name).is_file():
        abort(404)
    resp = send_from_directory(folder, name, as_attachment=request.args.get("download") == "1")
    resp.headers["Cache-Control"] = "no-cache"
    return resp


# ---------------------------------------------------------------- word translation + vocabulary (additive; off unless picked)
def _tr_ok():
    if word_translate is None:
        return jsonify(error="translation module missing"), 503
    return None


@app.get("/api/translate/info")
def api_translate_info():
    return _tr_ok() or jsonify(word_translate.info())


@app.post("/api/translate/<job_id>")
def api_translate(job_id):
    if (r := _tr_ok()):
        return r
    if not job_id.isalnum() or not (JOBS_DIR / job_id).is_dir():
        return jsonify(error="unknown job"), 404
    data = request.get_json(silent=True) or {}
    lang = str(data.get("lang") or "")
    lines = data.get("lines") or []
    if lang not in word_translate.LANGS or not isinstance(lines, list) or len(lines) > 3000:
        return jsonify(error="lang must be en, ar or sv and lines a list of word lists"), 400
    lines = [[str(w) for w in (ln or [])][:200] for ln in lines]
    try:
        return jsonify(word_translate.translate_job(JOBS_DIR / job_id, lang, lines))
    except Exception as e:
        traceback.print_exc()
        return jsonify(state="error", msg=f"{type(e).__name__}: {e}"), 500


@app.post("/api/translate/<job_id>/word")
def api_translate_word(job_id):
    if (r := _tr_ok()):
        return r
    if not job_id.isalnum() or not (JOBS_DIR / job_id).is_dir():
        return jsonify(error="unknown job"), 404
    data = request.get_json(silent=True) or {}
    lang = str(data.get("lang") or "")
    words = [str(w) for w in (data.get("words") or [])][:200]
    try:
        k = int(data.get("k"))
    except (TypeError, ValueError):
        return jsonify(error="k must be a number"), 400
    if lang not in word_translate.LANGS or not words:
        return jsonify(error="bad request"), 400
    try:
        return jsonify(word_translate.details(JOBS_DIR / job_id, lang, words, k))
    except ValueError as e:
        return jsonify(error=str(e)), 400
    except Exception as e:
        traceback.print_exc()
        return jsonify(error=f"{type(e).__name__}: {e}"), 500


@app.get("/api/vocab")
def api_vocab():
    return _tr_ok() or jsonify(items=word_translate.vocab_load())


@app.post("/api/vocab")
def api_vocab_add():
    if (r := _tr_ok()):
        return r
    try:
        return jsonify(word_translate.vocab_add(request.get_json(silent=True) or {}))
    except ValueError as e:
        return jsonify(error=str(e)), 400


@app.delete("/api/vocab/<vid>")
def api_vocab_del(vid):
    if (r := _tr_ok()):
        return r
    if not vid.isalnum():
        abort(404)
    return jsonify(word_translate.vocab_delete(vid))


@app.get("/api/vocab.csv")
def api_vocab_csv():
    if (r := _tr_ok()):
        return r
    from flask import Response
    return Response(word_translate.vocab_csv(), mimetype="text/csv; charset=utf-8",
                    headers={"Content-Disposition": "attachment; filename=vocabulary.csv"})



# ---------------------------------------------------------------- original song at 100% (Normal speed)
_ORIGINAL_LOCK = threading.Lock()


def _extract_original_mp3(src, dest):
    """Audio-only 320 kbps copy of the upload; no limiter, so the song is unchanged."""
    r = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(src), "-vn", *MP3_ARGS, str(dest)],
                       capture_output=True)
    if r.returncode != 0 or not dest.is_file() or dest.stat().st_size < 64:
        dest.unlink(missing_ok=True)
        raise RuntimeError("could not encode the original song: " + r.stderr.decode(errors="ignore")[-400:])


def _mix_stems_mp3(voc, inst, dest):
    """Sum the vocal and instrumental stems at 100% (no voice-forward boost)."""
    r = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(voc), "-i", str(inst),
         "-filter_complex", "[0:a][1:a]amix=inputs=2:normalize=0:duration=longest",
         *MP3_ARGS, str(dest)],
        capture_output=True)
    if r.returncode != 0 or not dest.is_file() or dest.stat().st_size < 64:
        dest.unlink(missing_ok=True)
        raise RuntimeError("could not mix the stems: " + r.stderr.decode(errors="ignore")[-400:])


def ensure_original(job_id):
    """A playable file of the full original song at 100%, for ▶ Normal speed.

    Preference: the uploaded original (input.mp3 as-is; other formats transcoded once
    to original.mp3); else mix.mp3 / mix.wav; else a one-time sum of the vocal and
    instrumental stems cached as original_mix.mp3. Never falls back to vocals only.
    """
    outdir = JOBS_DIR / job_id
    if not job_id.isalnum() or not outdir.is_dir():
        raise FileNotFoundError("unknown job")
    with _ORIGINAL_LOCK:
        src = _input_file(outdir)
        if src and src.is_file():
            if src.suffix.lower() == ".mp3":
                return {"file": src.name, "what": "original song", "source": "upload"}
            dest = outdir / "original.mp3"
            if not dest.is_file():
                _extract_original_mp3(src, dest)
            return {"file": "original.mp3", "what": "original song", "source": "upload"}
        if (outdir / "mix.mp3").is_file():
            return {"file": "mix.mp3", "what": "original song", "source": "mix"}
        if (outdir / "mix.wav").is_file():
            to_mp3(outdir / "mix.wav", outdir / "mix.mp3")
            if (outdir / "mix.mp3").is_file():
                return {"file": "mix.mp3", "what": "original song", "source": "mix"}
        if (outdir / "original_mix.mp3").is_file():
            return {"file": "original_mix.mp3", "what": "original song", "source": "stems"}
        voc = outdir / "vocals.wav" if (outdir / "vocals.wav").is_file() else outdir / "vocals.mp3"
        inst = outdir / "instrumental.wav" if (outdir / "instrumental.wav").is_file() else outdir / "instrumental.mp3"
        if voc.is_file() and inst.is_file():
            _mix_stems_mp3(voc, inst, outdir / "original_mix.mp3")
            return {"file": "original_mix.mp3", "what": "original song", "source": "stems"}
        raise FileNotFoundError("no original song or stems to mix")


@app.get("/api/original/<job_id>")
def api_original(job_id):
    job = get_job(job_id)
    if not job:
        return jsonify(error="unknown job"), 404
    try:
        return jsonify(ensure_original(job_id))
    except FileNotFoundError as e:
        return jsonify(error=str(e)), 404
    except RuntimeError as e:
        return jsonify(error=str(e)), 500


@app.get("/api/file/<job_id>/<name>")
def get_file(job_id, name):
    if not job_id.isalnum():
        abort(404)
    allowed = name in FILES or bool(RENDER_RE.match(name))
    if not allowed and INPUT_AUDIO_RE.match(name):
        src = _input_file(JOBS_DIR / job_id)
        allowed = bool(src and src.name == name)
    if not allowed:
        abort(404)
    resp = send_from_directory(JOBS_DIR / job_id, name, as_attachment=request.args.get("download") == "1")
    resp.headers["Cache-Control"] = "no-cache"  # always revalidate (ETag), so a re-made file is never stale
    return resp


if __name__ == "__main__":
    if not shutil.which("ffmpeg"):
        print("WARNING: ffmpeg not found on PATH. Install it (see README) or uploads will fail.", file=sys.stderr)
    b, wd = whisper_backend()
    print(f"\n  Vocal & Lyrics Extractor running at  http://127.0.0.1:{PORT}"
          f"\n  Separation: {DEVICE_LABELS[device()]}   Lyrics: {b} on {wd}"
          f"\n  Slow-down: {vocal_tools.stretcher_info()[1]}   Intonation: {vocal_tools.intonation_info()[1]}"
          f"\n  Models: {'inside this folder (models/)' if offline_env.LOCAL else 'usual caches (~/.cache)'}"
          f"{'   OFFLINE MODE: nothing is downloaded' if offline_env.OFFLINE else ''}"
          f"\n  (Ctrl+C to stop)\n")
    if not shutil.which("rubberband"):
        print("  TIP: for the best slow-down quality install Rubber Band:  brew install rubberband"
              "  (Linux: sudo apt install rubberband-cli)\n", file=sys.stderr)
    app.run(host=HOST, port=PORT, debug=False, threaded=True)
