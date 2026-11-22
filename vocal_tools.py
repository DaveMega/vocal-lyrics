"""Premium vocal tools for language learning.

1. High-quality slow-down (pitch unchanged): Rubber Band R3 ("finer" engine) with
   --centre-focus so left and right stay phase-locked (without it the stereo image smears
   and the voice sounds hollow / watery), falling back to Rubber Band R2, then WSOLA
   (audiotsm) on the mid channel only.  ffmpeg atempo is never used.
2. Word-separated slow and Spoken / Reading (v2): the vocal is cut ONLY where the energy
   really dips between words (never inside a word, never through a held note), each phrase
   chunk gets one smooth time-varying Rubber Band stretch, chunks are joined with 30 ms
   equal-power crossfades over low-level room tone (no digital silence).  Spoken / Reading
   additionally shortens long held notes (never more than 1.5x faster than sung).
   Optional speech-like intonation (Praat PSOLA / WORLD) is off by default.
"""
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import soundfile as sf

VOWELS = set("aeiouyàáâãäåæèéêëìíîïòóôõöøùúûüýÿœAEIOUYÀÁÂÃÄÅÆÈÉÊËÌÍÎÏÒÓÔÕÖØÙÚÛÜÝŸŒ")
SONORANTS = set("lmnrwj")
PHRASE_PUNCT = ".!?;:…"
COMMA_PUNCT = ",—–"


# ---------------------------------------------------------------- engines
_RB_CAPS = None


def _rb_caps():
    """(has R3 --fine, has --centre-focus) for the installed rubberband CLI (cached)."""
    global _RB_CAPS
    if _RB_CAPS is None:
        try:
            r = subprocess.run(["rubberband", "--full-help"], capture_output=True, text=True)
            h = r.stdout + r.stderr
        except Exception:
            h = ""
        _RB_CAPS = ("--fine" in h, "--centre-focus" in h)
    return _RB_CAPS


def stretcher_info():
    rb = shutil.which("rubberband")
    if rb:
        fine, centre = _rb_caps()
        cf = ", centre-focus" if centre else ", mid channel"
        if fine:
            return "rubberband-r3", "Rubber Band R3 (finer" + cf + ")"
        return "rubberband-r2", "Rubber Band R2" + (" (centre-focus)" if centre else " (mid channel)")
    try:
        import audiotsm  # noqa: F401
        return "wsola", "WSOLA (audiotsm, mid channel) - install rubberband for best quality"
    except ImportError:
        return None, "none (pip install audiotsm, or install rubberband)"


def intonation_info():
    try:
        import parselmouth  # noqa: F401
        return "psola", "Praat PSOLA (parselmouth)"
    except ImportError:
        pass
    try:
        import pyworld  # noqa: F401
        return "world", "WORLD vocoder (pyworld)"
    except ImportError:
        return None, "unavailable (pip install praat-parselmouth)"


# ---------------------------------------------------------------- time map application
def _clean_anchors(anchors, sr):
    """Monotonic integer-frame anchors, each step >= 1 frame in source and target."""
    out = []
    for s, d in anchors:
        fs, fd = int(round(s * sr)), int(round(d * sr))
        if out and (fs <= out[-1][0] or fd <= out[-1][1]):
            continue
        out.append((fs, fd))
    return out


def apply_timemap(audio, sr, anchors):
    """audio: (n, ch) float32.  anchors: [(src_sec, dst_sec), ...] from (0,0) to (T, T')."""
    engine, _ = stretcher_info()
    fr = _clean_anchors(anchors, sr)
    n, ch = audio.shape
    if fr[-1][0] != n:
        # extend last anchor to end of audio keeping the last ratio
        ls, ld = fr[-1]
        fr.append((n, ld + (n - ls)))
    target_len = fr[-1][1]
    if engine and engine.startswith("rubberband"):
        fine, centre = _rb_caps()
        # Without --centre-focus, L and R are stretched independently and drift out of phase
        # (measured: L/R correlation 0.94 -> 0.14-0.65).  Old CLIs: stretch the mid channel only.
        x = audio if (centre or ch == 1) else audio.mean(1, keepdims=True)
        with tempfile.TemporaryDirectory() as td:
            src, dst, tm = os.path.join(td, "in.wav"), os.path.join(td, "out.wav"), os.path.join(td, "map.txt")
            sf.write(src, x, sr, subtype="FLOAT")
            with open(tm, "w") as f:
                for a, b in fr[1:-1]:
                    f.write(f"{a} {b}\n")
            cmd = ["rubberband", "-q", "-D", f"{target_len / sr:.6f}", "-M", tm, src, dst]
            opts = ["--fine"] if engine == "rubberband-r3" else ["--crisp", "6"]
            if centre and ch > 1:
                opts.append("--centre-focus")
            cmd[1:1] = opts
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode == 0 and os.path.exists(dst):
                y, _ = sf.read(dst, dtype="float32", always_2d=True)
                if y.shape[1] != ch:
                    y = np.repeat(y[:, :1], ch, axis=1)
                return _fit(y, target_len)
            print(f"[stretch] rubberband failed: {r.stderr[-300:]}; using WSOLA", file=sys.stderr)
    # WSOLA on the mid channel only (per-channel WSOLA decorrelates L/R: measured 0.94 -> 0.10)
    mid = audio.mean(1, keepdims=True)
    y = _fit(_piecewise_wsola(mid, sr, fr), target_len)
    return np.repeat(y, ch, axis=1)


def stretch_uniform(audio, sr, speed):
    """Whole-file stretch at one constant speed (Slow whole song): Rubber Band --time 1/speed
    over the entire file in one pass (no chunks, so no seams).  Sync measured on a click track:
    <= 8 ms drift over 60 s at 75 % and 50 %."""
    n, ch = audio.shape
    target = int(round(n / speed))
    engine, _ = stretcher_info()
    if engine and engine.startswith("rubberband"):
        fine, centre = _rb_caps()
        x = audio if (centre or ch == 1) else audio.mean(1, keepdims=True)
        with tempfile.TemporaryDirectory() as td:
            src, dst = os.path.join(td, "in.wav"), os.path.join(td, "out.wav")
            sf.write(src, x, sr, subtype="FLOAT")  # float: no clipping or re-quantising before the stretch
            opts = ["--fine"] if engine == "rubberband-r3" else ["--crisp", "6"]
            if centre and ch > 1:
                opts.append("--centre-focus")
            r = subprocess.run(["rubberband", "-q", *opts, "--time", f"{1.0 / speed:.6f}", src, dst],
                               capture_output=True, text=True)
            if r.returncode == 0 and os.path.exists(dst):
                y, _ = sf.read(dst, dtype="float32", always_2d=True)
                if y.shape[1] != ch:
                    y = np.repeat(y[:, :1], ch, axis=1)
                return _fit(y, target)
            print(f"[stretch] rubberband failed: {r.stderr[-300:]}; using WSOLA", file=sys.stderr)
    T = n / sr
    return apply_timemap(audio, sr, [(0.0, 0.0), (T, T / speed)])


def _fit(y, n):
    if len(y) > n:
        return y[:n]
    if len(y) < n:
        return np.vstack([y, np.zeros((n - len(y), y.shape[1]), np.float32)])
    return y


def _piecewise_wsola(audio, sr, fr):
    """Fallback: stretch each anchor segment with WSOLA (tiny segments: resample) and join
    with 5 ms crossfades.  Every anchor is honoured, so lyric timing stays exact."""
    from audiotsm import wsola
    from audiotsm.io.array import ArrayReader, ArrayWriter
    ch = audio.shape[1]
    out = np.zeros((fr[-1][1] + sr, ch), np.float32)
    xf = int(0.005 * sr)
    for (s0, d0), (s1, d1) in zip(fr[:-1], fr[1:]):
        lead = min(xf, s0, d0)
        seg = audio[s0 - lead:s1]
        want = d1 - d0 + lead
        if len(seg) == 0 or want <= 0:
            continue
        if len(seg) == want:
            y = seg.copy()
        elif len(seg) >= int(0.06 * sr):
            reader, writer = ArrayReader(seg.T.copy()), ArrayWriter(ch)
            wsola(ch, speed=len(seg) / want).run(reader, writer)
            y = _fit(writer.data.T.astype(np.float32), want)
        else:  # very short piece (mostly gaps that get silenced): plain resample
            idx = np.linspace(0, len(seg) - 1, want)
            y = np.stack([np.interp(idx, np.arange(len(seg)), seg[:, c]) for c in range(ch)], 1).astype(np.float32)
        start = d0 - lead
        k = min(lead, len(y))
        if k > 0:
            ramp = np.linspace(0, 1, k, dtype=np.float32)[:, None]
            y[:k] *= ramp
            out[start:start + k] *= (1 - ramp)
        y = y[:max(0, len(out) - start)]
        out[start:start + len(y)] += y
    return out[:fr[-1][1]]


# ---------------------------------------------------------------- helpers
def _gate(y, sr, gaps, fade=0.012):
    """Silence the given output intervals with raised-cosine fades (no clicks)."""
    env = np.ones(len(y), np.float32)
    f = int(fade * sr)
    for a, b in gaps:
        ia, ib = int(a * sr), int(b * sr)
        if ib - ia < 2 * f + 2:
            continue
        env[ia + f:ib - f] = 0
        env[ia:ia + f] = np.minimum(env[ia:ia + f], 0.5 * (1 + np.cos(np.linspace(0, np.pi, f))))
        env[ib - f:ib] = np.minimum(env[ib - f:ib], 0.5 * (1 - np.cos(np.linspace(0, np.pi, f))))
    return y * env[:, None]


def map_segments(segments, anchors):
    """Re-time segments/words through the piecewise-linear time map."""
    src = np.array([a for a, _ in anchors]); dst = np.array([b for _, b in anchors])
    m = lambda t: round(float(np.interp(t, src, dst)), 3)
    out = []
    for seg in segments:
        words = [{"s": m(w["s"]), "e": m(w["e"]), "w": w["w"]} for w in seg.get("words", [])]
        out.append({"start": words[0]["s"] if words else m(seg["start"]),
                    "end": words[-1]["e"] if words else m(seg["end"]), "text": seg["text"], "words": words})
    return out


def _finish(y):
    y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
    peak = float(np.abs(y).max()) if len(y) else 0.0
    if peak > 0.98:
        y = y * (0.98 / peak)
    return y.astype(np.float32)


# ---------------------------------------------------------------- 1. uniform slow-down
def slow_down(audio, sr, segments, speed):
    T = len(audio) / sr
    anchors = [(0.0, 0.0), (T, T / speed)]
    y = apply_timemap(audio, sr, anchors) if abs(speed - 1) > 1e-3 else audio.copy()
    return _finish(y), map_segments(segments, anchors)


# ---------------------------------------------------------------- 2. spoken / reading
def _word_regions(w, ws, we):
    """Split [ws, we] into consonant / vowel regions: [(a, b, is_vowel)]."""
    chars = w.get("chars")
    regions = []
    if chars:
        starts = [max(ws, min(we, c["s"])) for c in chars]
        bounds = [ws] + starts[1:] + [we]
        # CTC marks a short peak at each letter's start, so a held note is usually credited to
        # the letter it began on.  Vowels are sustains; so are sonorants (l m n r, e.g. French
        # nasal "on") when they are held longer than 120 ms.
        kinds = [c["c"] in VOWELS or (c["c"].lower() in SONORANTS and bounds[k + 1] - bounds[k] > 0.12)
                 for k, c in enumerate(chars)]
        for k in range(len(chars)):
            a, b = bounds[k], bounds[k + 1]
            if b > a:
                regions.append([a, b, kinds[k]])
    else:  # Whisper-only timing: onset consonant / vowel nucleus / coda heuristic
        d = we - ws
        on, co = min(0.12, 0.35 * d), min(0.08, 0.15 * d)
        regions = [[ws, ws + on, False], [ws + on, we - co, True], [we - co, we, False]]
    merged = []
    for r in regions:  # merge neighbours of the same kind
        if merged and merged[-1][2] == r[2]:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    return [tuple(r) for r in merged if r[1] - r[0] > 0.002]


def _speech_target(times, lf0, voiced, word_spans, line_spans):
    """Speech-like log-F0 contour: per-line declination around the line median, words pulled
    toward it, and only a little of the sung micro-melody kept."""
    tgt = lf0.copy()
    for la, lb in line_spans:
        m = voiced & (times >= la) & (times <= lb)
        if m.sum() < 3:
            continue
        med = np.median(lf0[m])
        st = np.log(2) / 12
        decl = med + st * (1.5 - 3.0 * (times - la) / max(lb - la, 1e-3))  # +1.5 -> -1.5 semitones
        for wa, wb in word_spans:
            wm = m & (times >= wa) & (times <= wb)
            if wm.sum() < 2:
                continue
            wmean = lf0[wm].mean()
            pos = (times[wm] - wa) / max(wb - wa, 1e-3)
            word_level = decl[wm] + 0.35 * (wmean - decl[wm])
            micro = 0.2 * (lf0[wm] - wmean)
            tgt[wm] = word_level + micro - st * 0.8 * pos  # gentle fall within each word
        rest = m & (tgt == lf0)
        tgt[rest] = decl[rest]
    return tgt


def speechify_intonation(y, sr, amount, word_spans, line_spans):
    """Blend the sung F0 toward a speech-like contour by `amount` (0..1). Mono in/out."""
    if amount <= 0:
        return y, "off"
    engine, label = intonation_info()
    if engine == "psola":
        import parselmouth
        from parselmouth.praat import call
        snd = parselmouth.Sound(y.astype(np.float64), sampling_frequency=sr)
        manip = call(snd, "To Manipulation", 0.01, 70, 1000)
        pt = call(manip, "Extract pitch tier")
        n = int(call(pt, "Get number of points"))
        if n < 3:
            return y, label + " (no pitch found)"
        times = np.array([call(pt, "Get time from index", i + 1) for i in range(n)])
        f0 = np.array([call(pt, "Get value at index", i + 1) for i in range(n)])
        lf0 = np.log(f0)
        tgt = _speech_target(times, lf0, np.ones(n, bool), word_spans, line_spans)
        new = np.exp(lf0 + amount * (tgt - lf0))
        call(pt, "Remove points between", 0, snd.duration + 1)
        for t, v in zip(times, new):
            call(pt, "Add point", float(t), float(v))
        call([manip, pt], "Replace pitch tier")
        out = call(manip, "Get resynthesis (overlap-add)")
        z = out.values[0].astype(np.float32)
        return _fit(z[:, None], len(y))[:, 0], label
    if engine == "world":
        import pyworld as pw
        x = y.astype(np.float64)
        f0, t = pw.harvest(x, sr, f0_floor=70, f0_ceil=1000, frame_period=5.0)
        sp = pw.cheaptrick(x, f0, t, sr)
        ap = pw.d4c(x, f0, t, sr)
        voiced = f0 > 0
        lf0 = np.log(np.where(voiced, f0, 1.0))
        tgt = _speech_target(t, lf0, voiced, word_spans, line_spans)
        nf0 = np.where(voiced, np.exp(lf0 + amount * (tgt - lf0)), 0.0)
        z = pw.synthesize(nf0, sp, ap, sr, frame_period=5.0).astype(np.float32)
        return _fit(z[:, None], len(y))[:, 0], label
    return y, label


# ---------------------------------------------------------------- 2. word-separated / spoken (v2)
def _env_db(m, sr, hop=0.005, win=0.02):
    h, w = int(hop * sr), int(win * sr)
    n = max(1, (len(m) - w) // h)
    idx = np.arange(n)[:, None] * h + np.arange(0, w, 4)[None, :]
    e = np.sqrt(np.mean(m[np.minimum(idx, len(m) - 1)] ** 2, axis=1) + 1e-12)
    return 20 * np.log10(e), hop


def _room_tone(m, sr, n, level_db, seed=0):
    """Low-level noise with the spectrum of the stem's quietest moments (avoids 'dead air')."""
    f = int(0.05 * sr)
    if n <= 0:
        return np.zeros(0, np.float32)
    fr = m[:max(f, len(m) // f * f)].reshape(-1, f) if len(m) >= f else np.zeros((1, f), np.float32)
    q = fr[np.argsort((fr ** 2).mean(1))[:max(3, len(fr) // 10)]]
    mag = np.abs(np.fft.rfft(q * np.hanning(f), axis=1)).mean(0) + 1e-9
    noise = np.random.default_rng(seed).standard_normal(n)
    N = np.fft.rfft(noise)
    k = np.interp(np.linspace(0, 1, len(N)), np.linspace(0, 1, len(mag)), mag)
    y = np.fft.irfft(N * k, n)
    y /= (np.sqrt(np.mean(y ** 2)) + 1e-12)
    return (y * 10 ** (level_db / 20)).astype(np.float32)


def plan_phrases(m, sr, segments, dip_db=12.0):
    """Find cut points at real energy dips.  Returns (words, chunks [(a, b)], gap kinds, stats)."""
    total = len(m) / sr
    # pre-emphasised envelope so quiet fricatives (f, s, ch) don't look like silence
    E, hop = _env_db(np.append(m[:1], m[1:] - 0.9 * m[:-1]), sr)
    peak = np.percentile(E, 99)
    floor = peak - 40
    fi = lambda t: int(np.clip(round(t / hop), 0, len(E) - 1))

    def lowest(a, b):
        a, b = fi(a), max(fi(a) + 1, fi(b))
        k = a + int(np.argmin(E[a:b]))
        return k * hop + 0.01, E[k]

    def release(t, limit):  # first quiet 30 ms after t (the held note has died away)
        a, b = fi(t), fi(limit)
        for k in range(a, b - 6):
            if E[k:k + 6].max() < floor:
                return k * hop + 0.01
        return lowest(t, limit)[0] if limit > t + 0.01 else t

    def attack(t, limit):  # last quiet 30 ms before t
        a, b = fi(limit), fi(t)
        for k in range(b, a + 6, -1):
            if E[k - 6:k].max() < floor:
                return k * hop
        return lowest(limit, t)[0] if t > limit + 0.01 else t

    words = []
    for s in segments:
        ws = [w for w in s.get("words", []) if w["e"] - w["s"] >= 0.02]
        for k, w in enumerate(ws):
            words.append(dict(w, line_end=(k == len(ws) - 1)))
    words.sort(key=lambda w: w["s"])
    stats = {"splits": 0, "legato": 0, "breaks": 0}
    if not words:
        return words, [], [], stats
    end_kind = lambda w: "pause" if (w["line_end"] or (w["w"].strip()[-1:] in PHRASE_PUNCT)) else (
        "comma" if w["w"].strip()[-1:] in COMMA_PUNCT else "gap")
    cuts = [(attack(words[0]["s"], max(0.0, words[0]["s"] - 0.5)), "in")]
    for a, b in zip(words, words[1:]):
        hard = end_kind(a) == "pause"
        if b["s"] - a["e"] > 0.45:  # rest / instrumental break: cut after a, before b, drop the middle
            ta = release(a["e"], min(a["e"] + 1.5, b["s"] - 0.05))
            tb = attack(b["s"], max(ta + 0.02, b["s"] - 0.5))
            cuts += [(ta, "out", "pause" if hard else "comma"), (tb, "in")]
            stats["breaks"] += 1
            continue
        lo, hi = max(a["s"] + 0.04, a["e"] - 0.03), min(b["e"] - 0.04, b["s"] + 0.01)
        if hi <= lo:
            stats["legato"] += 1
            continue
        t, e = lowest(lo, hi)
        pk = min(E[fi(a["s"]):fi(a["e"]) + 1].max(), E[fi(b["s"]):fi(b["e"]) + 1].max())
        if pk - e >= dip_db or e < floor or (hard and pk - e >= dip_db / 2):
            cuts.append((t, "split", end_kind(a)))
            stats["splits"] += 1
        else:
            stats["legato"] += 1  # sung legato: keep the connection, never cut through sound
    cuts.append((release(words[-1]["e"], min(total, words[-1]["e"] + 1.5)), "out", "pause"))
    chunks, kinds, cur = [], [], None
    for c in cuts:
        if c[1] == "in":
            cur = c[0]
            continue
        if cur is not None and c[0] > cur + 0.03:
            chunks.append((cur, c[0]))
            kinds.append(c[2])
        cur = c[0] if c[1] == "split" else None
    return words, chunks, kinds, stats


def phrase_render(vocals, sr, segments, speed=0.75, gap_ms=120, pause_ms=500, shorten_holds=True,
                  sustain_ms=220, keep_excess=0.35, max_speedup=1.5, xfade_ms=30, intonation=0.0, bed=None,
                  bed_db=-20.0):
    """Word-separated slow (shorten_holds=False) or Spoken / Reading v2 (True).
    vocals: (n, ch) float32.  Returns (audio (n, 2), segments, info)."""
    C = vocals.shape[1]
    m = vocals.mean(1)
    total = len(m) / sr
    words, chunks, kinds, stats = plan_phrases(m, sr, segments)
    if not chunks:
        y, segs = slow_down(vocals, sr, segments, speed)
        return y, segs, {"note": "no word timings; plain slow-down"}
    hop = 0.005
    g = np.arange(0, total + hop, hop)
    ratio = np.full(len(g), 1.0 / speed)
    if shorten_holds:  # long sung vowels toward spoken length, never > max_speedup faster than sung
        cap = sustain_ms / 1000.0
        for w in words:
            for ra, rb, vow in _word_regions(w, w["s"], w["e"]):
                d = rb - ra
                if vow and d > cap:
                    t = max(d / max_speedup, (cap + keep_excess * (d - cap)) / speed)
                    ratio[(g >= ra) & (g < rb)] = t / d
        k = int(0.04 / hop)
        ker = np.hanning(2 * k + 1); ker /= ker.sum()
        ratio = np.convolve(np.pad(ratio, k, mode="edge"), ker, mode="valid")[:len(g)]
    gp = {"gap": gap_ms, "comma": (gap_ms + pause_ms) / 2, "pause": pause_ms}
    xf = int(xfade_ms / 1000 * sr)
    Eq = 20 * np.log10(np.sqrt(np.mean(m[:len(m) // 2205 * 2205].reshape(-1, 2205) ** 2, axis=1)) + 1e-9)
    tone_db = float(np.clip(np.percentile(Eq, 5), -70, -60))
    est = int((sum(b - a for a, b in chunks) * max(1.0 / speed, 1.0) * 1.1 +
               len(chunks) * pause_ms / 1000 * 1.5 + 1.0) * sr)
    out = np.zeros((est, C), np.float32)
    ramp = np.sin(np.linspace(0, np.pi / 2, xf)).astype(np.float32)[:, None]  # equal-power
    tone = lambda n, seed: np.repeat(_room_tone(m, sr, n, tone_db, seed)[:, None], C, axis=1)
    cur = int(0.25 * sr)
    out[:cur] = tone(cur, 1)
    wmap = {}
    for ci, ((a, b), kind) in enumerate(zip(chunks, kinds)):
        st = np.unique(np.concatenate([[a], g[(g > a) & (g < b)][::4], [b]]))
        rr = np.interp(st, g, ratio)
        dt = np.concatenate([[0.0], np.cumsum(np.diff(st) * (rr[1:] + rr[:-1]) / 2)])
        ia, ib = int(round(a * sr)), int(round(b * sr))
        y = apply_timemap(vocals[ia:ib], sr, list(zip(st - a, dt)))
        if len(y) <= 2 * xf:
            continue
        y = y.copy()
        y[:xf] *= ramp
        y[-xf:] *= ramp[::-1]
        s0 = max(0, cur - xf)
        if s0 + len(y) + 2 * sr > len(out):
            out = np.vstack([out, np.zeros((len(y) + 4 * sr, C), np.float32)])
        out[s0:cur] *= ramp[::-1][:cur - s0]
        out[s0:s0 + len(y)] += y
        for wi, w in enumerate(words):
            if a <= (w["s"] + w["e"]) / 2 < b:
                wmap[wi] = (s0 / sr + float(np.interp(max(w["s"], a), st, dt)),
                            s0 / sr + float(np.interp(min(w["e"], b), st, dt)))
        end = s0 + len(y)
        gl = int(gp[kind] / 1000 / max(speed, 0.5) ** 0.5 * sr)
        t = tone(gl + xf, ci + 2)
        t[:xf] *= ramp
        out[end - xf:end + gl] += t
        cur = end + gl
    out = out[:cur + int(0.3 * sr)]
    # lyric timing: words in source order, mapped into the output
    new_segs = []
    for s in segments:
        ws = []
        for w in s.get("words", []):
            k = next((i for i, x in enumerate(words) if x["s"] == w["s"] and x["w"] == w["w"]), None)
            if k is not None and k in wmap:
                ws.append({"w": w["w"], "s": round(wmap[k][0], 3), "e": round(max(wmap[k][1], wmap[k][0] + 0.02), 3)})
        if ws:
            new_segs.append({"text": s["text"], "start": ws[0]["s"], "end": ws[-1]["e"], "words": ws})
    info = dict(stats, chunks=len(chunks), room_tone_db=round(tone_db, 1))
    if intonation > 0 and shorten_holds:
        mono, label = speechify_intonation(out.mean(1), sr, intonation,
                                           [(w["s"], w["e"]) for s in new_segs for w in s["words"]],
                                           [(s["start"], s["end"]) for s in new_segs])
        out = np.repeat(mono[:, None], C, axis=1)
        info["intonation_engine"] = label
    else:
        info["intonation_engine"] = "off"
    if bed is not None:
        bt = len(bed) / sr
        bb = apply_timemap(bed, sr, [(0.0, 0.0), (bt, len(out) / sr)])
        out = out + _fit(bb, len(out))[:, :C] * (10 ** (bed_db / 20))
    if C == 1:
        out = np.repeat(out, 2, axis=1)
    return _finish(out), new_segs, info


def spoken_reading(vocals, sr, segments, speed=0.75, gap_ms=120, pause_ms=500, intonation=0.0, bed=None):
    return phrase_render(vocals, sr, segments, speed, gap_ms, pause_ms, True, intonation=intonation, bed=bed)


def word_separated(vocals, sr, segments, speed=0.75, gap_ms=120, pause_ms=500):
    return phrase_render(vocals, sr, segments, speed, gap_ms, pause_ms, False)
