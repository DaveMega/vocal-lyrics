"""'Read, then sung': for every lyric line, a natural neural voice reads the line aloud, then the
singer's own line follows, slowed (pitch unchanged).  Sung material can't sound like reading;
this gives the real spoken rhythm and the real sung version side by side.

Voices: Microsoft Edge neural voices via the free `edge-tts` package (no key, needs internet;
only the lyric text is sent, never audio).  Lines are cached per job, so re-renders are offline.
Voice-cloned reading (XTTS-v2 in the singer's timbre) was prototyped but is not built in (see README).

Offline: engine="piper" reads with the local Piper voice instead (offline_voice.py).  With the default
'Auto' choice app.py tries the online voice first (cached lines work offline) and switches to Piper
only when a line would need the network (VoiceOffline)."""
import asyncio
import hashlib
import os
import subprocess

import numpy as np

import offline_env
import vocal_tools as vt


class VoiceOffline(RuntimeError):
    """The online voice is needed for a line that is not cached, and there is no connection."""


def need_online(todo):
    """Raise VoiceOffline at once (no network attempt) in offline mode when lines are missing."""
    if todo and offline_env.OFFLINE:
        raise VoiceOffline("offline mode: the online voice (edge-tts) has not read these lines before")

VOICES = {  # (male, female)
    "fr": ("fr-FR-HenriNeural", "fr-FR-DeniseNeural"),
    "en": ("en-GB-RyanNeural", "en-GB-SoniaNeural"),
    "it": ("it-IT-DiegoNeural", "it-IT-ElsaNeural"),
    "es": ("es-ES-AlvaroNeural", "es-ES-ElviraNeural"),
    "sv": ("sv-SE-MattiasNeural", "sv-SE-SofieNeural"),
    "de": ("de-DE-ConradNeural", "de-DE-KatjaNeural"),
    "pt": ("pt-PT-DuarteNeural", "pt-PT-RaquelNeural"),
}


def available():
    try:
        import edge_tts  # noqa: F401
        return True
    except ImportError:
        return False


def split_lines(segments, max_gap=0.35):
    """Lyric lines -> short readable lines (split at punctuation or a pause)."""
    out = []
    for s in segments:
        ws = s.get("words") or []
        cur = []
        for i, w in enumerate(ws):
            cur.append(w)
            last = i == len(ws) - 1
            gap = 0 if last else ws[i + 1]["s"] - w["e"]
            if last or (len(cur) >= 3 and (w["w"].strip().endswith((",", ".", "!", "?", ";")) or gap > max_gap)):
                txt = "".join(x["w"] for x in cur).strip(" ,")
                if txt and not any(c.isalnum() for c in txt):
                    # punctuation-only piece (e.g. a lone "!" token): the voice service returns no
                    # audio for it, so it joins the previous line
                    if out and out[-1]["words"] and out[-1]["words"][-1] in ws:
                        out[-1]["words"] += cur; out[-1]["text"] += txt; out[-1]["e"] = cur[-1]["e"]
                    cur = []
                    continue
                if txt:
                    out.append({"text": txt, "s": cur[0]["s"], "e": cur[-1]["e"], "words": list(cur)})
                cur = []
    return out


def _decode(path, sr):
    x = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(sr),
                        "-f", "f32le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(x, np.float32).copy()


BASE_RATE = "-10%"   # the reading voice's normal pace (what 100 % means for the reading)
MIN_RATE = -50       # slowest prosody rate the voice service honours: -60 % ... -100 % give exactly the
                     # same audio as -50 % (measured 2026-11-21, fr-FR-HenriNeural: 7.37 s for all of them)
SLOW_RATES = (-20, -30, -40, -50)  # native rates tried for "Natural slow voice" (a few steps, so caching works)


def synth_lines(lines, voice, cache_dir, rate=BASE_RATE):
    """Returns list of mp3 paths (cached by voice+rate+text; non-default rates also carry the
    rate in the file name, e.g. tts_m50_<hash>.mp3, so old caches are never mixed up)."""
    import edge_tts
    paths, todo = [], []
    tag = "" if rate == BASE_RATE else "m%d_" % abs(int(rate.rstrip("%"))) if rate.startswith("-") else "p%d_" % int(rate.strip("+%"))
    for ln in lines:
        h = hashlib.sha1(f"{voice}|{rate}|{ln['text']}".encode()).hexdigest()[:12]
        p = os.path.join(cache_dir, f"tts_{tag}{h}.mp3")
        paths.append(p)
        if not os.path.isfile(p) or os.path.getsize(p) < 500:
            todo.append((ln["text"], p))
    need_online(todo)

    async def run():
        for text, p in todo:
            for attempt in range(3):  # the free service occasionally drops one request (NoAudioReceived)
                try:
                    await edge_tts.Communicate(text, voice, rate=rate).save(p)
                    break
                except Exception:
                    if attempt == 2:
                        raise
                    await asyncio.sleep(1.5 * (attempt + 1))
    if todo:
        asyncio.run(run())
    return paths


def _active_rms(y, sr):
    f = int(0.02 * sr); n = len(y) // f
    if n == 0:
        return 1e-9
    r = np.sqrt((y[:n * f].reshape(n, f) ** 2).mean(1)); r = r[r > r.max() * 0.1]
    return float(np.sqrt((r ** 2).mean())) + 1e-9


def _trim(y, sr):
    e = np.convolve(y ** 2, np.ones(441) / 441, "same")
    idx = np.where(e > e.max() * 10 ** (-4.5))[0]
    return y[max(0, idx[0] - 441):idx[-1] + int(0.05 * sr)] if len(idx) else y


def _fade(y, sr, ms):
    k = min(int(ms / 1000 * sr), len(y) // 2)
    r = np.sin(np.linspace(0, np.pi / 2, k)).astype(np.float32)[:, None]
    y = y.copy(); y[:k] *= r; y[-k:] *= r[::-1]
    return y


def native_rate_for(speed):
    """Natural slow voice: the native prosody rate (percent) to request for a reading pace of `speed`
    x the normal reading voice (-10 %).  The slowest step that is still not slower than the target,
    so whatever remains is a light stretch (never a speed-up).  None = nothing to gain (keep -10 %)."""
    base = 1 + int(BASE_RATE.rstrip("%")) / 100          # 0.9
    want = base * speed                                    # pace vs the voice's default
    best = None
    for r in SLOW_RATES:
        if 1 + r / 100 >= want - 1e-6:
            best = r
    return best


def speech_stretch(y, sr, factor):
    """Lengthen one clean spoken line (mono float32) by `factor` (> 1), pitch unchanged.
    For a single clean voice, pitch-synchronous overlap-add (Praat PSOLA) sounds far more natural
    than a phase vocoder: measured UTMOS on the French test line, voice at -50 % then stretched to
    40 % / 30 % / 25 %: Praat PSOLA 2.80 / 2.33 / 2.19, Rubber Band R3 1.84 / 1.58 / 1.44.
    (Rubber Band stays for songs and music, where PSOLA would fail.)  Returns (audio, method)."""
    try:
        import parselmouth
        from parselmouth.praat import call
        snd = parselmouth.Sound(y.astype(np.float64), sr)
        # Praat caps one pass at 3x: longer factors are done in two equal passes
        steps = [float(factor)] if factor <= 2.9 else [float(np.sqrt(factor))] * 2
        for f in steps:
            snd = call(snd, "Lengthen (overlap-add)", 60, 500, f)
        return snd.values[0].astype(np.float32), "Praat PSOLA"
    except Exception:
        pass
    try:
        from audiotsm import wsola
        from audiotsm.io.array import ArrayReader, ArrayWriter
        w = ArrayWriter(1)
        wsola(1, speed=1.0 / factor).run(ArrayReader(y[None].astype(np.float32)), w)
        return w.data[0].astype(np.float32), "WSOLA"
    except Exception:
        pass
    return vt.stretch_uniform(y[:, None], sr, 1.0 / factor)[:, 0], vt.stretcher_info()[1]


def _slow_voice_line(y_base, path_native, sr, speed):
    """Trimmed native-slow line, lengthened (PSOLA) so its length = normal reading / speed.
    Returns (audio, ratio, method); ratio < 1 = how much stretch was still needed."""
    y = _trim(_decode(path_native, sr), sr)
    target = int(round(len(y_base) / speed))
    ratio = len(y) / max(1, target)            # < 1: still needs slowing
    method = None
    if ratio < 0.985:
        y, method = speech_stretch(y, sr, 1.0 / ratio)
    return y, ratio, method


def read_then_sung(vocals, sr, segments, lang, cache_dir, speed=0.85, gender="male", read_only=False,
                   pause_after_read=0.45, pause_after_sung=0.9, dictation=False, liaison=True, slow_voice=False,
                   pacing=None, engine="edge"):
    """vocals: (n, ch).  Returns (audio (n, 2), segments, info).
    dictation=True (reading only): words at natural speed with gaps between them (dictation.py).
    slow_voice=True: the reading voice follows the speed too - the voice itself speaks slowly (native
    rate down to -50 %, no stretching) and only what remains is stretched (PSOLA).
    100 % = the normal reading voice.  The sung part is stretched exactly as before (Rubber Band);
    the spoken line's remaining stretch uses Praat PSOLA (see speech_stretch)."""
    piper = engine == "piper"
    base = (lang or "en").split("-")[0]
    if piper:
        import offline_voice as ov
        if not ov.have_engine():
            raise RuntimeError("the offline voice needs the piper-tts package: pip install 'piper-tts[alignment]'")
        voice = ov.voice_for(lang, gender)
    else:
        if not available():
            raise RuntimeError("Read aloud needs the edge-tts package: pip install edge-tts")
        voice = VOICES.get(base, VOICES["en"])[0 if gender == "male" else 1]
    lines = split_lines(segments)
    if not lines:
        raise RuntimeError("no word timings to build lines from")
    if pacing:  # Punctuation pacing (reading only): a mark after every word, the voice pauses itself
        import punct_pacing as pp
        return pp.read_paced(vocals, sr, lines, lang, cache_dir, voice, level=pacing, liaison=liaison, engine=engine)
    if dictation:
        import dictation as dic
        return dic.dictate(vocals, sr, lines, lang, cache_dir, voice, speed=speed, liaison=liaison, engine=engine)
    nrate = native_rate_for(speed) if (slow_voice and speed < 0.995) else None
    if piper:  # Piper: the native slow rate is the model's own length_scale (no stretching either)
        paths = ov.synth_lines(lines, voice, cache_dir)
        npaths = ov.synth_lines(lines, voice, cache_dir, length_scale=1.0 / (1 + nrate / 100)) if nrate is not None else None
    else:
        try:
            paths = synth_lines(lines, voice, cache_dir)
            npaths = synth_lines(lines, voice, cache_dir, rate=f"{nrate}%") if nrate is not None else None
        except Exception as e:
            raise VoiceOffline(f"could not reach the online voice service ({type(e).__name__}); "
                               "Read aloud needs internet the first time each line is spoken") from e
    m = vocals.mean(1)
    C = 2
    E, hop = vt._env_db(np.append(m[:1], m[1:] - 0.9 * m[:-1]), sr)
    floor = np.percentile(E, 99) - 40
    fi = lambda t: int(np.clip(round(t / hop), 0, len(E) - 1))
    tone_db = -62.0
    parts, pos, segs = [], 0, []

    def add(y):
        nonlocal pos
        parts.append(y.astype(np.float32)); pos += len(y)

    def tone(sec, seed):
        return np.repeat(vt._room_tone(m, sr, int(sec * sr), tone_db, seed)[:, None], C, 1)

    ratios, methods = [], set()
    # with the slow voice the pause between read lines grows a little with the speed (0.65 s -> max 1.3 s)
    line_gap = min(1.3, 0.65 / speed) if (slow_voice and speed < 0.995) else 0.65
    add(tone(0.3, 0))
    for i, ln in enumerate(lines):
        # sung slice: extend to where the voice really starts / dies away
        k = fi(ln["s"])
        while k > fi(ln["s"] - 0.3) and E[k] > floor:
            k -= 1
        a = k * hop
        nxt = lines[i + 1]["s"] if i + 1 < len(lines) else ln["e"] + 0.8
        k = fi(ln["e"])
        while k < fi(min(ln["e"] + 0.8, max(ln["e"], nxt - 0.05))) and E[k] > floor:
            k += 1
        b = k * hop + 0.02
        sung = vocals[int(a * sr):int(b * sr)]
        if sung.shape[1] == 1:
            sung = np.repeat(sung, 2, 1)
        y = _trim(_decode(paths[i], sr), sr)
        if slow_voice and speed < 0.995:
            if npaths is not None:
                y, r, m = _slow_voice_line(y, npaths[i], sr, speed)
                ratios.append(r); methods.add(m)
            else:
                y, m = speech_stretch(y, sr, 1.0 / speed); methods.add(m)
        y = y * (_active_rms(sung.mean(1), sr) / _active_rms(y, sr)) * 0.9
        # spoken part (word highlight spread by character count)
        t0 = pos / sr; dur = len(y) / sr
        tot = sum(max(1, len(w["w"].strip())) for w in ln["words"]); acc = 0; ws = []
        for w in ln["words"]:
            n = max(1, len(w["w"].strip()))
            ws.append({"w": w["w"], "s": round(t0 + dur * acc / tot, 3), "e": round(t0 + dur * (acc + n) / tot, 3)})
            acc += n
        segs.append({"text": "🗣 " + ln["text"], "start": ws[0]["s"], "end": ws[-1]["e"], "words": ws})
        add(_fade(np.repeat(y[:, None], C, 1), sr, 15))
        if read_only:
            add(tone(line_gap, i + 1))
            continue
        add(tone(pause_after_read, 100 + i))
        sl = vt.apply_timemap(sung, sr, [(0, 0), (len(sung) / sr, len(sung) / sr / speed)])
        t1 = pos / sr
        ws = [{"w": w["w"], "s": round(t1 + (w["s"] - a) / speed, 3), "e": round(t1 + (w["e"] - a) / speed, 3)}
              for w in ln["words"]]
        segs.append({"text": "🎵 " + ln["text"], "start": ws[0]["s"], "end": ws[-1]["e"], "words": ws})
        add(_fade(sl, sr, 30))
        add(tone(pause_after_sung, 200 + i))
    out = vt._finish(np.concatenate(parts))
    info = {"voice": voice, "lines": len(lines), "voice_engine": engine,
            "tts": ov.label(voice) if piper else "Microsoft Edge neural voice (edge-tts, online)"}
    if slow_voice and speed < 0.995:
        st = round(float(np.median(ratios)), 2) if ratios else round(speed, 2)
        info.update(slow_voice=True, native_rate=f"{nrate}%" if nrate is not None else BASE_RATE,
                    voice_stretch=st if st < 0.985 else 1.0,
                    voice_stretcher=", ".join(sorted(m for m in methods if m)) or None)
    return out, segs, info
