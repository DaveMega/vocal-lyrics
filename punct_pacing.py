"""Punctuation pacing for 'Read, then sung' -> Reading only.

Ahmad's idea: put a punctuation mark after every word, so the Microsoft Edge neural voice itself
pauses between the words, the way a person dictating does.  Nothing in the words is cut or stretched.

  "Ce soir, je lui dirai que les amis arrivent."   (example; early measurements used a
                                                     12-word lyric line from a personal test song)
  Short (comma)  -> "Ce, soir, je, lui, dirai, que, les‿amis, arrivent."
  Medium         -> the same comma text; only the silence between words is lengthened to ~0.52 s
  Long (full stop) -> "Ce. soir. je. ..."

Measured 2026-11-21, edge-tts 7.3.1, rate -10 %, test line above (pause = gap between the voice's
WordBoundary events; total = whole line; the 12-word test line):
                    Henri (male)            Denise (female)
  normal            0.01 s, 4.1 s total     0.01 s, ~4.1 s
  Short (comma)     0.26 s, 7.4 s           0.31 s
  Medium            ~0.52 s (comma intonation; silence only, added 2026-11-22)
  Long (full stop)  0.97 s, 17.2 s          0.96 s
  The old Colon/semicolon choice sounded the same as comma (~0.22 s) and was replaced by Medium.
  Saved settings with 'colon' map to Medium.  Repeated marks collapse: the voice only has two
  natural pause lengths (short / long); Medium is the short one with a longer silence.
Intonation: comma (Short and Medium) makes every word rise (continuation, "more is coming");
the full stop makes each word a little sentence with a falling, finished tone.
The voice also lengthens each word a little before a mark (natural phrase-final lengthening, not
processing).  Medium keeps those word lengths and only extends the quiet gap between them.

French liaisons (les_amis, dans_une) stay together (optional), elisions (l'aime) are never split:
the grouping is dictation.units().  Karaoke timing: the voice's WordBoundary events (punctuation
produces no boundary), mapped letter by letter onto the lyric words; times are shifted when
Medium inserts silence.

Offline (engine="piper"): the same punctuated text is read by the local Piper voice; its short
natural pauses are lengthened to the online voice's measured pauses (see offline_voice.py).
"""
import asyncio
import hashlib
import json
import os

import numpy as np

LEVELS = {  # id -> (label, mark after each word)
    "comma": ("Short (comma)", ","),
    "medium": ("Medium", ","),   # comma intonation; silence lengthened to MEDIUM_PAUSE
    "stop": ("Long (full stop)", "."),
}
ALIASES = {"colon": "medium"}  # old saved settings / cache requests
END_PAUSE = {"comma": 0.8, "medium": 1.0, "stop": 1.2}  # pause between lines (s)
MEDIUM_PAUSE = 0.52  # target inter-word silence for Medium (0.50–0.55 s)
PACING_VERSION = 1  # bumped only in the Medium render key; comma / full-stop caches stay valid
_STRIP = ".,;:!?…«»\"()—–-"


def _clean(w):
    return w.strip().strip(_STRIP).replace("’", "'")


def norm_level(level):
    """Canonical pacing id; 'colon' (removed) becomes 'medium'."""
    level = ALIASES.get(level, level)
    if level not in LEVELS:
        raise ValueError("pacing must be one of " + ", ".join(LEVELS))
    return level


def _energy_cands(y, sr, min_s=0.08, max_s=0.8):
    """Silent runs between words, used when WordBoundary timings are missing."""
    import offline_voice as ov
    db, h = ov._db_frames(y, sr)
    cands, i, n = [], 0, len(db)
    while i < n:
        if db[i] > ov.SIL_DB:
            i += 1
            continue
        j = i
        while j < n and db[j] <= ov.SIL_DB:
            j += 1
        dur = (j - i) * h / sr
        # skip leading / trailing silence of the line
        if min_s <= dur <= max_s and i > 2 and j < n - 2:
            cands.append((i * h, j * h))
        i = j
    return cands


def _wb_cands(wb, sr, n):
    """[(start_sample, end_sample)] for the gap between consecutive voice words."""
    out = []
    for a, b in zip(wb, wb[1:]):
        s, e = int(round(float(a["e"]) * sr)), int(round(float(b["s"]) * sr))
        if e > s and s < n and e > 0:
            out.append((max(0, s), min(n, e)))
    return out


def _apply_medium(y, sr, wb, vocals, voc_sr):
    """Lengthen only the silence of each inter-word pause to MEDIUM_PAUSE.  Words are untouched.
    Returns (new audio, new word-boundary list)."""
    import offline_voice as ov
    import vocal_tools as vt
    cands = _wb_cands(wb, sr, len(y)) if wb and len(wb) >= 2 else _energy_cands(y, sr)
    m = vocals.mean(1) if vocals is not None and getattr(vocals, "ndim", 1) == 2 else vocals
    def pad(c, n, seed=[0]):
        seed[0] += 1
        # prefer the existing pause (same noise floor); fall back to the stem's room tone
        loop = ov._loop_silence(y, c, n, sr)
        if loop.std() > 1e-6 or m is None:
            return loop
        return vt._room_tone(m, voc_sr or sr, n, -62.0, 7000 + seed[0])
    y2, ins, _, _ = ov._lengthen_pauses(y, sr, cands, MEDIUM_PAUSE, pad=pad)
    if not ins or not wb:
        return y2, wb
    out = []
    for b in wb:
        out.append({"w": b["w"], "s": ov._shift(b["s"] * sr, ins) / sr,
                    "e": ov._shift(b["e"] * sr, ins) / sr})
    return y2, out


def paced_text(words, lang, level, liaison=True):
    """Lyric words -> the punctuated text the voice reads, and the word groups used."""
    import dictation as dic
    level = norm_level(level)
    mark = LEVELS[level][1]
    base = (lang or "en").split("-")[0]
    groups = dic.units(words, base, liaison)
    chunks = []
    for g in groups:
        s = ""
        for k in g:
            w = _clean(words[k]["w"])
            if not w:
                continue
            s += w if (not s or s.endswith("'")) else " " + w
        if s:
            chunks.append(s)
    out = ""
    for i, c in enumerate(chunks):
        if i:
            m = mark
            if m == ":" and out[-1:].isdigit() and c[:1].isdigit():
                m = ";"   # "10: 30" could be read as a time
            out += m + " "
        out += c
    return out + ".", groups


def synth(texts, voice, cache_dir, rate="-10%"):
    """[(mp3, boundaries)] for each punctuated text, cached as tts_pp_<hash>.mp3 / .wb.json
    (hash of voice + rate + the punctuated text, so each level and grouping has its own file)."""
    import edge_tts
    import read_aloud as ra
    out, todo = [], []
    for text in texts:
        h = hashlib.sha1(f"pp|{voice}|{rate}|{text}".encode()).hexdigest()[:12]
        p = os.path.join(cache_dir, f"tts_pp_{h}.mp3")
        j = os.path.join(cache_dir, f"tts_pp_{h}.wb.json")
        out.append((p, j))
        if not (os.path.isfile(p) and os.path.getsize(p) >= 500 and os.path.isfile(j)):
            todo.append((text, p, j))
    ra.need_online(todo)

    async def one(text, p, j):
        audio, wb = bytearray(), []
        try:
            com = edge_tts.Communicate(text, voice, rate=rate, boundary="WordBoundary")
        except TypeError:  # edge-tts 6.x: word boundaries are the default
            com = edge_tts.Communicate(text, voice, rate=rate)
        async for ch in com.stream():
            if ch["type"] == "audio":
                audio += ch["data"]
            elif ch["type"] == "WordBoundary":
                wb.append({"w": ch["text"], "s": ch["offset"] / 1e7, "e": (ch["offset"] + ch["duration"]) / 1e7})
        if len(audio) < 500:
            raise RuntimeError("no audio received")
        with open(p, "wb") as f:
            f.write(audio)
        with open(j, "w") as f:
            json.dump(wb, f, ensure_ascii=False)

    async def run():
        for text, p, j in todo:
            for attempt in range(3):  # the free service occasionally drops one request
                try:
                    await one(text, p, j)
                    break
                except Exception:
                    if attempt == 2:
                        raise
                    await asyncio.sleep(1.5 * (attempt + 1))
    if todo:
        asyncio.run(run())
    res = []
    for p, j in out:
        try:
            wb = json.load(open(j))
        except (OSError, ValueError):
            wb = None
        res.append((p, wb))
    return res


def _lead(y, sr):
    """Samples of leading silence to drop (same rule as read_aloud._trim) and the trimmed audio."""
    e = np.convolve(y ** 2, np.ones(441) / 441, "same")
    idx = np.where(e > e.max() * 10 ** (-4.5))[0]
    if not len(idx):
        return 0, y
    a = max(0, idx[0] - 441)
    return a, y[a:idx[-1] + int(0.05 * sr)]


def read_paced(vocals, sr, lines, lang, cache_dir, voice, level="comma", liaison=True, rate="-10%", engine="edge"):
    """Reading only, punctuation-paced.  Returns (audio (n, 2), segments, info)."""
    import dictation as dic
    import read_aloud as ra
    import vocal_tools as vt
    level = norm_level(level)
    base = (lang or "en").split("-")[0]
    texts = [paced_text(ln["words"], lang, level, liaison)[0] for ln in lines]
    if engine == "piper":
        import offline_voice as ov
        syn = ov.synth_boundaries([ov.paced_text(t, level) for t in texts], voice, cache_dir,
                                  pause=ov.PAUSE_TARGET[level], tag="pp_pip",
                                  loop_silence=(level == "medium"))
    else:
        try:
            syn = synth(texts, voice, cache_dir, rate)
        except Exception as e:
            raise ra.VoiceOffline(f"could not reach the online voice service ({type(e).__name__}); "
                                  "Read aloud needs internet the first time each line is spoken") from e
    m = vocals.mean(1)
    lvl = ra._active_rms(m, sr) * 0.9
    C = 2
    parts, pos, segs, methods = [], 0, [], set()

    def add(y):
        nonlocal pos
        parts.append(y.astype(np.float32)); pos += len(y)

    def tone(sec, seed):
        return np.repeat(vt._room_tone(m, sr, int(sec * sr), -62.0, seed)[:, None], C, 1)

    add(tone(0.3, 0))
    for i, (ln, (path, wb)) in enumerate(zip(lines, syn)):
        y0 = ra._decode(path, sr)
        cut, y = _lead(y0, sr)
        off = cut / sr
        y = y * (lvl / ra._active_rms(y, sr))
        wb2 = None if not wb else [{"w": b["w"], "s": b["s"] - off, "e": b["e"] - off} for b in wb]
        if level == "medium" and engine != "piper":
            y, wb2 = _apply_medium(y, sr, wb2, vocals, sr)
        words = ln["words"]
        times, cov = (dic.map_boundaries(words, wb2) if wb2 else ([None] * len(words), 0.0))
        method = "Piper phoneme alignments" if engine == "piper" else "edge-tts word boundaries"
        if cov < 0.6:
            t2, m2 = dic.align_fallback(y, sr, words, base)
            times, method = (t2, m2) if t2 else (times, "spread by letters")
        methods.add(method)
        times = dic.fill_missing(times, words, 0.02, len(y) / sr - 0.02)
        t0 = pos / sr
        ws = [{"w": w["w"], "s": round(t0 + max(0.0, s), 3), "e": round(t0 + max(s + 0.03, e), 3)}
              for w, (s, e) in zip(words, times)]
        segs.append({"text": "🗣 " + ln["text"], "start": ws[0]["s"], "end": ws[-1]["e"], "words": ws})
        add(ra._fade(np.repeat(y[:, None], C, 1), sr, 15))
        add(tone(END_PAUSE[level], i + 1))
    out = vt._finish(np.concatenate(parts))
    extra = "comma intonation, pauses lengthened in silence only, no stretching" if level == "medium" else "paced by punctuation (no stretching)"
    return out, segs, {"voice": voice, "lines": len(lines), "pacing": level, "pacing_label": LEVELS[level][0],
                       "liaison": liaison, "word_timing": ", ".join(sorted(methods)), "voice_engine": engine,
                       "tts": ("Piper %s (offline), paced by punctuation; pauses lengthened in silence, no stretching" % voice)
                       if engine == "piper" else
                       "Microsoft Edge neural voice (edge-tts, online), " + extra}
