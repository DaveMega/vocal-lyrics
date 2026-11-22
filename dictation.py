"""Dictation (word by word) for 'Read, then sung' -> Reading only.

The same Microsoft Edge neural voice reads each lyric line once, at its natural pace.  To slow
down, the words are NOT stretched: the line is cut at the word boundaries and silence (room tone)
is put between the words, like a teacher dictating to a child.  Every word keeps the voice's own
speed, pitch and quality.

  * Word timings: edge-tts WordBoundary events (sent with the audio, no extra cost).  If they are
    missing (offline, with an old cached line), wav2vec2 forced alignment of the spoken line is
    used, and as a last resort a spread by character count.
  * Cuts: in the quietest 5 ms frame near each boundary (between the end of one word and the start
    of the next: 35 ms before to 12 ms after the voice's word start), with 8 ms raised-cosine fades, so no clicks.
  * Speed: 100 % = the natural reading, uncut.  Below 100 % the extra time (line length x
    (1/speed - 1)) is shared between the word gaps; the line end gets a double share on top of
    the usual 0.65 s pause.  Total length ~ 1/speed of the natural reading.
  * French liaison: words joined by an obligatory liaison (les_amis, dans_une, vous_avez, c'est_un)
    stay together, because the linking sound belongs to both words and cannot be cut cleanly.
    Elisions (l'aime, j'ai, qu'il) are already one word for the voice and are never split.
"""
import asyncio
import difflib
import hashlib
import json
import os
import sys
import unicodedata

import numpy as np

import offline_env

FADE_MS = 8
SEARCH_BEFORE = 0.035
SEARCH_AFTER = 0.012
LINE_END_PAUSE = 0.65
LAST_PIECES = []  # (start, end) seconds of each spoken piece in the last render (for tests)

# French words after which a liaison is made with a following vowel / mute h
LIAISON_FR = set("""les des mes tes ses ces nos vos leurs aux un deux trois six dix
nous vous ils elles on en dans chez sans sous très plus moins bien tout quand dont
mon ton son aucun petit petits grand grands gros bon premier dernier est sont quels quelles
certains plusieurs aux""".split())
H_ASPIRE = set("""haut haute hauts hautes héros hibou hiboux hache haine hasard honte huit hors hockey
hall hamac hanche handicap haricot harpe hâte hausse hêtre hollande homard hongrie hurler hutte
hérisson hargne halte hameau""".split())
VOWELS = set("aeiouyàâäéèêëîïôöùûüœæh")


def _norm(s):
    s = unicodedata.normalize("NFKD", s.lower())
    return "".join(c for c in s if c.isalnum() and not unicodedata.combining(c))


def _plain(w):
    return w.strip().strip(".,;:!?«»\"()…").lower().replace("’", "'")


# ---------------------------------------------------------------- synthesis with word boundaries
def synth_with_boundaries(lines, voice, cache_dir, rate="-10%"):
    """Same cache file names as read_aloud.synth_lines (same audio); the word boundaries are kept
    next to it in tts_<h>.wb.json.  Returns [(mp3_path, boundaries or None)]."""
    import edge_tts
    out, todo = [], []
    for ln in lines:
        h = hashlib.sha1(f"{voice}|{rate}|{ln['text']}".encode()).hexdigest()[:12]
        p = os.path.join(cache_dir, f"tts_{h}.mp3")
        j = os.path.join(cache_dir, f"tts_{h}.wb.json")
        out.append((p, j))
        if not (os.path.isfile(j) and os.path.isfile(p) and os.path.getsize(p) >= 500):
            todo.append((ln["text"], p, j))
    import read_aloud as ra
    ra.need_online([t for t in todo if not (os.path.isfile(t[1]) and os.path.getsize(t[1]) >= 500)])
    if offline_env.OFFLINE:
        todo = []  # offline: lines with cached audio but no boundaries use the aligner fallback

    async def one(text, p, j):
        audio, wb = bytearray(), []
        try:
            com = edge_tts.Communicate(text, voice, rate=rate, boundary="WordBoundary")
        except TypeError:  # edge-tts 6.x: word boundaries are the default, no 'boundary' argument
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
            for attempt in range(3):
                try:
                    await one(text, p, j)
                    break
                except Exception:
                    if attempt == 2:
                        if os.path.isfile(p) and os.path.getsize(p) >= 500:
                            break  # offline but the audio is cached: aligner fallback
                        raise
                    await asyncio.sleep(1.5 * (attempt + 1))
    if todo:
        asyncio.run(run())
    res = []
    for p, j in out:
        wb = None
        if os.path.isfile(j):
            try:
                wb = json.load(open(j))
            except ValueError:
                wb = None
        res.append((p, wb))
    return res


# ---------------------------------------------------------------- word timings in the spoken line
def map_boundaries(words, wb):
    """Lyric words -> (s, e) from the voice's boundary words, matched letter by letter (the two
    tokenisations may differ).  Returns list (None where nothing matched) and coverage 0..1."""
    L, lo = [], []
    for i, w in enumerate(words):
        for c in _norm(w["w"]):
            L.append(c); lo.append(i)
    B, bo = [], []
    for k, b in enumerate(wb):
        for c in _norm(b["w"]):
            B.append(c); bo.append(k)
    if not L or not B:
        return [None] * len(words), 0.0
    sm = difflib.SequenceMatcher(None, "".join(L), "".join(B), autojunk=False)
    hit = {}
    for a, b, n in sm.get_matching_blocks():
        for t in range(n):
            hit.setdefault(lo[a + t], set()).add(bo[b + t])
    times = []
    for i in range(len(words)):
        ks = hit.get(i)
        times.append((min(wb[k]["s"] for k in ks), max(wb[k]["e"] for k in ks)) if ks else None)
    return times, sum(1 for t in times if t) / max(1, len(words))


def align_fallback(y, sr, words, lang):
    """wav2vec2 alignment of the spoken line (16 kHz)."""
    try:
        import align
        y16 = np.interp(np.arange(0, len(y), sr / 16000), np.arange(len(y)), y).astype(np.float32)
        dur = len(y) / sr
        tot = sum(max(1, len(_norm(w["w"]))) for w in words); acc = 0; guess = []
        for w in words:
            n = max(1, len(_norm(w["w"])))
            guess.append({"w": w["w"], "s": dur * acc / tot, "e": dur * (acc + n) / tot}); acc += n
        segs, method = align.align(y16, [{"start": 0, "end": dur, "text": "", "words": guess}], lang)
        if "wav2vec2" in method:
            return [(w["s"], w["e"]) for w in segs[0]["words"]], "wav2vec2 alignment"
    except Exception as e:
        print(f"[dictation] aligner fallback failed: {e}", file=sys.stderr)
    return None, None


def fill_missing(times, words, t0, t1):
    """Interpolate words the matcher missed (by character count between known neighbours)."""
    n = len(times)
    out = list(times)
    i = 0
    while i < n:
        if out[i] is not None:
            i += 1; continue
        j = i
        while j < n and out[j] is None:
            j += 1
        a = out[i - 1][1] if i > 0 else t0
        b = out[j][0] if j < n else t1
        lens = [max(1, len(_norm(words[k]["w"]))) for k in range(i, j)]
        tot = sum(lens); acc = 0
        for k, ln in zip(range(i, j), lens):
            out[k] = (a + (b - a) * acc / tot, a + (b - a) * (acc + ln) / tot); acc += ln
        i = j
    return out


# ---------------------------------------------------------------- grouping and cutting
def units(words, lang, liaison=True):
    """Index groups that are cut as one piece."""
    groups = [[0]] if words else []
    for i in range(1, len(words)):
        prev, cur = _plain(words[i - 1]["w"]), _plain(words[i]["w"])
        join = prev.endswith("'")  # a split elision (l' aime)
        if (liaison and lang == "fr" and not words[i - 1]["w"].strip().endswith((",", ".", ";", ":", "!", "?"))
                and cur and cur[0] in VOWELS and cur not in H_ASPIRE
                and prev.split("'")[-1] in LIAISON_FR and len(groups[-1]) < 3):
            join = True
        if join:
            groups[-1].append(i)
        else:
            groups.append([i])
    return groups


def _energy(y, sr, hop_s=0.0025, win_s=0.005):
    h, w = max(1, int(hop_s * sr)), max(2, int(win_s * sr))
    n = max(1, (len(y) - w) // h + 1)
    idx = np.arange(n)[:, None] * h + np.arange(w)[None, :]
    return (y[np.minimum(idx, len(y) - 1)] ** 2).mean(1), h, w


def best_cut(y, sr, e_prev, s_next, E, h, w):
    """Sample index of the quietest point just before the next word.  The voice's boundary
    *starts* are accurate (they come from the synthesiser itself); the ends are not used.  The
    search covers 35 ms before to 12 ms after the start, with a light pull towards the start."""
    lo, hi = s_next - SEARCH_BEFORE, s_next + SEARCH_AFTER
    if e_prev < lo:  # a real pause between the words: search it all
        lo = e_prev
    a, b = max(0, int(lo * sr / h)), min(len(E) - 1, int(hi * sr / h))
    if b <= a:
        return int(np.clip(s_next * sr, 0, len(y)))
    t = (np.arange(a, b + 1) * h + w / 2) / sr
    cost = 10 * np.log10(E[a:b + 1] + 1e-12) + 0.25 * np.abs(t - s_next) * 1000
    k = a + int(np.argmin(cost))
    c = k * h + w // 2
    # then the nearest zero crossing within 2 ms
    r = int(0.002 * sr)
    seg = y[max(0, c - r):c + r]
    if len(seg) > 1:
        zc = np.where(np.signbit(seg[:-1]) != np.signbit(seg[1:]))[0]
        if len(zc):
            c = max(0, c - r) + int(zc[np.argmin(np.abs(zc - (c - max(0, c - r))))]) + 1
    return int(np.clip(c, 0, len(y)))


def fade(y, sr, ms=FADE_MS, head=True, tail=True):
    k = min(int(ms / 1000 * sr), len(y) // 2)
    if k < 2:
        return y
    r = (0.5 - 0.5 * np.cos(np.linspace(0, np.pi, k))).astype(np.float32)
    y = y.copy()
    if head:
        y[:k] *= r
    if tail:
        y[-k:] *= r[::-1]
    return y


def line_pieces(y, sr, times, groups, speed):
    """Returns ([(audio, [(word_idx, s_rel, e_rel)])], gap_s, end_pause_s, natural_dur)."""
    # trim: a little before the first word, up to where the voice really dies away
    E, h, w = _energy(y, sr)
    thr = E.max() * 10 ** (-4.5)
    loud = np.where(E > thr)[0]
    t_first = times[0][0]
    a = max(0, min(int((t_first - 0.05) * sr), (loud[0] * h if len(loud) else 0)))
    end_v = (loud[-1] * h + w + int(0.05 * sr)) if len(loud) else len(y)
    b = min(len(y), max(end_v, int((times[-1][1] + 0.03) * sr)))
    nat = (b - a) / sr
    cuts = [a]
    if speed < 0.995:
        for g0, g1 in zip(groups[:-1], groups[1:]):
            c = best_cut(y, sr, times[g0[-1]][1], times[g1[0]][0], E, h, w)
            cuts.append(max(cuts[-1] + 1, min(c, b - 1)))
    else:
        groups = [sum(groups, [])]
    cuts.append(b)
    pieces = []
    for gi, g in enumerate(groups):
        p0, p1 = cuts[gi], cuts[gi + 1]
        seg = y[p0:p1]
        # fade only at real cuts (the line's own start/end get the usual short fades)
        seg = fade(seg, sr, FADE_MS if gi > 0 else 5, True, True) if len(groups) > 1 else fade(seg, sr, 5)
        wl = [(k, max(0.0, times[k][0] - p0 / sr), min(len(seg) / sr, times[k][1] - p0 / sr)) for k in g]
        pieces.append((seg, wl))
    nb = len(groups) - 1
    extra = nat * (1 / speed - 1) if speed < 0.995 else 0.0
    gap = extra / (nb + 2) if nb else 0.0
    end_pause = LINE_END_PAUSE + (extra - gap * nb)
    return pieces, gap, end_pause, nat


def dictate(vocals, sr, lines, lang, cache_dir, voice, speed=0.75, liaison=True, rate="-10%", engine="edge"):
    """Returns (audio (n, 2), segments, info).  engine="piper": the offline voice (offline_voice.py)."""
    import read_aloud as ra
    import vocal_tools as vt
    base = (lang or "en").split("-")[0]
    if engine == "piper":
        import offline_voice as ov
        synth = ov.synth_boundaries([ln["text"] for ln in lines], voice, cache_dir)
    else:
        try:
            synth = synth_with_boundaries(lines, voice, cache_dir, rate)
        except Exception as e:
            raise ra.VoiceOffline(f"could not reach the online voice service ({type(e).__name__}); "
                                  "Read aloud needs internet the first time each line is spoken") from e
    m = vocals.mean(1)
    level = ra._active_rms(m, sr) * 0.9
    C = 2
    parts, pos, segs = [], 0, []
    methods = set()

    def add(y):
        nonlocal pos
        parts.append(y.astype(np.float32)); pos += len(y)

    def tone(sec, seed):
        return np.repeat(vt._room_tone(m, sr, int(sec * sr), -62.0, seed)[:, None], C, 1)

    LAST_PIECES.clear()
    add(tone(0.3, 0))
    for i, (ln, (path, wb)) in enumerate(zip(lines, synth)):
        y = ra._decode(path, sr)
        y = y * (level / ra._active_rms(y, sr))
        words = ln["words"]
        times, cov = (map_boundaries(words, wb) if wb else ([None] * len(words), 0.0))
        method = "Piper phoneme alignments" if engine == "piper" else "edge-tts word boundaries"
        if cov < 0.6:
            t2, m2 = align_fallback(y, sr, words, base)
            if t2:
                times, method = t2, m2
            else:
                method = "spread by letters"
        methods.add(method)
        times = fill_missing(times, words, 0.05, len(y) / sr - 0.05)
        groups = units(words, base, liaison)
        pieces, gap, end_pause, _ = line_pieces(y, sr, times, groups, speed)
        ws = []
        for pi, (seg, wl) in enumerate(pieces):
            t0 = pos / sr
            for k, s, e in wl:
                ws.append({"w": words[k]["w"], "s": round(t0 + s, 3), "e": round(t0 + max(e, s + 0.03), 3)})
            LAST_PIECES.append((pos / sr, (pos + len(seg)) / sr))
            add(np.repeat(seg[:, None], C, 1))
            if pi < len(pieces) - 1 and gap > 0:
                add(tone(gap, 1000 + 50 * i + pi))
        segs.append({"text": "🗣 " + ln["text"], "start": ws[0]["s"], "end": ws[-1]["e"], "words": ws})
        add(tone(end_pause, i + 1))
    out = vt._finish(np.concatenate(parts))
    return out, segs, {"voice": voice, "lines": len(lines), "dictation": True, "word_timing": ", ".join(sorted(methods)),
                       "voice_engine": engine,
                       "tts": ("Piper %s (offline), dictated word by word (no stretching)" % voice) if engine == "piper" else
                       "Microsoft Edge neural voice (edge-tts, online), dictated word by word (no stretching)"}
