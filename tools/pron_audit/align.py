"""Letter-to-phoneme aligner for French: which written letters are silent in a reference pronunciation.

Output labels per letter: 'p' pronounced, 's' silent, 'm' spelling marker inside a digraph (u in qu/gu, e in ge+a/o).
"""
import re, unicodedata
from functools import lru_cache

NORM = {"ẽ": "ɛ̃", "ã": "ɑ̃", "õ": "ɔ̃", "ɪ": "i", "ʊ": "u", "ʏ": "y", "r": "ʁ", "ɐ": "a", "ɑ": "a", "g": "ɡ",
        "ɒ": "ɔ", "ʀ": "ʁ", "χ": "ʁ", "ɾ": "ʁ"}
PH_RE = re.compile(r"[a-zœøɛɔəɑɲŋɥʁʒʃɡ][\u0303]?")

def tok_ipa(s):
    """IPA string (espeak, no spaces) or space separated tokens -> list of phonemes."""
    s = unicodedata.normalize("NFD", s)
    s = re.sub(r"[ˈˌː.‿ʰ̯ᵑ()\-]", "", s)
    s = s.replace("ʲ", "")
    out = []
    for m in PH_RE.finditer(s.replace(" ", "")):
        p = unicodedata.normalize("NFC", m.group(0))
        if p in ("ẽ", "ã", "õ"):
            p = NORM[p]
        p = NORM.get(p, p)
        out.append(p)
    # merge t+ʃ, d+ʒ? keep separate
    return tuple(out)

V = set("aeiouyàâäéèêëîïôöùûüœæ")
L1 = {  # single letter -> phoneme sequences
    "a": ["a"], "à": ["a"], "â": ["a"], "ä": ["a", "ɛ"],
    "e": ["ə", "e", "ɛ", "ø", "œ", "a"], "é": ["e", "ɛ"], "è": ["ɛ", "e"], "ê": ["ɛ", "e"], "ë": ["ɛ", "e"],
    "i": ["i", "j"], "î": ["i"], "ï": ["i", "j"], "y": ["i", "j"], "o": ["o", "ɔ"], "ô": ["o", "ɔ"], "ö": ["ø", "o"],
    "u": ["y", "ɥ", "u", "w", "ɔ", "œ"], "û": ["y"], "ù": ["y", "u"], "ü": ["y", "ɥ", "u"], "œ": ["œ", "ø", "e"], "æ": ["e"],
    "b": ["b", "p"], "c": ["k", "s", "ɡ"], "ç": ["s"], "d": ["d", "t"], "f": ["f", "v"], "g": ["ɡ", "ʒ", "k"],
    "h": [], "j": ["ʒ", "d ʒ", "j"], "k": ["k"], "l": ["l"], "m": ["m"], "n": ["n"], "p": ["p"], "q": ["k"],
    "r": ["ʁ"], "s": ["s", "z"], "t": ["t", "s"], "v": ["v"], "w": ["w", "v", "u"], "x": ["k s", "ɡ z", "s", "z"],
    "z": ["z", "s"],
}
# multi-letter units: (letters, phoneme options, labels)  labels default all 'p'
UNITS = []
def U(g, phs, lab=None):
    UNITS.append((g, [tuple(p.split()) for p in phs], lab or "p" * len(g)))
for g in ("an", "am", "en", "em", "aen", "aon"): U(g, ["ɑ̃"])
for g in ("in", "im", "yn", "ym", "ain", "aim", "ein", "eim", "en", "ën", "un", "um"): U(g, ["ɛ̃"])
for g in ("on", "om"): U(g, ["ɔ̃"])
for g in ("un", "um"): U(g, ["œ̃"])
U("oin", ["w ɛ̃"]); U("ien", ["j ɛ̃"]); U("ein", ["ɛ̃"])
for g in ("ou", "où", "oû", "aou", "aoû"): U(g, ["u", "w"])
U("au", ["o", "ɔ"]); U("eau", ["o"])
for g in ("ai", "aî", "ei", "ay", "ey"): U(g, ["ɛ", "e"])
U("ay", ["ɛ j", "e j", "e i"]); U("oi", ["w a"]); U("oî", ["w a"]); U("oy", ["w a j", "w a"]); U("oe", ["w a"]); U("oê", ["w a"])
for g in ("eu", "œu", "eû", "ue"): U(g, ["ø", "œ"])
U("eu", ["y"]); U("eû", ["y"])
U("ill", ["j", "i j", "i l"]); U("il", ["j"]); U("ll", ["l", "j"])
U("ch", ["ʃ", "t ʃ"]); U("ch", ["k"], "ps"); U("ck", ["k"]); U("cq", ["k"]); U("cqu", ["k"], "ppm"); U("oe", ["ø", "œ", "e"]); U("oeu", ["ø", "œ"]); U("ai", ["ə"]); U("ïn", ["ɛ̃"]); U("gh", ["ɡ"], "ps"); U("xc", ["k s"]); U("oo", ["ɔ", "u", "o"]); U("ng", ["ŋ", "n ɡ"]); U("ph", ["f"]); U("sh", ["ʃ"]); U("sch", ["ʃ"]); U("gn", ["ɲ", "n j", "ɡ n"])
U("th", ["t"], "ps"); U("rh", ["ʁ"], "ps"); U("qu", ["k"], "pm"); U("qu", ["k w", "k ɥ"])
U("gu", ["ɡ"], "pm"); U("gu", ["ɡ w", "ɡ ɥ"]); U("ge", ["ʒ"], "pm"); U("sc", ["s"]); U("cc", ["k", "k s"]); U("ç", ["s"])
for c in "bdfgklmnprstzc": U(c + c, ["k" if c == "c" else ("ʁ" if c == "r" else ("ɡ" if c == "g" else c))])
U("ss", ["s"]); U("x", ["k s", "ɡ z"])
UNITS_BY = {}
for g, phs, lab in UNITS:
    UNITS_BY.setdefault(g[0], []).append((g, phs, lab))

def align(word, phon):
    w = word; P = phon; n, m = len(w), len(P)
    INF = 1e9
    @lru_cache(None)
    def best(i, j):
        if i == n:
            return (0.0 if j == m else 3.0 * (m - j), ())
        res = (INF, ())
        def consider(cost, ni, nj, lab):
            nonlocal res
            c, rest = best(ni, nj)
            if cost + c < res[0]:
                res = (cost + c, tuple(lab) + rest)
        # units
        for g, phs, lab in UNITS_BY.get(w[i], ()):
            if w.startswith(g, i):
                if g == "ge" and not (i + 2 < n and w[i + 2] in "aoâôuû"):
                    continue
                if g == "gu" and lab == "pm" and not (i + 2 < n and w[i + 2] in "eiéèêyï"):
                    continue
                for ph in phs:
                    if P[j:j + len(ph)] == ph:
                        consider(-0.01 * len(g), i + len(g), j + len(ph), lab)
        for ph in L1.get(w[i], []):
            ph = tuple(ph.split())
            if P[j:j + len(ph)] == ph:
                consider(0.0, i + 1, j + len(ph), "p")
        # silent letter (later silences slightly cheaper)
        consider(1.0 + 0.001 * (n - i), i + 1, j, "s")
        # substitution / insertion
        if j < m:
            consider(2.5, i + 1, j + 1, "p")
            c, rest = best(i, j + 1)
            if 3.0 + c < res[0]:
                res = (3.0 + c, rest)
        return res
    cost, lab = best(0, 0)
    return cost, "".join(lab)

if __name__ == "__main__":
    import sys
    for w, p in [("sept", "s ɛ t"), ("automne", "o t ɔ n"), ("chantent", "ʃ ɑ̃ t"), ("homme", "ɔ m"), ("quand", "k ɑ̃"),
                 ("guerre", "ɡ ɛ ʁ"), ("mangeons", "m ɑ̃ ʒ ɔ̃"), ("vingt", "v ɛ̃"), ("doigt", "d w a"), ("second", "s ə ɡ ɔ̃"),
                 ("théâtre", "t e a t ʁ"), ("fille", "f i j"), ("heureux", "ø ʁ ø"), ("monsieur", "m ə s j ø")]:
        print(w, align(w, tok_ipa(p)))
