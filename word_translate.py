"""Word-level translation of French lyrics (English / Arabic / Swedish) - additive, opt-in.

Nothing else in the app imports this unless the lyrics window's Translation dropdown is switched on.
Everything runs on this computer.  The first use of a language downloads its models into
models/translate/ (not shipped in the zip); after that it works offline.

How a gloss is made (chosen by measurement, see README "Word translation"):
  1. French -> English line translation with the Argos fr->en model (CTranslate2).  That model was
     trained with guided alignment, so its attention says which English words came from which French
     word: on a test lyric line it gives heure=hour, ses=his, dirai='ll tell -> "will tell", l'=him.  This is the contextual English meaning.
  2. Swedish: English -> Swedish line (Argos en->sv); Arabic: French -> Arabic line (OPUS-MT fr-ar,
     clearly better than going through English).  French words are matched to the Swedish / Arabic
     words with multilingual BERT (SimAlign-style, no training).
  3. Grammar words (l', ses, que, en ...) use a small hand-made table, picked by the English word the
     line used (ses -> "his" -> hans / ـهُ).  Lemma (dirai -> dire), part of speech and tense come from
     spaCy fr_core_news_sm + simplemma, checked against the WikDict (Wiktionary) dictionary, which also
     gives the "other meanings".
"""
from __future__ import annotations

import json
import os
import re
import shutil
import sqlite3
import threading
import time
import traceback
import unicodedata
import urllib.request
import zipfile
from pathlib import Path

import word_tables as TW

BASE = Path(__file__).resolve().parent
MDIR = BASE / "models" / "translate"
VERSION = 1
LANGS = {"en": "English", "ar": "Arabic", "sv": "Swedish"}
HF = "https://huggingface.co/{repo}/resolve/main/{f}"
ARGOS_INDEX = "https://raw.githubusercontent.com/argosopentech/argospm-index/main/index.json"

ASSETS = {
    "fr_en": dict(label="French→English translator (Argos)", mb=67, kind="argos", code=("fr", "en"),
                  urls=["https://argos-net.com/v1/translate-fr_en-1_9.argosmodel"]),
    "en_sv": dict(label="English→Swedish translator (Argos)", mb=108, kind="argos", code=("en", "sv"),
                  urls=["https://argos-net.com/v1/translate-en_sv-1_5.argosmodel"]),
    "fr_ar": dict(label="French→Arabic translator (OPUS-MT)", mb=156, kind="hf", repo="gaudi/opus-mt-fr-ar-ctranslate2",
                  files=["config.json", "model.bin", "shared_vocabulary.json", "source.spm", "target.spm"]),
    "mbert": dict(label="word matcher (multilingual BERT)", mb=717, kind="hf", repo="google-bert/bert-base-multilingual-cased",
                  files=["config.json", "tokenizer_config.json", "vocab.txt", "tokenizer.json", "model.safetensors"]),
    "dict_en": dict(label="French–English dictionary (WikDict)", mb=23, kind="file", name="fr-en.sqlite3",
                    urls=["https://download.wikdict.com/dictionaries/sqlite/2/fr-en.sqlite3"]),
    "dict_sv": dict(label="French–Swedish dictionary (WikDict)", mb=9, kind="file", name="fr-sv.sqlite3",
                    urls=["https://download.wikdict.com/dictionaries/sqlite/2/fr-sv.sqlite3"]),
}
NEEDS = {"en": ["fr_en", "dict_en"],
         "sv": ["fr_en", "dict_en", "dict_sv", "en_sv", "mbert"],
         "ar": ["fr_en", "dict_en", "fr_ar", "mbert"]}
PY_NEEDS = {"en": ["ctranslate2", "sentencepiece"], "sv": ["ctranslate2", "sentencepiece", "torch", "transformers"],
            "ar": ["ctranslate2", "sentencepiece", "torch", "transformers"]}

_LOCK = threading.RLock()          # models
_CACHE_LOCK = threading.Lock()     # cache files
_DL = {"thread": None, "state": {}}  # lang -> {state, msg, pct}
_WORK = {}                          # (job_dir, lang) -> {"thread", "done", "total", "error"}
_M = {}

FUNC_POS = {"DET", "PRON", "ADP", "CCONJ", "SCONJ", "AUX", "PART"}
CONTENT_POS = {"NOUN", "VERB", "ADJ", "ADV", "PROPN", "NUM", "INTJ"}
PUNCT_RE = re.compile(r"^[\W_]+$")


# ---------------------------------------------------------------- downloads
def _ok_marker(key):
    return MDIR / key / ".ok"


def asset_ready(key):
    return _ok_marker(key).is_file()


def _have(mod):
    try:
        __import__(mod)
        return True
    except Exception:
        return False


def missing_python(lang):
    return [m for m in PY_NEEDS.get(lang, []) if not _have(m)]


def info():
    out = {}
    for lang, keys in NEEDS.items():
        todo = [k for k in keys if not asset_ready(k)]
        out[lang] = {"name": LANGS[lang], "ready": not todo and not missing_python(lang),
                     "download_mb": sum(ASSETS[k]["mb"] for k in todo), "total_mb": sum(ASSETS[k]["mb"] for k in keys),
                     "missing_python": missing_python(lang), "state": _DL["state"].get(lang)}
    return {"langs": out, "spacy": _have("spacy") and _spacy_model_ok(), "simplemma": _have("simplemma")}


def _spacy_model_ok():
    try:
        import importlib.util
        return importlib.util.find_spec("fr_core_news_sm") is not None
    except Exception:
        return False


def _fetch(url, dest: Path, progress, timeout=60):
    import offline_env
    offline_env.guard_download(dest.name)  # offline mode: never touch the network
    tmp = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "vocal-lyrics/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        got = 0
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)
            got += len(b)
            progress(got, total)
    tmp.replace(dest)


def _argos_urls(a):
    urls = list(a["urls"])
    import offline_env
    if offline_env.OFFLINE:
        return urls
    try:
        with urllib.request.urlopen(ARGOS_INDEX, timeout=20) as r:
            for p in json.loads(r.read().decode()):
                if (p.get("from_code"), p.get("to_code")) == a["code"]:
                    urls += [u for u in p.get("links", []) if u.startswith("http") and u not in urls]
    except Exception:
        pass
    return urls


def _download_asset(key, progress):
    a = ASSETS[key]
    folder = MDIR / key
    if folder.exists():
        shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True, exist_ok=True)
    if a["kind"] == "file":
        _fetch(a["urls"][0], folder / a["name"], progress)
    elif a["kind"] == "hf":
        sizes = {}
        for f in a["files"]:
            def prog(g, t, f=f):
                sizes[f] = (g, t)
                progress(sum(x[0] for x in sizes.values()), a["mb"] * 1_000_000)
            _fetch(HF.format(repo=a["repo"], f=f), folder / f, prog)
    elif a["kind"] == "argos":
        last = None
        for url in (a["urls"] + _argos_urls(a)[len(a["urls"]):]):
            try:
                z = folder / "pkg.zip"
                _fetch(url, z, progress)
                with zipfile.ZipFile(z) as zf:
                    zf.extractall(folder / "x")
                z.unlink()
                inner = next(p.parent for p in (folder / "x").rglob("sentencepiece.model"))
                for p in inner.iterdir():
                    shutil.move(str(p), str(folder / p.name))
                shutil.rmtree(folder / "x", ignore_errors=True)
                shutil.rmtree(folder / "stanza", ignore_errors=True)  # sentence splitter, not used here
                last = None
                break
            except Exception as e:  # try the next mirror
                last = e
        if last:
            raise last
    _ok_marker(key).write_text(time.strftime("%Y-%m-%d %H:%M"))


def start_download(lang):
    """Download what `lang` needs in a background thread (one at a time); returns the state dict."""
    with _LOCK:
        st = _DL["state"].get(lang)
        if st and st["state"] == "downloading":
            return st
        th = _DL["thread"]
        if th and th.is_alive():
            st = {"state": "queued", "msg": "Waiting for another translation download to finish…", "pct": 0}
            _DL["state"][lang] = st
            return st
        todo = [k for k in NEEDS[lang] if not asset_ready(k)]
        if not todo:
            _DL["state"].pop(lang, None)
            return {"state": "ready"}
        import offline_env
        if offline_env.OFFLINE:
            st = {"state": "error", "pct": 0,
                  "msg": f"Offline mode: the {LANGS[lang]} translation models are not in models/translate/. "
                         "Connect once and run scripts/prepare_offline.sh."}
            _DL["state"][lang] = st
            return st
        total_mb = sum(ASSETS[k]["mb"] for k in todo)
        st = {"state": "downloading", "pct": 0, "msg": f"Downloading {LANGS[lang]} translation models (first time only, about {total_mb} MB)…"}
        _DL["state"][lang] = st

        def run():
            done_mb = 0
            try:
                for k in todo:
                    a = ASSETS[k]

                    def prog(got, total, k=k, a=a):
                        frac = min(1.0, got / total) if total else 0
                        st["pct"] = int(100 * (done_mb + frac * a["mb"]) / total_mb)
                        st["msg"] = (f"Downloading {LANGS[lang]} translation models (first time only): {a['label']} "
                                     f"{got / 1e6:.0f}/{(total or a['mb'] * 1e6) / 1e6:.0f} MB · {st['pct']}% of {total_mb} MB")
                    _download_asset(k, prog)
                    done_mb += a["mb"]
                st.update(state="ready", pct=100, msg="Models ready.")
            except Exception as e:
                traceback.print_exc()
                st.update(state="error", msg=f"Download failed ({type(e).__name__}: {e}). Check the internet connection and pick the language again.")
        th = threading.Thread(target=run, daemon=True)
        _DL["thread"] = th
        th.start()
        return st


# ---------------------------------------------------------------- models (lazy)
def _ct2(key):
    with _LOCK:
        if key in _M:
            return _M[key]
        import ctranslate2
        import sentencepiece as spm
        d = MDIR / key
        threads = max(1, min(4, (os.cpu_count() or 4)))
        if ASSETS[key]["kind"] == "argos":
            tr = ctranslate2.Translator(str(d / "model"), device="cpu", compute_type="float32", intra_threads=threads)  # int8 kernels gave non-deterministic, sometimes garbled output in tests
            sp = spm.SentencePieceProcessor(model_file=str(d / "sentencepiece.model"))
            _M[key] = (sp, sp, tr)
        else:
            tr = ctranslate2.Translator(str(d), device="cpu", compute_type="float32", intra_threads=threads)
            _M[key] = (spm.SentencePieceProcessor(model_file=str(d / "source.spm")),
                       spm.SentencePieceProcessor(model_file=str(d / "target.spm")), tr)
        return _M[key]


def _nlp():
    with _LOCK:
        if "nlp" not in _M:
            try:
                import spacy
                _M["nlp"] = spacy.load("fr_core_news_sm", exclude=["ner", "parser"])
            except Exception:
                _M["nlp"] = None
        return _M["nlp"]


def _simplemma(word):
    try:
        import simplemma
        return simplemma.lemmatize(word, lang="fr")
    except Exception:
        return None


def _mbert():
    with _LOCK:
        if "mbert" not in _M:
            import torch
            from transformers import AutoModel, AutoTokenizer
            d = str(MDIR / "mbert")
            tok = AutoTokenizer.from_pretrained(d)
            mdl = AutoModel.from_pretrained(d, output_hidden_states=True).eval()
            torch.set_num_threads(max(1, min(4, os.cpu_count() or 4)))
            _M["mbert"] = (tok, mdl)
        return _M["mbert"]


def _db(key):
    with _LOCK:
        if key not in _M:
            p = MDIR / key / ASSETS[key]["name"]
            _M[key] = sqlite3.connect(f"file:{p}?mode=ro", uri=True, check_same_thread=False) if p.is_file() else None
        return _M[key]


# ---------------------------------------------------------------- text helpers
def _clean(s):
    """Same length as the input (so character offsets stay valid)."""
    return s.replace("’", "'").replace("‘", "'").replace("\u00a0", " ").replace("ʼ", "'")


def _norm(t):
    t = _clean(t).lower().strip()
    return t.lstrip("-")


def _key(t):  # lookup key of a token: lower case, elision kept as x'
    t = _norm(t)
    return t


AR_DIAC = re.compile(r"[\u064B-\u065F\u0670\u0640]")


def _fold(w):
    w = AR_DIAC.sub("", w.lower())
    return unicodedata.normalize("NFC", w).strip(".,;:!?«»\"'()…،؛؟-")


def _en_words(s):
    return [w for w in re.findall(r"[a-zA-Z]+(?:'[a-z]+)?", s.lower())]


def _match_en(cands, ctx_words):
    """Does any dictionary translation match one of the English words of the line (cheap stemming)?"""
    def stem(w):
        for suf in ("ing", "ed", "es", "s"):
            if len(w) > len(suf) + 2 and w.endswith(suf):
                return w[: -len(suf)]
        return w
    cw = {stem(w) for w in ctx_words}
    for c in cands:
        for w in _en_words(c):
            s = stem(w)
            if s in cw or any(len(s) >= 4 and (x.startswith(s) or s.startswith(x)) and len(x) >= 4 for x in cw):
                return True
    return False


WORD_RE = re.compile(r"[^\s.,;:!?«»\"()\[\]…،؛؟]+|[.,;:!?«»\"()…،؛؟]")


def _target_words(s):
    return WORD_RE.findall(s)


# ---------------------------------------------------------------- French analysis
def _tokens(text):
    """Tokens with char offsets into `text`: {t, s, e, lemma, pos, morph}."""
    nlp = _nlp()
    out = []
    if nlp is not None:
        for t in nlp(_clean(text)):
            if t.is_space:
                continue
            out.append({"t": text[t.idx:t.idx + len(t.text)], "s": t.idx, "e": t.idx + len(t.text),
                        "lemma": t.lemma_, "pos": t.pos_, "morph": t.morph.to_dict()})
    else:
        pat = re.compile(r"(?:[cdjlmnst]|qu|jusqu|lorsqu|puisqu)'|[^\W\d_]+(?:'[^\W\d_]+)?|\d+|-[^\W\d_]+|\S", re.I)
        for m in pat.finditer(_clean(text)):
            tt = text[m.start():m.end()]
            out.append({"t": tt, "s": m.start(), "e": m.end(), "lemma": None,
                        "pos": "PUNCT" if PUNCT_RE.match(tt) else "", "morph": {}})
    for t in out:
        t["k"] = _key(t["t"])
        t["punct"] = not t["k"] or bool(PUNCT_RE.match(t["k"])) or t["pos"] == "PUNCT"
    return out


def _piece_spans(text, pieces):
    spans, pos = [], 0
    for p in pieces:
        core = p.replace("▁", "")
        if p.startswith("▁"):
            while pos < len(text) and text[pos].isspace():
                pos += 1
        if core and text.startswith(core, pos):
            spans.append((pos, pos + len(core)))
            pos += len(core)
        else:
            j = text.find(core, pos) if core else -1
            if j >= 0 and j - pos < 4:
                spans.append((j, j + len(core)))
                pos = j + len(core)
            else:
                spans.append((pos, pos))
    return spans


CONTR = {"ll": "will", "ve": "have", "re": "are", "m": "am", "d": "would", "s": "is", "t": "not"}


def _en_units(hyp):
    """English hypothesis pieces -> words with sub-parts: [{text, parts:[(text, [piece idx])]}]."""
    words = []
    for i, p in enumerate(hyp):
        if p.startswith("▁") or not words:
            words.append({"pieces": [i], "text": p.replace("▁", "")})
        else:
            words[-1]["pieces"].append(i)
            words[-1]["text"] += p
    out = []
    for w in words:
        txt = w["text"]
        # split off punctuation pieces and contractions ("I'll" -> I + will, "don't" -> do + not)
        parts, cur, cur_idx = [], "", []
        for i in w["pieces"]:
            pt = hyp[i].replace("▁", "")
            if PUNCT_RE.match(pt) and pt != "'":
                if cur:
                    parts.append([cur, cur_idx])
                cur, cur_idx = "", []
                continue
            if pt == "'" or pt.startswith("'"):
                if cur:
                    parts.append([cur, cur_idx])
                cur, cur_idx = pt, [i]
                continue
            cur += pt
            cur_idx.append(i)
        if cur:
            parts.append([cur, cur_idx])
        fixed = []
        for t, idx in parts:
            if t.startswith("'"):
                c = t[1:].lower()
                t = CONTR.get(c, t)
                if c == "t" and fixed and fixed[-1][0].lower().endswith("n"):
                    fixed[-1][0] = {"don": "do", "can": "can", "won": "will", "didn": "did", "doesn": "does",
                                    "isn": "is", "wasn": "was", "couldn": "could", "wouldn": "would", "haven": "have",
                                    "aren": "are", "shouldn": "should", "hasn": "has", "weren": "were", "ain": "am"}.get(fixed[-1][0].lower(), fixed[-1][0][:-1])
                if c == "s" and fixed and fixed[-1][0].lower() == "let":
                    t = "us"
            fixed.append([t, idx])
        if fixed:
            out.append({"text": txt, "parts": fixed})
    return out


def _translate(key, texts, attention=False, prefix=None, nbest=1, beam=4):
    sp_s, sp_t, tr = _ct2(key)
    batch = []
    for t in texts:
        p = sp_s.encode(t, out_type=str)
        if ASSETS[key]["kind"] == "hf":
            p = (prefix or []) + p + ["</s>"]
        batch.append(p)
    res = tr.translate_batch(batch, beam_size=max(beam, nbest), num_hypotheses=nbest, return_attention=attention,
                             max_decoding_length=200)
    return batch, res, sp_t


def _dec(pieces):
    return "".join(pieces).replace("▁", " ").strip()


def _align_mbert(src_words, tgt_words):
    """SimAlign 'argmax' (layer 8, mean of sub-words) + a looser pass for words left over."""
    import torch
    if not src_words or not tgt_words:
        return {}
    tok, mdl = _mbert()

    def emb(ws):
        enc = tok(ws, is_split_into_words=True, return_tensors="pt", truncation=True, max_length=256)
        with torch.no_grad():
            h = mdl(**enc).hidden_states[8][0]
        wid = enc.word_ids()
        vec = []
        for i in range(len(ws)):
            idx = [k for k, w in enumerate(wid) if w == i]
            vec.append(h[idx].mean(0) if idx else torch.zeros(h.shape[1]))
        return torch.nn.functional.normalize(torch.stack(vec), dim=-1)
    S = (emb(src_words) @ emb(tgt_words).T).numpy()
    fwd, bwd = S.argmax(1), S.argmax(0)
    al = {}
    for i in range(len(src_words)):
        j = int(fwd[i])
        if bwd[j] == i or S[i, j] >= 0.55:
            al.setdefault(i, []).append(j)
    return al


def _dict_rows(db, word):
    if db is None or not word:
        return []
    try:
        return db.execute("SELECT lexentry, trans_list, score, importance FROM translation WHERE written_rep=? "
                          "ORDER BY importance DESC, score DESC LIMIT 12", (word,)).fetchall()
    except Exception:
        return []


WD_POS = {"nom": "noun", "verb": "verb", "adj": "adjective", "adv": "adverb", "préposition": "preposition",
          "conjonction": "conjunction", "interjection": "interjection", "nompr": "proper noun", "prénom": "first name"}
UD_POS = {"NOUN": "noun", "VERB": "verb", "AUX": "helper verb", "ADJ": "adjective", "ADV": "adverb", "PRON": "pronoun",
          "DET": "determiner", "ADP": "preposition", "CCONJ": "conjunction", "SCONJ": "conjunction", "PROPN": "name",
          "NUM": "number", "INTJ": "interjection"}
UD_TO_WD = {"NOUN": {"nom"}, "VERB": {"verb"}, "AUX": {"verb"}, "ADJ": {"adj"}, "ADV": {"adv"}, "PROPN": {"nompr", "nom", "prénom"}}


def _wd_pos(lexentry):
    if not lexentry or "__" not in lexentry:
        return None
    p = lexentry.split("__")[1]
    if p.startswith("pronom"):
        return "pronoun"
    if p.startswith("article"):
        return "article"
    if p.startswith("adjectif"):
        return "adjective"
    if p.startswith("conjonction"):
        return "conjunction"
    if p.startswith("locution"):
        return "expression"
    return WD_POS.get(p, p.replace("_", " "))


def _morph_text(tok):
    m = tok.get("morph") or {}
    pos = tok.get("pos")
    bits = []
    if pos in ("VERB", "AUX"):
        vf, mood, tense = m.get("VerbForm"), m.get("Mood"), m.get("Tense")
        if vf == "Inf":
            bits.append("infinitive")
        elif vf == "Part":
            bits.append("past participle" if tense == "Past" else "present participle")
        else:
            if mood == "Cnd":
                bits.append("conditional")
            elif mood == "Sub":
                bits.append("subjunctive")
            elif mood == "Imp":
                bits.append("imperative")
            w = (tok.get("k") or "").lower()
            if mood not in ("Cnd", "Sub", "Imp") and tense == "Imp" and re.search(r"r(ais|ait|ions|iez|aient)$", w):
                bits.append("conditional")   # tagger often reads viendrait/aimerais as imperfect
                tense = "Pres"
            if mood != "Imp":
                bits.append({"Pres": "present", "Fut": "future", "Imp": "imperfect", "Past": "simple past"}.get(tense, ""))
            per, num = m.get("Person"), m.get("Number")
            if per and num:
                bits.append({("1", "Sing"): "je", ("2", "Sing"): "tu", ("3", "Sing"): "il/elle", ("1", "Plur"): "nous",
                             ("2", "Plur"): "vous", ("3", "Plur"): "ils/elles"}.get((per, num), ""))
    elif pos in ("NOUN", "ADJ", "DET", "PRON"):
        g = {"Masc": "masculine", "Fem": "feminine"}.get(m.get("Gender"))
        n = {"Sing": "singular", "Plur": "plural"}.get(m.get("Number"))
        bits += [x for x in (g, n) if x]
    return ", ".join(b for b in bits if b)


def _choose_lemma(tok, ctx_en, db):
    k = tok["k"]
    if k in TW.FW and tok.get("pos") not in ("NOUN", "VERB", "ADJ", "PROPN"):
        lem = (tok.get("lemma") or "").lower()
        base = TW.ELISION.get(k, k)
        if not (TW.FW[k][0] in ("possessive", "article", "determiner") and lem in TW.FW and lem != base):
            lem = base
        if k in ("l'", "la", "les") and tok.get("pos") == "DET":
            lem = "le"
        return lem, _dict_rows(db, lem)
    cands = []
    for c in (TW.ELISION.get(k), tok.get("lemma"), _simplemma(k.strip("'")), k.strip("'")):
        if c and c.lower() not in [x.lower() for x in cands] and c != "-":
            cands.append(c.lower() if c != tok.get("lemma") else c)
    best, best_s, best_rows = (cands[0] if cands else k), -1.0, []
    for i, c in enumerate(cands):
        rows = _dict_rows(db, c)
        s = 0.0
        if rows:
            s += 1
            if ctx_en and _match_en([r[1] for r in rows], ctx_en):
                s += 2
            allowed = UD_TO_WD.get(tok.get("pos"))
            if allowed and any((r[0] or "").split("__")[1:2] and r[0].split("__")[1] in allowed for r in rows if r[0] and "__" in r[0]):
                s += 0.5
        if c == tok.get("lemma"):
            s += 0.3
        if c != k and re.search(r"(er|ir|re|oir)$", c) and rows and ctx_en and _match_en([r[1] for r in rows], ctx_en) \
                and tok.get("lemma", "").lower() == k:
            s += 1.0   # "donne"/"aime" read as nouns by the tagger; the verb's infinitive fits the line
        s -= 0.01 * i
        if s > best_s:
            best, best_s, best_rows = c, s, rows
    return best, best_rows


def _alts_from_rows(rows, pos_ud=None, ctx_words=(), limit=3, prefer_lexentry=None):
    allowed = UD_TO_WD.get(pos_ud or "")
    ranked = sorted(rows, key=lambda r: (
        0 if prefer_lexentry and r[0] == prefer_lexentry else 1,
        0 if (allowed and r[0] and "__" in r[0] and r[0].split("__")[1] in allowed) else 1,
        -(r[3] or 0), -(r[2] or 0)))
    seen, out = {w.lower() for w in ctx_words}, []
    for r in ranked:
        for t in (r[1] or "").split(" | "):
            t = t.strip()
            if t and t.lower() not in seen and len(t) < 40:
                seen.add(t.lower())
                out.append(t)
            if len(out) >= limit:
                return out
    return out


def _find_expr(toks):
    """Mark known multi-word expressions: returns {token index: (start, end, (en, sv, ar), text)}."""
    keys = [t["k"] for t in toks]
    out = {}
    for pat, tr in TW.EXPR:
        n = len(pat)
        for i in range(len(keys) - n + 1):
            if keys[i:i + n] == pat:
                txt = "".join(toks[j]["t"] + (" " if j < i + n - 1 and toks[j + 1]["s"] > toks[j]["e"] else "") for j in range(i, i + n))
                for j in range(i, i + n):
                    if j not in out or (out[j][1] - out[j][0]) < n:
                        out[j] = (i, i + n, tr, txt)
    return out


AR_STOP = {_w for _w in "به بها له لها في من على عن إلى الى أن أنّ ان الذي التي و أو او لا لم لن ما هو هي هم يا قد ثم مع".split()}
NEG_OK = {"not", "never", "nothing", "no", "nobody", "longer", "nor", "neither"}
EN_ART = {"a", "an", "the"}


def _fw_known(fw):
    known = set()
    for x in fw[1]:
        known |= {w.lower() for w in re.findall(r"[A-Za-z']+", x)}
    for k, v in fw[4].items():
        known.add(k.lower())
        known |= {w.lower() for w in re.findall(r"[A-Za-z']+", v[0])}
    return known


AUX_EN = {"will", "would", "shall", "should", "have", "has", "had", "is", "are", "was", "were", "am", "been", "be", "do", "does", "did"}
FUTURE_EN = {"will", "would", "shall"}


def _fix_function_words(toks, ctx):
    """Clean-ups after attention alignment:
    - "will"/"would" from I'll / he'd go to the next verb (dirai = will tell, viendrait = would come);
    - grammar words that grabbed a content word ("l'" = summer, "la" = life) hand it to a neighbour;
    - negation keeps only negative words, helper verbs only helper words."""
    def is_fw(j):
        return toks[j]["k"] in TW.FW and toks[j]["pos"] not in ("NOUN", "VERB", "ADJ", "PROPN")

    def next_verb(i):
        for j in range(i + 1, min(len(toks), i + 4)):
            if toks[j]["pos"] == "VERB" or (toks[j]["pos"] == "AUX" and j + 1 < len(toks) and toks[j + 1]["pos"] != "VERB"):
                return j
        return None
    for i, tk in enumerate(toks):
        if not ctx.get(i):
            continue
        if is_fw(i) or tk["pos"] in ("PRON", "AUX"):
            fut = [w for w in ctx[i] if w.lower() in FUTURE_EN]
            if fut and tk["pos"] != "VERB":
                j = next_verb(i)
                ctx[i] = [w for w in ctx[i] if w.lower() not in FUTURE_EN]
                if j is not None:
                    ctx[j] = fut + [w for w in ctx[j] if w not in fut]
        if tk["pos"] == "AUX":
            ctx[i] = [w for w in ctx[i] if w.lower() in AUX_EN or w.lower() in NEG_OK and False]
            continue
        if not is_fw(i):
            continue
        fw = TW.FW[tk["k"]]
        known = _fw_known(fw) | (EN_ART if fw[0] in ("article", "determiner") else set())
        if fw[0] == "negation":
            ctx[i] = [w for w in ctx[i] if w.lower() in NEG_OK]
            continue
        stray = [w for w in ctx[i] if w.lower() not in known]
        if not stray:
            continue
        ctx[i] = [w for w in ctx[i] if w.lower() in known]
        for w in stray:
            near = [j for j in (i - 1, i + 1, i - 2, i + 2) if 0 <= j < len(toks) and not toks[j]["punct"] and not ctx.get(j)]
            dest = next((j for j in near if is_fw(j) and w.lower() in _fw_known(TW.FW[toks[j]["k"]])), None)
            if dest is None:
                dest = next((j for j in near if not is_fw(j) and toks[j]["pos"] != "AUX"), None)
            if dest is not None:
                ctx[dest] = [w]
    for i, tk in enumerate(toks):
        # content words: drop a leading English article the model tied to the noun ("enfant" = a child)
        if not is_fw(i) and len(ctx.get(i, [])) > 1 and ctx[i][0].lower() in EN_ART:
            ctx[i] = ctx[i][1:]


# ---------------------------------------------------------------- line analysis
def analyze_lines(texts, lang):
    """texts: display lines (Whisper words joined). Returns a list of analyses (same order)."""
    if lang not in LANGS:
        raise ValueError("unsupported language")
    db_en = _db("dict_en")
    db_sv = _db("dict_sv") if lang == "sv" else None
    clean = [_clean(t).strip() or "." for t in texts]
    # 1) French -> English with attention
    batch, res, sp_t = _translate("fr_en", clean, attention=True)
    en_lines, en_ctx = [], []
    for t, src, r in zip(texts, batch, res):
        hyp = r.hypotheses[0]
        att = r.attention[0]
        en_lines.append(_dec(hyp))
        ctext = _clean(t)
        spans = _piece_spans(ctext.strip(), src)
        off = len(ctext) - len(ctext.lstrip())
        spans = [(a + off, b + off) for a, b in spans]
        toks = _tokens(t)
        piece_tok = []
        for (a, b) in spans:
            ti = next((i for i, tk in enumerate(toks) if a < tk["e"] and b > tk["s"]), None) if b > a else None
            piece_tok.append(ti if ti is not None and not toks[ti]["punct"] else None)
        units = _en_units(hyp)
        ctx = {i: [] for i in range(len(toks))}
        for u in units:
            for ptxt, idx in u["parts"]:
                # each English word (or contraction half) goes to the French token with the most attention
                votes = {}
                for pi in idx:
                    row = att[pi][:len(src)]
                    for j, wgt in enumerate(row):
                        if piece_tok[j] is not None:
                            votes[piece_tok[j]] = votes.get(piece_tok[j], 0.0) + wgt
                if votes:
                    ti = max(votes, key=votes.get)
                    if votes[ti] >= 0.15 * len(idx) and ptxt not in ctx[ti]:
                        ctx[ti].append(ptxt)
        _fix_function_words(toks, ctx)
        en_ctx.append((toks, ctx))
    # 2) target line
    if lang == "en":
        tgt_lines = en_lines
    elif lang == "sv":
        _, r2, sp2 = _translate("en_sv", en_lines)
        tgt_lines = [_dec(x.hypotheses[0]) for x in r2]
    else:
        _, r2, sp2 = _translate("fr_ar", clean, prefix=[">>ara<<"])
        tgt_lines = [sp2.decode(x.hypotheses[0]) for x in r2]
    out = []
    for t, en, tgt, (toks, ctx) in zip(texts, en_lines, tgt_lines, en_ctx):
        tgt_words = _target_words(tgt) if lang != "en" else []
        al = {}
        if lang != "en":
            idx = [i for i, tk in enumerate(toks) if not tk["punct"]]
            try:
                a = _align_mbert([toks[i]["t"].strip() for i in idx], tgt_words)
                al = {idx[i]: js for i, js in a.items()}
            except Exception:
                traceback.print_exc()
        exprs = _find_expr(toks)
        tok_out = []
        for i, tk in enumerate(toks):
            if tk["punct"]:
                tok_out.append({"t": tk["t"], "s": tk["s"], "e": tk["e"], "p": 1})
                continue
            cen = ctx.get(i, [])[:3]
            if tk["pos"] != "PROPN":
                cen = [w if w == "I" else w.lower() for w in cen]
            lemma, rows = _choose_lemma(tk, cen, db_en)
            fw = TW.FW.get(tk["k"])
            if fw and tk["pos"] in ("NOUN", "VERB", "ADJ", "PROPN"):
                # tagged as a content word (e.g. "ton" = tone): keep the table only if the English agrees
                fw_words = {w.lower() for w in fw[1]} | set(fw[4])
                if not any(w.lower() in fw_words for w in cen):
                    fw = None
            aux = TW.AUX.get((tk.get("lemma") or "").lower()) if tk["pos"] == "AUX" else None
            # contextual English gloss
            g_en, c_en = " ".join(cen), bool(cen)
            pick = None
            if fw:
                low = [w.lower() for w in cen]
                for w in low:
                    if w in fw[4]:
                        pick = fw[4][w]
                        break
                nxt = next((toks[j]["k"] for j in range(i + 1, len(toks)) if not toks[j]["punct"]), "")
                if tk["k"] == "il" and not cen and nxt in ("faut", "fallait", "fallu", "y", "pleut", "était", "suffit", "paraît", "semble"):
                    pick = ("it", "det", "(—)")   # impersonal "il": il faut, il y a
                if not cen:
                    g_en, c_en = (pick[0] if pick else fw[1][0]), False
            elif aux and not cen:
                m = tk.get("morph") or {}
                third = m.get("Person") == "3" and m.get("Number") != "Plur"
                if (tk.get("lemma") or "").lower() == "avoir":
                    g_en = "(has)" if third else "(have)"
                else:
                    g_en = "(is)" if third else ("(am)" if m.get("Person") == "1" and m.get("Number") != "Plur" else "(are)")
                c_en = False
            if not g_en:
                alt = _alts_from_rows(rows, tk["pos"], limit=1)
                g_en, c_en = (alt[0] if alt else ""), False
            # gloss in the chosen language
            if lang == "en":
                g, c = g_en, c_en
            else:
                aligned = [tgt_words[j] for j in al.get(i, []) if j < len(tgt_words) and not PUNCT_RE.match(tgt_words[j])]
                li = 1 if lang == "ar" else 2   # FW tuple: (pos, en, sv, ar)
                if fw:
                    cand = pick[2 if lang == "ar" else 1] if pick else fw[3 if lang == "ar" else 2][0]
                    obj_pron = fw[4] is TW.OBJ3 and pick is not None and pick[0] in ("him", "her", "it", "them")
                    if lang == "ar" and (fw[4] is TW.POSS3 or obj_pron or tk["k"] == "lui"):
                        # Arabic glues his/her onto the word: follow the Arabic line (حفلتها -> ـها) so gloss and line agree
                        near = [i] + ([j for j in range(i + 1, min(len(toks), i + 3)) if not toks[j]["punct"]][:1])
                        words_ar = [tgt_words[j] for n in near for j in al.get(n, []) if j < len(tgt_words)]
                        table = TW.POSS3 if fw[4] is TW.POSS3 else TW.OBJ3
                        for wa in words_ar:
                            f = _fold(wa)
                            key = "their" if f.endswith("هم") else "her" if f.endswith("ها") else "his" if f.endswith("ه") and len(f) > 2 else None
                            if key and fw[4] is not TW.POSS3:
                                key = {"their": "them", "her": "her", "his": "him"}[key]
                            if tk["k"] == "lui" and key:
                                cand, pick = {"them": "لهم", "her": "لها / ـها", "him": "لهُ / ـهُ"}[key], pick or ("", "", "")
                                break
                            if key and key in table:
                                cand, pick = table[key][2], table[key]
                                break
                    if lang == "sv" and aligned:
                        okset = {_fold(x) for x in ([pick[1]] if pick else []) + fw[2]}
                        okset |= {_fold(p) for x in list(okset) for p in x.split("/")}
                        okset |= {_fold(x) for row in _dict_rows(db_sv, lemma) for x in (row[1] or "").split(" | ")}
                        good = [w[:1].lower() + w[1:] if tk["k"] not in ("je", "j'") else w.lower() for w in aligned if _fold(w) in okset]
                        g, c = (" ".join(good), True) if good else (cand, bool(pick))
                    else:
                        g, c = cand, bool(pick)
                elif aux:
                    if lang == "sv" and aligned and _fold(aligned[0]) in ("har", "är", "hade", "var", "blev", "blir"):
                        g, c = aligned[0], True
                    else:
                        g, c = aux[3 if lang == "ar" else 2][0], False
                elif aligned and lang == "ar" and all(_fold(w) in AR_STOP for w in aligned):
                    g, c = "", False   # only a little grammar word was matched (به, في ...): use the dictionary instead
                elif aligned:
                    if lang == "sv" and tk["pos"] != "PROPN":
                        aligned = [w if w.isupper() and len(w) > 1 else w[:1].lower() + w[1:] for w in aligned]
                    g, c = " ".join(w for w in aligned[:3] if not (lang == "ar" and _fold(w) in AR_STOP) or len(aligned) == 1), True
                else:
                    g, c = "", False
                    if lang == "sv":
                        sv_rows = _dict_rows(db_sv, lemma)
                        sv_alts = _alts_from_rows(sv_rows, tk["pos"], limit=6)
                        tw = {_fold(w): w for w in tgt_words}
                        for a in sv_alts:
                            fa = _fold(a)
                            hit = next((orig for fw_, orig in tw.items() if len(fa) >= 3 and fw_.startswith(fa[:max(3, len(fa) - 1)])), None)
                            if hit:
                                g, c = hit, True
                                break
                        if not g and sv_alts:
                            g = sv_alts[0]
                if lang == "ar" and not g:
                    g = ""  # filled lazily in details; the gloss line stays empty rather than guessing
            pos_label = UD_POS.get(tk["pos"], "")
            if fw:
                pos_label = fw[0]
                if fw is TW.ART and pick and pick[0] in ("him", "her", "it", "them", "so"):
                    pos_label = "pronoun"
                if tk["k"] == "les" and pick and pick[0] == "them":
                    pos_label = "pronoun"
            elif aux:
                pos_label = "helper verb"
            else:
                best_lex = next((r[0] for r in rows if _match_en([r[1]], cen)), None) if cen else None
                wdp = _wd_pos(best_lex) if best_lex else None
                if wdp and wdp != pos_label and tk["pos"] not in ("PROPN",):
                    pos_label = wdp
            cat_ok = (UD_POS.get(tk["pos"]) == pos_label or (tk["pos"] == "AUX" and pos_label == "helper verb")
                      or (tk["pos"] == "DET" and pos_label in ("article", "possessive", "determiner"))
                      or (tk["pos"] == "PRON" and pos_label == "pronoun"))
            item = {"t": tk["t"], "s": tk["s"], "e": tk["e"], "k": tk["k"], "lemma": lemma, "pos": pos_label,
                    "upos": tk["pos"], "morph": _morph_text(tk) if cat_ok else "",
                    "g": g, "c": c, "en": g_en, "cen": c_en}
            if i in exprs:
                a, b, trs, txt = exprs[i]
                item["x"] = {"text": txt, "en": trs[0], "sv": trs[1], "ar": trs[2], "a": a, "b": b}
            tok_out.append(item)
        out.append({"src": t, "tr": tgt, "en": en, "lang": lang, "tokens": tok_out, "v": VERSION})
    if lang == "ar":
        # content words the aligner could not place: dictionary-style meaning of the lemma (marked as not contextual)
        need = [(li, ti) for li, a in enumerate(out) for ti, tk in enumerate(a["tokens"]) if not tk.get("p") and not tk.get("g")]
        if need:
            try:
                lem = [out[li]["tokens"][ti]["lemma"] for li, ti in need]
                _, res, sp_t = _translate("fr_ar", lem, prefix=[">>ara<<"])
                for (li, ti), r in zip(need, res):
                    out[li]["tokens"][ti]["g"] = sp_t.decode(r.hypotheses[0]).strip(" .:-\"'")
            except Exception:
                traceback.print_exc()
    return out


def word_details(line, lang, k_tokens):
    """Popover: alternatives for the given token indexes of an analysed line."""
    db_en = _db("dict_en")
    db_sv = _db("dict_sv") if lang == "sv" else None
    items = []
    for i in k_tokens:
        tk = line["tokens"][i]
        if tk.get("p"):
            continue
        fw = TW.FW.get(tk["k"])
        rows = _dict_rows(db_en, tk["lemma"])
        ctx_en = tk["en"].split() if tk.get("cen") else []
        if fw and tk["upos"] not in CONTENT_POS:
            alts_en = [a for a in fw[1] if a.lower() != tk["en"].lower()][:3]
        else:
            alts_en = _alts_from_rows(rows, tk["upos"], ctx_en + [tk["en"]], limit=3)
        alts = alts_en
        if lang == "sv":
            if fw and tk["upos"] not in CONTENT_POS:
                alts = [a for a in fw[2] if _fold(a) != _fold(tk["g"])][:3]
            else:
                alts = _alts_from_rows(_dict_rows(db_sv, tk["lemma"]), tk["upos"], [tk["g"]], limit=3)
        elif lang == "ar":
            if fw and tk["upos"] not in CONTENT_POS:
                alts = [a for a in fw[3] if a != tk["g"]][:3]
            else:
                try:
                    _, res, sp_t = _translate("fr_ar", [tk["lemma"]], prefix=[">>ara<<"], nbest=4, beam=6)
                    seen, alts = {_fold(tk["g"]).removeprefix("ال")}, []
                    for h in res[0].hypotheses:
                        a = sp_t.decode(h).strip(" .:-\"'")
                        f = _fold(a).removeprefix("ال")
                        if a and f and f not in seen and not re.search(r"[A-Za-z]", a):
                            seen.add(f)
                            alts.append(a)
                    alts = alts[:3]
                except Exception:
                    traceback.print_exc()
                    alts = []
        d = dict(tk)
        d["alts"] = alts
        d["alts_en"] = alts_en if lang != "en" else []
        items.append(d)
    return items


# ---------------------------------------------------------------- per-job cache + background work
def _cache_path(job_dir: Path, lang):
    return job_dir / "translate" / f"{lang}.json"


def _load_cache(job_dir, lang):
    p = _cache_path(job_dir, lang)
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        if d.get("v") == VERSION:
            return d
    except Exception:
        pass
    return {"v": VERSION, "lines": {}, "details": {}}


def _save_cache(job_dir, lang, d):
    p = _cache_path(job_dir, lang)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    tmp.replace(p)


def _display(an, words):
    """Map token glosses onto the app's lyric words (Whisper words, e.g. ' l' + "'aime")."""
    spans, pos = [], 0
    for w in words:
        spans.append((pos, pos + len(w)))
        pos += len(w)
    res = []
    toks = an["tokens"]
    for (a, b) in spans:
        idx = [i for i, t in enumerate(toks) if a <= t["s"] < b and not t.get("p")]
        gl, ctxs = [], []
        for i in idx:
            g = toks[i].get("g") or ""
            if g and (not gl or gl[-1] != g):
                gl.append(g)
            ctxs.append(bool(toks[i].get("c")))
        res.append({"g": " · ".join(gl), "c": bool(ctxs) and all(ctxs), "i": idx})
    return res


def _norm_words(words):
    """Whisper words carry their own leading space (' Je', ' t'aime'). If a caller sent bare words
    (['Je', "t'aime"]), add the spaces back so the line reads 'Je t'aime', not 'Jet'aime'."""
    words = [str(w) for w in words]
    if len(words) < 2 or any(w[:1].isspace() for w in words[1:]):
        return words
    out = [words[0]]
    for w in words[1:]:
        p = out[-1]
        glue = (not w) or (not p) or p[-1] in "'’-" or w[0] in "'’-,.;:!?)…»"
        out.append(w if glue else " " + w)
    return out


def _line_text(words):
    return "".join(words)


def translate_job(job_dir: Path, lang, lines):
    """lines: [[word,...],...] -> {state, done, total, lines:[{tr,en,words:[{g,c,i}]}|None], msg}"""
    if lang not in LANGS:
        raise ValueError("language must be en, ar or sv")
    lines = [_norm_words(ln or []) for ln in lines]
    miss = missing_python(lang)
    if miss:
        return {"state": "error", "msg": "Missing Python packages: " + ", ".join(miss) +
                ". Close the app and start it again with run.command (it installs them)."}
    if any(not asset_ready(k) for k in NEEDS[lang]):
        st = start_download(lang)
        if st.get("state") != "ready":
            return {"state": st["state"] if st["state"] != "error" else "error", "msg": st.get("msg", ""), "pct": st.get("pct", 0)}
    texts = [_line_text(ws) for ws in lines]
    with _CACHE_LOCK:
        cache = _load_cache(job_dir, lang)
    todo = [t for t in dict.fromkeys(texts) if t.strip() and t not in cache["lines"]]
    key = (str(job_dir), lang)
    w = _WORK.get(key)
    if todo and not (w and w["thread"].is_alive()):
        w = {"done": 0, "total": len(todo), "error": None}

        def run(w=w, todo=todo):
            try:
                for i in range(0, len(todo), 6):
                    chunk = todo[i:i + 6]
                    an = analyze_lines(chunk, lang)
                    with _CACHE_LOCK:
                        c = _load_cache(job_dir, lang)
                        for t, a in zip(chunk, an):
                            c["lines"][t] = a
                        _save_cache(job_dir, lang, c)
                    w["done"] += len(chunk)
            except Exception as e:
                traceback.print_exc()
                w["error"] = f"{type(e).__name__}: {e}"
        w["thread"] = threading.Thread(target=run, daemon=True)
        _WORK[key] = w
        w["thread"].start()
    out_lines = []
    for ws, t in zip(lines, texts):
        an = cache["lines"].get(t)
        out_lines.append({"tr": an["tr"], "en": an["en"], "words": _display(an, ws)} if an else None)
    if w and w.get("error") and todo:
        return {"state": "error", "msg": "Translation failed: " + w["error"], "lines": out_lines}
    if todo:
        done = w["done"] if w else 0
        total = (w["total"] if w else len(todo))
        first = not any(_M.get(k) for k in ("fr_en",))
        return {"state": "working", "lines": out_lines, "done": len(texts) - len(todo), "total": len(texts),
                "msg": f"Translating the lyrics into {LANGS[lang]}… {len(texts) - len(todo)}/{len(texts)} lines" +
                       (" (loading models, a few seconds the first time)" if first else "")}
    return {"state": "ready", "lines": out_lines}


def details(job_dir: Path, lang, words, k):
    words = _norm_words(words)
    text = _line_text(words)
    with _CACHE_LOCK:
        cache = _load_cache(job_dir, lang)
    an = cache["lines"].get(text)
    if not an:
        an = analyze_lines([text], lang)[0]
        with _CACHE_LOCK:
            c = _load_cache(job_dir, lang)
            c["lines"][text] = an
            _save_cache(job_dir, lang, c)
    disp = _display(an, words)
    if not (0 <= k < len(disp)):
        raise ValueError("word index out of range")
    dkey = f"{text}\u241f{k}"
    items = cache["details"].get(dkey)
    if items is None:
        items = word_details(an, lang, disp[k]["i"])
        with _CACHE_LOCK:
            c = _load_cache(job_dir, lang)
            c["details"][dkey] = items
            _save_cache(job_dir, lang, c)
    return {"word": words[k].strip(), "lang": lang, "items": items, "tr": an["tr"], "en": an["en"], "line": text.strip()}


# ---------------------------------------------------------------- vocabulary list (vocab.json at the app root)
VOCAB = BASE / "vocab.json"
_VLOCK = threading.Lock()


def vocab_load():
    try:
        d = json.loads(VOCAB.read_text(encoding="utf-8"))
        return d if isinstance(d, list) else []
    except Exception:
        return []


def vocab_add(entry: dict):
    keep = ("word", "lemma", "pos", "meaning", "lang", "meaning_en", "line", "line_tr", "song", "job")
    e = {k: str(entry.get(k) or "")[:500] for k in keep}
    if not e["word"]:
        raise ValueError("word missing")
    with _VLOCK:
        lst = vocab_load()
        for x in lst:
            if x.get("word", "").lower() == e["word"].lower() and x.get("line") == e["line"] and x.get("lang") == e["lang"]:
                return {"ok": True, "dup": True, "count": len(lst), "id": x.get("id")}
        e["id"] = f"{int(time.time() * 1000):x}"
        e["added"] = time.strftime("%Y-%m-%d %H:%M")
        lst.append(e)
        tmp = VOCAB.with_suffix(".tmp")
        tmp.write_text(json.dumps(lst, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(VOCAB)
        return {"ok": True, "count": len(lst), "id": e["id"]}


def vocab_delete(vid):
    with _VLOCK:
        lst = vocab_load()
        new = [x for x in lst if x.get("id") != vid]
        tmp = VOCAB.with_suffix(".tmp")
        tmp.write_text(json.dumps(new, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(VOCAB)
        return {"ok": True, "count": len(new)}


def vocab_csv():
    import csv
    import io
    buf = io.StringIO()
    w = csv.writer(buf)
    cols = ["word", "lemma", "pos", "meaning", "lang", "meaning_en", "line", "line_tr", "song", "added"]
    w.writerow(cols)
    for x in vocab_load():
        w.writerow([x.get(c, "") for c in cols])
    return "\ufeff" + buf.getvalue()  # BOM so Excel / Numbers open Arabic correctly
