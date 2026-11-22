"""Audit pronounce.py's French silent letters against Wiktionary (WikiPron) and espeak-ng.

  python tools/pron_audit/audit.py [N_WORDS] [N_SIGNATURES]
Reference data (not in git, see README.md here): $PRON_REF (default tools/pron_audit/ref/):
  fra_latn_broad.tsv  WikiPron French broad transcriptions;  fr_top30k.txt  wordfreq top French words (one per line).
For every word the engine's mask is compared with the masks a letter-to-phoneme alignment gives for each
reference pronunciation; disagreements are grouped by (position, letter, engine>reference) and written to
disagree.tsv.  'p' said, 's' silent, 'm' marker (u of qu/gu, e of ge+a/o).
"""
import sys, json, re, collections, glob, os
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
import pronounce as P
from align import align, tok_ipa
REF = os.environ.get("PRON_REF", os.path.join(HERE, "ref"))

def engine_mask(w):
    r = P.analyze_line([w], "fr")[0]
    out = []
    for t, k in r["s"]:
        out += [{"p": "p", "s": "s", "l": "s", "x": "x", "m": "m"}.get(k, k)] * len(t)
    return "".join(out)

def load_wiki():
    d = collections.defaultdict(list)
    for line in open(f"{REF}/fra_latn_broad.tsv", encoding="utf-8"):
        w, p = line.rstrip("\n").split("\t")
        if "‿" in p: continue
        d[w].append(p)
    return d

def espeak_all(words):
    cache = f"{REF}/espeak_cache.json"
    c = json.load(open(cache)) if os.path.exists(cache) else {}
    todo = [w for w in words if w not in c]
    if todo:
        import espeakng_loader
        from phonemizer.backend.espeak.wrapper import EspeakWrapper
        EspeakWrapper.set_library(espeakng_loader.get_library_path()); EspeakWrapper.set_data_path(espeakng_loader.get_data_path())
        from phonemizer.backend import EspeakBackend
        b = EspeakBackend("fr-fr")
        for i in range(0, len(todo), 2000):
            ch = todo[i:i + 2000]
            for w, p in zip(ch, b.phonemize(ch, strip=True)):
                c[w] = p
        json.dump(c, open(cache, "w"), ensure_ascii=False)
    return c

def wordlist(n=20000):
    top = [w for w in open(f"{REF}/fr_top30k.txt", encoding="utf-8").read().split() if re.fullmatch(r"[a-zàâäéèêëîïôöùûüçœæ]+", w)]
    top = top[:n]
    lyr = set()
    for f in glob.glob(os.path.join(ROOT, "jobs", "*", "alignment.json")):
        try: d = json.load(open(f))
        except Exception: continue
        for s in d.get("segments", []):
            for t in re.findall(r"[a-zàâäéèêëîïôöùûüçœæ]+", s.get("text", "").lower()):
                lyr.add(t)
    extra = [w for w in open(f"{REF}/lyrics_words.txt", encoding="utf-8").read().split()] if os.path.exists(f"{REF}/lyrics_words.txt") else []
    seen, out = set(), []
    for w in top + sorted(lyr) + extra:
        if w not in seen and len(w) > 1 or w in ("a", "y", "à", "ô"):
            if w not in seen: seen.add(w); out.append(w)
    return out

def run(n=20000, show=40, report=None):
    wiki = load_wiki(); words = wordlist(n); esp = espeak_all(words)
    stats = collections.Counter(); sig = collections.defaultdict(list); rows = []
    for w in words:
        em = engine_mask(w)
        if "x" in em: continue
        refs = {}
        for p in wiki.get(w, []):
            cost, lab = align(w, tok_ipa(p))
            if cost < 2.4 * (1 + len(w) // 8): refs.setdefault(lab, []).append("wk:" + p.replace(" ", ""))
        if w in esp:
            cost, lab = align(w, tok_ipa(esp[w]))
            if cost < 2.4 * (1 + len(w) // 8): refs.setdefault(lab, []).append("es:" + esp[w])
        if not refs: stats["noref"] += 1; continue
        stats["words"] += 1
        if em in refs: stats["agree"] += 1; continue
        # pick the reference with fewest differing letters (prefer the one espeak and wiki share)
        def score(lab): return (sum(a != b for a, b in zip(em, lab)), -len(refs[lab]))
        best = min(refs, key=score)
        stats["disagree"] += 1
        rows.append((w, em, best, refs[best]))
        for k, (a, b) in enumerate(zip(em, best)):
            if a != b:
                pos = "end" if k >= len(w) - 1 else ("start" if k == 0 else "mid")
                ctx = w[max(0, k - 2):k] + "[" + w[k] + "]" + w[k + 1:k + 3]
                key = (pos, w[k], a + ">" + b)
                sig[key].append(w + " " + ctx)
    print(dict(stats), f"agree {stats['agree'] / max(1, stats['words']):.1%}")
    for key, ex in sorted(sig.items(), key=lambda kv: -len(kv[1]))[:show]:
        print(len(ex), key, " | ".join(e.split()[0] for e in ex[:14]))
    if report:
        with open(report, "w", encoding="utf-8") as f:
            for w, em, best, src in rows:
                f.write(f"{w}\t{em}\t{best}\t{' '.join(src)}\n")
    return stats, rows

if __name__ == "__main__":
    run(int(sys.argv[1]) if len(sys.argv) > 1 else 20000, int(sys.argv[2]) if len(sys.argv) > 2 else 60, os.path.join(REF, "disagree.tsv"))
