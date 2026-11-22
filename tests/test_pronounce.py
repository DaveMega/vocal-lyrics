"""Regression tests for the silent-letter engine (pronounce.py).

Run:  python tests/test_pronounce.py        (or: python -m pytest tests/)
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import pronounce as P  # noqa: E402
from fr_silent_cases import CASES  # noqa: E402

# English / Spanish / Italian: unchanged rule engines (word -> marks)
OTHER = [
    ("en", "knight", "_ni__t"), ("en", "write", "_rit_"), ("en", "lamb", "lam_"), ("en", "island", "i_land"),
    ("en", "hour", "_our"), ("en", "make", "mak_"), ("en", "listen", "lis_en"), ("en", "autumn", "autum_"),
    ("es", "hola", "_ola"), ("es", "queso", "q_eso"), ("es", "guitarra", "g_itarra"), ("es", "chico", "chico"),
    ("it", "hanno", "_anno"), ("it", "ciao", "c_ao"), ("it", "giorno", "g_orno"), ("it", "figlio", "figl_o"),
]


def render(tokens, lang="fr"):
    """marks in the CASES notation."""
    out = []
    for w in P.analyze_line(tokens, lang):
        x = "".join(t.upper() if k == "l" else ("_" * len(t) if k == "s" else ("*" * len(t) if k == "m" else t.lower()))
                    for t, k in w["s"])
        if w["link"] and x[-1:].islower():
            x = x[:-1] + x[-1].upper()  # nasal liaison (un‿ami): the letter is already pronounced
        out.append(x)
    return " ".join(out)


def _tokens(text):
    return text if isinstance(text, list) else text.split()


def check_all(verbose=True):
    bad = []
    for text, exp in CASES:
        got = render(_tokens(text))
        if got != exp:
            bad.append((text, exp, got))
    for lang, word, exp in OTHER:
        got = render([word], lang)
        if got != exp:
            bad.append((f"[{lang}] {word}", exp, got))
    if verbose:
        n = len(CASES) + len(OTHER)
        words = sum(len(_tokens(t)) for t, _ in CASES)
        print(f"pronounce: {n - len(bad)}/{n} cases pass ({len(CASES)} French cases, {words} words; {len(OTHER)} en/es/it)")
        for t, e, g in bad:
            print(f"  FAIL {str(t):40s} expected {e!r:34s} got {g!r}")
    return bad


def test_french_and_others():
    assert not check_all(verbose=False)


def test_elided_clitics_never_silent():
    for cl in ("l", "d", "j", "m", "n", "s", "t", "c", "qu", "jusqu", "lorsqu", "puisqu", "presqu", "quelqu"):
        for toks in ([cl + "'ai"], [cl + "'", "ai"], [cl, "'ai"]):
            r = P.analyze_line(toks, "fr")[0]
            assert all(k != "s" for _, k in r["s"]), (toks, r["s"])


def test_api_shape():
    r = P.analyze_line(["Les", "amis,"], "fr")
    assert r[0]["link"] and r[0]["s"][-1] == ["s", "l"] and r[1]["s"][-1] == [",", "x"]
    assert isinstance(P.PRON_VERSION, int) and P.PRON_VERSION >= 2


if __name__ == "__main__":
    ok = not check_all()
    try:
        test_elided_clitics_never_silent(); test_api_shape()
        print("elision and API checks pass")
    except AssertionError as e:
        ok = False; print("FAIL", e)
    sys.exit(0 if ok else 1)
