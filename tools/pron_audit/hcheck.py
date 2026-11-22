# h muet / aspiré: compare pronounce._starts_vowel_fr with espeak-ng's liaison in "les <word>" (espeak calls most unknown h-words aspiré, so read the list with care)
import sys, re; import os; H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(os.path.dirname(H))); sys.path.insert(0, H)
import pronounce as P, audit
import espeakng_loader
from phonemizer.backend.espeak.wrapper import EspeakWrapper
EspeakWrapper.set_library(espeakng_loader.get_library_path()); EspeakWrapper.set_data_path(espeakng_loader.get_data_path())
from phonemizer.backend import EspeakBackend
from phonemizer.separator import Separator
b = EspeakBackend("fr-fr")
words = [w for w in audit.wordlist(20000) if w.startswith("h") and len(w) > 2]
out = b.phonemize(["les " + w for w in words], strip=True, separator=Separator(word=" | ", phone=""))
dis = []
for w, p in zip(words, out):
    es_vowel = p.startswith("lez")
    en = P._starts_vowel_fr(w)
    if es_vowel != en: dis.append((w, "espeak:" + ("muet" if es_vowel else "aspiré"), "engine:" + ("muet" if en else "aspiré")))
print(len(words), len(dis))
for d in dis: print(*d)
