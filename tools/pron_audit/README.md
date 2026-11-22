# Silent-letter audit (French)

Checks `pronounce.py` against real pronunciations instead of only hand-written tests.

1. Reference data (not in git; licences: WikiPron data CC BY-SA from Wiktionary, wordfreq lists CC BY-SA):
   ```
   mkdir -p tools/pron_audit/ref && cd tools/pron_audit/ref
   curl -LO https://raw.githubusercontent.com/CUNY-CL/wikipron/master/data/scrape/tsv/fra_latn_broad.tsv
   python -m pip install wordfreq && python -c "from wordfreq import top_n_list; open('fr_top30k.txt','w').write('\n'.join(top_n_list('fr', 30000)))"
   ```
2. espeak-ng comes with Piper (`espeakng_loader` + `phonemizer` in the venv); its output is cached in `ref/espeak_cache.json`.
3. Run `python tools/pron_audit/audit.py 20000 60`: agreement rate, the most frequent disagreement classes, and
   `ref/disagree.tsv` (word, engine mask, closest reference mask, sources).

`align.py` is a small dynamic-programming letter-to-phoneme aligner (French grapheme units such as ou, an, eau,
ch, gn, qu, double consonants). A letter that maps to no phoneme is silent. Both references can be wrong (espeak
guesses unknown words, Wiktionary lists regional variants), so a disagreement is a lead to check, not a verdict.
Inner e caduc (samedi, également) shows up as a big class on purpose: the app does not mark it (policy).

Result on 2026-11-22 (20k most frequent words + lyric words, 18,950 with a usable reference): the engine
matched a reference for 88.5 % of words before the fix and 95.1 % after; nearly all of the rest are the e caduc
policy (718), English loanwords and proper names.
