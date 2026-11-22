# Decision log

What was tried, what Ahmad (the user this was built for) accepted or rejected, and why. Newest decisions are
at the bottom of each section. "Measured" means an automatic measurement on the development box (Linux CPU):
Whisper WER/CER for intelligibility, UTMOS (utmos22_strong) as a rough naturalness score. UTMOS was trained
mostly on English, so treat it as a relative ranking only. Listening by Ahmad always overrides the numbers.

**Goal (from the start):** a local app on an Apple Silicon MacBook Air to learn French and soften the accent
through songs: separate the voice, transcribe the lyrics, play the voice forward, slow the whole song with high
quality ("like someone reading a poem"), synced karaoke lyrics with an editor. Phase 2: film dialogue.

## Platform and install

| Decision | Why |
|---|---|
| <a id="port-5050"></a>**Port 5050**, bound to 127.0.0.1 | macOS uses port 5000 for the AirPlay Receiver (ControlCenter), so Flask's default failed or reached the wrong server on the Mac. `PORT=` overrides it. |
| Everything local, Python + Flask + one HTML page | runs on the Mac with no account; no build step, easy to hack |
| `run.command` (Finder double-click) → `run.sh` | Ahmad starts it from Finder |
| Zips are built with Python `zipfile`, keeping the exec bits | an early zip lost them: zsh said "permission denied" for `vocal_tools.py` / `read_aloud.py` when running scripts |
| **"vocal-lyrics 2" install pitfall** | unzipping a new version next to the old folder made macOS create `vocal-lyrics 2`, while `run.command` kept starting the old `vocal-lyrics`. The new dropdown "was not there". Fix: copy the new files *into* `Downloads › vocal-lyrics` (Replace), or install from git. Lesson: always tell the user the exact folder, and check which folder the server runs from. |
| **Old server still running after an update** | Safari showed "The string did not match the expected pattern" (its message for a non-JSON reply): the page was new, the server was the old process. Fix: close the Terminal window (Terminate) and start `run.command` again; then Cmd+Shift+R. |
| mlx-whisper on Apple Silicon, faster-whisper elsewhere | Apple GPU transcription is several times faster on the Mac; faster-whisper is the CPU fallback |
| Demucs on MPS with automatic CPU retry | some MPS ops fail on some torch versions |

## Slowing down

| Tried | Result | Decision |
|---|---|---|
| ffmpeg `atempo` | phasey, metallic | never used |
| Rubber Band per channel | left/right drift: L/R correlation fell from 0.94 to 0.14–0.67 → hollow, "watery" voice (the v1 complaint) | replaced |
| **Rubber Band R3 `--fine --centre-focus`** | correlation stays 0.94 | **default** (install with `brew install rubberband`) |
| WSOLA (audiotsm) per channel | correlation 0.10 | fallback runs on the mid channel only |
| Some songs "did not slow" (e.g. a Dany Brillant song) + "if quality can be enhanced, even better" | fixed in render v3 (per the code: the slowed whole song now uses the same source the mode plays at 100 %, so slowing never switches mix; renders from older chains are never served again) | mode-aware source (`default_source`), `RENDER_VERSION` in every cache key (old renders deleted), 320 kbps CBR MP3 + FLAC download, float intermediates, −1 dB limiter |
| Separation *Best* = `mdx_extra`, 2 shifts | ~12 dB less music in the vocal where nobody sings (−62 vs −50 dB), ~4× slower | offered as *Best*; htdemucs stays *Fast* |
| "Spoken / Reading" (turn singing into speech by editing) | 88 of 132 word joins have no pause; melody/vibrato still say "singing" | kept, but honestly labelled; led to *Read, then sung* |

## Voices and reading

| Tried | Result | Decision |
|---|---|---|
| **Voice-cloned reading, XTTS-v2** (singer's timbre) | prototype worked (2–4 s/line CPU) but needs its own venv (torch 2.14 vs the app's < 2.9), 1.8 GB model, **Coqui Public Model License = non-commercial**, adds/drops words (6 of 24 lines re-generated) | **declined by Ahmad**; documented under "Premium options" |
| **Read, then sung** with Microsoft Edge neural voices (`edge-tts`, free, online, lyric text only) | natural speech rhythm, then the singer | **accepted**; Ahmad: "the reading is fantastic", "Reading only" option is his main use |
| Free offline French TTS (research + build): Piper, Kokoro, macOS voices, eSpeak NG, Coqui | measured ranking below | built as the **experimental Reading view** (nothing existing changed) |
| Reading view with one proportional speed/zoom slider (stretch the whole timeline) | Ahmad: "the quality is very bad" when slowed; *Read, then sung → Reading only* was better | Reading view stays experimental |
| **Dictation, cut-and-gap** (read once, cut at word boundaries, add pauses) | Ahmad: "not good at all" (words sound clipped out of context) | **rejected**; kept as an opt-in checkbox |
| Ahmad's idea: record at 40 %, then slow that recording again | speeds multiply (40 % × 50 % = 20 %) but the first stretch's artifacts get stretched again | explained, not built |
| **Native slow voice + PSOLA** (voice service asked for −50 %, the slowest it honours: −60…−100 % give identical audio; PSOLA for the rest) | measured much better than stretching (UTMOS at 40 %: 2.84 vs 1.57; at 25 %: 2.21 vs 1.41), but Ahmad: "not satisfied at all" | **rejected**; kept as the opt-in 🐢 checkbox |
| Finding: until then the speed buttons never slowed the *reading* voice, only the singing | explains why "40 %" sounded clean | noted |
| **Punctuation pacing** (Ahmad's idea): a comma / colon / full stop after every word, so the voice pauses by itself; Ahmad designed the single dropdown (Comma, Colon/semicolon, Full stop for the whole text) | nothing is cut or stretched; measured pauses (Henri/Denise, rate −10 %): comma 0.26/0.31 s, colon 0.22/0.32 s, full stop 0.97/0.96 s; repeated marks collapse, so there are only two lengths (short, long); comma/colon make words rise, full stop makes them fall | **loved**: "Now we are talking … You did it my friend" |
| Liaison groups kept together in pacing/dictation (dans‿une, les‿amis) | cutting inside a liaison sounds wrong | on by default, can be turned off |

### Offline French voice evaluation (2026-11-20, automatic, 5 French sentences)

| Rank | Voice | WER | CER | UTMOS | RTF (CPU) | Licence of the data |
|---|---|---|---|---|---|---|
| 1 | **Piper fr_FR-siwis-medium** (female) | 0.076 | 0.041 | 3.54 | 0.021 | CC BY 4.0 |
| 2 | Kokoro ff_siwis (female) | 0.104 | 0.057 | 3.37 | 0.149 | weights Apache-2.0, data CC BY 4.0 |
| 3 | Piper fr_FR-tom-medium (male) | 0.110 | 0.045 | 3.13 | 0.042 | AGPLv3 dataset |
| 4 | Piper fr_FR-gilles-low (male, 16 kHz) | 0.133 | 0.070 | 3.75 | 0.016 | CC0 |
| 5 | Piper fr_FR-upmc-medium | 0.145 | 0.074 | 3.21 | 0.036 | CC BY-SA 4.0 (Lessac-derived base) |
| 6 | Piper fr_FR-mls-medium | 0.303 | 0.196 | 3.02 | 0.020 | CC BY 4.0 |

Siwis became the default offline voice (best intelligibility, fast, clean CC BY chain). Ahmad got three MP3
samples (Siwis, Kokoro, Tom); the ranking is by measurement, he did not rank them by ear. macOS voices
(Thomas, Amélie, Audrey… Enhanced/Premium) can only be heard on the Mac: `scripts/compare_mac_voices.sh`.

### Offline Piper voice for Read-then-sung / Punctuation pacing (2026-11-21/22)

* Piper is the offline fallback only; online, edge-tts stays exactly as before (Ahmad's favourite sound).
  Voice source *Online (Edge)* uses cached edge lines offline and Piper only for lines never read before.
* Piper's own pauses at marks are short (natural median measured on a French song: comma ≈ 0.12 s,
  colon ≈ 0.23 s, full stop ≈ 0.36 s). To match the edge pauses Ahmad liked, silence is inserted *inside*
  Piper's own pause (at its quietest 5 ms, only if below −40 dB, zero-crossing snapped). Targets: comma 0.28 s,
  colon 0.27 s, full stop 0.96 s; measured word gaps after: 0.35 s / 0.30 s / 0.99 s. Where Piper makes no real
  pause (~1 in 5 commas) nothing is inserted, so a word is never cut.
* espeak reads "word. word." with a lower-case word as an abbreviation, so for Full stop each piece is
  capitalised: every word becomes its own short sentence with a falling tone.
* Piper sounds clearly more synthetic than the Edge voices; it is the "no internet" option, not a replacement.

## Pronunciation aid

| Decision | Why |
|---|---|
| Silent letters in **red**, French first, rule-based (`pronounce.py`), English via CMUdict | Ahmad's request: "mark the letters that are not pronounced" |
| Nasal n/m counted as pronounced; double consonants not red; swallowed inner e not red | only letters that are *never* said are marked |
| Liaison letters green with ‿ | they are silent alone but sounded here |
| **Red / Faded / Hidden** styles; unticking removes colour but keeps the letters | Ahmad: fade or hide silent letters; toggle off = normal text |
| Shift-click on a word plays just that word and no longer selects the page | Ahmad's screenshot of the whole page turning blue |
| ▶ **Normal speed** button | Ahmad: "play the song at normal speed, when tired with tutorial" |

### Silent-letter audit and fix (2026-11-22)

Ahmad noticed the reader saying letters that were red. In "Je t'ai volé ce sang" the **t** of *t'* was red,
but it is said. Cause: Whisper often splits an elision into two tokens (`t'` + `ai`, `j` + `'ai`), and the
engine read the lone `t` like the end of *et*/*chat* (silent). The reader was right; the marks were wrong.

The engine was then checked against real pronunciations: the 20,000 most frequent French words (wordfreq) plus
every word of the saved lyrics, against Wiktionary (WikiPron, ~97k entries) and espeak-ng, with an automatic
letter-to-phoneme alignment (`tools/pron_audit/`). Words matching a reference went from 88.7 % to 95.1 %;
excluding the two policy classes below, real disagreements fell from ~390 to ~210, nearly all loanwords and names.

| Decision | Why |
|---|---|
| Letters of an elided word (l' d' j' m' n' s' t' c' qu' jusqu' lorsqu' puisqu' presqu' quelqu' entr') are **never** silent, joined or split over two tokens | they are always pronounced; the split comes from Whisper |
| **u of qu/gu and e of ge+a/o = spelling marker** (`"m"` in the API): normal text, never red, never hidden; tooltip says "part of qu / gu" | they have no sound of their own but belong to the consonant. Hiding them would show *gerre*, *gitare*, *mangons*, which teaches the wrong sound (ge = ʒ). The u is said in aquarium, équation, linguistique, aiguille, ambiguïté (kept as pronounced) |
| **h** red whenever it adds nothing: initial h, th, rh, and ch = k (chœur, orchestre, psychologie, Christ, écho); pronounced only in ch = ʃ, ph, sh | one consistent rule: removing the h would not change the sound |
| Inner **e caduc** (samedi, également, maintenant) still **not** marked; an inner e right after a vowel before -ment or r+vowel **is** marked (paiement, dévouement, il jouera, tuerie, j'oublierai) | the first is often said in songs and slow speech; the second is never said |
| Final consonants: -er after a vowel stem is silent (jouer, tuer, créer, foyer; before only when the stem had 2 vowel groups); x said after one vowel or a consonant (index, thorax, lynx; not deux, prix, faux, flux); z said after a consonant or in zz (jazz, quartz); g said in -ing loanwords (parking); final -mb silent (plomb); -bourg silent g; final ch/ph/sh one sound (match, Joseph); final th = t (zénith) | from the audit classes |
| Exceptions added: cet, but (/byt/; buts /by/), yaourt, fret, internet, Latin -us (processus, consensus, autobus, opus…), -er loanwords (hacker, poker, master…), gars, cul, pouls, saoul, clerc, rompt, longtemps, vingtaine/vingtième, Renault-type -ault, lesquels/desquels/auxquels, tranquille, tiers, revers | audit + linguistic checking (espeak and Wiktionary each have errors, e.g. espeak treats unknown h-words as aspiré) |
| Context words: **tous** pronoun /tus/ unless a determiner follows (tous les jours /tu/); **plus** /plys/ in en plus, de plus, le plus at the end; **fait** /fɛt/ after le/un/en/au (not "il le fait"); **les os** /o/; **je sens** /sɑ̃/ (verb) vs le sens /sɑ̃s/; **tu as / tu m'as** /a/ vs un as; **dix ans** x linked as /z/; **vingt-deux** t said | the usual French rules |
| More -ent words read as nouns/adjectives (précédent, conséquent, occident, concurrent, cohérent, imminent…) and 3rd-singular verbs (il ressent, il consent, il ment) | they are not "ils …ent" plurals |
| h aspiré list extended (hagard, haleter, hamster, hanneton, hennir, héron, houx, huis, humer, hussard, hobby, hit, hall…); hallucination and haltère are muet | elision/liaison follow the h |
| Liaison after **suis** (je suis‿heureux) | very common in songs and careful speech |
| `PRON_VERSION = 2` in `pronounce.py`, returned by `/api/pron` and part of the page's cache key | marks from the old engine are not reused |
| Regression tests `tests/test_pronounce.py` + `tests/fr_silent_cases.py` (398 French cases incl. whole lyric lines and split elisions, 16 en/es/it) | the rules are many and interact |

Known limits: verb/noun homographs need context the engine does not have (*les poules couvent* vs *le couvent*,
*ils président* only with a subject, *fils* thread vs son, *est* direction mid-line); liaisons are the common
ones only (no optional liaisons after plural nouns/adjectives like *heureux‿enfants*); English words and proper
names inside French lyrics follow French rules unless listed; *août* is marked /u/ (also said /ut/); *cinq* keeps
its q before a consonant (both are heard); the tooltip IPA is rough.

## Simple view (2026-11-22)

| Decision | Why |
|---|---|
| **Simple view** on by default: only Spoken / Reading (mode), Read then sung + Spoken / Reading (Speed & style), ▶ Normal speed; Reading view hidden | Ahmad marked the parts he uses and asked to remove the rest, the Reading view entirely |
| **Hidden, not deleted**; *Show all options* brings everything back, choice saved in the browser | nothing breaks, older songs keep their modes, and the options can come back later. Deleting would save almost no disk space (the code is small; only the Reading view's voices are big, ~0.4 GB, and they stay downloadable) |
| The option in use for the open song stays visible even if it is a hidden one; a new upload uses Spoken / Reading | a song saved in another mode must still open, show what it plays, and play |
| Reading view is not even loaded while hidden | no needless work on song open |

## Translation

| Decision | Why |
|---|---|
| Word-level glosses (not only line translation) | Ahmad: "easier to build the vocabulary" |
| All offline and free: Argos fr→en on CTranslate2 (its guided-alignment attention gives word links) | no API keys, no text leaves the computer |
| Arabic: OPUS-MT fr→ar directly | clearly better than pivoting through English |
| Swedish: English pivot (Argos en→sv) | no good direct fr→sv model of that size; known to be clumsier |
| Word matching for ar/sv: multilingual BERT, SimAlign method | no training needed; 717 MB shared |
| Lemma/POS: spaCy `fr_core_news_sm` + simplemma, checked against WikDict; other meanings: WikDict | small, offline, Wiktionary-based |
| Grammar words from a hand table (`word_tables.py`) | aligners are unreliable on l', ses, que, en |
| Off by default, separate requirements file, failure-safe install | must not touch anything already working |

## Processing on servers (researched, not built)

Ahmad asked for faster processing and better quality on stronger servers, preferably via his Google (Gemini Pro)
and GitHub student subscriptions. The options discussed were GPU notebooks (Google Colab, Kaggle) running the same
pipeline; GitHub Codespaces is CPU-only and a Gemini subscription is not a place to run Demucs/Whisper. The offer to build a Colab/Kaggle notebook version is
open (see ROADMAP). The app stays local-first.

## Open source and offline (2026-11-22)

| Decision | Why |
|---|---|
| **MIT** for the project's own code | simple, permissive, compatible with every dependency here (including the GPL ones when combined) |
| Models and wheels are **not** in git; `scripts/prepare_offline.sh` fetches them into the folder | size (~5 GB) and their own licences (see THIRD_PARTY_LICENSES.md) |
| `wheelhouse/` pinned to what `.venv` already has (constraints from the installed versions) | an offline reinstall gives the same versions that already work |
| Offline mode automatic when there is no network and the bundle exists | Ahmad shouldn't have to remember a flag |
| No copyrighted audio or lyrics in the repository | songs are personal test material only |


## Punctuation pacing: Medium pause (2026-11-22)

Ahmad liked punctuation pacing but noticed that Comma, Colon/semicolon and the speed buttons from 20 % to 90 %
all sounded the same once pacing was on: the voice only has two natural pause lengths (short ≈ 0.25 s at a
comma or colon, long ≈ 1 s at a full stop), and the speed setting is ignored. He asked to hide the unused
speed controls and to add a pause between comma and full stop. Semicolon was agreed to be meaningless.

| Decision | Why |
|---|---|
| Rename the dropdown to **Short (comma) / Medium / Long (full stop)**; Off stays the default | the names say what you hear; "Colon/semicolon" did not |
| **Medium** uses the same comma punctuation (rising intonation, same word lengths), then lengthens only the silence in each inter-word pause to **0.50–0.55 s** (target 0.52 s) | the words stay exactly as the voice said them; only the quiet gap is extended, at a zero crossing, with the existing pause (or the stem's room tone) so there are no clicks. Karaoke word times are shifted by the inserted silence |
| The same Medium treatment on the **Piper** path (looped existing pause, not digital zero) | offline should match the three levels |
| Drop **Colon/semicolon**; saved settings and API values `'colon'` map to Medium | it measured the same as comma (~0.22–0.32 s) |
| When pacing is on, **hide the Speed buttons and the Fine slider**; show them again when pacing is Off. ▶ Normal speed stays visible | with pacing they have no effect, so offering 20/50/70/80/90 % would only waste work |
| Cache: do **not** bump the global `RENDER_VERSION`. Only Medium gets a pacing-key `pv`. Comma and full-stop renders are reused; cached metadata is relabelled Short / Long | already-made comma and full-stop versions stay instant |
