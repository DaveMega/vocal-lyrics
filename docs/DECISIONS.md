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
