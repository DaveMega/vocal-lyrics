# Features

Every feature, how to use it, and where it lives in the code. The README has the longer explanations and the
measurements behind each choice; [DECISIONS.md](DECISIONS.md) has the history.

## Processing a song

| Feature | How to use it | Code |
|---|---|---|
| **Upload / modes** | Drop a file, pick a mode: *Slow whole song*, *Vocals only*, *Spoken / Reading*, *Instrumental*, *Voice forward*, *Film dialogue (beta)*; language (or auto) and Whisper size (small = default, medium = better on singing) | `app.upload`, `run_job`, `MODES` |
| **Separation quality** | Advanced → *Fast* (htdemucs) or *Best* (mdx_extra, 2 passes, ~4× slower, ~12 dB less music bleed) | `app.separate`, `SEP_PRESETS` |
| **Lyrics transcription** | automatic; stem + mix passes merged, hallucinations ("sous-titres…") filtered | `app.transcribe`, `HALLUCINATIONS` |
| **Word + letter timings** | automatic on the first render | `align.py`, `app.ensure_alignment` |
| **My songs (saved sessions)** | every job is saved in `jobs/` and listed after a restart; the Speed & style settings per song are remembered in the browser | `/api/jobs`, `status.json`, `saveStudio()`/`restoreStudio()` |
| **Re-run / remix** | process a saved song again with other options; change the music level of Voice forward without re-separating | `/api/rerun`, `/api/remix` |
| **Downloads** | each render as MP3 320 kbps + lossless FLAC, the original vocal WAV, lyrics .txt/.srt | `_render_q`, `/api/file` |

## Listening and studying

| Feature | How to use it | Code |
|---|---|---|
| **Slow whole song** | mode *Slow whole song*, speed buttons 100 … 25 % + fine slider (20–100 %); source: song, song with voice a little forward, voice-forward mix, instrumental | `vocal_tools.slow_down`/`stretch_uniform`, `app._render_whole` |
| **Slow-down engine** | Rubber Band R3 `--fine --centre-focus` if installed (`brew install rubberband`), else WSOLA on the mid channel | `vocal_tools.stretcher_info()` |
| **Voice forward / Film dialogue** | modes; voice chain (EQ, de-esser, compressor) over ducked music; dialogue adds noise reduction | `dsp.py` |
| **Vocal study → Sung, slowed** | the isolated vocal, slowed | `vocal_tools.slow_down` |
| **Vocal study → Word-separated** | slowed + pauses only where the singer really pauses | `vocal_tools.word_separated` |
| **Vocal study → Spoken / Reading** | like word-separated + held notes shortened; optional intonation (PSOLA) and music bed | `vocal_tools.spoken_reading` |
| **Read, then sung** | a neural voice reads each line, then the singer sings it (slowed). *Reading only* drops the singing | `read_aloud.read_then_sung` |
| **… Punctuation pacing** ⭐ | dropdown *Off / Short (comma) / Medium / Long (full stop)*: a mark after every word so the voice pauses by itself; words are never stretched (Ahmad's favourite). Medium uses the comma sound and lengthens only the silence to ≈ 0.5 s. Turns on Reading only; the speed buttons and Fine slider are hidden (they have no effect). Old 'colon' settings become Medium | `punct_pacing.py` |
| **… Prepare all versions** | ⬇ button in *Read, then sung*: one click queues *Short*, *Medium*, *Long* and *Off* (plain Reading only) for the current voice and Voice source, in the background, without interrupting playback. Already-cached versions are skipped; later clicks play instantly from the same `r_<key>` cache a normal click uses. Progress (`Preparing 2/4…`, then `✓ All 4 ready`) is stored on the server and comes back after a page reload; a ✓ appears on each ready dropdown option | `POST/GET /api/prepare/<id>`, `prepare_requests`, `#prepareAll` |
| **… Voice source** | *Online (Edge)* (default: Microsoft neural voices; with no internet, new lines are read by Piper) or *Offline (Piper)* (local voice, fr_FR-siwis female / fr_FR-tom male) | `render_vocals`, `offline_voice.py`, `#voiceEngine` |
| **… Male / female voice** | *Reading voice* dropdown | `read_aloud.VOICES`, `offline_voice.VOICES` |
| **… Keep liaisons together** | on by default with pacing/dictation (les‿amis stays one unit) | `dictation.units()` |
| **… Natural slow voice** (opt-in, rejected by Ahmad) | 🐢 checkbox: native slower voice + PSOLA for the rest | `read_aloud.native_rate_for`, `speech_stretch` |
| **… Dictation (word by word)** (opt-in, rejected by Ahmad) | checkbox: cut at word boundaries + gaps | `dictation.py` |
| **▶ Normal speed** | one click plays the **original song** at 100 % (no slowing / reading / voice-forward), lyrics in sync; *↩ Back to study* returns. Uses the uploaded original if the job still has it (`input.mp3` as-is; other formats transcoded once to `original.mp3`); otherwise `mix.mp3`; otherwise a one-time mix of the vocal and instrumental stems cached as `original_mix.mp3`. Never falls back to vocals only | `GET /api/original/<id>`, `ensure_original`, `index.html` (`playNormal`) |

## Lyrics window

| Feature | How to use it | Code |
|---|---|---|
| **Synced karaoke lyrics** | the current word lights up; click a word to play from it, **Shift-click** to hear just that word (no page text selection), click a time to play from there, ⟳ loops a line | `index.html` (`showLyrics`, `playFrom`) |
| **Lyrics editor** | ✏️ edit the text, save → re-aligned, renders refreshed | `POST /api/lyrics`, `app.save_lyrics` |
| **Silent letters** | *Show silent letters* + style **Red / Faded / Hidden**: letters that are written but not pronounced are red, pale grey, or left out of the display (the word closes up). Off = no colour, letters stay. Liaison letters get a ‿ mark. Hover a word for a rough pronunciation. French first; also English (CMUdict), Spanish, Italian. French rules cover start (h muet / aspiré), middle (se**p**t, auto**m**ne, doi**g**t, pai**e**ment) and end of words (CaReFuL, -er, -ent verbs vs nouns, tous/plus/six/dix/os/fait/sens by context, loanwords); elided l' d' j' t' qu' jusqu'… are never red, also when Whisper splits them ("t'" + "ai"). The u of qu/gu and the e of ge+a/o are spelling markers: shown as normal text (never red or hidden), tooltip explains them. Tests: `python tests/test_pronounce.py` (414 cases); audit against Wiktionary + espeak-ng: `tools/pron_audit/` | `pronounce.py` (`PRON_VERSION`), `/api/pron`, `decorate()`, `SIL_STYLES` |
| **Word translation** | 🌐 menu: English / العربية / Svenska; a small gloss under each word. Click a gloss or Option-click a word for lemma (dirai → dire), part of speech, other meanings, the whole line translated | `word_translate.py`, `word_tables.py`, `/api/translate` |
| **Vocabulary list** | *Save word* in the popover → 📒 Words; export CSV | `/api/vocab`, `vocab.json` |

## Simple view

| Feature | How to use it | Code |
|---|---|---|
| **Simple view** (on by default) | the *Simple view* tick next to *2. Mode* shows only what Ahmad uses: mode *Spoken / Reading*; Speed & style *Read, then sung* and *Spoken / Reading*; *▶ Normal speed*. The other modes and cards, the *Other tracks (original speed)* section, and the whole Reading view are **hidden, not removed**. *Show all options* (next to *2. Mode* and *Speed & style*) brings everything back; the choice is saved in the browser (`vl.simpleView`). A song saved in a hidden mode still opens and plays, and the card it uses stays visible while it is selected | `index.html` (`body.simple` CSS, `applySimpleView()`, `setSimpleView()`) |

## Experimental Reading view

Under the lyrics window: the lyrics as plain text (repeats removed, editable), read by an offline voice (Piper
Siwis default, Piper Tom/UPMC/MLS/Gilles, Kokoro ff_siwis, macOS voices with `say` on a Mac), with one
proportional speed/zoom slider and green/red sound colouring. Code: `reading.py`, `/api/reading/*`,
`scripts/compare_mac_voices.sh`. Ahmad found the slowed quality poor (see DECISIONS), so it stays experimental; it is hidden in Simple view (and only
loaded when shown).

## Offline and project tools

| Feature | How to use it | Code |
|---|---|---|
| **Offline bundle** | `scripts/prepare_offline.sh` once while online → `wheelhouse/` + `models/` | `scripts/prepare_offline.sh`, `scripts/prepare_offline.py`, `offline_manifest.py` |
| **Offline mode** | `./run.sh --offline`, or automatic with no network; page shows "✈ Offline mode" | `run.sh`, `offline_env.py` |
| **Bundle check** | `./run.sh --check-offline` or `.venv/bin/python scripts/check_offline.py [--json]` | `scripts/check_offline.py` |
| **Mac voice comparison** | `./scripts/compare_mac_voices.sh` writes WAVs of the installed French macOS voices | `scripts/compare_mac_voices.sh` |
