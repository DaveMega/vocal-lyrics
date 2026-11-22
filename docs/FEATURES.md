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
| **… Punctuation pacing** ⭐ | dropdown *Off / Comma / Colon-semicolon / Full stop*: a mark after every word so the voice pauses by itself, nothing stretched (Ahmad's favourite). Turns on Reading only; speed buttons don't apply | `punct_pacing.py` |
| **… Voice source** | *Online (Edge)* (default: Microsoft neural voices; with no internet, new lines are read by Piper) or *Offline (Piper)* (local voice, fr_FR-siwis female / fr_FR-tom male) | `render_vocals`, `offline_voice.py`, `#voiceEngine` |
| **… Male / female voice** | *Reading voice* dropdown | `read_aloud.VOICES`, `offline_voice.VOICES` |
| **… Keep liaisons together** | on by default with pacing/dictation (les‿amis stays one unit) | `dictation.units()` |
| **… Natural slow voice** (opt-in, rejected by Ahmad) | 🐢 checkbox: native slower voice + PSOLA for the rest | `read_aloud.native_rate_for`, `speech_stretch` |
| **… Dictation (word by word)** (opt-in, rejected by Ahmad) | checkbox: cut at word boundaries + gaps | `dictation.py` |
| **▶ Normal speed** | one click plays the original song at 100 % (no slowing / reading / voice-forward), lyrics in sync; *↩ Back to study* returns | `index.html` (`normalPlay`, `leaveNormal`) |

## Lyrics window

| Feature | How to use it | Code |
|---|---|---|
| **Synced karaoke lyrics** | the current word lights up; click a word to play from it, **Shift-click** to hear just that word (no page text selection), click a time to play from there, ⟳ loops a line | `index.html` (`showLyrics`, `playFrom`) |
| **Lyrics editor** | ✏️ edit the text, save → re-aligned, renders refreshed | `POST /api/lyrics`, `app.save_lyrics` |
| **Silent letters** | *Show silent letters* + style **Red / Faded / Hidden**: letters that are written but not pronounced are red, pale grey, or left out of the display (the word closes up). Off = no colour, letters stay. Liaison letters get a ‿ mark. Hover a word for a rough pronunciation. French first; also English (CMUdict), Spanish, Italian | `pronounce.py`, `/api/pron`, `decorate()`, `SIL_STYLES` |
| **Word translation** | 🌐 menu: English / العربية / Svenska; a small gloss under each word. Click a gloss or Option-click a word for lemma (dirai → dire), part of speech, other meanings, the whole line translated | `word_translate.py`, `word_tables.py`, `/api/translate` |
| **Vocabulary list** | *Save word* in the popover → 📒 Words; export CSV | `/api/vocab`, `vocab.json` |

## Experimental Reading view

Under the lyrics window: the lyrics as plain text (repeats removed, editable), read by an offline voice (Piper
Siwis default, Piper Tom/UPMC/MLS/Gilles, Kokoro ff_siwis, macOS voices with `say` on a Mac), with one
proportional speed/zoom slider and green/red sound colouring. Code: `reading.py`, `/api/reading/*`,
`scripts/compare_mac_voices.sh`. Ahmad found the slowed quality poor (see DECISIONS), so it stays experimental.

## Offline and project tools

| Feature | How to use it | Code |
|---|---|---|
| **Offline bundle** | `scripts/prepare_offline.sh` once while online → `wheelhouse/` + `models/` | `scripts/prepare_offline.sh`, `scripts/prepare_offline.py`, `offline_manifest.py` |
| **Offline mode** | `./run.sh --offline`, or automatic with no network; page shows "✈ Offline mode" | `run.sh`, `offline_env.py` |
| **Bundle check** | `./run.sh --check-offline` or `.venv/bin/python scripts/check_offline.py [--json]` | `scripts/check_offline.py` |
| **Mac voice comparison** | `./scripts/compare_mac_voices.sh` writes WAVs of the installed French macOS voices | `scripts/compare_mac_voices.sh` |
