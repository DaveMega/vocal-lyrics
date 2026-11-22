# Developing

## Setup

Requirements: Python 3.10+ (3.11 recommended; the Mac uses Homebrew `python@3.11`), ffmpeg on PATH, optional
Rubber Band (`brew install rubberband`, Linux `apt install rubberband-cli`).

```bash
git clone <this repo> vocal-lyrics && cd vocal-lyrics
./run.sh                 # creates .venv, installs requirements*.txt, starts http://127.0.0.1:5050
PORT=5077 ./run.sh       # another port
```

`run.sh` re-installs when `requirements.txt` / `requirements-translate.txt` change (checksums in `.venv/*.ok`).
Apple Silicon also gets `requirements-mac.txt` (mlx-whisper). Without the launcher:

```bash
python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt -r requirements-translate.txt
.venv/bin/python app.py
```

Useful environment variables: `PORT`, `HOST`, `WHISPER_BACKEND=mlx|faster|openai`, `DEMUCS_DEVICE=cpu|mps|cuda`,
`CHUNK_SECONDS`, `VL_OFFLINE=1`, `VL_LOCAL_MODELS=1` (keep models in `models/` even without a bundle).

## Offline bundle

```bash
./scripts/prepare_offline.sh                 # once, online: wheelhouse/ + models/ (+ models/.bundle)
./scripts/prepare_offline.sh --no-wheels --langs fr,en,it,es --whisper small,medium,large-v3
./run.sh --check-offline                     # what is there, sizes
./run.sh --offline                           # never touch the network
```

* `offline_manifest.py` is the single list of downloadable models. **When you add a model, add an `Item` there**
  (files that must exist + a fetch function) and route any download through `offline_env.guard_download()`.
* `wheelhouse/` is platform-specific (the Mac's is macOS arm64 / cp311). Build it on the computer that will use it.

## Tests

The regression tests drive the real page with Puppeteer (headless Chrome) against a running server. They live
outside the repo for now (`/workspace/pwtest` on the development box) because they use local test songs; job ids
are hard-coded in each script.

```bash
PORT=5077 .venv/bin/python app.py &
cd pwtest && npm install puppeteer-core
node silent_styles.js   # silent-letter styles Red/Faded/Hidden, toggle off
node pacing.js          # Punctuation pacing dropdown + render
node translate.js       # word translation UI
node voice_engine.js    # Voice source select (Online/Offline) + Piper render
python offline_test.py PORT JOB_CACHED JOB_FRESH CLIP   # inside `unshare -rn` with lo up: full offline E2E
```

`offline_test.py` checks: no network, `/api/info` offline flags, slow/whole renders, edge-tts cache reuse,
automatic Piper fallback, Piper pacing at all three levels, read-then-sung with Piper, fr→en/ar/sv translation,
word popover, Reading view (Piper, Kokoro), and a brand-new upload through Demucs + Whisper + aligner.

Python checks used during development: `python -c "import pronounce; print(pronounce.fr_word('chantent'))"`, and the
measurement scripts referenced in the README (UTMOS/WER).

## Adding a song language

1. `languages.py`: add `("de", "German")` — any Whisper code works.
2. Word timings: add the torchaudio bundle to `align.BUNDLES` (e.g. `VOXPOPULI_ASR_BASE_10K_DE`; mind the
   CC BY-NC licence) — otherwise Whisper's own timestamps are used.
3. Read, then sung: add `(male, female)` Edge voice names to `read_aloud.VOICES` (`edge-tts --list-voices`).
4. Offline voice: add Piper voice keys to `offline_voice.VOICES` (names from
   https://huggingface.co/rhasspy/piper-voices); `prepare_offline.sh --langs ...,de` then downloads them.
5. Silent letters: add rules to `pronounce.py` and the code to `SUPPORTED`.
6. Punctuation pacing works for any language the voice supports; liaison grouping is French-only.

## Adding a translation target

In `word_translate.py`: add the language to `LANGS`, its assets to `ASSETS` (Argos package URL, or a Hugging Face
CTranslate2 repo with `files`), the list in `NEEDS`, optional grammar-word table in `word_tables.py`, and the
option in the 🌐 menu in `static/index.html`. The offline bundle picks it up through `NEEDS` automatically
(`--translate en,ar,sv,xx`).

## Adding a reading voice

* **Read-then-sung offline**: `offline_voice.VOICES[lang] = (male_key, female_key)`, add a licence note in
  `offline_voice.LICENSES` and in THIRD_PARTY_LICENSES.md.
* **Reading view**: `reading.PIPER_VOICES` (Piper) or a new engine branch next to `_synth_piper_text` / `_synth_kokoro_text` and in `list_voices`.
* Evaluate before switching defaults: Whisper WER/CER + UTMOS on the five sentences in DECISIONS.md, and let
  the learner listen.

## Conventions

* New features are **additive and opt-in**; "off" must produce byte-identical renders (keep "off" options out of
  the render key).
* Changing the render chain → bump `RENDER_VERSION` in `app.py`.
* Never commit `jobs/`, `models/`, `wheelhouse/`, `.venv/`, `vocab.json`, or any audio (see `.gitignore`).
* Keep the README user-facing; put internals in `docs/`.
