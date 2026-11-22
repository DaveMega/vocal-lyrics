# Architecture

Vocal & Lyrics Extractor is a single-user web app that runs on your own computer. A Flask server
(`app.py`) does the heavy work in background threads, and one HTML page (`static/index.html`, plain
JavaScript, no build step) is the interface. It listens on **http://127.0.0.1:5050** and nothing is
exposed to the network (see [DECISIONS.md](DECISIONS.md#port-5050) for why it isn't port 5000).

```
browser (static/index.html)
   │  fetch /api/...
   ▼
app.py ── Flask routes, job queue (one heavy job at a time), render cache
   ├─ offline_env.py      imported FIRST: model caches → models/, offline switches
   ├─ Demucs (torch)      separation: vocals / instrumental        [app.separate]
   ├─ Whisper             transcription: mlx-whisper (Apple GPU) → faster-whisper (CPU) → openai-whisper
   ├─ align.py            wav2vec2 CTC forced alignment → word + letter timings
   ├─ dsp.py              ffmpeg filter chains: voice-forward, film dialogue clarity
   ├─ vocal_tools.py      slow-down (Rubber Band R3 / WSOLA), word-separated, Spoken/Reading, intonation
   ├─ read_aloud.py       "Read, then sung" (edge-tts online voice, or Piper offline)
   │    ├─ punct_pacing.py    Punctuation pacing (a mark after every word)
   │    ├─ dictation.py       Dictation (word by word, cut + gaps)
   │    └─ offline_voice.py   Piper voice for the three above (offline fallback)
   ├─ pronounce.py        silent letters / liaisons (rules + CMUdict)          → /api/pron
   ├─ reading.py          experimental Reading view (plain text, Piper/Kokoro/macOS say)
   ├─ word_translate.py   word-level translation fr → en/ar/sv (+ word_tables.py)
   └─ languages.py        language list for the upload form
offline_manifest.py       list of every downloadable model (used by scripts/prepare_offline.py, check_offline.py)
```

## Modules

| Module | Role | Notes |
|---|---|---|
| `app.py` | Flask server, routes, job queue, Demucs separation, Whisper transcription, render dispatcher and cache | `RENDER_VERSION`, `SEP_PRESETS`, `MLX_REPOS`, `MODES` live here |
| `offline_env.py` | Points `HF_HOME`, `HF_HUB_CACHE` and `TORCH_HOME` into `models/` when the bundle exists (or `VL_LOCAL_MODELS=1`); in offline mode (`VL_OFFLINE=1`) sets `HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE`; `online()` quick TCP check; `guard_download()` | Must be imported before torch / transformers / huggingface_hub |
| `offline_manifest.py` | One list of everything downloaded lazily (Demucs, Whisper, wav2vec2, Piper, Kokoro, translation) with "files that must exist" and "how to fetch" | Add new models here so the offline bundle picks them up |
| `align.py` | CTC forced alignment of the Whisper transcript against the vocal stem (torchaudio wav2vec2: `WAV2VEC2_ASR_BASE_960H` en, `VOXPOPULI_ASR_BASE_10K_FR/IT/ES`) | Same method as WhisperX, without its 1 GB of dependencies |
| `vocal_tools.py` | Time-stretching (Rubber Band R3 `--fine --centre-focus` CLI, WSOLA fallback on the mid channel), word-separated and Spoken/Reading renderers, room tone, PSOLA/WORLD intonation, segment time maps | Rubber Band is an external program (GPL), called with `subprocess` |
| `dsp.py` | ffmpeg filter strings: `VOICE_CHAIN`, `DIALOGUE_CHAIN` | Edit these to change the voice-forward sound |
| `read_aloud.py` | "Read, then sung": splits lyrics into readable lines, gets the spoken line (edge-tts, cached), level-matches it, then appends the slowed sung line. Natural slow voice (native rate + PSOLA). Raises `VoiceOffline` when the online voice is needed and unreachable | `engine="piper"` routes to `offline_voice` |
| `punct_pacing.py` | Punctuation pacing: builds "Ce, soir, je, lui, …" text (liaison groups from `dictation.units()`), edge-tts with WordBoundary events, karaoke timing | Piper path: `offline_voice.synth_boundaries(..., pause=PAUSE_TARGET)` |
| `dictation.py` | Dictation: cuts the spoken line at word boundaries and adds room-tone gaps | Rejected by Ahmad but kept (opt-in checkbox) |
| `offline_voice.py` | Piper TTS for Read-then-sung / pacing / dictation: voice choice per language & gender, phoneme-aligned word timings, pause lengthening inside Piper's own silences | `VOICES`, `PAUSE_TARGET`, `BASE_LENGTH` |
| `pronounce.py` | Silent letters: per-character spans `p` pronounced / `s` silent / `l` liaison / `x` punctuation, plus tooltip pronunciation. French rules; English via rules + CMUdict; Spanish; Italian | Pure Python |
| `reading.py` | Experimental Reading view: plain-text lyrics (choruses deduplicated), offline TTS (Piper voices, Kokoro, optional macOS `say` with wav2vec2 alignment), one proportional speed/zoom slider, green/red sound colouring | Additive: nothing else imports it |
| `word_translate.py`, `word_tables.py` | Word-level translation, word popover details, vocabulary list (`vocab.json`) | Argos/OPUS-MT on CTranslate2, mBERT word matching, WikDict, spaCy + simplemma |
| `languages.py` | `(code, name)` list shown in the upload form | Any Whisper language code works |
| `static/index.html` | The whole UI: My songs, upload, Speed & style, Vocal study panel, player, synced lyrics window + editor, silent-letter styles, translation, Reading view | No framework, no build |

## Data flow

1. **Upload** (`POST /api/upload`): the file is saved as `jobs/<id>/input.<ext>`, a job entry is created
   (`status.json`), and `run_job` starts in a thread. `WORK_LOCK` makes sure only one heavy job runs at a time.
2. **Separation** (`separate`): Demucs `htdemucs` (Fast) or `mdx_extra` with 2 shifts (Best) on CUDA → MPS → CPU,
   with an automatic CPU retry if MPS fails. Long files are processed in `CHUNK_SECONDS` (600 s) pieces.
   Output: `vocals.wav/mp3`, `instrumental.wav/mp3`, and per mode `forward.*`, `clear_voice.mp3`, `mix.*`.
3. **Transcription** (`transcribe`): Whisper on the vocal stem (and, for Vocals only / Spoken, also on the
   mix, merging lines the stem pass missed where the stem really has voice; hallucination filter).
   Output: `segments` (lines with word timestamps) in `status.json`, `lyrics.txt`, `lyrics.srt`.
4. **Alignment** (`ensure_alignment`, lazy on the first render): wav2vec2 forced alignment → `alignment.json`
   (word and letter timings). Falls back to Whisper's own timestamps per line.
5. **Render** (`POST /api/render/<id>` → `render_vocals` → `_render_q`): from the cached stem + alignment;
   never re-separates. Result files `r_<key>.mp3` (320 kbps CBR) + `r_<key>.flac` + `r_<key>.json`
   (segments mapped through the same time map as the audio, so the karaoke highlight stays in sync).
6. **Lyrics window**: segments from the render; `/api/pron` adds silent-letter spans; `/api/translate`
   adds glosses; edits go back through `POST /api/lyrics/<id>` (`save_lyrics`: keeps or interpolates the old
   word times, re-aligns with wav2vec2, rewrites `alignment.json`/`lyrics.*`, deletes the cached `r_*` renders).

## API routes

| Method | Route | What |
|---|---|---|
| GET | `/` | the page |
| GET | `/api/info` | platform, devices, Whisper backend, stretcher, `offline`, `local_models`, installed offline voices, languages, modes |
| POST | `/api/upload` | multipart: `file`, `mode`, `language`, `model`, `transcribe`, `quality`, `separate`, `music_db` → `{job_id}` |
| GET | `/api/status/<id>` | job state (stage, progress, message, segments, outputs …) |
| GET | `/api/jobs` | My songs list |
| DELETE | `/api/jobs/<id>` | delete a saved song |
| POST | `/api/rerun/<id>` | process again with other options |
| POST | `/api/remix/<id>` | new music level for voice-forward |
| GET/POST | `/api/lyrics/<id>` | read / save edited lyrics |
| POST | `/api/render/<id>` | JSON params (below) → render info + segments |
| GET/POST | `/api/prepare/<id>` | queue or poll 'Prepare all versions' (Off + Short + Medium + Long, Reading only, current voice); same cache keys as `/api/render` |
| POST | `/api/pron` | `{lang, words}` → silent-letter spans |
| GET | `/api/original/<id>` | ensure + describe the original song at 100% (`input.mp3` / `original.mp3` / `mix.mp3` / `original_mix.mp3`) |
| GET | `/api/file/<id>/<name>` | job files (`?download=1`) |
| GET | `/api/reading/voices` | Reading view voices |
| GET/POST | `/api/reading/<id>` | Reading view text (build / save) |
| POST | `/api/reading/<id>/from-lyrics` | rebuild the text from the lyrics |
| POST | `/api/reading/<id>/speak` | `{voice, speed, text?}` → audio + word timings |
| GET | `/api/reading/<id>/file/<name>` | Reading view audio |
| GET | `/api/translate/info` | which languages are ready / need downloads |
| POST | `/api/translate/<id>` | `{lang, lines}` → glosses per word (background, poll) |
| POST | `/api/translate/<id>/word` | `{lang, words, k}` → popover details |
| GET/POST/DELETE | `/api/vocab`, `/api/vocab/<vid>`, `/api/vocab.csv` | vocabulary list |

**Render parameters** (`_norm_params`): `kind` = `slow` | `words` | `spoken` | `read` | `whole`; `speed` 0.2–1.0;
words/spoken: `gap_ms`, `pause_ms`, `intonation`, `bed`; whole: `source` = `mix` | `poem` | `forward` | `instrumental`;
read: `gender`, `read_only`, `pacing` (`comma`|`medium`|`stop`; old `colon` → `medium`), `dictation`, `liaison`, `slow_voice`,
`voice_engine` (`auto` default | `edge` | `piper`).

## Job folder layout (`jobs/<12-hex id>/`)

| File | Made by | Notes |
|---|---|---|
| `status.json` | app | job record: options, stage, segments, timings; survives restarts (My songs) |
| `input.<ext>` | upload | the original file |
| `vocals.wav/.mp3`, `instrumental.wav/.mp3` | separation | the stems everything else is rendered from |
| `mix.wav/.mp3`, `forward.wav/.mp3`, `clear_voice.mp3`, `poem_mix.wav` | separation / whole-song | per mode |
| `lyrics.txt`, `lyrics.srt` | transcription | |
| `alignment.json` | `ensure_alignment` | wav2vec2 word + letter timings |
| `r_<key>.mp3/.flac/.json` | `_render_q` | cached renders; `<key>` = sha1 of the normalised params (incl. `v`) |
| `prepare.json` | `api_prepare_*` | progress of a 'Prepare all versions' run; lets the page show progress again after a reload |
| `tts_<h>.mp3` | read_aloud | edge-tts line at the default rate (`-10%`); `<h>` = sha1(voice, rate, text) |
| `tts_m50_<h>.mp3` (…`m20/m30/m40`) | Natural slow voice | edge-tts at a native slower rate |
| `tts_<h>.wb.json` | dictation | edge-tts WordBoundary timings |
| `tts_pp_<h>.mp3` + `.wb.json` | punctuation pacing | edge-tts punctuated text + word boundaries |
| `tts_pip_<h>.wav/.wb.json`, `tts_pp_pip_<h>.wav/.wb.json` | offline_voice | Piper lines (plain / paced) + word timings + pause stats |
| `reading/reading.txt`, `reading/reading.json`, `reading/r_<h>[_<speed>].mp3` | reading.py | Reading view |
| `translate/<lang>.json` | word_translate | per-line glosses cache |

`vocab.json` (project root) holds the saved words. `jobs/` and `vocab.json` are personal data: git-ignored and never zipped.

## Caches and render versioning

* **Renders** are cached per parameter set. `RENDER_VERSION` (currently 6) is part of every key; bump it when the
  render chain changes. `_drop_old_renders` deletes renders made by an older version the next time a render is
  needed, so old sound never comes back from the cache. History: v3 = 320 kbps MP3 + FLAC copy, float
  intermediates, −1 dB limiter, mode-aware whole-song source; later bumps for the reading features.
* **Options that are "off" add nothing to the key**, so adding an option never invalidates existing renders
  (e.g. `voice_engine=edge` adds nothing; `piper` adds `engine: "piper"`).
* **TTS lines** are cached per voice + rate + exact text, so editing one lyric line re-reads only that line.
  Cached online lines keep working offline.
* **Models** live in `models/` once `scripts/prepare_offline.sh` has run (`models/.bundle` exists):
  `models/hf` (Whisper), `models/torch/hub/checkpoints` (Demucs, wav2vec2), `models/tts` (Piper, Kokoro),
  `models/translate` (Argos, OPUS-MT, mBERT, WikDict). Before that, Whisper/Demucs/wav2vec2 use the usual
  `~/.cache`; Piper, Kokoro and translation always use `models/`.

## Offline mode

`run.sh --offline`, or automatic when `run.sh` finds no network and the bundle exists: sets `VL_OFFLINE=1`,
`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `PIP_NO_INDEX=1`; installs only from `wheelhouse/`.
Every place that can download (`reading._download`, `offline_voice.ensure`, `word_translate._fetch` and
`start_download`, the Argos index lookup) calls `offline_env.guard_download()` first and fails with a clear
message instead of trying the network. Torch hub and Hugging Face loaders find their files in `models/` and do
not connect. "Read, then sung" with voice source *Online (Edge)* uses cached edge-tts lines and, for any line that
would need the network, switches to Piper (`VoiceOffline` → `render_vocals` retries with `engine="piper"`).

### Network calls (audit, 2026-11-22)

| Where | What | Offline behaviour |
|---|---|---|
| `read_aloud.synth_lines`, `punct_pacing.synth`, `dictation` | edge-tts (Microsoft speech service, `speech.platform.bing.com`), lyric text only | cached lines reused; otherwise `VoiceOffline` → Piper |
| `app.separate` → `demucs.pretrained.get_model` | torch hub download of Demucs checkpoints (`dl.fbaipublicfiles.com`) | found in `models/torch` |
| `app.transcribe` → faster-whisper / mlx-whisper | Hugging Face hub (`Systran/faster-whisper-*`, `mlx-community/whisper-*-mlx`) | `HF_HUB_OFFLINE=1`, found in `models/hf` |
| `align._load` → torchaudio bundles | `download.pytorch.org/torchaudio/models/*.pth` | found in `models/torch` |
| `offline_voice.ensure`, `reading.ensure_piper` | `huggingface.co/rhasspy/piper-voices` | guarded; models in `models/tts/piper` |
| `reading.ensure_kokoro` | GitHub release `thewh1teagle/kokoro-onnx` | guarded; `models/tts/kokoro` |
| `word_translate._download_asset` / `_argos_urls` | argos-net.com, raw.githubusercontent.com (Argos index), huggingface.co (OPUS-MT, mBERT), download.wikdict.com | guarded; `models/translate` |
| `offline_env.online()` | 1.5 s TCP connect to `speech.platform.bing.com:443` (no data sent) | skipped in offline mode |
| `run.sh` | pip / PyPI, Homebrew (Rubber Band prompt), `curl` 3 s connectivity check, `curl` to 127.0.0.1 to open the browser | offline: wheelhouse only, no brew |
| spaCy `fr_core_news_sm` | installed as a pip wheel (GitHub release URL) | in `wheelhouse/` |
| CMUdict, simplemma, espeak-ng data (Piper/Kokoro) | inside their pip packages | nothing to download |
