# Roadmap

Ideas and plans, roughly in order of value for learning French. Nothing here is promised; each item says what
it would take. Rule for every change (Ahmad's): **add options, don't change what already works**, and make
new things opt-in.

## Phase 2: film dialogue mode
* Today: *Film dialogue (beta)* separates speech from music/effects with Demucs and adds noise reduction
  (`dsp.DIALOGUE_CHAIN`); 10-minute chunks for long films.
* Next: subtitle-style lyrics view for long files (scroll, search, jump), import of existing `.srt` subtitles
  (skip Whisper, align with wav2vec2), per-sentence loop and "Read, then original" (TTS of a line, then the actor),
  speaker turns (diarization, e.g. pyannote; check licence), a speech-specific separator (e.g. a dialogue-trained
  model) if Demucs leaves too much music.

## Server / notebook processing (offered, waiting for a yes)
* A Google Colab / Kaggle notebook that runs the same pipeline on a free GPU (separation + Whisper large-v3 +
  alignment), writes a job folder, and lets the local app import it (`jobs/<id>/` is self-contained).
* Optional better separators there: BS-RoFormer / MelBand-RoFormer (`audio-separator`).
* Needs: an export/import button for job folders; no change to local processing.

## Reading voice
* Offline voice quality: try newer Piper/Kokoro French voices as they appear, MMS-TTS (check licence), a
  fine-tuned Piper voice; re-run the WER/CER/UTMOS evaluation (`docs/DECISIONS.md`) and let Ahmad listen.
* Use the macOS premium voices (via `say`, Thomas/Amélie Premium) for Read-then-sung when offline on a Mac,
  with wav2vec2 word timing (already done for the Reading view).
* Punctuation pacing: a fourth, longer level (double full stop is collapsed by the service, so it would need
  inserted silence like the Piper path); per-line repeat ("say it twice").
* A "dictation pronunciation" mode was discussed: each word or liaison group said on its own, slowly and clearly,
  then the full line (one TTS call per word). Not built.

## Translation and vocabulary
* More target languages (the engine structure supports any Argos/OPUS-MT pair); more source languages (Spanish,
  Italian, English songs) — needs lemma/POS models and dictionaries per language.
* Spaced-repetition review of 📒 Words (Anki export, or a small built-in review screen).
* Show translation in the Reading view and in Read-then-sung lines.

## Pronunciation
* Phonetic line (IPA or a simplified French spelling) under each line; per-word "say it" with the offline voice.
* Record yourself and compare (pitch/timing against the singer or the reading voice).
* Optional liaisons marked differently from obligatory ones.

## More languages for the app
* Add a language: `languages.py` (Whisper), `align.BUNDLES` (wav2vec2; VoxPopuli has de, nl, pl… — note CC BY-NC),
  `read_aloud.VOICES` (edge-tts), `offline_voice.VOICES` (Piper), `pronounce.py` rules. See DEVELOPING.md.

## Engineering
* Automated tests in the repo (move the Puppeteer regression scripts into `tests/`, add a tiny synthetic fixture
  song generated with Piper — no copyrighted audio).
* Windows offline mode (`run.bat --offline`), a signed macOS app wrapper.
* `torchaudio.functional.forced_align` is deprecated (removed in torchaudio 2.9): move alignment to a maintained
  implementation before raising the torch cap (`torch<2.9`).
* Commercial-friendly aligners for fr/it/es (the VoxPopuli models are CC BY-NC 4.0).
