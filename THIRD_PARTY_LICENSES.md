# Third-party licences

The project's own code is MIT (see `LICENSE`). **None of the packages or models below are stored in this
repository**: `run.sh` installs the packages from PyPI, the models download on first use, and
`scripts/prepare_offline.sh` copies both into `wheelhouse/` and `models/` (both git-ignored). Their licences
matter as soon as you **redistribute** a folder that contains them (e.g. a zip with `models/` or `wheelhouse/`).

Checked 2026-11-22 from package metadata, model cards and upstream pages. This is a summary, not legal advice;
the upstream licence text always wins.

## What this means in practice

1. **Personal use** (Ahmad's case): no obligations beyond keeping the notices.
2. **Sharing the source code only** (this repo): MIT; nothing else is included.
3. **Sharing a full offline bundle** (with `wheelhouse/` and `models/`):
   * GPL-3.0 packages are included (Piper TTS + espeak-ng, Praat/parselmouth, phonemizer, the `cmudict` package):
     the combined program is then distributed under GPL-3.0 terms. MIT is GPL-compatible, so the project code can
     stay MIT, but you must pass on the GPL licence texts and offer the corresponding source (the PyPI sdists /
     upstream repositories).
   * LGPL parts (edge-tts, lameenc/LAME, libsndfile in soundfile, FFmpeg inside PyAV, spaCy's French model under
     LGPL-LR) must stay replaceable (they are separate Python packages/shared libraries, so they are).
   * **Non-commercial**: the French/Italian/Spanish word aligners (VoxPopuli wav2vec2) are **CC BY-NC 4.0**. A
     bundle containing them must not be used commercially.
   * **Share-alike**: WikDict dictionaries (CC BY-SA), Piper UPMC voice (CC BY-SA 4.0 data), Piper Tom voice
     (AGPLv3 data): keep their licences when passing them on.
   * **Attribution**: CC BY models (OPUS-MT, Argos fr→en, Piper Siwis/MLS/Cori, Kokoro's Siwis voice) need credit:
     keep this file and the `*.MODEL_CARD` files next to the Piper voices.
4. **Rubber Band** (GPL-2.0-or-later) and **ffmpeg** are separate programs installed by the user (Homebrew/apt) and
   run as command-line tools (`subprocess`); nothing is linked or redistributed.
5. **edge-tts** talks to Microsoft's online Read Aloud speech service (the one Microsoft Edge uses). It is not an
   official, documented API: it can change or stop, and Microsoft's terms apply. Only the lyric text is sent.

## Python packages

| Package | Licence | Used for | Duties when redistributed |
|---|---|---|---|
| Flask, Werkzeug, Jinja2, click, itsdangerous | BSD-3-Clause | web server | keep notice |
| torch, torchaudio | BSD-3 / BSD-2 | Demucs, alignment | keep notice |
| demucs, dora-search, julius, openunmix, einops | MIT | separation | keep notice |
| lameenc | LGPL-3.0-or-later (bundles LAME) | Demucs MP3 export | LGPL: replaceable, licence text |
| numpy | BSD-3 (+0BSD, MIT, Zlib, CC0 parts) | everywhere | keep notice |
| soundfile | BSD-3 (bundled libsndfile: LGPL-2.1) | audio I/O | LGPL text for libsndfile |
| faster-whisper | MIT | transcription (CPU) | keep notice |
| ctranslate2 | MIT | Whisper (CPU), translation | keep notice |
| av (PyAV) | BSD-3 (bundled FFmpeg: LGPL) | faster-whisper audio decode | LGPL text for FFmpeg |
| mlx, mlx-whisper (Mac) | MIT | transcription on the Apple GPU | keep notice |
| huggingface_hub, tokenizers, safetensors, transformers | Apache-2.0 | model download/loading, mBERT | licence + NOTICE |
| praat-parselmouth (includes Praat) | **GPL-3.0-or-later** | PSOLA intonation, natural slow voice | GPL |
| audiotsm | MIT | WSOLA stretcher fallback | keep notice |
| edge-tts | LGPL-3.0 | online reading voice | LGPL |
| cmudict (package code) | **GPL-3.0-or-later**; dictionary data: CMU BSD-style | English silent letters | GPL |
| piper-tts (piper1-gpl, includes espeak-ng) | **GPL-3.0-or-later** | offline reading voice | GPL |
| onnx | Apache-2.0 | Piper word timings | licence |
| onnxruntime | MIT | Piper, Kokoro | keep notice |
| kokoro-onnx | MIT | Reading view (Kokoro) | keep notice |
| phonemizer / phonemizer-fork | **GPL-3.0** | Kokoro phonemes | GPL |
| espeakng-loader (bundles espeak-ng) | MIT wrapper; espeak-ng **GPL-3.0** | Kokoro phonemes | GPL |
| spacy, thinc, blis, srsly, … | MIT | French grammar | keep notice |
| fr_core_news_sm 3.8.0 | **LGPL-LR** (Lesser GPL for Linguistic Resources) | French lemma/POS | LGPL-LR |
| simplemma | MIT | lemmas | keep notice |
| sentencepiece | Apache-2.0 | translation tokenizers | licence |
| PyYAML, tqdm, requests, … (indirect) | MIT / Apache-2.0 / BSD | dependencies | keep notice |

## External programs (not bundled)

| Program | Licence | How it is used |
|---|---|---|
| Rubber Band Library / CLI (R3 engine) | GPL-2.0-or-later (commercial licence available from Breakfast Quay) | `rubberband` CLI via subprocess, optional |
| FFmpeg | LGPL-2.1+ or GPL (depends on the build; Homebrew's is GPL) | `ffmpeg`/`ffprobe` CLI via subprocess |
| macOS `say` voices | Apple macOS licence | Reading view only, on a Mac |

## Models (downloaded into `models/`)

| Model | Source | Licence | Attribution / notes |
|---|---|---|---|
| Demucs `htdemucs`, `mdx_extra` | facebookresearch/demucs (dl.fbaipublicfiles.com) | MIT | Défossez et al., Hybrid Transformers for Music Source Separation |
| Whisper (base/small/medium/large-v3) | OpenAI; CTranslate2 conversions `Systran/faster-whisper-*`; MLX conversions `mlx-community/whisper-*-mlx` | MIT | Radford et al., Robust Speech Recognition via Large-Scale Weak Supervision |
| wav2vec2 `WAV2VEC2_ASR_BASE_960H` (English aligner) | fairseq via torchaudio | MIT | Baevski et al. |
| wav2vec2 `VOXPOPULI_ASR_BASE_10K_FR/IT/ES` (aligners) | VoxPopuli via torchaudio | **CC BY-NC 4.0** | Wang et al., VoxPopuli (2021); non-commercial only |
| Piper `fr_FR-siwis-medium` (default offline voice) | rhasspy/piper-voices | data CC BY 4.0 (SIWIS); model card kept | credit SIWIS (Univ. of Edinburgh datashare 10283/2353) |
| Piper `fr_FR-tom-medium` | rhasspy/piper-voices | data **AGPLv3** (Tjiho/French-tts-model-piper) | check the MODEL_CARD before redistributing |
| Piper `fr_FR-upmc-medium` | rhasspy/piper-voices | data CC BY-SA 4.0 (MaryTTS upmc-pierre); base model Lessac-derived (research-only corpus) | Reading view only; avoid redistributing |
| Piper `fr_FR-mls-medium` | rhasspy/piper-voices | data CC BY 4.0 (MLS, OpenSLR 94) | credit MLS |
| Piper `fr_FR-gilles-low` | rhasspy/piper-voices | data CC0 | — |
| Piper `en_GB-cori-medium` | rhasspy/piper-voices | data CC BY 4.0 (Hi-Fi TTS, NVIDIA) / LibriVox public domain | credit Hi-Fi TTS |
| Piper `en_GB-alan-medium` | rhasspy/piper-voices | data from Mycroft mimic3-voices (apope); licence "see URL" | check before redistributing |
| Kokoro-82M v1.0 (fp16 ONNX) + voices | hexgrad/Kokoro-82M via thewh1teagle/kokoro-onnx releases | Apache-2.0; `ff_siwis` trained on SIWIS (CC BY 4.0) | credit hexgrad, SIWIS |
| Argos Translate fr→en 1.9 | argos-net.com | derived from OPUS-MT, **CC BY 4.0** | Tiedemann & Thottingal, OPUS-MT (EAMT 2020) |
| Argos Translate en→sv 1.5 | argos-net.com | licence not stated in the package; trained on OPUS / CCMatrix / WikiMatrix data | keep its README (credits) |
| OPUS-MT fr→ar (CTranslate2 conversion `gaudi/opus-mt-fr-ar-ctranslate2`) | Helsinki-NLP | **CC BY 4.0** | Tiedemann & Thottingal, OPUS-MT |
| bert-base-multilingual-cased (word matcher) | google-bert | Apache-2.0 | Devlin et al.; method: SimAlign (Jalili Sabet et al.) |
| WikDict fr-en, fr-sv dictionaries | download.wikdict.com | **CC BY-SA** (Wiktionary content) | credit WikDict and Wiktionary contributors; share-alike |

## Services (online, optional)

| Service | Used by | Terms |
|---|---|---|
| Microsoft Edge Read Aloud neural voices | `edge-tts` (Read, then sung, Online) | Microsoft's terms; unofficial endpoint; lyric text only is sent |
| PyPI, Hugging Face, GitHub, dl.fbaipublicfiles.com, download.pytorch.org, argos-net.com, wikdict.com | first-run downloads / `prepare_offline.sh` | each host's terms |

## Not included

No songs, audio or lyrics are part of this project. Test songs used during development were personal copies and
are excluded by `.gitignore`.
