# 🎤 Vocal & Lyrics Extractor (runs on your own computer)

A local, Mac-first app for **learning French (and English, Italian, Spanish) through songs**. Upload a song or a film's audio in your browser, pick a mode, pick a language, and press play: it separates the voice (Demucs), transcribes time-synced lyrics (Whisper), slows the song down without changing pitch, reads lines aloud before they are sung, marks silent letters and liaisons, and translates word by word.

**Quick start (Mac, Apple Silicon):**

```bash
brew install python@3.11 ffmpeg rubberband
git clone https://github.com/DaveMega/vocal-lyrics.git
cd vocal-lyrics
./run.sh            # first run sets up .venv, then opens http://localhost:5050
```

No songs, lyrics or model weights are included in this repository: you bring your own audio, and models are
downloaded on first run (or once with `./scripts/prepare_offline.sh` for offline use).

| Mode | What you get |
|---|---|
| **🐢 Slow whole song** (default) | The whole song, music and voice together, slowed to 100/90/85/75/60/50 % (or anything on the Fine slider) with the pitch unchanged and the lyrics scrolling in sync. "Voice a little forward" (on by default) raises the voice a few dB over the music, like a poem read over music. Works with separation switched off too. |
| **Vocals only** | Just the singer (Demucs vocals stem), with a **Vocal study** panel: slowed (100/85/75/60/50 % plus a fine slider; the pitch stays the same), word-separated, Spoken / Reading, and **Read, then sung** |
| **Spoken / Reading** | Same as Vocals only, but it opens on the Spoken / Reading view: the same singer, words separated where they really part, long held notes shortened. Honestly, it still sounds like singing; for real speech rhythm use **Read, then sung**. |
| **Instrumental** | The band with the voice removed |
| **Voice forward** | The voice with clarity processing, and the music turned down underneath it (-6 to -30 dB slider, default -15 dB). Made for language learning and accent work. |
| **Film dialogue (beta)** | Speech lifted over the effects and music. On 5.1 files it uses the centre channel. |

Every mode also writes out the **lyrics with timestamps**. The current word lights up as the track plays, and you can download the lyrics as `.txt` or `.srt`. Transcription uses Whisper. On Apple Silicon it runs **mlx-whisper** on the Apple GPU. Everywhere else, or if MLX isn't available, it uses **faster-whisper** (CPU int8, or NVIDIA CUDA), with openai-whisper as a last fallback. Voice separation (Demucs) picks **NVIDIA CUDA → Apple GPU (MPS) → CPU** automatically. It handles English, Italian, Spanish, and French, or detects the language for you.

Nothing gets uploaded to the internet (the one exception is the optional **Read, then sung** view, which sends only the lyric text to Microsoft's free voice service; pick **Voice source › Offline (Piper)** to avoid even that). Everything runs at `http://localhost:5050`. It's **Mac-first**: on Apple Silicon it uses the Apple GPU for both separation and lyrics. It can run **100 % offline** (see [Offline use](#offline-use)).

**Project map** (all offline, in `docs/`): [Architecture](docs/ARCHITECTURE.md) · [Features](docs/FEATURES.md) ·
[Decisions](docs/DECISIONS.md) · [Roadmap](docs/ROADMAP.md) · [Developing](docs/DEVELOPING.md) ·
Licence: [MIT](LICENSE) + [third-party licences](THIRD_PARTY_LICENSES.md).

## Offline use

Once, while online (after the app has started at least once with `run.command`), open Terminal in the
`vocal-lyrics` folder and run:

```bash
./scripts/prepare_offline.sh
```

It downloads into this folder the Python packages for this Mac (`wheelhouse/`, ~0.5 GB) and every model
(`models/`, ~5 GB: Demucs Fast + Best, Whisper small + medium, French + English aligners, Piper voices, Kokoro,
English/Arabic/Swedish translation). Already-downloaded models in `~/.cache` are copied, not downloaded again.
From then on the app keeps all its models inside the folder.

* **Start offline:** `./run.sh --offline`, or just double-click `run.command`: with no internet it switches to
  offline mode by itself (the page shows "✈ Offline mode").
* **Check:** `./run.sh --check-offline` lists every model and its size.
* **Reading voice offline:** *Read, then sung › Voice source*: **Online (Edge)** uses the lines the Edge voice
  already read (saved per song) and reads any new line with the offline Piper voice; **Offline (Piper)** always
  uses the local voice. Punctuation pacing works with both (Piper's pauses are lengthened to match the Edge ones).
* Options: `--langs fr,en,it,es`, `--whisper small,medium,large-v3`, `--translate en,ar,sv`, `--no-reading-view`,
  `--no-wheels`. Details: [docs/DEVELOPING.md](docs/DEVELOPING.md#offline-bundle).

---

## 1. Mac (Apple Silicon, M1 or later): recommended path

1. **Install Homebrew** (skip this if `brew --version` already works). Paste this into Terminal:
   ```bash
   /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
   ```
   Then run the two "Next steps" lines it prints. They add `/opt/homebrew/bin` to your PATH.
2. **Install Python 3.11 and ffmpeg:**
   ```bash
   brew install python@3.11 ffmpeg rubberband
   ```
3. **Get the code** and go to the folder in Terminal:
   ```bash
   git clone https://github.com/DaveMega/vocal-lyrics.git
   cd vocal-lyrics
   ```
4. **Run it:**
   ```bash
   chmod +x run.sh run.command   # only needed once, if macOS dropped the "executable" flag
   ./run.sh
   ```
   You can also double-click **`run.command`** in Finder. If macOS says it "cannot be opened because it is from an unidentified developer", **right-click → Open → Open** once. You can also run `xattr -dr com.apple.quarantine .` in the folder.
5. The first run creates `.venv` and installs everything, which takes several minutes and downloads 1-3 GB. On Apple Silicon it also installs **mlx-whisper** (from `requirements-mac.txt`). Then your browser opens **http://localhost:5050**.

`run.sh` checks for Python 3.10+ (it prefers `python3.11`) and for ffmpeg. If either is missing, it prints the exact `brew` commands to fix it.

**How it uses the Mac's hardware:**
| Step | Engine on Apple Silicon | Fallback |
|---|---|---|
| Voice separation (Demucs) | **Apple GPU (MPS)** through PyTorch | If MPS hits an unsupported operation or an error, that part is redone on the **CPU**. `PYTORCH_ENABLE_MPS_FALLBACK=1` is set automatically. |
| Lyrics (Whisper) | **mlx-whisper** on the Apple GPU, using `mlx-community/whisper-<size>-mlx` with word timestamps | **faster-whisper** on the CPU (int8) |

The page shows what is in use under the title, for example *"⚡ Separation on Apple GPU (MPS) · Lyrics on Apple GPU (MLX)"*. Each job's status shows it too.

**Expected speed on an M1/M2/M3 (estimates, not measured on a Mac yet).** For a 4-minute song:
| | CPU only | Apple GPU |
|---|---|---|
| Separation (htdemucs) | ~2-4 min | ~30-60 s (about 3-5x faster) |
| Lyrics, small model | ~40-90 s | ~10-20 s (about 3-6x faster) |
| Lyrics, medium model | ~4-6 min | ~40-80 s |
M-series Pro and Max chips are faster still. A Mac with 8 GB of memory handles `small` and `medium` comfortably. `large-v3` works better on 16 GB or more.

Use the native Terminal, not one running under Rosetta, and Homebrew in `/opt/homebrew`. Otherwise Python runs in Intel mode and the GPU isn't used. `run.sh` warns you if it detects Rosetta.

Overrides for troubleshooting: `DEMUCS_DEVICE=cpu ./run.sh` forces separation onto the CPU. `WHISPER_BACKEND=faster ./run.sh` skips MLX.

## 2. Windows and Linux

### a) Install Python 3.10 or newer (3.11 recommended)
- **Windows:** `winget install Python.Python.3.11`, or use the python.org installer and tick **"Add python.exe to PATH"**.
- **Linux (Ubuntu/Debian):** `sudo apt install python3 python3-venv python3-pip`

### b) Install ffmpeg
- **Windows:** `winget install Gyan.FFmpeg`, then open a **new** terminal.
- **Linux:** `sudo apt install ffmpeg`

### c) Run it
- **Windows:** double-click `run.bat`. **Linux:** `./run.sh`.
- Manual alternative on any OS:
  ```bash
  python -m venv .venv
  # Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
  pip install -r requirements.txt
  pip install -r requirements-mac.txt   # Apple Silicon only (does nothing elsewhere)
  python app.py
  ```
  Then open **http://localhost:5050**.

### Optional: NVIDIA GPU (Windows/Linux, about 10x faster)
Install the CUDA build of PyTorch **before** you install the requirements:
```bash
pip install "torch<2.9" "torchaudio<2.9" --index-url https://download.pytorch.org/whl/cu124
```
On Linux without a GPU, use `--index-url https://download.pytorch.org/whl/cpu` to save about 2 GB.

The device order is **NVIDIA CUDA → Apple MPS → CPU**, chosen automatically.

## 3. Using it
**Simplest path: Slow whole song (the default mode).** Drop a song, press **Start**, and when it is done it plays the whole song at 75 % with the lyrics scrolling and the sung word lit. Pick another speed (100/90/85/75/60/50 % or the Fine slider) at the top. The pitch does not change.

1. Drag in a song or video: mp3, wav, m4a, flac, ogg, opus, aac, aiff, mp4, mkv, mov, or webm.
2. Pick a **mode**. For Voice forward and Film dialogue, set the music level with the slider.
3. Pick a **language**. Auto-detect works, but choosing the language is more reliable for singing.
4. Press **Start**. Progress shows on the page. When it's done, press play. For Voice forward, you can move the **Music level** slider and press **Apply** to re-mix in a few seconds without separating the song again.
5. Click a lyric line to jump to it. Use **Other tracks** to hear or download the other stems.

**Advanced** lets you pick the Whisper model:
| model | download | CPU speed | accuracy |
|---|---|---|---|
| base | ~150 MB | fastest | rough |
| **small** (default) | ~470 MB | fast | good |
| medium | ~1.5 GB | ~4-5x slower than small | noticeably better on singing |
| large-v3 | ~3 GB | slow (GPU advised) | best |

Results are saved in `jobs/<job-id>/`. You can delete that folder at any time. Opening `http://localhost:5050/?job=<job-id>` brings back a past result.

## Slow whole song (mode `whole`)
* The **full mix** (music and voice together) is slowed with one Rubber Band R3 pass (`--fine --centre-focus --time 1/speed`) over the whole file: no chunks, so no seams, and the stereo image is kept (L/R correlation 0.873 before, 0.878 after).
* **Voice a little forward** (on by default) separates the voice first (Demucs htdemucs), then puts the lightly clarified voice (high-pass 80 Hz, +2 dB at 3 kHz, gentle 2:1 compression) **+4.5 dB** over the music before slowing: "a poem read over music". Turn it off on the upload page to skip separation entirely (faster; the lyrics are then transcribed from the mix).
* **Every mode can be slowed.** In the Speed & style panel, "What is slowed" picks the track: the original song, the song with the voice a little forward, the Voice forward mix (the default for Voice forward and Film dialogue songs, at the music level you set), or the instrumental (the default for Instrumental songs). Vocals only songs slow the voice. Songs without lyrics can be slowed too.
* **The player always tells you what it has loaded:** "▶ Loaded: 75% speed · …". While a new speed is being made it says so ("⏳ Making the 60% version… you are still hearing 75%") and switches by itself when it is ready. The "Other tracks" players are always the original speed, and only one player plays at a time.
* **Sound quality of renders (v3):** every slowed version is made from a WAV (never from an MP3), with float files in between (no clipping), at the song's own sample rate, then a gentle limiter that only touches peaks above -1 dB. Playback MP3s are **320 kbps CBR**, and every slowed version also has a **lossless FLAC** download. Versions made by an older app version are made again once, automatically, the first time you open them.
* Measured on a 3:50 song, CPU, 8 cores: the stretch takes about **27 s** (plain) and **41 s** (voice forward) for 75 %; peak memory is about 400 MB. A full first run (separation + two transcription passes + alignment + 75 % render) took about **3 minutes**. Renders are cached.
* Sync: on a click track, the drift stays under 8 ms over 60 s at 75 % and 50 %. On the song, the envelope lag of the slowed mix against the original is 0 to 10 ms in every 20 s window.
* Long run-on lines from Whisper are re-cut at breaths (12 words max) so the lyrics window stays readable.

## Lyrics window and editing
* The **Lyrics** panel sits under the player: big text, the current line centred and bright, the sung word in yellow, past lines dimmed. It auto-scrolls and pauses for 3 s if you scroll by hand. Click a word to jump there (Shift-click plays just that word); ⟳ loops a line. **A− / A+** set the text size (remembered), **⛶** shows it full screen (Space plays and pauses), and **⏯** plays and pauses.
* It follows every view: the original, the whole song at any speed, sung slowed, word-separated, Spoken / Reading and Read then sung (including the read line), because each render returns its own re-timed words.
* **✎ Edit**: correct the words (one line per lyric line) and press **Save & re-time**. The words are forced-aligned again against the voice (or the mix when there are no stems). New words start from the old line's timing, or from positional mapping when you add or remove lines. The .txt/.srt files are rewritten, the edits are kept with the job, and every cached render is redone with the new text. It takes about 5 s for a 4-minute song.
* `?job=<id>&t=95` opens a result at 1:35.

## My songs: sessions survive a restart
* Every song you prepare is saved on disk in `jobs/<id>/` (the voice, the music, the lyrics, the word timings and every slowed version). Nothing is lost when you close the app or restart the Mac.
* **📂 My songs** at the top of the page lists them, newest first. Click one to reopen it with its player, lyrics window, lyrics editor and speed controls, exactly as when it finished. Slowed versions you made before open instantly (they are cached).
* The page also remembers, in the browser: the last song you opened, where you were in it, its speed and style settings (speed, view, gaps, pauses, voice forward, reading voice…), and the upload settings (mode, language, model, quality). Start the app again and it picks up where you left off.
* If the app was closed **while a song was being prepared**, it shows as **interrupted**. Press **↻ Re-run**: it starts again from the song file it kept (no re-upload needed). Failed songs can be re-run the same way.
* **🗑** deletes a song and all its files (it asks first). A song still being prepared cannot be deleted.
* **Updating the app:** your songs live in the `jobs` folder inside the app folder. When you unzip a new version into a new folder, move the old `jobs` folder into it to keep them.

## Vocal study: slowed, word-separated, Spoken / Reading, Read then sung (in `vocal_tools.py`, `align.py`, `read_aloud.py`)

Pick **Vocals only** or **Spoken / Reading**. When the job is done, a **Vocal study** panel appears under the player with four views. You can switch between them without uploading again:

| View | What you hear |
|---|---|
| 🎙️ **Sung, slowed** | The singer's own vocal, slowed. Pitch and timbre stay the same. |
| 🔤 **Word-separated** | Slowed the same way, plus a short pause wherever the singer really lets go between words. Legato joins are kept, so no word is cut. |
| 📖 **Spoken / Reading** | Like word-separated, but long held notes are also shortened toward spoken length (never more than 1.5x faster than sung). Optional speech-like intonation and a soft music bed. |
| 🗣️ **Read, then sung** | For every line, a natural neural voice **reads it aloud**, then the singer **sings the same line**, slowed (85 % by default). "Reading only" skips the singing. **🐢 Natural slow voice** makes the speed buttons slow the reading voice too (see below). **Dictation (word by word)** reads one word at a time instead: see below. |

- **Speed:** 100 / 90 / 85 / 75 / 60 / 50 / 40 / 35 / 30 / 25 % buttons, plus a fine slider from 20 to 100 %. For Read then sung, this sets the speed of the sung part (and, with **Natural slow voice**, the reading voice too); with **Dictation** it sets the length of the pauses between words (the words themselves are never slowed).
- **▶ Normal speed** (under Speed & style, next to the player): one click plays the original song mix at 100%, with no slowing, no reading and no voice-forward. The lyrics stay in sync with the original timings. It uses the existing `mix.mp3` when the song has one (or the original vocals if there is no mix), and does not render a new file. **↩ Back to study**, or clicking the mode or speed you were using, returns you there.
- **Gap between words** (40-200 ms, default 120) and **Pause at line ends** (200-800 ms, default 500) apply to Word-separated and Spoken / Reading.
- **Speech-like intonation** (0-100 %, **default 0**) and **Soft music bed** apply to Spoken / Reading.
- **Natural slow voice (Read, then sung):** 100 % = the normal reading voice. The voice service is first asked to speak slowly by itself (prosody rate down to -50 %, the slowest it honours: -60 % ... -100 % give exactly the same audio). That costs no quality at all. Only what is left is lengthened, with Praat PSOLA, which suits a single clean voice far better than a music stretcher (UTMOS at 40 %: 2.84 vs 1.57 for the old stretch-only way; at 25 %: 2.21 vs 1.41). Slow-rate lines are cached separately (`tts_m50_*.mp3`). The sung part is slowed with Rubber Band as before. Off = exactly the old output.
- Every change re-renders from the saved vocal stem and word timings. Separation never runs again, and each setting combination is cached. On a CPU a render takes about 2-8 s for a 1-minute clip; the first Read then sung render takes 10-16 s.
- **Lyrics:** click a **word** to hear just that word, click a **time** to play from there, and click **⟳** to loop that line (A-B). The current word lights up in sync, because the timestamps go through the same time map as the audio.

**Being honest about "Spoken / Reading".** You can't turn sung material into real speech by editing it. Most sung word joins have no pause to cut at (88 of 132 on a French pop test song), and the melody, vibrato and held vowels still say "singing". Spoken / Reading v2 removes the chopping, but it still sounds like edited singing. That's why **Read, then sung** exists: you hear real speech rhythm first, then the real singer.

**How it works**
1. **Lyrics.** Whisper transcribes the vocal stem, then (in Vocals only and Spoken / Reading) the **full mix** as well. Mix lines that the stem pass missed are merged in, but only where the vocal stem really has a voice. This rejects Whisper's "subtitles by…" hallucinations over instrumental parts. In one test, Whisper dropped a whole Spanish chorus on the stem but heard it on the mix.
2. **Word and letter timings.** The transcript is force-aligned to the vocal stem with wav2vec2 CTC models. These are the same models WhisperX uses: `WAV2VEC2_ASR_BASE_960H` for English and `VOXPOPULI_ASR_BASE_10K_FR/IT/ES`, via torchaudio. Each downloads once (~360 MB). Other languages fall back to Whisper's word timestamps. *Why not the `whisperx` package?* It adds over 1 GB of dependencies just to run the same step.
3. **Slow-down:** **Rubber Band R3** (`--fine`) with **`--centre-focus`**. Without centre-focus, Rubber Band stretches left and right separately, and they drift out of phase. Measured left/right correlation fell from 0.94 to 0.14-0.67, which you hear as a hollow, watery, metallic voice (the v1 problem). With centre-focus it stays at 0.94. `--formant` is not used, because it only matters for pitch shifting. Without Rubber Band, **WSOLA** (audiotsm) runs on the **mid channel only** (per-channel WSOLA dropped the correlation to 0.10). ffmpeg `atempo` is never used.
4. **Word-separated / Spoken / Reading (v2):**
   - The vocal is cut **only at real energy dips** between words. The dip must be at least 12 dB, measured on a pre-emphasised envelope so quiet consonants like f and s don't look like silence. The search stays inside the gap and never enters the next word. At line ends the cut waits until the held note has died away.
   - Each phrase chunk gets **one smooth time-varying Rubber Band stretch** (no per-word slicing).
   - Chunks are joined with **30 ms equal-power crossfades** over low-level **room tone** (about -60 to -70 dBFS) instead of digital silence.
   - Spoken / Reading also shortens sustained vowels (over 220 ms) toward spoken length, smoothed over 80 ms.
5. **Speech-like intonation:** Praat **PSOLA** (parselmouth) pulls the sung pitch toward a spoken contour. WORLD (pyworld) is the fallback. It's off by default: it doesn't add buzz, but vibrato survives, so on its own it doesn't make singing sound spoken.
6. **Read, then sung:** lines are split at punctuation or pauses. Each line is spoken by a Microsoft Edge neural voice via the free **`edge-tts`** package: no account or key, but it **needs internet**, and **only the lyric text** is sent, never audio. The reading is level-matched to the singer, then the sung line follows, slowed with the same R3 settings. Lines are cached in the job folder and keep working offline. With no internet, lines that were never read are read by the offline **Piper** voice (fr_FR-tom male / fr_FR-siwis female), or pick **Voice source › Offline (Piper)** to always use it. Voices are male and female for fr, en (UK), it, es, sv, de and pt.
   *Warning:* the voice reads the **transcript**, so misheard lyrics are read aloud as if they were correct. Check them first.
7. **Dictation (word by word)** (Read, then sung › tick *Dictation*; it turns on *Reading only*), in `dictation.py`. Like a teacher dictating to a child: every word is spoken at the voice's natural speed and quality, and slowing down **adds pauses between the words instead of stretching them**.
   - The line is read once by the same edge-tts voice. Word timings come from the voice service's own **WordBoundary** events (saved as `tts_<id>.wb.json` next to the cached line). Offline, with a line cached by an older version, wav2vec2 alignment of the spoken line is used instead (rougher), then a letter-count spread.
   - Each cut is placed in the quietest 5 ms between 35 ms before and 12 ms after the next word's start, snapped to a zero crossing, with 8 ms raised-cosine fades: no clicks. Gaps are filled with the same faint room tone as the other views.
   - Speed: **100 %** = the natural reading, uncut. Below 100 %, the extra time (line length × (1/speed − 1)) is shared between the gaps, and the line end gets a double share on top of the usual 0.65 s pause, so the length is about 1/speed (50 % ≈ twice as long).
   - **Keep liaisons together** (on by default, French): words joined by an obligatory liaison (*les‿amis, dans‿une, nous‿avons, un‿enfant, c'est‿un*) stay one piece, because the linking sound belongs to both words and can't be cut cleanly. Elisions (*l'aime, j'ai, qu'il*) are one word for the voice anyway. Enchaînement (*une‿heure*) is cut, since the vowel-initial word still sounds natural on its own. Untick to split everything.
   - The karaoke highlight follows each word in the new timing.

8. **Punctuation pacing** (Read, then sung › *Punctuation pacing* dropdown, off by default; it turns on *Reading only*), in `punct_pacing.py`. A punctuation mark is put after every word, so the voice **pauses by itself**, the way a person dictating does: "Ce, soir, je, lui, dirai, que, les‿amis, arrivent." Nothing is cut or stretched; the audio is exactly what the voice says.
   - Choices: **Short (comma)**, **Medium**, **Long (full stop)**. Measured pauses between words (fr-FR-HenriNeural, rate −10 %): Short ≈ 0.26 s, Medium ≈ 0.52 s (same comma intonation, only the silence is lengthened), Long ≈ 0.97 s (female voice Short/Long: 0.31 / 0.96 s). The old Colon/semicolon choice sounded like Short and was replaced by Medium.
   - Repeated marks (", , ", ",,,", ". . "), "…", dashes and line breaks give **no** longer pause: the voice service collapses them (a line break acts like a full stop). So the voice itself has two pause lengths: short (comma) and long (full stop). Medium is the short one with a longer silence inserted in the gap.
   - Intonation: with Short and Medium (comma) each word rises a little ("…and then"); with Long (full stop) each word sounds finished (falling). The voice also says short words a little more fully before a mark (de, je, ses: about 0.3 s instead of 0.12–0.15 s), as a person does when dictating. Long words keep their normal length; Medium does not change them.
   - **Keep liaisons together** (on by default) keeps *dans‿une, les‿amis, est‿arrivé* in one piece, without a mark between them.
   - The speed buttons do not change this reading. The karaoke highlight comes from the voice's own word timings (WordBoundary events). The first read of each line needs internet; it is cached (`tts_pp_<id>.mp3`).

**Separation quality** (Advanced): **Fast** = htdemucs; **Best** = `mdx_extra` with 2 passes (overlap 0.5). On a French pop test song, Best measured about 12 dB less music in the vocal where nobody sings (-62 vs -50 dB) and slightly less "watery" mask jitter, at about 4x the time. On CPU a 1-minute clip took 138 s; expect an Apple GPU to be much faster (not measured).

**Install Rubber Band for the best quality:** `brew install rubberband` (Mac) or `sudo apt install rubberband-cli` (Linux). `run.sh` offers to install it on a Mac. The page shows which stretcher is in use (look for "Rubber Band R3 (finer, centre-focus)").

## Premium options (not built in)
| Option | What it adds | Needs |
|---|---|---|
| **Voice-cloned reading (XTTS-v2, local)**: tested as a prototype | The reading in a voice close to the singer's timbre, cloned zero-shot from about 11 s of the isolated vocal | Runs on CPU (about 2-4 s per line once loaded). It needs its **own venv** (it installs torch 2.14, which conflicts with this app's torch below 2.9), the model is about 1.8 GB, and its **Coqui Public Model License is non-commercial**. It sometimes adds or drops words: 6 of 24 lines had to be re-generated before the error rate fell from 10 % to 4 %. For personal study only, and only with respect for the singer's voice. |
| **Local BS-RoFormer / MelBand-RoFormer** via [`audio-separator`](https://github.com/nomadkaraoke/python-audio-separator) (`vocals_mel_band_roformer.ckpt`, `model_bs_roformer_ep_317_sdr_12.9755.ckpt`) | Cleaner vocals than Demucs | Free, but it pulls in torch 2.14 + CUDA libraries. Use a separate venv, then upload the vocal file it writes. |
| **LALAL.AI API** | Cloud stem separation | API key; API access is on the Pro plan (~$15-20/month) |
| **Music.ai / AudioShake** APIs | Studio-grade cloud stems | API key; paid or enterprise |
| **ElevenLabs** voice-cloned re-speak | A polished voice-cloned reading | API key. Professional cloning only allows **your own** voice, and singing isn't supported as training audio. A singer's voice needs the singer to create and share the clone themselves. |

## The voice-forward chain (in `dsp.py`)
These are ffmpeg filters, applied to the Demucs vocal stem:
high-pass at 90 Hz → -3 dB at 300 Hz (cuts the "mud") → +4 dB at 3.5 kHz (presence and consonants) → +2 dB high shelf at 8 kHz (air) → de-esser → 3:1 compressor. The ducked music is then mixed underneath, and the result is loudness-normalised to about -16 LUFS. Film dialogue mode adds FFT noise reduction (`afftdn`).
To change the sound, edit the `VOICE_CHAIN` and `DIALOGUE_CHAIN` strings.

## Adding a language
Add one line to `languages.py`, for example `("sv", "Swedish"),`, and restart. Any Whisper language code works.

## Notes
- **First run downloads models:** Demucs htdemucs is about 80 MB (Best quality, mdx_extra, about 670 MB). Whisper small is about 470 MB, medium about 1.5 GB. The word aligner is about 360 MB per language (English, French, Italian, Spanish), downloaded the first time Vocals only or Spoken / Reading is used. They're cached in `~/.cache` and reused after that, or inside `models/` once `scripts/prepare_offline.sh` has run (see [Offline use](#offline-use)).
- **Speed:** on a CPU, separation takes about 0.3-1x the song length, plus the transcription time. Apple GPU or NVIDIA is several times faster (see above). Long films are processed in 10-minute pieces so they don't run out of memory. You can change the piece size with `CHUNK_SECONDS`.
- **Sung lyrics are harder than speech.** Expect mostly correct lines with some misheard words, especially with reverb, harmonies, or old recordings. Choosing the language and using `medium` helps the most. Spoken / Reading follows the transcript, so a misheard word is still placed correctly, but it shows the wrong text.
- Only one file is processed at a time. Extra uploads wait in a queue.

## Files
| File | Purpose |
|---|---|
| `app.py` | Server, job queue, Demucs separation (CUDA/MPS/CPU with CPU retry), Whisper (MLX / faster-whisper / openai-whisper) |
| `dsp.py` | Voice-forward and dialogue clarity chains (ffmpeg filters) |
| `vocal_tools.py` | Rubber Band R3 centre-focus / mid-channel WSOLA slow-down, word-separated and Spoken / Reading v2 phrase renderer, PSOLA/WORLD intonation |
| `read_aloud.py` | Read, then sung: edge-tts neural reading of each line plus the slowed sung line |
| `dictation.py` | Read, then sung › Dictation: word-by-word reading with pauses, no stretching |
| `punct_pacing.py` | Read, then sung › Punctuation pacing: Short (comma) / Medium / Long (full stop) after every word, the voice pauses itself |
| `align.py` | wav2vec2 forced alignment (word and letter timings) |
| `languages.py` | Language list; add a line to extend it |
| `static/index.html` | The page (My songs, upload, speed and style, player, synced lyrics window and editor) |
| `requirements.txt` | Core dependencies, all platforms |
| `requirements-mac.txt` | mlx-whisper, Apple Silicon only (installed by `run.sh`) |
| `run.sh` / `run.command` | Mac/Linux launcher; `run.command` is the Finder double-click version |
| `run.bat` | Windows launcher |
| `word_translate.py` / `word_tables.py` | Word-by-word translation (English / Arabic / Swedish), word popover, saved words (`vocab.json`) |
| `requirements-translate.txt` | Optional translation add-on (installed by `run.sh` / `run.bat`, failure-safe) |
| `pronounce.py` | Silent letters and liaisons (`/api/pron`) |
| `reading.py` | Experimental Reading view (offline Piper / Kokoro / macOS voices) |
| `offline_voice.py` | Offline Piper voice for Read, then sung / Punctuation pacing / Dictation |
| `offline_env.py` | Keeps models inside `models/` and switches offline mode on |
| `offline_manifest.py` | The list of every model the app downloads (used by the offline scripts) |
| `scripts/prepare_offline.sh` / `.py` | One-time download of wheels + models for offline use |
| `scripts/check_offline.py` | Checks the offline bundle (models, sizes, packages) |
| `docs/` | Project map: architecture, features, decisions, roadmap, developing |

## API (for scripts)
```bash
curl -F file=@song.mp3 -F mode=voice_forward -F language=it -F model=small -F music_db=-15 http://localhost:5050/api/upload   # -> {"job_id": "..."}
curl http://localhost:5050/api/status/<job_id>
curl -X POST -H "Content-Type: application/json" -d '{"music_db":-22}' http://localhost:5050/api/remix/<job_id>
curl -X POST -H "Content-Type: application/json" -d '{"kind":"spoken","speed":0.75,"gap_ms":120,"pause_ms":500,"intonation":0,"bed":false}' http://localhost:5050/api/render/<job_id>   # -> {"file":"r_<hash>.mp3","segments":[...re-timed words...]}
curl -X POST -H "Content-Type: application/json" -d '{"kind":"slow","speed":0.6}' http://localhost:5050/api/render/<job_id>
curl -X POST -H "Content-Type: application/json" -d '{"kind":"words","speed":0.75}' http://localhost:5050/api/render/<job_id>
curl -X POST -H "Content-Type: application/json" -d '{"kind":"read","speed":0.85,"gender":"male","read_only":false}' http://localhost:5050/api/render/<job_id>   # 503 if offline
curl -X POST -H "Content-Type: application/json" -d '{"kind":"read","speed":0.5,"dictation":true,"liaison":true}' http://localhost:5050/api/render/<job_id>   # word by word, pauses between words
curl -F file=@song.mp3 -F mode=whole -F language=fr -F separate=1 http://localhost:5050/api/upload   # Slow whole song (separate=0: no stems, faster)
curl -X POST -H "Content-Type: application/json" -d '{"kind":"whole","speed":0.75,"forward":true}' http://localhost:5050/api/render/<job_id>
curl http://localhost:5050/api/lyrics/<job_id>                                                     # -> {"text": "one line per lyric line"}
curl -X POST -H "Content-Type: application/json" -d '{"text":"line one\nline two"}' http://localhost:5050/api/lyrics/<job_id>   # re-align + re-time
curl http://localhost:5050/api/jobs                                                           # saved songs, newest first (status done|error|interrupted|running stages)
curl -X DELETE http://localhost:5050/api/jobs/<job_id>                                         # delete a song and its folder
curl -X POST http://localhost:5050/api/rerun/<job_id>                                          # re-run an interrupted or failed song
curl -O http://localhost:5050/api/file/<job_id>/forward.mp3    # also vocals/instrumental .mp3/.wav, clear_voice.mp3, lyrics.txt, lyrics.srt
```
Use `mode` values `whole|vocals|spoken|instrumental|voice_forward|dialogue`, `language` values `auto|en|it|es|fr` (or anything you add), and `model` values `base|small|medium|large-v3`. Send `transcribe=0` to skip the lyrics, and `quality=best` for the slower, cleaner separator.


## Show silent letters (pronunciation aid)

In the lyrics window, tick **Show silent letters**. Next to the checkbox, a small dropdown sets how those letters are shown (remembered in the browser):
- **Red** (the default): **red** letters are written but not pronounced (French *ils chant<b>ent</b>*, *le<b>s</b>*, *t<b>h</b>éâtre*; English *<b>k</b>now*, *clim<b>b</b>*, *ni<b>gh</b>t*, *mak<b>e</b>*);
- **Faded**: the same letters are a pale grey, still readable but clearly de-emphasised;
- **Hidden**: the silent letters are not shown. Word spacing, karaoke highlighting, click-to-seek, Shift-click, Option/Alt-click and translation glosses still work;
- **green** letters with a small ‿ are silent on their own but sounded here because the next word starts with a vowel (liaison: *les‿amis* = "lé-z-ami", *c'est‿un*);
- hover a word to see a rough pronunciation (IPA) and which letters are silent.

Untick **Show silent letters** and every letter comes back in the normal text colour: no red, no faded grey, no hidden letters, and no green liaison marks. The style you picked is kept for when you tick it again.

Languages: French (detailed rules: final consonants, -ent verbs vs nouns, mute e, h, qu/gu, -er/-ez, nasal vowels, elision,
liaisons, ~150 exceptions), English (rules + the CMU dictionary), Spanish (h, u in que/qui/gue/gui), Italian (h, the spelling i in
cia/cio/gia/gli...). It shows the standard pronunciation, not what this singer actually dropped.
Decisions: the n/m of a nasal vowel (*an, on, in*) counts as pronounced; doubled letters (*ll, tt*) are not red; an inner e that is
often swallowed (*samedi*) is not red; the u of *qu/gu* and the e of *ge+a/o* (*que, guerre, mangeons*) are spelling markers, shown
as normal text (never red or hidden); the letters of an elision (*l', t', qu', jusqu'*) are always said, also when Whisper splits
them into two words. Tests: `python tests/test_pronounce.py`; audit against Wiktionary and espeak-ng: `tools/pron_audit/`. Known limits: words spelled the same but said differently (*les poules couvent* = verb vs
*le couvent*), optional liaisons (only the common, expected ones are marked), names and loanwords.
The setting is remembered per song. It is pure text work (`pronounce.py`), so it follows every speed and view and re-runs after
you edit the lyrics. Nothing is added to the `jobs` folder.


## Simple view

**Simple view** (ticked by default, next to *2. Mode*) shows only Spoken / Reading, Read then sung, and ▶ Normal speed, and hides
the Reading view. The other options are only hidden: click **Show all options** to get them back (remembered in the browser).
Songs saved in another mode still open and play.


## Reading view (experimental)

A new card under the lyrics window. It does **not** change Slow whole song, Vocals only, Spoken / Reading, or Read-then-sung.

1. The song's lyrics are copied into an editable box and cleaned into ordinary reading text: repeated choruses and ad-libs such as "oh oh" are dropped, mid-sentence line breaks are merged, and punctuation and capitalisation are normalised.
2. Press **Play reading**. A **local, offline** voice reads the text (default: Piper Siwis, a French female voice). Kokoro Siwis is also listed, and on a Mac you can pick an installed French system voice (Thomas, Amélie, Audrey, Aurélie — Enhanced or Premium if you have downloaded them). The first Play of a Piper or Kokoro voice downloads the model into `models/tts/` (about 61 MB for Siwis, about 180 MB for Kokoro) and is then cached.
3. The **Speed / zoom** slider (0.25×–2×) always starts from the normal-speed recording and stretches or compresses the *whole* timeline with Rubber Band R3 (or WSOLA if Rubber Band is not installed), so pronunciation and the gaps between words scale together. Pitch is unchanged. Each speed is cached.
4. If **Show silent letters** is on, letters are coloured as in the lyrics window (red = written but not said, green ‿ = liaison), and the current word lights up as it is spoken.

On a Mac you can compare every installed French system voice with the same sentences we used in testing:

```bash
./scripts/compare_mac_voices.sh
# writes WAVs to ~/Downloads/mac-french-voices
```

Optional for the Kokoro voice: `brew install espeak-ng` (the Python package also bundles a loader, so this is only a fallback).

API (additive; existing routes are unchanged):

```bash
curl http://localhost:5050/api/reading/voices
curl http://localhost:5050/api/reading/<job_id>
curl -X POST -H "Content-Type: application/json" -d '{"text":"…"}' http://localhost:5050/api/reading/<job_id>
curl -X POST http://localhost:5050/api/reading/<job_id>/from-lyrics
curl -X POST -H "Content-Type: application/json" -d '{"voice":"piper:fr_FR-siwis-medium","speed":0.75}' http://localhost:5050/api/reading/<job_id>/speak
```


## Word translation (French lyrics → English / العربية / Svenska)

Off by default; nothing changes until you pick a language. In the lyrics window choose **🌐 Off / English / العربية / Svenska**.

- A small meaning appears under every word, chosen **for this line** (*dirai* → "will tell", *l'aime* → "him" + "love", *ce soir* → "tonight").
  Arabic is written right-to-left in its own element. Glosses in *dim italics with °* are a dictionary meaning, not taken from the line's translation.
  Expressions get one gloss across their words (*il faut*, *il y a*, *ce soir*, *trop tard*, *la vie en rose*…).
  Karaoke highlighting, silent-letter colours, click-to-seek and Shift-click work as before.
- **Word details:** click the small gloss, or **Alt/Option-click** a word (plain click still seeks), or long-press on a phone.
  Shows the word, its base form, part of speech (and tense/person for verbs), the meaning here, 1–3 other meanings, and the whole line translated. Esc closes it.
- **Save word** puts it in **📒 Words**, a list with delete and **CSV** export (works in Excel/Numbers). Saved in `vocab.json` next to `app.py`.
- The choice is remembered. French songs only for now.

Engine (free, offline after the first download, nothing sent online):
- English: Argos Translate fr→en model run with CTranslate2; its attention tells which English word belongs to which French word. Base forms/POS: spaCy `fr_core_news_sm` + simplemma; other meanings: WikDict fr-en.
- Swedish: the same English step, then Argos en→sv for the line; French↔Swedish words are matched with multilingual BERT (SimAlign method); other meanings: WikDict fr-sv.
- Arabic: OPUS-MT fr→ar (CTranslate2) for the line, words matched with multilingual BERT; other meanings from the same model.
- Downloads on first use into `models/translate/` (a status line shows progress): English ~90 MB; Swedish ~925 MB; Arabic ~965 MB
  (717 MB of that is the BERT word matcher, shared by Arabic and Swedish). Python packages ~250 MB. Results are cached per song and language in
  `jobs/<id>/translate/`.

Caveats: if Whisper misheard a word the gloss follows the mistake (fix the lyrics first). Swedish line translations go through English and can be clumsy;
the Arabic line comes from a different engine than the English one. *lui / l' / ses* can be "him/her/his/her" — the gender is guessed from the translation.
Arabic small words (articles, pronoun suffixes) come from a table. Occasional wrong base form or part of speech.

API (additive):
```bash
curl http://localhost:5050/api/translate/info
curl -X POST -H "Content-Type: application/json" -d '{"lang":"en","lines":[["Je","t'"'"'aime"]]}' http://localhost:5050/api/translate/<job_id>   # lines = words per lyric line; state downloading|queued|working|ready
curl -X POST -H "Content-Type: application/json" -d '{"lang":"ar","words":["Je","t'"'"'aime"],"k":1}' http://localhost:5050/api/translate/<job_id>/word   # popover data for word k
curl http://localhost:5050/api/vocab ;  curl -O http://localhost:5050/api/vocab.csv
```

