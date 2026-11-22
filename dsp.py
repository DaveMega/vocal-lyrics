"""Voice-forward / dialogue clarity chains, built from ffmpeg filters.

Voice chain (for language learning / accent work):
  high-pass 90 Hz  -> remove rumble
  -3 dB @ 300 Hz   -> cut low-mid "mud" (200-400 Hz)
  +4 dB @ 3.5 kHz  -> presence / consonant boost (~2-5 kHz)
  +2 dB shelf 8k   -> a little air
  de-esser         -> tame harsh "s" sounds the boost exaggerates
  compressor 3:1   -> even out loud/quiet syllables
Then the music/background bed is ducked by `music_db` (default -15 dB),
mixed under the voice and the result loudness-normalised to -16 LUFS.
"""
import subprocess

VOICE_CHAIN = ("highpass=f=90,"
               "equalizer=f=300:t=q:w=1.0:g=-3,"
               "equalizer=f=3500:t=q:w=0.9:g=4,"
               "highshelf=f=8000:g=2,"
               "deesser=i=0.35:m=0.5:f=0.5,"
               "acompressor=threshold=0.1:ratio=3:attack=5:release=120:makeup=2")

# Film dialogue: same idea, plus FFT denoise to strip residual effects/hiss
DIALOGUE_CHAIN = ("highpass=f=100,"
                  "afftdn=nr=12:nf=-40,"
                  "equalizer=f=250:t=q:w=1.0:g=-3,"
                  "equalizer=f=3000:t=q:w=0.9:g=4,"
                  "deesser=i=0.3:m=0.5:f=0.5,"
                  "acompressor=threshold=0.1:ratio=3.5:attack=5:release=150:makeup=2")

LOUDNORM = "loudnorm=I=-16:TP=-1.5:LRA=11,aresample=44100"


MP3_ARGS = ["-codec:a", "libmp3lame", "-b:a", "320k"]  # 320 kbps CBR (was VBR ~160-190 kbps)


def render_forward(vocals_wav, music_wav, out_forward_mp3, out_clear_mp3, music_db=-15.0, dialogue=False,
                   out_forward_wav=None):
    """Write forward mix (voice + ducked music) and clear-voice-only MP3s (+ the forward mix as a
    float WAV when out_forward_wav is given, so slowing it never starts from an MP3)."""
    chain = DIALOGUE_CHAIN if dialogue else VOICE_CHAIN
    music_db = max(-60.0, min(0.0, float(music_db)))
    fc = (f"[0:a]{chain},asplit=2[v1][v2];"
          f"[1:a]volume={music_db}dB[m];"
          f"[v1][m]amix=inputs=2:normalize=0:duration=longest,{LOUDNORM}" + (",asplit=2[mix][mixw];" if out_forward_wav else "[mix];") +
          f"[v2]{LOUDNORM}[clear]")
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(vocals_wav), "-i", str(music_wav),
           "-filter_complex", fc,
           "-map", "[mix]", *MP3_ARGS, str(out_forward_mp3),
           "-map", "[clear]", *MP3_ARGS, str(out_clear_mp3)]
    if out_forward_wav:
        cmd += ["-map", "[mixw]", "-c:a", "pcm_f32le", str(out_forward_wav)]
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0:
        raise RuntimeError("ffmpeg mix failed: " + r.stderr.decode(errors="ignore")[-600:])


# "Slow whole song" with the voice a little forward ("a poem read over music"):
# gentle clarity only (no de-esser / heavy compression), voice raised over the music.
LIGHT_CHAIN = ("highpass=f=80,"
               "equalizer=f=3000:t=q:w=1.0:g=2,"
               "acompressor=threshold=0.15:ratio=2:attack=10:release=150:makeup=1")


def render_poem_mix(vocals_wav, music_wav, out_wav, voice_db=4.5):
    """Original-speed mix: lightly clarified vocal at +voice_db over the music (float WAV)."""
    voice_db = max(0.0, min(9.0, float(voice_db)))
    fc = (f"[0:a]{LIGHT_CHAIN},volume={voice_db}dB[v];"
          f"[v][1:a]amix=inputs=2:normalize=0:duration=longest,alimiter=limit=0.89:level=false[mix]")
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(vocals_wav), "-i", str(music_wav),
           "-filter_complex", fc, "-map", "[mix]", "-ar", "44100", "-c:a", "pcm_f32le", str(out_wav)]
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0:
        raise RuntimeError("ffmpeg mix failed: " + r.stderr.decode(errors="ignore")[-600:])
