"""Normal speed: play the full original song, never vocals only."""
import json
import os
import shutil
import struct
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import app


def _sine_wav(path, seconds=0.25, freq=220, sr=16000, amp=0.2):
    import math
    n = int(seconds * sr)
    with wave.open(str(path), "w") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        frames = b"".join(
            struct.pack("<h", int(amp * 32767 * math.sin(2 * math.pi * freq * i / sr)))
            for i in range(n)
        )
        w.writeframes(frames)


class EnsureOriginal(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="vl-orig-")
        self.jobs = Path(self.tmp)
        self.jid = "0123456789ab"
        self.d = self.jobs / self.jid
        self.d.mkdir()
        (self.d / "status.json").write_text(json.dumps({"id": self.jid, "stage": "done"}))
        self._jobs_patch = mock.patch.object(app, "JOBS_DIR", self.jobs)
        self._mem_patch = mock.patch.object(app, "JOBS", {})
        self._jobs_patch.start()
        self._mem_patch.start()

    def tearDown(self):
        self._mem_patch.stop()
        self._jobs_patch.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_prefers_uploaded_mp3_over_vocals_and_mix(self):
        (self.d / "input.mp3").write_bytes(b"ID3" + b"\x00" * 200)
        (self.d / "mix.mp3").write_bytes(b"ID3" + b"\x00" * 200)
        (self.d / "vocals.mp3").write_bytes(b"ID3" + b"\x00" * 200)
        info = app.ensure_original(self.jid)
        self.assertEqual(info["file"], "input.mp3")
        self.assertEqual(info["what"], "original song")
        self.assertEqual(info["source"], "upload")

    def test_transcodes_non_mp3_upload_once(self):
        src = self.d / "input.wav"
        _sine_wav(src)
        info = app.ensure_original(self.jid)
        self.assertEqual(info["file"], "original.mp3")
        self.assertEqual(info["source"], "upload")
        self.assertTrue((self.d / "original.mp3").is_file())
        size = (self.d / "original.mp3").stat().st_size
        # second call reuses the cache
        info2 = app.ensure_original(self.jid)
        self.assertEqual(info2["file"], "original.mp3")
        self.assertEqual((self.d / "original.mp3").stat().st_size, size)

    def test_mix_mp3_when_no_upload(self):
        (self.d / "mix.mp3").write_bytes(b"ID3" + b"\x00" * 200)
        (self.d / "vocals.mp3").write_bytes(b"ID3" + b"\x00" * 200)
        info = app.ensure_original(self.jid)
        self.assertEqual(info["file"], "mix.mp3")
        self.assertEqual(info["source"], "mix")

    def test_encodes_mix_wav_when_no_upload(self):
        _sine_wav(self.d / "mix.wav")
        info = app.ensure_original(self.jid)
        self.assertEqual(info["file"], "mix.mp3")
        self.assertTrue((self.d / "mix.mp3").is_file())

    def test_mixes_stems_when_no_upload_or_mix(self):
        _sine_wav(self.d / "vocals.wav", freq=220)
        _sine_wav(self.d / "instrumental.wav", freq=330)
        info = app.ensure_original(self.jid)
        self.assertEqual(info["file"], "original_mix.mp3")
        self.assertEqual(info["source"], "stems")
        self.assertTrue((self.d / "original_mix.mp3").is_file())
        # cached: do not remake (stamp size stays)
        size = (self.d / "original_mix.mp3").stat().st_size
        info2 = app.ensure_original(self.jid)
        self.assertEqual(info2["file"], "original_mix.mp3")
        self.assertEqual((self.d / "original_mix.mp3").stat().st_size, size)

    def test_never_returns_vocals_only(self):
        (self.d / "vocals.mp3").write_bytes(b"ID3" + b"\x00" * 200)
        (self.d / "vocals.wav").write_bytes(b"RIFF")
        with self.assertRaises(FileNotFoundError):
            app.ensure_original(self.jid)

    def test_api_returns_input_and_serves_it(self):
        (self.d / "input.mp3").write_bytes(b"ID3" + b"\x00" * 400)
        client = app.app.test_client()
        r = client.get(f"/api/original/{self.jid}")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.get_json()["file"], "input.mp3")
        f = client.get(f"/api/file/{self.jid}/input.mp3")
        self.assertEqual(f.status_code, 200)
        self.assertEqual(f.data[:3], b"ID3")


if __name__ == "__main__":
    unittest.main()
