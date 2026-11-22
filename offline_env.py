"""Where models live, and whether the app may use the network.

Imported first by app.py (before torch / transformers / huggingface_hub read their settings).

* Project-local models: once scripts/prepare_offline.sh has run (it writes models/.bundle), or when
  VL_OFFLINE=1 / VL_LOCAL_MODELS=1, every model cache points inside the project folder:
      HF_HOME    -> models/hf      (faster-whisper, mlx-whisper)
      TORCH_HOME -> models/torch   (Demucs checkpoints, torchaudio wav2vec2 aligners)
  Piper / Kokoro voices (models/tts/) and translation models (models/translate/) always live there.
  Before the bundle exists nothing changes: the libraries use their usual caches (~/.cache).
* Offline mode: VL_OFFLINE=1 (run.sh --offline sets it, or run.sh sets it by itself when there is
  no network and a bundle exists).  Then HF_HUB_OFFLINE / TRANSFORMERS_OFFLINE are set, nothing
  tries to download, and 'Read, then sung' uses the offline Piper voice for lines that are not
  cached from the online voice yet.
"""
import os
import socket
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent
MODELS = BASE / "models"
BUNDLE_MARK = MODELS / ".bundle"

OFFLINE = os.environ.get("VL_OFFLINE", "").strip().lower() in ("1", "true", "yes", "on")
LOCAL = OFFLINE or BUNDLE_MARK.is_file() or os.environ.get("VL_LOCAL_MODELS", "") == "1"


def setup():
    """Point the model caches into the project (if LOCAL) and switch the hubs offline (if OFFLINE).
    Safe to call more than once."""
    if LOCAL:
        os.environ["HF_HOME"] = str(MODELS / "hf")
        os.environ["HF_HUB_CACHE"] = str(MODELS / "hf" / "hub")
        os.environ["TORCH_HOME"] = str(MODELS / "torch")
        os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    if OFFLINE:
        for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
            os.environ[k] = "1"
    return {"local_models": LOCAL, "offline": OFFLINE,
            "hf_home": os.environ.get("HF_HOME"), "torch_home": os.environ.get("TORCH_HOME")}


_NET = {"t": 0.0, "ok": None}


def online(host="speech.platform.bing.com", port=443, timeout=1.5, ttl=30.0):
    """False in offline mode; otherwise a quick TCP check (cached for `ttl` seconds)."""
    if OFFLINE:
        return False
    now = time.time()
    if _NET["ok"] is not None and now - _NET["t"] < ttl:
        return _NET["ok"]
    try:
        with socket.create_connection((host, port), timeout=timeout):
            ok = True
    except OSError:
        ok = False
    _NET.update(t=now, ok=ok)
    return ok


class NoDownloadOffline(RuntimeError):
    """A model is missing and the app is in offline mode."""


def guard_download(what):
    """Call before any download.  In offline mode it raises instead of touching the network."""
    if OFFLINE:
        raise NoDownloadOffline(f"{what} is not in the offline bundle (models/). Connect to the internet once "
                                "and run scripts/prepare_offline.sh, then try again.")
