#!/usr/bin/env bash
# Vocal & Lyrics Extractor launcher (macOS first; also Linux)
# First time on a Mac:  chmod +x run.sh && ./run.sh
#   ./run.sh --offline        never use the internet (needs scripts/prepare_offline.sh run once before)
#   ./run.sh --online         never switch to offline mode by itself
#   ./run.sh --check-offline  list what the offline bundle has (models, wheels) and exit
# With no option: offline mode starts by itself when there is no network and the bundle exists.
set -e
cd "$(dirname "$0")"

OFFLINE_ARG=""; CHECK_ONLY=0
for a in "$@"; do
  case "$a" in
    --offline) OFFLINE_ARG=1 ;;
    --online) OFFLINE_ARG=0 ;;
    --check-offline) CHECK_ONLY=1 ;;
    -h|--help) sed -n '2,8p' "$0"; exit 0 ;;
    *) echo "unknown option: $a (try --help)"; exit 2 ;;
  esac
done
HAVE_BUNDLE=0; [ -f models/.bundle ] && HAVE_BUNDLE=1
HAVE_WHEELS=0; [ -f wheelhouse/requirements-offline.txt ] && HAVE_WHEELS=1
net_ok() {  # a quick look for internet (3 s at most)
  curl -s -o /dev/null --max-time 3 https://pypi.org/simple/pip/ 2>/dev/null
}
OFFLINE=0
if [ "$OFFLINE_ARG" = "1" ]; then
  OFFLINE=1
elif [ "$OFFLINE_ARG" != "0" ] && [ "${VL_OFFLINE:-}" = "1" ]; then
  OFFLINE=1
elif [ "$OFFLINE_ARG" != "0" ] && [ "$CHECK_ONLY" = "0" ] && { [ "$HAVE_BUNDLE" = "1" ] || [ "$HAVE_WHEELS" = "1" ]; } && ! net_ok; then
  echo "No internet connection: starting in OFFLINE mode (models from models/, packages from wheelhouse/)."
  OFFLINE=1
fi
if [ "$OFFLINE" = "1" ]; then
  export VL_OFFLINE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 PIP_NO_INDEX=1
  [ "$HAVE_BUNDLE" = "1" ] || echo "!! Offline mode, but models/.bundle is missing: run scripts/prepare_offline.sh once while online."
else
  export VL_OFFLINE=0
fi

OS=$(uname -s); ARCH=$(uname -m)
MAC=0; APPLE_SILICON=0
if [ "$OS" = "Darwin" ]; then
  MAC=1
  # uname -m says x86_64 inside Rosetta even on an M-series Mac; ask the kernel directly
  if [ "$ARCH" = "arm64" ] || [ "$(sysctl -n hw.optional.arm64 2>/dev/null)" = "1" ]; then APPLE_SILICON=1; fi
  if [ "$APPLE_SILICON" = "1" ] && [ "$(sysctl -n sysctl.proc_translated 2>/dev/null)" = "1" ]; then
    echo "!! This Terminal is running under Rosetta (Intel mode). For Apple-GPU speed, open Terminal"
    echo "   normally (Get Info on Terminal.app -> untick 'Open using Rosetta') and use Homebrew in /opt/homebrew."
  fi
fi

missing=0
# ---- pick Python: $PYTHON, else python3.11, else python3 (must be >= 3.10)
PY=${PYTHON:-}
if [ -z "$PY" ]; then
  for c in python3.11 /opt/homebrew/bin/python3.11 python3.12 python3; do
    if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)' 2>/dev/null; then
      PY=$(command -v "$c"); break
    fi
  done
fi
if [ -z "$PY" ]; then
  echo "Python 3.10+ not found."; missing=1
fi
if ! command -v ffmpeg >/dev/null 2>&1 && [ ! -x /opt/homebrew/bin/ffmpeg ]; then
  echo "ffmpeg not found."; missing=1
fi
[ -x /opt/homebrew/bin/ffmpeg ] && export PATH="/opt/homebrew/bin:$PATH"

if [ "$missing" = "1" ]; then
  if [ "$MAC" = "1" ]; then
    if ! command -v brew >/dev/null 2>&1 && [ ! -x /opt/homebrew/bin/brew ]; then
      echo
      echo "Homebrew is not installed. Install it first (paste into Terminal):"
      echo '  /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"'
      echo '  then follow the "Next steps" it prints (adds brew to your PATH).'
    fi
    echo
    echo "Then install Python 3.11 and ffmpeg:"
    echo "  brew install python@3.11 ffmpeg"
    echo "and run ./run.sh again."
  else
    echo "Install them, e.g. Ubuntu/Debian:  sudo apt install python3 python3-venv ffmpeg"
  fi
  exit 1
fi
echo "Using $PY ($("$PY" --version 2>&1)) on $OS $ARCH"

if [ ! -x .venv/bin/python ]; then
  echo "Creating virtual environment (first run only)..."
  "$PY" -m venv .venv
fi
if [ "$CHECK_ONLY" = "1" ]; then
  exec .venv/bin/python scripts/check_offline.py
fi
REQ_SUM=$(cksum requirements.txt | cut -d' ' -f1)
TR_SUM=$(cksum requirements-translate.txt 2>/dev/null | cut -d' ' -f1)
if [ "$OFFLINE" = "1" ]; then
  # Offline: install only from wheelhouse/ (the exact versions prepare_offline.sh pinned), never the internet
  if [ ! -f .venv/installed.ok ] || [ "$(cat .venv/installed.ok 2>/dev/null)" != "$REQ_SUM" ]; then
    if [ "$HAVE_WHEELS" = "1" ]; then
      echo "Installing dependencies from wheelhouse/ (offline)..."
      if .venv/bin/python -m pip install --no-index --find-links wheelhouse -c wheelhouse/constraints.txt -r wheelhouse/requirements-offline.txt; then
        echo "$REQ_SUM" > .venv/installed.ok; echo "$TR_SUM" > .venv/installed-translate.ok; touch .venv/installed-mac.ok
      elif [ -f .venv/installed.ok ]; then
        echo "!! Offline install from wheelhouse/ failed; starting with the packages already installed."
      else
        echo "!! Offline install from wheelhouse/ failed. Connect to the internet and run ./run.sh once."; exit 1
      fi
    elif [ -f .venv/installed.ok ]; then
      echo "Offline: requirements changed but there is no wheelhouse/; starting with the packages already installed."
    else
      echo "Offline and no wheelhouse/: the first install needs internet (or run scripts/prepare_offline.sh on a"
      echo "connected computer of the same kind and copy the whole folder). Stopping."; exit 1
    fi
  fi
fi
# (re)install when requirements.txt changed since the last install (e.g. after an app update)
if [ "$OFFLINE" = "0" ] && { [ ! -f .venv/installed.ok ] || [ "$(cat .venv/installed.ok 2>/dev/null)" != "$REQ_SUM" ]; }; then
  echo "Installing dependencies (first run: about 1-3 GB, several minutes)..."
  .venv/bin/python -m pip install --upgrade pip
  .venv/bin/python -m pip install -r requirements.txt
  echo "$REQ_SUM" > .venv/installed.ok
fi
if [ "$OFFLINE" = "0" ] && [ "$APPLE_SILICON" = "1" ] && [ ! -f .venv/installed-mac.ok ]; then
  echo "Apple Silicon detected: installing mlx-whisper (Whisper on the Apple GPU)..."
  if .venv/bin/python -m pip install -r requirements-mac.txt; then
    touch .venv/installed-mac.ok
  else
    echo "!! mlx-whisper did not install; lyrics will use faster-whisper on the CPU (still works)."
    touch .venv/installed-mac.ok
  fi
fi

# Word-by-word translation (optional, lyrics window -> Translation). Never blocks the app if it fails.
if [ "$OFFLINE" = "0" ] && [ -n "$TR_SUM" ] && [ "$(cat .venv/installed-translate.ok 2>/dev/null)" != "$TR_SUM" ]; then
  echo "Installing the word-translation add-on (first time only, about 250 MB)..."
  if .venv/bin/python -m pip install -r requirements-translate.txt; then
    echo "$TR_SUM" > .venv/installed-translate.ok
  else
    echo "!! The translation add-on did not install; everything else works. It will try again next start."
  fi
fi

# Rubber Band = best-quality slow-down (R3 engine). Optional: without it the app uses WSOLA.
if ! command -v rubberband >/dev/null 2>&1 && [ ! -x /opt/homebrew/bin/rubberband ]; then
  if [ "$OFFLINE" = "0" ] && [ "$MAC" = "1" ] && command -v brew >/dev/null 2>&1; then
    if [ -t 0 ] && [ ! -f .venv/rubberband-declined ]; then
      printf "Rubber Band (best slow-down quality) is not installed. Install it now with 'brew install rubberband'? [Y/n] "
      read -r ans
      case "$ans" in
        n|N|no|NO) touch .venv/rubberband-declined; echo "OK - using the built-in WSOLA stretcher. Run 'brew install rubberband' any time." ;;
        *) brew install rubberband || echo "!! brew install rubberband failed; continuing with WSOLA." ;;
      esac
    else
      echo "Tip: for the best slow-down quality run:  brew install rubberband"
    fi
  elif [ "$MAC" = "1" ]; then
    echo "Tip: for the best slow-down quality install Homebrew, then:  brew install rubberband"
  else
    echo "Tip: for the best slow-down quality:  sudo apt install rubberband-cli"
  fi
fi

PORT=${PORT:-5050}
URL="http://127.0.0.1:$PORT"
echo "Opening $URL once the server is ready (if the browser doesn't open, paste that address)."
( for i in $(seq 1 120); do curl -s -o /dev/null "$URL" && break; sleep 1; done
  (command -v open >/dev/null && open "$URL") || (command -v xdg-open >/dev/null && xdg-open "$URL") ) >/dev/null 2>&1 &
PORT=$PORT exec .venv/bin/python app.py
