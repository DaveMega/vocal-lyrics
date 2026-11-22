#!/usr/bin/env bash
# Make this folder work with NO internet.  Run ONCE, while online, on the computer that will use it
# (Ahmad: the Apple Silicon Mac).  Everything lands inside this folder:
#   wheelhouse/   pip wheels for this computer (macOS arm64 / CPython 3.11) + requirements-lock.txt
#   models/       Demucs, Whisper, wav2vec2, Piper, Kokoro, translation models (+ models/.bundle)
# Afterwards:  ./run.sh --offline   (or just ./run.sh: it switches to offline mode by itself when
# there is no network).  Check with:  .venv/bin/python scripts/check_offline.py
#
# Options (passed on to scripts/prepare_offline.py):
#   --langs fr,en           song languages (aligners + offline reading voices); add it,es if needed
#   --whisper small,medium  Whisper sizes (base, small, medium, large-v3)
#   --translate en,ar,sv    word-translation targets ('' = none)
#   --no-reading-view       skip the experimental Reading view voices (saves ~500 MB)
#   --no-wheels             models only (skip the pip wheelhouse)
set -e
cd "$(dirname "$0")/.."
ROOT=$(pwd)

WHEELS=1; ARGS=()
for a in "$@"; do
  case "$a" in
    --no-wheels) WHEELS=0 ;;
    *) ARGS+=("$a") ;;
  esac
done

if [ ! -x .venv/bin/python ]; then
  echo "No .venv yet: start the app once with ./run.sh (or run.command) while online, close it, then run this again."
  exit 1
fi
[ -x /opt/homebrew/bin/ffmpeg ] && export PATH="/opt/homebrew/bin:$PATH"
PY=.venv/bin/python
echo "== Offline bundle for $(uname -s) $(uname -m), $($PY --version 2>&1)"
df -h . | tail -1 | awk '{print "   free disk space here: "$4}'
echo "   needs about 6-8 GB free (models ~4-5 GB, wheels ~1 GB)."

if [ "$WHEELS" = "1" ]; then
  echo
  echo "== 1/2  pip wheels -> wheelhouse/  (exact versions of what .venv has now)"
  mkdir -p wheelhouse
  # lock = every package installed in .venv, pinned; direct-URL packages (the spaCy model) by name
  $PY - <<'PYEOF'
import importlib.metadata as md, re
skip = {"pip"}
lines, cons = [], []
for d in md.distributions():
    n = d.metadata["Name"]
    if not n or n.lower() in skip:
        continue
    lines.append(f"{n}=={d.version}")
    direct = d.read_text("direct_url.json")
    if not direct:
        cons.append(f"{n}=={d.version}")
lines = sorted(set(lines), key=str.lower)
open("wheelhouse/requirements-lock.txt", "w").write("\n".join(lines) + "\n")
open("wheelhouse/constraints.txt", "w").write("\n".join(sorted(set(cons), key=str.lower)) + "\n")
print(f"   {len(lines)} packages pinned in wheelhouse/requirements-lock.txt")
PYEOF
  REQS=(-r requirements.txt -r requirements-translate.txt)
  REQFILES="requirements.txt requirements-translate.txt"
  if [ "$(uname -s)" = "Darwin" ] && [ "$(uname -m)" = "arm64" ]; then REQS+=(-r requirements-mac.txt); REQFILES="$REQFILES requirements-mac.txt"; fi
  # what run.sh --offline installs: the same requirement files, direct-URL lines reduced to the bare name
  cat $REQFILES | sed -E 's/^([A-Za-z0-9_.-]+) @ [^ ;#]+/\1/' > wheelhouse/requirements-offline.txt
  WOK=1
  # pip wheel: downloads ready wheels and builds the few source-only packages (demucs, audiotsm, ...)
  if ! $PY -m pip wheel --wheel-dir wheelhouse --find-links wheelhouse -c wheelhouse/constraints.txt "${REQS[@]}" pip setuptools wheel; then
    echo "!! pinned wheel download failed; retrying without the version pins"
    $PY -m pip wheel --wheel-dir wheelhouse --find-links wheelhouse "${REQS[@]}" pip setuptools wheel || WOK=0
  fi
  # anything else installed in .venv (pinned), so a fresh offline install can match it
  $PY -m pip wheel --wheel-dir wheelhouse --find-links wheelhouse --no-deps -r <(grep -v -i '^fr[-_]core[-_]news[-_]sm==' wheelhouse/requirements-lock.txt) \
    >/dev/null 2>&1 || echo "   (a few extra pinned packages could not be fetched; the app does not need them)"
  if [ "$WOK" = "1" ]; then
    echo "   $(ls wheelhouse/*.whl | wc -l | tr -d ' ') wheels, $(du -sh wheelhouse | cut -f1)"
    # proves the wheelhouse is complete (an install with the internet switched off for pip), and makes
    # sure .venv has everything the model step below imports; already-installed packages are left alone
    echo "   checking the wheelhouse with an offline (--no-index) install into .venv..."
    if $PY -m pip install -q --no-index --find-links wheelhouse -c wheelhouse/constraints.txt -r wheelhouse/requirements-offline.txt; then
      echo "   wheelhouse OK: everything installs without the internet"
    else
      echo "!! the offline install test failed (see above): a fresh offline install would fail too"
    fi
  else
    rm -f wheelhouse/requirements-offline.txt
    echo "!! The wheelhouse is incomplete (see the pip messages above). The models still download now;"
    echo "   the app runs offline with the packages already in .venv, but a fresh offline install is not possible."
  fi
fi

echo
echo "== 2/2  models -> models/"
VL_LOCAL_MODELS=1 $PY scripts/prepare_offline.py "${ARGS[@]}"
echo
VL_LOCAL_MODELS=1 $PY scripts/check_offline.py || true
echo
echo "Done. From now on:  ./run.sh --offline   (or double-click run.command: with no network it goes offline by itself)."
