#!/usr/bin/env bash
# Render the same French sentences with every installed French macOS voice
# (Thomas, Amélie, Audrey, Aurélie, compact / Enhanced / Premium / Siri, etc.).
# This cannot be tested on Linux. Run it on Ahmad's Mac, then listen to the WAVs.
#
# Usage:
#   chmod +x scripts/compare_mac_voices.sh
#   ./scripts/compare_mac_voices.sh
#   ./scripts/compare_mac_voices.sh ~/Desktop/mac-french-voices
#
# Requires the macOS `say` command. Download Premium/Enhanced voices first in
# System Settings → Accessibility → Spoken Content → System Voice → Manage Voices,
# or in the Voice list under French.

set -e
if [ "$(uname -s)" != "Darwin" ]; then
  echo "This script only works on macOS (it uses the built-in say command)." >&2
  exit 1
fi

OUT="${1:-$HOME/Downloads/mac-french-voices}"
mkdir -p "$OUT"

SENTENCES=(
  "Ce soir, je lui dirai que les amis arrivent à huit heures."
  "Les enfants jouent dans le jardin, et le chat dort sous la table."
  "Je ne t'ai pas oubliée, même si le temps a passé."
  "Quand tu souris, le monde s'arrête un instant."
  "Depuis que j'habite à Stockholm, j'apprends le français tous les jours."
)

echo "French voices reported by say:"
say -v '?' | grep -E '[[:space:]]fr[_-](FR|CA|fr|ca)[[:space:]]' | tee "$OUT/voices.txt"

# Collect unique voice names (first column(s) before the locale)
mapfile -t VOICES < <(say -v '?' | awk '/[[:space:]]fr[_-](FR|CA|fr|ca)[[:space:]]/{
  # voice name is everything before the locale token
  for (i=1;i<=NF;i++) if ($i ~ /^fr[_-]/) { name=""; for (j=1;j<i;j++) name=name $j " "; gsub(/[ \t]+$/,"",name); print name; break }
}')

if [ "${#VOICES[@]}" -eq 0 ]; then
  echo "No French voices found. In System Settings, add a French voice and run this again." >&2
  exit 1
fi

echo
echo "Will render ${#SENTENCES[@]} sentences with ${#VOICES[@]} voices into $OUT"
n=0
for voice in "${VOICES[@]}"; do
  safe=$(echo "$voice" | tr -cs 'A-Za-z0-9._-' '_' )
  echo "== $voice =="
  i=0
  for text in "${SENTENCES[@]}"; do
    i=$((i+1))
    wav="$OUT/${safe}_$(printf '%02d' "$i").wav"
    # 22.05 kHz 16-bit WAV; some older voices ignore --data-format
    if ! say -v "$voice" -o "$wav" --data-format=LEI16@22050 "$text" 2>/dev/null; then
      say -v "$voice" -o "$wav" "$text"
    fi
    echo "  wrote $wav"
    n=$((n+1))
  done
done

{
  echo "macOS French voice comparison"
  echo "Output: $OUT"
  echo
  echo "Voices:"
  printf '  %s\n' "${VOICES[@]}"
  echo
  echo "Sentences:"
  printf '  %s\n' "${SENTENCES[@]}"
} > "$OUT/README.txt"

echo
echo "Done: $n files in $OUT"
echo "Listen to *_01.wav first (the 'Ce soir…' line) across voices."
