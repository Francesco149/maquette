#!/usr/bin/env bash
# watch VIDEO [START END]   a stretch of a clip as ONE picture: up to 12 frames in a labelled grid (frame numbers, 30 fps),
# shown with look. Without START END: 12 frames spread over the whole clip; with them: every frame from START to END
# seconds (at most 12, so 0.4 s at a time). One sheet costs about what one picture costs; each loose video frame costs
# 5-10k tokens of context, so a burst of them fills a whole window. Never attach frames one by one.
set -euo pipefail
V=$1; H=$(cd "$(dirname "$0")" && pwd); T=$(mktemp -d)
FPS=30; N=$(ffprobe -v error -count_frames -select_streams v:0 -show_entries stream=nb_read_frames -of csv=p=0 "$V")
if [ $# -ge 3 ]; then a=$(python3 -c "print(round($2*$FPS))"); b=$(python3 -c "print(min($N, round($3*$FPS), round($2*$FPS)+12))"); FR=$(seq "$a" $((b - 1)))
else FR=$(python3 -c "n=$N; k=min(12,n); print(' '.join(str(round(i*(n-1)/max(1,k-1))) for i in range(k)))"); fi
L=()
for f in $FR; do p="$T/f_$(printf %04d "$f").png"; ffmpeg -v error -y -i "$V" -vf "select=eq(n\,$f)" -frames:v 1 "$p"; L+=("frame $((f + 1))=$p"); done
SZ=900x300; CO=2; case "$V" in *_close.mp4) SZ=760x380; CO=3;; esac      # two close views beside each other
uv run -q --script "$H/sheet.py" "$T/sheet.png" --cols $CO --size $SZ --gap 3 --font 18 --bg '#2a2f36' "${L[@]}"
[ -n "${MQ_SHEET:-}" ] && cp "$T/sheet.png" "$MQ_SHEET"
W=${W:-1600} bash "$H/look.sh" "$T/sheet.png"
