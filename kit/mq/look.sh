#!/usr/bin/env bash
# look FILE...   still pictures at a size an agent can read ($W pixels wide at most, default 1600)
# $MQ_LOOK, if set, is a command that shows one picture to the agent. Freehand's own viewer is used inside Freehand (it takes only video, so
# the picture goes in as one lossless frame). Anywhere else the path is printed: open it with your own picture tool.
[ -f agent.env ] && . ./agent.env
V=$HOME/.local/bin/fh-view
for f in "$@"; do
  [ -f "$f" ] || { echo "no such picture: $f"; continue; }
  if [ -n "${MQ_LOOK:-}" ]; then $MQ_LOOK "$f"
  elif [ -n "${FREEHAND_SESSION:-}" ] && [ -x "$V" ]; then t=$(mktemp -d)/$(basename "$f").mkv; ffmpeg -v error -y -i "$f" -frames:v 1 -c:v ffv1 "$t" && "$V" "$t" --attach --count 1 --width "${W:-1600}"
  else o=$(mktemp -d)/$(basename "${f%.*}").png; ffmpeg -v error -y -i "$f" -frames:v 1 -vf "scale='min(${W:-1600},iw)':-1:flags=lanczos" "$o" && echo "open this picture with your own picture tool: $o"; fi
done
