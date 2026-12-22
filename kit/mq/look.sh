#!/usr/bin/env bash
# look FILE...   still pictures at a size an agent can read ($W pixels wide at most, default 1600)
# $MQ_LOOK, if set, is a command that shows one picture to the agent. Inside Freehand they are attached to the conversation. Anywhere else
# the path is printed: open it with your own picture tool.
H=$(cd "$(dirname "$0")" && pwd); [ -f agent.env ] && . ./agent.env
O=; [ -d out ] && O=out/looked && mkdir -p "$O"      # in a workspace: where the pictures wait to be opened; two hours later they go (journal.py)
for f in "$@"; do
  [ -f "$f" ] || { echo "no such picture: $f"; continue; }
  o=${O:-$(mktemp -d)}/$(basename "${f%.*}")_$$.png; [ -z "$O" ] || o=$PWD/$o; ffmpeg -v error -y -i "$f" -frames:v 1 -vf "scale='min(${W:-1600},iw)':-1:flags=lanczos" "$o" || { echo "cannot read $f"; continue; }
  if [ -n "${MQ_LOOK:-}" ]; then $MQ_LOOK "$o"
  elif [ -n "${FREEHAND_SESSION:-}" ]; then python3 "$H/fh_look.py" "$o" "$(basename "$f")"
  else echo "open this picture with your own picture tool: $o"; fi
done
