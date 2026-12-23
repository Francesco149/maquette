#!/usr/bin/env bash
# look FILE...   still pictures at a size an agent can read. One wider than $W (default 2200) is cut into pieces beside each other, never shrunk: an agent's eye takes in some 3.7 million
# pixels, and a cell of 300 on a sheet of 3,600 arrived as one of 130, where nothing small is seen.
# $MQ_LOOK, if set, is a command that shows one picture to the agent. Inside Freehand they are attached to the conversation. Anywhere else
# the path is printed: open it with your own picture tool.
H=$(cd "$(dirname "$0")" && pwd); [ -f agent.env ] && . ./agent.env
O=; [ -d out ] && O=out/looked && mkdir -p "$O"      # in a workspace: where the pictures wait to be opened; two hours later they go (journal.py)
for f in "$@"; do
  [ -f "$f" ] || { echo "no such picture: $f"; continue; }
  w=$(ffprobe -v error -select_streams v:0 -show_entries stream=width -of csv=p=0 "$f" | tr -dc 0-9); n=$(( (${w:-1} + ${W:-2200} - 1) / ${W:-2200} ))
  o=${O:-$(mktemp -d)}/$(basename "${f%.*}")_$$; [ -z "$O" ] || o=$PWD/$o
  for i in $(seq 1 $n); do
    p=$o; [ $n = 1 ] || p=${o}_${i}of$n; p=$p.png; ffmpeg -v error -y -i "$f" -frames:v 1 -vf "crop=min(iw\,ceil(iw/$n*1.06)):ih:min(iw-ow\,iw*$((i - 1))/$n):0" "$p" || { echo "cannot read $f"; break; }      # a little over each other
    if [ -n "${MQ_LOOK:-}" ]; then $MQ_LOOK "$p"
    elif [ -n "${FREEHAND_SESSION:-}" ]; then python3 "$H/fh_look.py" "$p" "$(basename "$f")"
    else echo "open this picture with your own picture tool: $p"; fi
  done
done
