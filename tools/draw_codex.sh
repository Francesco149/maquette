#!/usr/bin/env bash
# draw_codex.sh OUT ASPECT PROMPT [IMAGE...]   one picture by the image tool of a command-line agent, here Codex on a ChatGPT plan; the same shape does for any other. MQ_IMAGE in config.env (docs/models.md)
set -uo pipefail; full() { case $1 in /*) echo "$1";; *) echo "$PWD/$1";; esac; }; O=$(full "$1"); A=$2; P=$3; shift 3; D=$(mktemp -d); I=(); for i in "$@"; do I+=(-i "$(full "$i")"); done; cd "$D" || exit 1      # an empty folder: it is to draw, not to look round
codex exec --skip-git-repo-check --sandbox workspace-write -m "${CODEX_MODEL:-gpt-6.3-astra}" -c model_reasoning_effort=low "Make exactly one picture with your image generation tool, at high quality, by the description below, then copy the PNG file to ./picture.png in this folder and stop. Do not draw it with code, do not change it afterwards.
Picture shape: $A, as large as it goes. The pictures attached are picture 1, picture 2 and so on, in this order.
$P" ${I[@]+"${I[@]}"} < /dev/null > "$D/log" 2>&1
[ -s picture.png ] && mv picture.png "$O"; [ -s "$O" ] || { echo "no picture; $D/log ends:"; tail -c 600 "$D/log"; exit 1; }
