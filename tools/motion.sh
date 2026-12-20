#!/usr/bin/env bash
# motion.sh FILE [CLIP] [--out DIR] [--map role=bone ...]   a reference animation as a picture sheet (NAME.jpg) and channels (NAME.md, NAME.json)
set -euo pipefail
H=$(cd "$(dirname "$0")/.." && pwd); B=${BLENDER:-$(command -v blender || echo /Applications/Blender.app/Contents/MacOS/Blender)}; O=motion; A=(); M=()
while [ $# -gt 0 ]; do case "$1" in --out) O=$2; shift 2;; --map) M+=(--map "$2"); shift 2;; *) A+=("$1"); shift;; esac; done
[ -f "${A[0]}" ] || { echo "no such file: ${A[0]}"; exit 1; }; mkdir -p "$O"; O=$(cd "$O" && pwd)
L=$("$B" -setaudio None -b --disable-autoexec -P "$H/kit/mq/motion_ref.py" -- "${A[@]}" "$O" ${M[@]+"${M[@]}"} 2>&1 | grep -E '^(MOTION|TAG)|Error|Traceback|line [0-9]') || true
echo "$L" | grep -v '^TAG' || true; T=$(echo "$L" | sed -n 's/^TAG //p'); [ -n "$T" ] || exit 1
F=(); for f in "$O/.$T"/*.png; do n=$(basename "$f" .png); F+=("f$((10#${n#*_}))=$f"); done
uv run -q --script "$H/kit/mq/sheet.py" "$O/$T.jpg" --rows 3 --size 300x300 --bg '#454f5c' "${F[@]}"; rm -rf "${O:?}/.$T"; echo "$O/$T.jpg"
