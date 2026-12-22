#!/usr/bin/env bash
# tools/hands.sh OUTDIR [HEADS ...]     the kit's own arm and hand on a bare figure, no AI: OUTDIR/HEADS/out/look_hands.jpg (every shape, four sides) and look_arm.jpg
set -euo pipefail
H=$(cd "$(dirname "$0")/.." && pwd); O=$1; shift; [ $# -gt 0 ] || set -- 2.5 4 6.5; mkdir -p "$O"
for h in "$@"; do W=$O/$h; mkdir -p "$W/ref"; rm -rf "$W/mq"; cp -r "$H/kit/mq" "$H/kit/mq.sh" "$W/"; cp "$H/examples/hands/model.py" "$W/"; [ -z "${CLIPS:-}" ] || cp "$CLIPS" "$W/clips.py"; echo '{"views": {"front": [0, 0]}, "face_focus": [0, 0, 0.8, 0.4]}' > "$W/ref/task.json"
  export MQ_HEADS=$h; (cd "$W"; ./mq.sh build; ./mq.sh rig | grep -E 'RIGGED|FAULTS|Error|line' || true; ./mq.sh hands; ./mq.sh hands arm); done
