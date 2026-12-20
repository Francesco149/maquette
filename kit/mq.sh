#!/usr/bin/env bash
# ./mq.sh build | check | zoom ... | probe ... | column ... | outline ... | look FILE... | review | rig | poses [names] [json] | lab [clip:frame] | anim [clips] [--fast] | merge | deliver [NAME] | dress | study [CLIP ...] | film-make NAME "what she does" | film-start [CLIP] | film VIDEO [NAME] | film-beside CLIP NAME | watch CLIP [close] [START END] | review-anim | help
set -uo pipefail
{                                                                      # read whole before it runs: editing this file does not break a run under way
W=$(cd "$(dirname "$0")" && pwd); cd "$W"; mkdir -p out; [ -f agent.env ] && . ./agent.env; MQ_VIDEO=${MQ_VIDEO:-}
# Blender: $BLENDER, else on the PATH, else the Mac app. No sound (an agent's sandbox may block it, and Blender waits for ever); two threads
# and low priority: a run lasts hours and the machine is yours
BB=${BLENDER:-$(command -v blender || echo /Applications/Blender.app/Contents/MacOS/Blender)}; command -v "$BB" >/dev/null || { echo "Blender not found: put it on the PATH or set BLENDER=/path/to/blender (in agent.env)"; exit 1; }
B=mqb; mqb() { "$BB" -setaudio None -t "${MQ_THREADS:-2}" "$@"; }; renice -n 8 -p $$ >/dev/null 2>&1
bl() { "$B" -b --disable-autoexec -P "$@" 2>&1 | grep -vE '^(ERROR MeshOptimizer|Blender |$|Info|[0-9:. |]+(render|bke|gltf|glTF|INFO)|Saved|Fra:|.*Saved:|.*INFO|.*Finished glTF|.*Starting glTF)'; return "${PIPESTATUS[0]}"; }
sheet() { uv run -q --script mq/sheet.py "$@"; }
fresh() {                                                              # fresh OUTFILE: a new agent, who knows nothing of this run, judges the folder $R
  if [ -n "${MQ_AGENT:-}" ]; then (cd "$R" && $MQ_AGENT "Read AGENTS.md in this folder and answer it.") 2>/dev/null | tee "$1"
  else echo "No MQ_AGENT is set (agent.env), so start the reviewer yourself: a fresh agent or subagent that knows nothing of your work, in the folder"; echo "  $R"
       echo "with the one instruction: Read AGENTS.md in this folder and answer it. Save its answer as $1. Do not review your own work instead."; fi; }
case "${1:-help}" in
  build) export MQ_DRAFT=4; bl mq/build.py -- "$W" | tee out/build.log; ! grep -qE 'BUILD FAILED|Traceback' out/build.log ;;
  check) rm -f out/build.json; bl mq/build.py -- "$W" | tee out/build.log; grep -q '^BUILT' out/build.log || exit 1
         bl mq/inspect_mesh.py -- "$W" | grep -E 'Error|Traceback|File' ; bl mq/expr_check.py -- "$W" | grep -E 'Error|Traceback|File|^EXPR'
         uv run -q --script mq/gates.py "$W" ;;
  review) R=$(mktemp -d); cp out/look_*.jpg "$R"/; cp ref/*.png "$R"/; cp mq/look.sh "$R/look"; cp mq/fh_look.py "$R/"; cp mq/REVIEW.md "$R/AGENTS.md"; echo '@AGENTS.md' > "$R/CLAUDE.md"; fresh out/review.md ;;
  rig) "$B" -b --disable-autoexec out/model.blend -P mq/rig.py -- "$W" 2>&1 | grep -E '^(RIGGED|FAULTS)|Error|Traceback|File "' | tee out/rig.log
       grep -q '^RIGGED' out/rig.log || exit 1
       "$B" -b --disable-autoexec out/rig.blend -P mq/weights.py -- "$W" "${2:-}" 2>&1 | grep -E '^WEIGHTS|Error|Traceback'; "$0" poses ;;
  poses) shift; mkdir -p out/rig; rm -f out/rig/pose_*.png
         "$B" -b --disable-autoexec out/rig.blend -P mq/poses.py -- "$W" "$@" 2>&1 | grep -E '^POSE|^JOINT|Error|Traceback|File "'
         if [ $# -lt 2 ]; then sheet out/look_rig.jpg --rows 3 out/rig/pose_*_front.png out/rig/pose_*_q.png out/rig/pose_*_side.png
           sheet out/look_bones.jpg --rows 1 --size 700x700 out/rig/bones_front.png out/rig/bones_side.png out/rig/bones_handL.png
         else sheet out/look_rig_zoom.jpg --rows 2 --size 600x600 out/rig/zoom_*.png && rm -f out/rig/zoom_*.png; fi ;;
  anim) shift; C=; FAST=; for a in "$@"; do [ "$a" = --fast ] && FAST=--fast || C=${C:+$C,}$a; done
        ALL=$(cat clips.py clips/*.py 2>/dev/null | "$0" names); [ -z "$C" ] && C=$(echo $ALL | tr ' ' ,); mkdir -p out/anim
        for n in ${C//,/ }; do while [ "$(jobs -rp | wc -l)" -ge "${MQ_JOBS:-3}" ]; do sleep .2; done; "$0" anim1 "$n" $FAST & done; wait
        { echo '# Animation check'; for n in $ALL; do cat "out/anim/$n.md" 2>/dev/null; done; } > out/anim_report.md
        [ -n "$FAST" ] || "$0" merge
        for n in ${C//,/ }; do grep -HE 'FAIL|note' "out/anim/$n.md" 2>/dev/null | sed 's#^out/anim/##; s#\.md:- #: #'; done; echo 'look at out/look_flicker_CLIP.jpg and out/look_time_CLIP.jpg too: what changes for one frame shows on no other sheet' ;;
  anim1) n=$2; rm -f "out/anim/$n.md" "out/anim/$n.takes.json"; ck() { "$B" -b --disable-autoexec "out/anim/$n.blend" -P mq/anim_check.py -- "$W" "$n" "$@"; }
        for t in 1 2 3 4 5 last; do                                      # cloth is chance: a sleeve with a fault is taken again, at most five times, and the best take kept (takes.py)
          rm -f "out/anim/$n.blend"; "$B" -b --disable-autoexec out/rig.blend -P mq/clip.py -- "$W" "$n" > "out/anim/$n.log" 2>&1; [ -f "out/anim/$n.blend" ] || { grep -E 'Error|Traceback|line [0-9]' "out/anim/$n.log"; exit 1; }
          [ $t = last ] && break; ck --fast > "out/anim/$n.check.log" 2>&1; [ "$(python3 mq/takes.py "$n" $([ $t = 5 ] && echo last))" = again ] || break; done
        grep -E 'BAKED|NOTE' "out/anim/$n.log"
        if [ "${3:-}" = --fast ]; then [ $t != last ] || ck --fast > "out/anim/$n.check.log" 2>&1
        else rm -rf "out/anim/$n"; ck > "out/anim/$n.check.log" 2>&1 & for i in 0 1; do ck --draw $i/2 > /dev/null 2>&1 & done; ck --trail > /dev/null 2>&1 & wait; fi
        grep -E 'CHECKED|Error|Traceback|line [0-9]' "out/anim/$n.check.log"; [ "${3:-}" = --fast ] && exit 0; d=out/anim/$n/
        P=$(python3 -c "import glob,sys; n=len(glob.glob('${d}q_*.png')); k=min(12,n); print(' '.join(str(f) for f in sorted({round(1+i*(n-1)/max(1,k-1)) for i in range(k)})))"); L=(); for v in q f s c d e; do for f in $P; do L+=("$f=$d${v}_$(printf %04d "$f").png"); done; done
        sheet "out/look_anim_$n.jpg" --cols "$(echo $P | wc -w | tr -d ' ')" --size 300x300 --bg '#454f5c' "${L[@]}" &
        uv run -q --script mq/slice.py "$d" "out/look_time_$n.jpg" "out/anim/$n.tracks.json" &
        for v in q f s; do ffmpeg -v error -y -framerate 30 -i "$d${v}_%04d.png" -vf format=yuv420p -c:v libx264 -crf 18 "out/anim/${n}_$v.mp4" & done; wait
        ffmpeg -v error -y -framerate 30 -i "${d}c_%04d.png" -framerate 30 -i "${d}d_%04d.png" -filter_complex hstack=2,format=yuv420p -c:v libx264 -crf 18 "out/anim/${n}_close.mp4" &
        ffmpeg -v error -y -i "out/anim/${n}_q.mp4" -i "out/anim/${n}_f.mp4" -i "out/anim/${n}_s.mp4" -filter_complex hstack=3 -c:v libx264 -crf 18 "out/anim/$n.mp4"; wait ;;
  names) grep -oE "(Clip|moves\.[a-z_]+)\('[a-zA-Z0-9_]+'" | sed "s/.*('//; s/'//" | awk '!s[$0]++' ;;
  merge) "$B" -b --disable-autoexec out/rig.blend -P mq/clip.py -- "$W" --merge 2>&1 | grep -E 'EXPORTED|NOTE|Error|Traceback|line [0-9]' ;;
  deliver) N=${2:-character}; mkdir -p out/play; rm -f out/play/reel_*.png; "$B" -b --disable-autoexec out/anim.blend -P mq/deliver.py -- "$W" "$N" 2>&1 | grep -E '^(DELIVERED|READBACK)|Error|Traceback|line [0-9]'
       for i in 0 1 2 3 4 5; do "$B" -b --disable-autoexec out/anim.blend -P mq/deliver.py -- "$W" "$N" $i/6 > out/play/reel$i.log 2>&1 & done; wait
       ffmpeg -v error -y -framerate 30 -start_number 1 -i out/play/reel_0_%05d.png -framerate 30 -start_number 1 -i out/play/reel_1_%05d.png -framerate 30 -start_number 1 -i out/play/reel_2_%05d.png -filter_complex hstack=3 -pix_fmt yuv420p -c:v libx264 -crf 17 "out/play/$N.mp4" && rm -f out/play/reel_*.png out/play/reel?.log; ls out/play ;;
  dress) mkdir -p out; "$B" -b --disable-autoexec -P mq/dress.py -- "$W" 2>&1 | grep -E '^DRESS|Error|Traceback|line [0-9]' ;;
  lab) shift; rm -f out/lab/*.png; mkdir -p out/lab; "$B" -b --disable-autoexec out/rig.blend -P mq/lab.py -- "$W" "$@" 2>&1 | grep -E '^LAB|Error|Traceback|line [0-9]'
       L=(); for f in out/lab/[0-9]*.png; do L+=("$(basename "$f" .png)=$f"); done
       sheet out/look_lab.jpg --rows "$(ls out/lab | sed 's/.*_//' | sort -u | wc -l | tr -d ' ')" --size 330x330 --bg '#454f5c' "${L[@]}" ;;
  watch) shift; V=$1; shift; [ "${1:-}" = close ] && { V=${V}_close; shift; }; bash mq/watch.sh "out/anim/$V.mp4" "$@" ;;
  review-anim) R=$(mktemp -d); cp out/look_anim_*.jpg out/look_trail_*.jpg out/look_flicker_*.jpg out/look_time_*.jpg out/anim/*.mp4 "$R"/ 2>/dev/null; rm -f "$R"/*_[qfs].mp4
         cp mq/REVIEW_ANIM.md "$R/AGENTS.md"; echo '@AGENTS.md' > "$R/CLAUDE.md"; cat clips.py clips/*.py > "$R/clips.txt" 2>/dev/null; cp mq/look.sh mq/fh_look.py mq/sheet.py "$R/"; cp mq/watch.sh "$R/watch"; chmod +x "$R/watch"; fresh out/review_anim.md ;;
  film-start) c=${2:-idle}; [ -f "out/anim/$c.blend" ] || { echo "no baked clip $c: ./mq.sh anim $c --fast"; exit 1; }; "$B" -b --disable-autoexec "out/anim/$c.blend" -P mq/still.py -- "$W" "$c" 2>&1 | grep -E '^STILL|Error|line [0-9]' ;;
  film-make) shift; [ $# = 2 ] || { echo './mq.sh film-make NAME "what she does"'; exit 1; }; [ -s out/film/start.png ] || ./mq.sh film-start || exit 1; export MQ_VIDEO; uv run -q --script mq/film.py make "$@" ;;
  film-beside) [ $# = 3 ] && [ -f "out/anim/$2.blend" ] || { echo './mq.sh film-beside CLIP NAME (a baked clip, a film read by ./mq.sh film)'; exit 1; }; "$B" -b --disable-autoexec "out/anim/$2.blend" -P mq/still.py -- "$W" "$2" "$3" 2>&1 | grep -E 'Error|line [0-9]'; uv run -q --script mq/film.py beside "$2" "$3" ;;
  film) shift; uv run -q --script mq/film.py "$@" ;;
  study) shift; uv run -q --script mq/study.py "$@" ;;
  look) shift; bash mq/look.sh "$@" ;;
  zoom|probe|column|outline) uv run -q --script mq/ref.py "$@" ;;
  *) sed -n '2p' "$0"; sed -n '6,10p' mq/ref.py ;;
esac
exit
}
