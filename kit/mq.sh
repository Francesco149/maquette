#!/usr/bin/env bash
# ./mq.sh build | check | zoom ... | probe ... | column ... | outline ... | look FILE... | review | rig | poses [names] [json] | lab [clip:frame] | anim [clips] [--draft | --fast] | merge | deliver [NAME] | dress | study [CLIP ...] | hands [names] | eye CLIP FRAME|all [what] | film-look [DIR] | film-start [CLIP] | film-make NAME "what she does" | film NAME [FILE] | beside CLIP FILM [what] [frames] | hand CLIP FILM L|R [arm] [frames | video] | vary CLIP [FILE] [NAMES] [--draft] [--take best] | watch CLIP [close] [START END] | review-anim | journal [N | restore ID DIR] | help
set -uo pipefail
{                                                                      # read whole before it runs: editing this file does not break a run under way
W=$(cd "$(dirname "$0")" && pwd); cd "$W"; mkdir -p out; R_=${MQ_REMOTE-unset}; [ -f agent.env ] && { set -a; . ./agent.env; set +a; }; [ "$R_" = unset ] || MQ_REMOTE=$R_; [ -z "${MQ_FAR:-}" ] || MQ_REMOTE=; MQ_VIDEO=${MQ_VIDEO:-}
[ "${MQ_RUN:-}" = "$W" ] || exec python3 mq/journal.py run "$W" "$@"      # every command goes through the journal (journal/), with a temporary folder of its own that goes with it; the commands it calls itself do not
# MQ_REMOTE, a command: Blender on another machine. It gets this folder and the command's words, runs the same mq.sh there with MQ_FAR=1 (nothing is sent on, and the journal is left to this side) and brings the results home. MQ_REMOTE= by hand: this once, here
[ -n "${MQ_REMOTE:-}" ] && case "${1:-}" in build|check|rig|poses|anim|lab|watch|hands|eye|beside|hand|vary|film-start|film-still|film-read|deliver) exec $MQ_REMOTE "$W" "$@" ;; esac
# Blender: $BLENDER, else on the PATH, else the Mac app. No sound (an agent's sandbox may block it, and Blender waits for ever); two threads
# and low priority: a run lasts hours and the machine is yours
BB=${BLENDER:-$(command -v blender || echo /Applications/Blender.app/Contents/MacOS/Blender)}; [ "${1:-}" = journal ] || command -v "$BB" >/dev/null || { echo "Blender not found: put it on the PATH or set BLENDER=/path/to/blender (in agent.env)"; exit 1; }
B=mqb; mqb() { python3 mq/slot.py "$BB" -setaudio None -t "${MQ_THREADS:-2}" "$@"; local r=$?; echo "end $(date +%s)" >> "${MQ_WAITS:-/dev/null}"; return $r; }; renice -n 8 -p $$ >/dev/null 2>&1
bl() { "$B" -b --disable-autoexec -P "$@" 2>&1 | grep -vE '^(ERROR MeshOptimizer|Blender |$|Info|[0-9:. |]+(render|bke|gltf|glTF|INFO)|Saved|Fra:|.*Saved:|.*INFO|.*Finished glTF|.*Starting glTF)'; return "${PIPESTATUS[0]}"; }
bb() { "$B" -b --disable-autoexec "$@" 2>&1; }
pics() { L=(); for f in "$1"/*.png; do f_=$(basename "$f" .png); L+=("${f_#??_}=$f"); done; }      # pictures named NN_label: the label under each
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
  rig) "$B" -b --disable-autoexec out/model.blend -P mq/rig.py -- "$W" 2>&1 | grep -E '^(RIGGED|FAULTS|HELD)|Error|Traceback|File "' | tee out/rig.log
       grep -q '^RIGGED' out/rig.log || exit 1
       "$B" -b --disable-autoexec out/rig.blend -P mq/weights.py -- "$W" "${2:-}" 2>&1 | grep -E '^WEIGHTS|Error|Traceback'; "$0" poses ;;
  poses) shift; mkdir -p out/rig; rm -f out/rig/pose_*.png
         "$B" -b --disable-autoexec out/rig.blend -P mq/poses.py -- "$W" "$@" 2>&1 | grep -E '^POSE|^JOINT|Error|Traceback|File "'
         if [ $# -lt 2 ]; then sheet out/look_rig.jpg --rows 3 out/rig/pose_*_front.png out/rig/pose_*_q.png out/rig/pose_*_side.png
           sheet out/look_bones.jpg --rows 1 --size 700x700 out/rig/bones_front.png out/rig/bones_side.png out/rig/bones_handL.png
         else sheet out/look_rig_zoom.jpg --rows 2 --size 600x600 out/rig/zoom_*.png && rm -f out/rig/zoom_*.png; fi ;;
  anim) shift; C=; FAST=; DRAFT=; for a in "$@"; do case "$a" in --fast) FAST=--fast;; --draft) DRAFT=1;; *) C=${C:+$C,}$a;; esac; done
        for n in ${C//,/ }; do rm -rf "out/anim/$n"; [ -n "$DRAFT" ] || rm -f "out/vary/$n"/*/shot/{body,cell}_*.png "out/vary/$n"/*/shot/.spec; done      # the frames of the last bake: its sheets are done with them
        if [ -n "$DRAFT" ]; then                                         # body, hands, face, hair; the wide sleeves stiff, nothing checked: to look at with beside and eye
          for n in ${C//,/ }; do { MQ_DRAFT_CLIP=1 "$B" -b --disable-autoexec out/rig.blend -P mq/clip.py -- "$W" "$n" > "out/anim/$n.log" 2>&1; grep -E 'BAKED|NOTE|Error|Traceback|line [0-9]' "out/anim/$n.log"; echo 'a draft' >> "out/anim/$n.log"; } & done; wait; echo 'a draft: look with beside and eye, then bake it with --fast'; exit; fi
        ALL=$(cat clips.py clips/*.py 2>/dev/null | "$0" names); [ -z "$C" ] && C=$(echo $ALL | tr ' ' ,); mkdir -p out/anim
        for n in ${C//,/ }; do rm -rf "out/anim/$n"; while [ "$(jobs -rp | wc -l)" -ge "${MQ_JOBS:-3}" ]; do sleep .2; done; "$0" anim1 "$n" $FAST & done; wait
        { echo '# Animation check'; for n in $ALL; do cat "out/anim/$n.md" 2>/dev/null; done; } > out/anim_report.md
        [ -n "$FAST" ] || "$0" merge
        for n in ${C//,/ }; do grep -HE 'FAIL|note' "out/anim/$n.md" 2>/dev/null | sed 's#^out/anim/##; s#\.md:- #: #'; done; echo 'look at out/look_flicker_CLIP.jpg and out/look_time_CLIP.jpg too: what changes for one frame shows on no other sheet' ;;
  anim1) n=$2; rm -f "out/anim/$n.md" "out/anim/$n.takes.json"; LEND=$(python3 mq/takes.py --lent "$n"); [ -z "$LEND" ] || export MQ_LEND=$LEND MQ_FULL=1; ck() { "$B" -b --disable-autoexec "out/anim/$n.blend" -P mq/anim_check.py -- "$W" "$n" "$@"; }
        for t in 1 2 3 4 5 last; do                                      # cloth is chance: a sleeve with a fault is taken again, at most five times, and the best take kept (takes.py)
          rm -f "out/anim/$n.blend"; "$B" -b --disable-autoexec out/rig.blend -P mq/clip.py -- "$W" "$n" > "out/anim/$n.log" 2>&1; [ -f "out/anim/$n.blend" ] || { grep -E 'Error|Traceback|line [0-9]' "out/anim/$n.log"; exit 1; }
          [ $t = last ] && break; ck --fast > "out/anim/$n.check.log" 2>&1; [ "$(python3 mq/takes.py "$n" $([ $t = 5 ] && echo last))" = again ] || break; done
        grep -E 'BAKED|NOTE' "out/anim/$n.log"
        if [ "${3:-}" = --fast ]; then [ $t != last ] || ck --fast > "out/anim/$n.check.log" 2>&1
        else rm -rf "out/anim/$n"; { [ $t != last ] || ck > "out/anim/$n.check.log" 2>&1; } & for i in 0 1; do ck --draw $i/2 > /dev/null 2>&1 & done; ck --trail > /dev/null 2>&1 & wait; fi
        grep -E 'CHECKED|Error|Traceback|line [0-9]' "out/anim/$n.check.log"; [ "${3:-}" = --fast ] && exit 0; d=out/anim/$n/
        P=$(python3 -c "import glob,sys; n=len(glob.glob('${d}q_*.png')); k=min(12,n); print(' '.join(str(f) for f in sorted({round(1+i*(n-1)/max(1,k-1)) for i in range(k)})))"); L=(); for v in q f s c d e; do for f in $P; do L+=("$f=$d${v}_$(printf %04d "$f").png"); done; done
        sheet "out/look_anim_$n.jpg" --cols "$(echo $P | wc -w | tr -d ' ')" --size 300x300 --bg '#454f5c' "${L[@]}" &
        uv run -q --script mq/slice.py "$d" "out/look_time_$n.jpg" "out/anim/$n.tracks.json" &
        for v in q f s; do ffmpeg -v error -y -framerate 30 -i "$d${v}_%04d.png" -vf format=yuv420p -c:v libx264 -crf 18 "out/anim/${n}_$v.mp4" & done; wait
        ffmpeg -v error -y -framerate 30 -i "${d}c_%04d.png" -framerate 30 -i "${d}d_%04d.png" -filter_complex hstack=2,format=yuv420p -c:v libx264 -crf 18 "out/anim/${n}_close.mp4" &
        ffmpeg -v error -y -i "out/anim/${n}_q.mp4" -i "out/anim/${n}_f.mp4" -i "out/anim/${n}_s.mp4" -filter_complex hstack=3 -c:v libx264 -crf 18 "out/anim/$n.mp4"; wait ;;
  vary) shift; uv run -q --script mq/vary.py "$W" "$@" ;;
  vary1) d=$2 n=$3 a=$d/out/anim/$3                                       # one candidate, in a folder of its own that borrows this workspace's rig, film and motion: one take, then the quick checks
        [ "$4" = draft ] && export MQ_DRAFT_CLIP=1; bb out/rig.blend -P mq/clip.py -- "$d" "$n" > "$a.log"; grep -E 'BAKED|Error|Traceback|line [0-9]' "$a.log"; [ "$4" = draft ] || [ ! -f "$a.blend" ] || MQ_LIGHT=1 bb "$a.blend" -P mq/anim_check.py -- "$d" "$n" --fast > "$a.check.log" ;;
  eyeat) D=$(mktemp -d); bb "$2/out/anim/$3.blend" -P mq/eye.py -- "$2" "$3" "$4" "$5" --out "$D" | grep -E '^EYE|^   ' ;;      # eye, for a candidate
  varyshot) bb "$2" -P mq/varyshot.py -- "$3" | grep -E '^SHOT|Error|line [0-9]' ;;
  names) grep -oE "(Clip|moves\.[a-z_]+)\('[a-zA-Z0-9_]+'" | sed "s/.*('//; s/'//" | awk '!s[$0]++' ;;
  merge) "$B" -b --disable-autoexec out/rig.blend -P mq/clip.py -- "$W" --merge 2>&1 | grep -E 'EXPORTED|NOTE|Error|Traceback|line [0-9]' ;;
  deliver) N=${2:-character}; mkdir -p out/play; rm -f out/play/reel_*.png; "$B" -b --disable-autoexec out/anim.blend -P mq/deliver.py -- "$W" "$N" 2>&1 | grep -E '^(DELIVERED|READBACK)|Error|Traceback|line [0-9]'
       for i in 0 1 2 3 4 5; do "$B" -b --disable-autoexec out/anim.blend -P mq/deliver.py -- "$W" "$N" $i/6 > out/play/reel$i.log 2>&1 & done; wait
       ffmpeg -v error -y -framerate 30 -start_number 1 -i out/play/reel_0_%05d.png -framerate 30 -start_number 1 -i out/play/reel_1_%05d.png -framerate 30 -start_number 1 -i out/play/reel_2_%05d.png -filter_complex hstack=3 -pix_fmt yuv420p -c:v libx264 -crf 17 "out/play/$N.mp4" && rm -f out/play/reel_*.png out/play/reel?.log; ls out/play ;;
  dress) mkdir -p out; "$B" -b --disable-autoexec -P mq/dress.py -- "$W" 2>&1 | grep -E '^DRESS|Error|Traceback|line [0-9]' ;;
  lab) shift; rm -f out/lab/*.png; mkdir -p out/lab; "$B" -b --disable-autoexec out/rig.blend -P mq/lab.py -- "$W" "$@" 2>&1 | grep -E '^LAB|Error|Traceback|line [0-9]'
       L=(); for f in out/lab/[0-9]*.png; do L+=("$(basename "$f" .png)=$f"); done
       sheet out/look_lab.jpg --rows "$(ls out/lab | sed 's/.*_//' | sort -u | wc -l | tr -d ' ')" --size 330x330 --bg '#454f5c' "${L[@]}" ;;
  watch) shift; V=$1; shift; if [ "out/anim/$V.blend" -nt "out/anim/$V.mp4" ]; then n=$V; rm -rf "out/anim/$n"; for i in 0 1 2; do bb "out/anim/$n.blend" -P mq/anim_check.py -- "$W" "$n" --draw $i/3 > /dev/null & done; wait; d=out/anim/$n/      # a fast bake has no video yet
         ffmpeg -v error -y -framerate 30 -i "${d}q_%04d.png" -framerate 30 -i "${d}f_%04d.png" -framerate 30 -i "${d}s_%04d.png" -filter_complex hstack=3,format=yuv420p -c:v libx264 -crf 18 "out/anim/$n.mp4"; ffmpeg -v error -y -framerate 30 -i "${d}c_%04d.png" -framerate 30 -i "${d}d_%04d.png" -filter_complex hstack=2,format=yuv420p -c:v libx264 -crf 18 "out/anim/${n}_close.mp4"; fi
         [ "${1:-}" = close ] && { V=${V}_close; shift; }; bash mq/watch.sh "out/anim/$V.mp4" "$@" ;;
  review-anim) R=$(mktemp -d); cp out/look_anim_*.jpg out/look_trail_*.jpg out/look_flicker_*.jpg out/look_time_*.jpg out/anim/*.mp4 "$R"/ 2>/dev/null; rm -f "$R"/*_[qfs].mp4
         cp mq/REVIEW_ANIM.md "$R/AGENTS.md"; echo '@AGENTS.md' > "$R/CLAUDE.md"; cat clips.py clips/*.py > "$R/clips.txt" 2>/dev/null; cp mq/look.sh mq/fh_look.py mq/sheet.py "$R/"; cp mq/watch.sh "$R/watch"; chmod +x "$R/watch"; fresh out/review_anim.md ;;
  hands) shift; [ -f out/rig.blend ] || { echo 'no rig yet: ./mq.sh rig'; exit 1; }; D=$(mktemp -d); bb out/rig.blend -P mq/hands_sheet.py -- "$W" "$D" "$@" | grep -E '^HANDS|Error|line [0-9]'; pics "$D"; sheet "out/look_$([ "${1:-}" = arm ] && echo arm || echo hands).jpg" --cols 8 --size 260x260 --bg '#cfd6dc' "${L[@]}" ;;
  eye) c=$2; [ -f "out/anim/$c.blend" ] || { echo "./mq.sh eye CLIP FRAME|all [handL | handR | hands | face | a bone] (a baked clip)"; exit 1; }; shift; mkdir -p out/eye; D=$(mktemp -d); bb "out/anim/$c.blend" -P mq/eye.py -- "$W" "$@" --out "$D" | grep -E '^EYE|^   |Error|line [0-9]'
       [ "${2:-}" = all ] || { pics "$D"; sheet "out/look_eye_$c.jpg" --cols 6 --size 420x420 --bg '#cfd6dc' "${L[@]}"; } ;;
  beside) [ $# -ge 3 ] && [ -f "out/anim/$2.blend" ] && [ -f "out/film/$3.fit.npz" ] || { echo './mq.sh beside CLIP FILM [body | face | handL | handR] [N | f,f,f | START-END]   (a baked clip; a film read by ./mq.sh film)'; exit 1; }; shift
       rm -f out/film/beside/*.png; uv run -q --script mq/beside_sheet.py plan "$W" "$@" && bb "out/anim/$1.blend" -P mq/beside.py -- "$W" "$1" out/film/cams.json out/film/beside.json | grep -E 'Error|line [0-9]'; uv run -q --script mq/beside_sheet.py sheet "$W" "$@" ;;
  hand) [ $# -ge 4 ] && [ -f "out/anim/$2.blend" ] && [ -f "out/film/$3.fit.npz" ] || { echo './mq.sh hand CLIP FILM L|R [arm] [N | f,f,f | START-END | video]   (a baked clip; a film read by ./mq.sh film)'; exit 1; }; shift
       rm -f "out/hand/$1_$3"/*.png; N=$(uv run -q --script mq/hand_sheet.py plan "$W" "$@") || exit 1; for i in $(seq 0 $((N - 1))); do bb "out/anim/$1.blend" -P mq/handcam.py -- "out/hand/$1_$3/spec$i.json" | grep -E 'Error|line [0-9]' & done; wait; uv run -q --script mq/hand_sheet.py sheet "$W" "$@" ;;
  film-start) c=${2:-idle}; [ -f "out/anim/$c.blend" ] && ! { grep -q "a draft" "out/anim/$c.log" 2>/dev/null; } || { echo "no clip $c baked with its cloth: ./mq.sh anim $c --fast"; exit 1; }; bb "out/anim/$c.blend" -P mq/still.py -- "$W" "$c" | grep -E '^STILL|Error|line [0-9]'; V="drawbox=x=iw-2:w=2:h=ih:color=0x30363d:t=fill"
       ffmpeg -v error -y -i out/film/view_front.png -i out/film/view_side.png -i out/film/view_face.png -filter_complex "[0]$V[a];[1]$V[b];[a][b][2]hstack=3,format=rgb24" out/film/start.png
       bb "out/anim/$c.blend" -P mq/filmpts.py -- out/film/cams.json "$c" 1 "$W/out/film/pts.npz" 6 | grep -E 'Error|line [0-9]' & bb out/rig.blend -P mq/facemap.py -- "$W" | grep -E 'Error|line [0-9]' & bb out/rig.blend -P mq/facedict.py -- "$W" | grep -E 'Error|line [0-9]' & wait ;;
  film-make) shift; [ $# = 2 ] || { echo './mq.sh film-make NAME "what she does"'; exit 1; }; [ -s out/film/pts.npz ] || "$0" film-start || exit 1; n=$1; O="$W/out/film/$n.mp4"
       H=$(python3 mq/filmsay.py out/film/cams.json); C3="a close-up of her face"; [ -n "$H" ] && C3="a camera closer to her face"      # what she holds, in words
       T="Split screen of three panels. Three synchronized cameras film the same single performance of the same one girl at the same instant: the left panel is the camera in front of her, the middle panel is the camera at her side, the right panel is $C3. Every movement and every change of her face happens in all three panels at exactly the same moment; they are three views of one action, not three girls. Her face is very expressive, as in hand drawn anime: the eyebrows, eyelids and mouth act clearly; an open mouth has a clean outline, a white strip of teeth and a pink tongue. Flat cel-shaded anime 3D model, clean outlines, plain grey background, the cameras are locked and never move.$H $2 Then she stands again exactly as she began. Smooth, high quality game animation, natural timing, clear poses."
       [ -n "$MQ_VIDEO" ] || { echo "No MQ_VIDEO is set (agent.env; docs/models.md). Make the film yourself with an image-to-video model that takes a first and a last frame, both out/film/start.png, 1600x896, 5 seconds, this text:"; echo "  $T"; echo "then ./mq.sh film $n FILE"; exit 1; }
       [ -f "$O" ] && mv "$O" "${O%.mp4}_before.mp4"; C=${MQ_VIDEO//\{image\}/$W/out/film/start.png}; C=${C//\{last\}/$W/out/film/start.png}; C=${C//\{out\}/$O}; A=(); for a in $C; do A+=("${a//\{prompt\}/$T}"); done; "${A[@]}" && "$0" film "$n" ;;
  film-still) [ -f out/model.blend ] || { echo 'build her first'; exit 1; }; mkdir -p out/drawn; bb out/model.blend -P mq/still.py -- "$W" built drawn | grep -E 'Error|line [0-9]'; V="drawbox=x=iw-2:w=2:h=ih:color=0x30363d:t=fill"
       ffmpeg -v error -y -i out/drawn/view_front.png -i out/drawn/view_side.png -i out/drawn/view_face.png -filter_complex "[0]$V[a];[1]$V[b];[a][b][2]hstack=3,format=rgb24" out/drawn/built.png ;;
  film-look) "$0" film-still || exit 1; L='Split screen of three panels: three synchronized cameras film the same single performance of the same one girl, from the front, from the side and close to. Flat cel-shaded anime 3D model, clean outlines, plain grey background, the cameras are locked and never move.'
       H="$L She lifts both hands to the sides of her face, palms to the viewer, fingers spread wide; she turns them over to show their backs, closes both to fists, opens them again and lowers them. Then she stands again exactly as she began."; B="$L She stretches both arms straight up over her head as high as they go, then takes one wide step to the side, bends her knees deeply and leans forward with her hands on her knees, and comes back up. Then she stands again exactly as she began."; A=()
       for n in hands limbs; do O=$W/out/drawn/$n.mp4; [ $n = hands ] && T=$H || T=$B; if [ -n "${2:-}" ] && [ -f "$2/$n.mp4" ]; then cp "$2/$n.mp4" "$O"; fi
         if [ ! "$O" -nt out/model.blend ]; then [ -n "${MQ_VIDEO:-}" ] || { echo "No MQ_VIDEO is set. Make the film yourself (first and last frame out/drawn/built.png, 1600x896, 5 seconds), save both as DIR/hands.mp4 and DIR/limbs.mp4, then ./mq.sh film-look DIR:"; echo "  hands: $H"; echo "  limbs: $B"; exit 1; }
           C=${MQ_VIDEO//\{image\}/$W/out/drawn/built.png}; C=${C//\{last\}/$W/out/drawn/built.png}; C=${C//\{out\}/$O}; Q=(); for a in $C; do Q+=("${a//\{prompt\}/$T}"); done; "${Q[@]}" || exit 1; fi; A+=("$n=$O"); done
       uv run -q --script mq/film_look.py out/drawn/cams.json out/look_drawn.jpg "${A[@]}" && echo 'the first cell is yours, the rest is how it was drawn: CRAFT.md "Let somebody else draw her"' ;;
  film) n=${2:-}; [ -n "$n" ] || { echo './mq.sh film NAME [FILE]'; exit 1; }; [ -s out/film/pts.npz ] || "$0" film-start || exit 1; F=out/film/$n.mp4; [ -z "${3:-}" ] || cp "$3" "$F"; [ -s "$F" ] || { echo "no film $F"; exit 1; }
       for v in front side face; do X=$(python3 -c "import json,sys; print(','.join(str(x) for v in json.load(open('out/film/cams.json'))['views'] if v['name']==sys.argv[1] for x in v['box']))" $v); T=out/film/$n.$v.trk.npz; [ "$T" -nt "$F" ] && continue
         if [ -n "${MQ_TRACK:-}" ]; then C=${MQ_TRACK//\{film\}/$W/$F}; C=${C//\{out\}/$W/$T}; C=${C//\{box\}/$X}; $C; else uv run -q --script mq/track.py "$F" "$T" "$X"; fi 2>&1 | grep -E 'TRACK|frames|NOTE|Error|failed'; done; "$0" film-read "$n" ;;
  film-read) n=$2 F=out/film/$2.mp4; D=$(mktemp -d)                         # the film is there and its points are followed: back onto her
       uv run -q --script mq/filmfit.py "$F" out/film/pts.npz "out/film/$n.fit.npz" front="out/film/$n.front.trk.npz" side="out/film/$n.side.trk.npz" face="out/film/$n.face.trk.npz" | grep -E 'pts|patches|stuck|disagree|Error' | tee "out/film/$n.fit.log"; [ -s "out/film/$n.fit.npz" ] || exit 1
       uv run -q --script mq/filmcloth.py "$W" "$n" | tee "out/film/$n.cloth.log" & uv run -q --script mq/faceread.py "$W" "$n" | tee "out/film/$n.face.log"; wait; bb out/rig.blend -P mq/filmclip.py -- "$W" "out/film/$n.fit.npz" "$n" | grep -E '^FILMCLIP|Error|line [0-9]'; mkdir -p motion
       MQ_FILM=1 bb out/film/"$n".blend -P mq/motion_ref.py -- "out/film/$n.blend" "$n" "$D" > "$D/log" 2>&1; G=$(ls "$D"/*.clip.gz | head -1); cp "$G" "motion/$n.clip.gz" && bb "out/film/$n.blend" -P mq/keep.py -- "$W" "$n" "$W/motion/$n.clip.gz" | grep -E '^KEPT|Error|line [0-9]'
       [ -f "clips/$n.py" ] || { mkdir -p clips; printf "c = moves.play('%s', '%s')      # the film, on her: body, arms, feet, face. Yours: the fingers (moves.shape), what she touches, whatever ./mq.sh beside shows\n" "$n" "$n" > "clips/$n.py"; }
       rm -f "out/film/$n.blend"; uv run -q --script mq/sheet_film.py "$F" "out/look_film_$n.jpg"; echo "clips/$n.py. Next: ./mq.sh anim $n --fast; ./mq.sh beside $n $n; then beside ... handL, handR, face" ;;
  journal) shift; if [ "${1:-}" = restore ]; then shift; python3 mq/journal.py restore "$W" "$@"; else python3 mq/journal.py list "$W" "$@"; fi ;;
  study) shift; uv run -q --script mq/study.py "$@" ;;
  look) shift; bash mq/look.sh "$@" ;;
  zoom|probe|column|outline) uv run -q --script mq/ref.py "$@" ;;
  *) sed -n '2p' "$0"; sed -n '6,10p' mq/ref.py ;;
esac
exit
}
