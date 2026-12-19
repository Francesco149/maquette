#!/usr/bin/env bash
# run_agent.sh PROMPT   $MQ_AGENT on PROMPT in the current folder: its answer in result.md, its progress in run.log, .end when it is done.
# Freehand stops a headless run after 1000 turns; a long model needs more, so the same session is continued, at most five times.
$MQ_AGENT "$1" > result.md 2> run.log
case "$MQ_AGENT" in freehand*|*/freehand*)
  for i in 1 2 3 4 5; do
    grep -q 'max_turns=' result.md || break
    echo "== turn cap reached, continuing ($i)" >> run.log; cp result.md "result.$i.md"; O=${MQ_AGENT#* }
    ${MQ_AGENT%% *} -c $O 'You stopped at the turn limit. Continue the same task from where you were, by AGENTS.md.' > result.md 2>> run.log
  done ;;
esac
date +%s > .end
