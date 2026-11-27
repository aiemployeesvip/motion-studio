#!/usr/bin/env bash
# Keeps a SplatKit World job going until it's done: if ComfyUI dies or the job errors, restart ComfyUI and resume.
# After a crash it retries with a smaller composite (less RAM). Survives the terminal/session closing (run with setsid).
JOB="$1"; AI="$(cd "$(dirname "$0")" && pwd)"; L="$HOME/.local/share/ai-staff/logs/world-watchdog.log"
URL=http://127.0.0.1:8188/splatkit/world
tries=0
say(){ echo "$(date '+%F %T') $*" >> "$L"; }
token(){ curl -s "$URL/" | grep -o 'const TOKEN = "[^"]*"' | cut -d'"' -f2; }
status(){ curl -s -m 10 "$URL/api/jobs/$JOB" | python3 -c "import json,sys; print(json.load(sys.stdin).get('status',''))" 2>/dev/null; }
say "watching job $JOB"
while true; do
  if ! curl -sf -m 10 http://127.0.0.1:8188/system_stats >/dev/null; then
    tries=$((tries+1)); [ $tries -gt 6 ] && { say "gave up after $tries restarts"; exit 1; }
    [ $tries -ge 2 ] && export MOTION_STUDIO_COMPOSITE_WIDTH=2048     # crashed before: use less RAM
    say "ComfyUI down -> restart #$tries (composite ${MOTION_STUDIO_COMPOSITE_WIDTH:-4096})"
    "$AI/start_comfy.sh" >> "$L" 2>&1; sleep 15
    T=$(token); curl -s -X POST -H "X-SplatKit-Token: $T" -H 'Content-Type: application/json' -d '{}' "$URL/api/jobs/$JOB/resume" >> "$L"; echo >> "$L"
    continue
  fi
  s=$(status)
  case "$s" in
    done) say "WORLD DONE"; exit 0 ;;
    error|cancelled)
      tries=$((tries+1)); [ $tries -gt 6 ] && { say "gave up after $tries tries"; exit 1; }
      say "job $s -> restart ComfyUI with less RAM and resume (#$tries)"
      P=$(ss -ltnp | grep ':8188' | grep -o 'pid=[0-9]*' | cut -d= -f2); [ -n "$P" ] && kill $P; sleep 8
      export MOTION_STUDIO_COMPOSITE_WIDTH=2048
      "$AI/start_comfy.sh" >> "$L" 2>&1; sleep 15
      T=$(token); curl -s -X POST -H "X-SplatKit-Token: $T" -H 'Content-Type: application/json' -d '{}' "$URL/api/jobs/$JOB/resume" >> "$L"; echo >> "$L" ;;
  esac
  sleep 30
done
