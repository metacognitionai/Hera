#!/bin/bash
# sim_slot runs a command in one of two locked Isaac Sim slots.
# A blocking queue lock gives waiting jobs a turn in roughly the order they arrive.
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
PIPE=$REPO/outputs/pipeline
LOCKS=$PIPE/locks
mkdir -p "$LOCKS" "$PIPE/logs" "$REPO/outputs/sim_runtime"

sim_slot() {
  local q s n rc
  exec {q}>"$LOCKS/sim.queue"; flock "$q"
  while true; do
    for n in 0 1; do
      if [ "$n" = 0 ]; then exec {s}>"$REPO/outputs/sim_runtime/isaac.lock"; else exec {s}>"$REPO/outputs/sim_runtime/isaac.lock.1"; fi
      if flock -n "$s"; then
        flock -u "$q"; exec {q}>&-
        (
          cd "$REPO" || exit 1
          if [ "$n" = 0 ]; then unset HERA_SIM_SLOT; else export HERA_SIM_SLOT=1; fi
          if command -v choom >/dev/null 2>&1; then
            choom -n 700 -- "$@"
          else
            "$@"
          fi
        )
        rc=$?
        flock -u "$s"; exec {s}>&-
        return $rc
      fi
      exec {s}>&-
    done
    sleep 3
  done
}

result() {   # result CASE SCENE STAGE ok|FAIL SECONDS DETAIL -> outputs/pipeline/results.tsv
  printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\n" "$(date +%F_%T)" "$1" "$2" "$3" "$4" "$5" "$6" >> "$PIPE/results.tsv"
}
