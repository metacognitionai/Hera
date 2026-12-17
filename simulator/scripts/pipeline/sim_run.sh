#!/bin/bash
# sim_run.sh <log> <test-or-script> [args...]: an Isaac Sim run through scripts/run_sim_check.py in a sim slot.
#   bash scripts/pipeline/sim_run.sh outputs/pipeline/logs/x.log ../hera_eval/reference/replay.py scenes/kujiale_0058/episodes/E01_cold_soup.json --out outputs/replay_check
if (( $# < 2 )); then
  echo "Usage: $0 <log> <script> [args...]" >&2
  exit 2
fi
source "$(dirname "$0")/slots.sh" || exit 1

# sim_slot changes to the simulator directory. Resolve caller paths first, but
# keep simulator-relative script and episode names when absent from the caller.
LOG=$(realpath -m -- "$1") || exit 1
shift
mkdir -p "$(dirname "$LOG")" || exit 1
args=("$@")
if [[ $1 != /* && -f $1 ]]; then
  args[0]=$(realpath -- "$1") || exit 1
fi
if [[ ${2:-} == *.json && $2 != /* && -f $2 ]]; then
  args[1]=$(realpath -- "$2") || exit 1
fi
for ((i = 1; i < ${#args[@]}; i++)); do
  case ${args[i]} in
    --) break ;;
    --out) ((++i)); prefix=""; out=${args[i]:-} ;;
    --out=*) prefix=--out=; out=${args[i]#--out=} ;;
    *) continue ;;
  esac
  if [[ -z $out || ( -z $prefix && $out == --* ) ]]; then
    echo "[sim_run] --out requires a directory" >&2
    exit 2
  fi
  if [[ $out != /* ]]; then
    args[i]="$prefix$(realpath -m -- "$out")" || exit 1
  fi
done

if [ -n "${HERA_PYTHON:-}" ]; then
  SIM_PY=("$HERA_PYTHON" -B)
  # Preserve a virtual environment's Python symlink when given a relative path.
  if [[ $HERA_PYTHON == */* && $HERA_PYTHON != /* ]]; then SIM_PY[0]=$PWD/$HERA_PYTHON; fi
elif [ -n "${HERA_CONDA_ENV:-}" ]; then
  SIM_PY=(conda run --no-capture-output -n "$HERA_CONDA_ENV" python -B)
elif command -v python3 >/dev/null 2>&1; then
  SIM_PY=(python3 -B)
else
  SIM_PY=(python -B)
fi
STATUS=$(mktemp "$PIPE/sim-exit.XXXXXX") || exit 1
sim_slot env HERA_SIM_EXIT_STATUS_PATH="$STATUS" timeout --kill-after=30 "${HERA_SIM_TIMEOUT_S:-5400}" "${SIM_PY[@]}" scripts/run_sim_check.py "${args[@]}" > "$LOG" 2>&1
RC=$?
if [ "$RC" -eq 0 ]; then
  if read -r RECORDED_RC < "$STATUS" && [[ "$RECORDED_RC" =~ ^[0-9]+$ ]]; then
    RC=$RECORDED_RC
  else
    echo '[sim_run] No script completion status: refusing to count the simulator shutdown as success.' >> "$LOG"
    RC=1
  fi
fi
rm -f "$STATUS" "$STATUS.tmp"
exit "$RC"
