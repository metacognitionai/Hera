#!/bin/bash
# server.sh start|stop|status|setup|run MODEL [PORT] : (a GPU worker) one model server on 127.0.0.1:PORT.
#
# MODEL                         default port   environment built by
#   pi05 | gr00t | cosmos3      8000           manipulation/<model>/setup.sh
#   navgpt3                     18080          navigation/navgpt3/setup.sh
#   uninavid                    18081          navigation/uninavid/setup.sh
#   omninav                     18082          navigation/omninav/setup.sh
#   streamvln                   18083          navigation/streamvln/setup.sh
#   navid                       18085          navigation/navid/setup.sh
#
# `setup` builds the model's environment on the worker's local disk (CPU and disk only). `start` runs the
# server in the background and logs to $HERA_RUNS/logs/server-MODEL-<host>.log; `run` keeps it in the
# foreground; `status` says whether the port is open and how much GPU memory is in use.
#
# The simulator reaches a server through HERA_MANIPULATOR_URL (ws://127.0.0.1:8000) or HERA_NAVIGATOR_URL
# (http://127.0.0.1:<port>). Checkpoints are read from $HERA_MODELS (see README.md for what goes there).
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/paths.sh" || exit 1
case $HERE in */staged/servers) HERA_RUNS=${HERE%/staged/servers} ;; esac
R=${HERA_RUNS:-./runs}
M=$HERA_MODELS
C=$HERA_CACHE
NAVGPT3_SOURCE=${HERA_NAVGPT3_SOURCE:-$M/NavGPT-3}      # a checkout of the NavGPT-3 code
DO=${1:-}; MODEL=${2:-}
case $MODEL in
  pi05)      PORT=${3:-8000};  KIND=manipulation; ENVDIR=$C/vla;         PROGRAM=$HERE/manipulation/pi05/serve.py ;;
  gr00t)     PORT=${3:-8000};  KIND=manipulation; ENVDIR=$C/groot;       PROGRAM=$HERE/manipulation/gr00t/serve.py ;;
  cosmos3)   PORT=${3:-8000};  KIND=manipulation; ENVDIR=$C/cosmos;      PROGRAM=action_policy_server_robolab ;;
  navgpt3)   PORT=${3:-18080}; KIND=navigation;   ENVDIR=$C/navgpt3-env; PROGRAM=$HERE/navigation/navgpt3/serve.py ;;
  uninavid)  PORT=${3:-18081}; KIND=navigation;   ENVDIR=$C/uninavid;    PROGRAM=$HERE/navigation/uninavid/serve.py ;;
  omninav)   PORT=${3:-18082}; KIND=navigation;   ENVDIR=$C/omninav;     PROGRAM=$HERE/navigation/omninav/serve.py ;;
  streamvln) PORT=${3:-18083}; KIND=navigation;   ENVDIR=$C/streamvln;   PROGRAM=$HERE/navigation/streamvln/serve.py ;;
  navid)     PORT=${3:-18085}; KIND=navigation;   ENVDIR=$C/navid;       PROGRAM=$HERE/navigation/navid/serve.py ;;
  *) echo "server.sh start|stop|status|setup|run pi05|gr00t|cosmos3|navgpt3|uninavid|omninav|streamvln|navid [PORT]"; exit 2 ;;
esac
SETUP=$HERE/$KIND/$MODEL/setup.sh
LOG=$R/logs/server-$MODEL-$(hostname).log; mkdir -p "$R/logs"
pids() { ps -eo pid,args | grep -F -- "$PROGRAM" | grep -v -e grep -e server.sh | awk '{print $1}'; }
serve() {
  case $MODEL in
  pi05)       # OpenPI at 215abfb, the pi05_droid checkpoint
    L=$C/vla; cd "$L/openpi" || exit 1
    export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=${HERA_JAX_FRACTION:-0.45}
    export OPENPI_DATA_HOME=$L/openpi-data JAX_COMPILATION_CACHE_DIR=$L/cache/jax CUDA_VISIBLE_DEVICES=0
    exec "$L/pi05/bin/python" "$PROGRAM" --checkpoint "$M/pi05_droid/6f93a067aecc4cd4/checkpoint" \
      --revision 215abfb217dbac7d5f1273282331b9b1866c0479 --port "$PORT" ;;
  gr00t)      # Isaac-GR00T at 3b49067, the GR00T-N1.7-DROID checkpoint
    L=$C/groot; cd "$L/Isaac-GR00T" || exit 1
    mkdir -p nvidia && ln -sfn "$M/Cosmos-Reason2-2B/hub/models--nvidia--Cosmos-Reason2-2B/snapshots/9ce19a195e423419c349abfc86fd07178b230561" nvidia/Cosmos-Reason2-2B
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_CACHE=$M/Cosmos-Reason2-2B/hub HF_HOME=$L/cache/hf CUDA_VISIBLE_DEVICES=0
    exec "$L/env/bin/python" "$PROGRAM" --checkpoint "$M/GR00T-N1.7-DROID/113eb584e6b4a0c3214483c53bce132cd0ddf5e7" \
      --revision 3b49067943eb1ab2eb2203b93d461c4390c78da3 --port "$PORT" ;;
  cosmos3)    # cosmos-framework's own policy server, the Cosmos3-Edge-Policy-DROID checkpoint
    L=$C/cosmos; cd "$L/cosmos-framework" || exit 1
    unset PYTHONPATH
    export PATH=$L/tools/uv/bin:$L/env/bin:$PATH CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1
    export UV_OFFLINE=1 UV_CACHE_DIR=$L/cache/uv UV_PYTHON_INSTALL_DIR=$L/python IMAGINAIRE_HF_CLI_ENVIRONMENT=$L/env-hf
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 COSMOS_TRAINING=0 OMP_NUM_THREADS=4 EVAL_VERBOSE=1
    export XDG_CACHE_HOME=$L/cache HF_HOME=$L/cache/hf HF_HUB_CACHE=$L/cache/hf/hub TORCH_HOME=$L/cache/torch
    mkdir -p "$L/server-output"
    exec "$L/env/bin/python" -m cosmos_framework.scripts.action_policy_server_robolab \
      --checkpoint-path "$M/Cosmos3-Edge-Policy-DROID/0110e64ca982589f1a3d856cbdd7d465dccb79bc" \
      --host 127.0.0.1 --port "$PORT" --format-prompt-as-json True --guidance-interval 960 1001 --output-dir "$L/server-output" ;;
  navgpt3)
    exec "$ENVDIR/bin/python" "$PROGRAM" --source "$NAVGPT3_SOURCE" --precision bf16 --port "$PORT" ;;
  uninavid|omninav|streamvln|navid)
    cd "$ENVDIR" || exit 1
    # StreamVLN keeps about 0.6 GB per dialogue (four fit on a 23 GB card).
    if [ "$MODEL" = streamvln ]; then set -- --legs "${HERA_STREAMVLN_LEGS:-4}"; fi
    exec env/bin/python "$PROGRAM" --port "$PORT" "$@" ;;
  esac
}
case $DO in
  start)
    [ -d "$ENVDIR" ] || { echo "$(hostname): no environment for $MODEL here ($ENVDIR): run '$0 setup $MODEL' first"; exit 1; }
    [ -z "$(pids)" ] || { echo "$(hostname): $MODEL server already running"; exit 0; }
    ( serve ) > "$LOG" 2>&1 < /dev/null &
    disown; echo "$(hostname): $MODEL server starting on port $PORT, log $LOG" ;;
  run) serve ;;
  stop)
    for p in $(pids); do kill $p; done; sleep 3; for p in $(pids); do kill -9 $p; done; sleep 2
    echo "$(hostname): $MODEL stopped; GPU $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)" ;;
  status)
    up=no; (exec 3<>/dev/tcp/127.0.0.1/$PORT) 2>/dev/null && up=yes
    echo "$(hostname): $MODEL process $(pids | tr '\n' ' '), port $PORT open: $up, GPU $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)" ;;
  setup)
    nice -n 10 bash "$SETUP" > "$R/logs/setup-$MODEL-$(hostname).log" 2>&1; echo "$(hostname): setup $MODEL exit $?" ;;
  *) echo "server.sh start|stop|status|setup|run MODEL [PORT]"; exit 2 ;;
esac
