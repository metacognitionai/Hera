# Model servers

A learned model behind a tool runs in its own process and its own Python environment, on the
GPU worker beside the simulators. The simulator side (`hera_eval/models/`) is a thin client.

```
servers/
  server.sh                      start | stop | status | setup | run  MODEL [PORT]
  manipulation/<model>/          serve.py, setup.sh, download.sh       (OpenPI websocket protocol)
  navigation/<model>/            serve.py, setup.sh, download.sh       (HTTP, JSON)
```

| Model | Folder | Checkpoint | Code it is served with | Port |
|---|---|---|---|---|
| pi0.5 | `manipulation/pi05` | `pi05_droid` (gs://openpi-assets/checkpoints/pi05_droid) | openpi at `215abfb` | 8000 |
| GR00T N1.7 | `manipulation/gr00t` | `nvidia/GR00T-N1.7-DROID`, backbone `nvidia/Cosmos-Reason2-2B` | Isaac-GR00T at `3b49067` | 8000 |
| Cosmos3-Edge | `manipulation/cosmos3` | `Cosmos3-Edge-Policy-DROID` | cosmos-framework at `50e8834` (its own `action_policy_server_robolab`) | 8000 |
| NavGPT-3 (8B) | `navigation/navgpt3` | `Metacognition-AI/NavGPT3-8B` | the NavGPT-3 code (`HERA_NAVGPT3_SOURCE`) | 18080 |
| Uni-NaVid | `navigation/uninavid` | `Jzzhang/Uni-NaVid` at `0437222` | the released code | 18081 |
| OmniNav | `navigation/omninav` | `chongchongjj/OmniNav_Flow` (ModelScope) | amap-cvlab/OmniNav at `e8b4859` | 18082 |
| StreamVLN | `navigation/streamvln` | `mengwei0427/StreamVLN_Video_qwen_1_5_r2r_rxr_envdrop_scalevln` at `1a96b9d` | the released code | 18083 |
| NaVid | `navigation/navid` | `Jzzhang/NaVid` at `1f96dbd` | jzhzhang/NaVid-VLN-CE | 18085 |

Every model is used with its released checkpoint, without fine-tuning, and is given the camera
views and inputs that checkpoint was trained with. The simulator-side file of each model
(`hera_eval/models/<kind>/<model>.py`) states where each of those choices comes from in the
released code.

## Use

```sh
# once: fetch a checkpoint into $HERA_MODELS (default: ./models)
export HERA_MODELS=/path/to/models
bash servers/navigation/omninav/download.sh

# build the model's isolated Python environment in $HERA_CACHE, then start the server
bash servers/server.sh setup omninav
bash servers/server.sh start omninav
bash servers/server.sh status omninav
bash servers/server.sh stop omninav
```

The simulator finds a server through `HERA_MANIPULATOR_URL` (default `ws://127.0.0.1:8000`) or
`HERA_NAVIGATOR_URL` (default: the model's port on `127.0.0.1`), enabled with `HERA_MANIPULATOR=<model>`
or `HERA_NAVIGATOR=<model>`.

The scripts resolve relative paths from the directory where you invoke them.

- `HERA_MODELS` sets the checkpoint directory and defaults to `./models`.
- `HERA_CACHE` sets the server environment directory. It defaults to the `hera-servers` subdirectory
  of `$XDG_CACHE_HOME` or, if unset, `~/.cache`.
- `HERA_VENV_PYTHON` selects the Python executable for creating the NavGPT-3 and OmniNav
  environments. It defaults to `python3`.
- `HERA_NAVGPT3_SOURCE` points to the NavGPT-3 checkout.
- `HERA_JAX_FRACTION` sets the pi0.5 server's GPU memory share and defaults to `0.45`.

`download.sh` scripts fetch public files without credentials, except GR00T's backbone, which is
gated: its script reads a Hugging Face token from `~/.hera-hf-token` and writes it nowhere.
