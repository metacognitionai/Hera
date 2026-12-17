# HERA evaluation with Magic Grasp

[Source on GitHub](https://github.com/metacognitionai/Hera) · [Baked scenes](https://huggingface.co/datasets/Metacognition-AI/hera-scenes) · [Reproduction guide](docs/REPRODUCING.md)

HERA (Household Event-Driven Reasoning and Action) tests how an agent handles changing
requests in a simulated home. The agent controls a robot through [ten tools](docs/INTERFACE.md).
People can move, change their requests or react while the robot is acting. The scorer checks the
result and the actions that led to it against each scenario's goals, constraints and events.

## Install and browse episodes

Use Python 3.12 or later. From the release root, install the command in a virtual environment.
Keep the source tree in place so the command can find the simulator and scene files.

```sh
python -m pip install -e .
hera-eval --help
hera-eval splits
hera-eval list --split magic
hera-eval list --split all --json
```

You can also run `python -m hera_eval` from the release root without installing the command.
Listing episodes, checking the lock and previewing commands with `--dry-run` require no GPU.

Magic Grasp uses assisted actions in 80 episodes across 53 layouts. Each of the
[40 scenarios](docs/SCENARIOS.md) runs in two homes. The split names `magic`, `magic80`
and `all` select the full set. The runtime mode is `magic`.

Each episode has an ID like `E08_thick_book@kujiale_0075`. Both commands also accept a path
like `simulator/scenes/kujiale_0075/episodes/E08_thick_book.json`. For a separate scene pack,
point `--scenes-dir` at the directory containing `<scene>/episodes/<case>.json`.
An explicit directory takes precedence over `HERA_MAGIC_SCENES_DIR` and `HERA_SCENES_DIR`.

## Check the references offline

The [paired trajectories](reference_trajectories/README.md) include tool observations,
authored steps, measured paths and official scores. No scene download is needed here.

```sh
hera-eval lock verify
python3 -B -m hera_eval.scoring.paper_metrics reference_trajectories
python3 -B -m hera_eval.scoring.checkpoint_counts reference_trajectories
hera-eval export-viewer outputs/viewer reference_trajectories
```

Open `outputs/viewer/index.html` in a browser to explore the runs.

## Replay a reference

For a live episode, use a Linux machine with a compatible GPU, Isaac Sim 6.0.1 and the HERA
binary assets. Install `tar` and `zstd` and download the assets for the example below.
The default location is `data/assets`. Set `HERA_ASSET_ROOT` to use another directory.

```sh
hera-eval download-assets --episode E08_thick_book@kujiale_0075
hera-eval download-assets --verify
```

Use `hera-eval download-assets --all` for the complete benchmark. Scripted replay
defaults to sighted registration with known fixtures. Agent evaluation starts blind.

The launcher uses `HERA_PYTHON` if set to an Isaac Sim Python executable, then
`HERA_CONDA_ENV` if set to a Conda environment name. If both are unset, activate your
Isaac Sim environment first so the launcher finds its `python3` or `python` on `PATH`.
The first launch can take several minutes while shaders compile.

```sh
episode=E08_thick_book@kujiale_0075
hera-eval replay "$episode" --out "runs/reference/$episode" --dry-run
hera-eval replay "$episode" --out "runs/reference/$episode"
```

The first command shows the resolved paths and command line. The second runs the scripted
solution through the same tools as an agent and scores the resulting log. Check `sim.log`
for startup problems and `score/episode_metrics.jsonl` for the verdict. Use `--no-score`
to defer scoring or `--launch-sim` to force a fresh simulator launch from an Isaac session.

## Run an agent

Start the episode server in one terminal. Use a fresh output folder for each episode.

```sh
hera-eval serve E08_thick_book@kujiale_0075 --port 19010 --delivery steer \
  --out runs/agent/E08_thick_book@kujiale_0075
```

When `sim.log` contains `[serve] listening on 19010`, run the driver in a second terminal
from the same directory. Install and sign in to the selected harness first. Set `MODEL`
to a model ID that your harness offers.

```sh
hera-eval run-agent --harness codex --model "$MODEL" --port 19010 --delivery steer \
  --out runs/agent/E08_thick_book@kujiale_0075
```

The driver connects to localhost and starts the harness. Both commands must use the same
delivery mode. With `steer`, new speech is submitted during the current turn. With `queue`,
it starts the next turn. See the [agent driver guide](docs/AGENT_DRIVER.md) for Codex,
Claude Code and Antigravity options.

## Score and compare runs

After the server exits, score the episode using the `runs.json` it wrote. A reference replay
already performs this step by default. The report command reads existing scores, so you
can compare runs without launching any simulator or model.

Keep `runs.json` and `case_log.jsonl` together when moving a run. Bundled episode paths
are relative to `simulator/`. For an external scene pack, the CLI saves a copy of the
episode under `scenes/` in the run directory, which the scorer checks first.

```sh
out=runs/agent/E08_thick_book@kujiale_0075
hera-eval score --runs "$out/runs.json" --out "$out/score"
hera-eval report runs/agent runs/reference --out reports/comparison
```

Use one `<case>@<scene>` folder per episode under each run. The [report](docs/REPORTING.md)
includes coverage, success rate, goal completion, process compliance, event response and
path efficiency. Open `tables.md` for an overview or use `numbers.json` and the CSV tables
for analysis. Unscored episodes appear as missing.

## Optional learned models

The clients in `hera_eval/models/` can delegate individual skills to model servers in
`servers/`. Each server runs in its own environment and needs its model checkpoint.
Review the model's setup and download scripts for dependencies and local paths before use.

| Task | Setting for the simulator process | Server endpoint override |
|---|---|---|
| Vision-language-action (VLA) manipulation | `HERA_MANIPULATOR=pi05`, `gr00t` or `cosmos3` | `HERA_MANIPULATOR_URL` |
| Vision-language navigation (VLN) | `HERA_NAVIGATOR=navgpt3`, `uninavid`, `omninav`, `navid` or `streamvln` | `HERA_NAVIGATOR_URL` |

With a model environment and weights in place, run e.g. `bash servers/server.sh run pi05`
in a separate terminal, then set `HERA_MANIPULATOR=pi05` on the `serve` or `replay` command.
This selects the model for `pick`. See [the interface](docs/INTERFACE.md) for other skills,
direct control and model inputs, or [the extension guide](docs/EXTENDING.md) to add a model.

## Release contents and verification

```text
reference_trajectories/  Paired logs, score evidence and checksums
docs/           Interface, scenarios, agent driver, reporting and extension guides
hera_eval/      CLI, episode service, agent harnesses, model clients and reporting
servers/        Optional manipulation and navigation model servers
simulator/      Isaac runtime, episode definitions and official scorer
LOCK.json       Content hashes and benchmark episode list
LICENSE         MIT license
pyproject.toml  Package metadata and command registration
```

Run `hera-eval lock verify` before comparing results. Only freeze a new lock when
defining a new benchmark revision.

## Roadmap / TODO

- [x] Release Magic-Grasp evaluation harness, official scorer, paired reference trajectories, and offline HTML trajectory viewer (80 episodes across 53 household layouts)
- [x] Release self-contained baked OpenUSD scenes and one-command downloader ([`Metacognition-AI/hera-scenes`](https://huggingface.co/datasets/Metacognition-AI/hera-scenes))
- [ ] Release full physical manipulation mode (`--mode physical`) and physics-refined scene update through the same `hera-eval` workflow and `Metacognition-AI/hera-scenes` dataset
- [ ] Release paper preprint on arXiv

## License and attribution

HERA code is distributed under the [MIT License](LICENSE). The modified home scenes
are adapted from VLNVerse by the HERA Benchmark Authors and distributed under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Credit the
VLNVerse creators and the HERA modifications when redistributing those scenes.
See the [scene dataset](https://huggingface.co/datasets/Metacognition-AI/hera-scenes)
for asset details.

## Citation

If you use HERA in your research, please cite our paper (preprint forthcoming):

> **HERA: Benchmarking Household Event-Driven Reasoning and Action for Mobile Manipulation**

```bibtex
@misc{hera2026benchmark,
  title  = {HERA: Benchmarking Household Event-Driven Reasoning and Action for Mobile Manipulation},
  author = {HERA Benchmark Team},
  year   = {2026},
  url    = {https://hera-benchmark.github.io/},
  note   = {Preprint forthcoming}
}
```
