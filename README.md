<div align="center">

<h1>HERA: Benchmarking Household Event-Driven Reasoning and Action for Mobile Manipulation</h1>

<div>
    <a href='https://github.com/metacognitionai/Hera' target='_blank'><img alt="HERA" src="https://img.shields.io/badge/HERA-v1.0-blue"></a>
    <a href='https://hera-benchmark.github.io/' target='_blank'><img alt="Project Page" src="https://img.shields.io/badge/Project-Page-green"></a>
    <a href='https://hera-benchmark.github.io/leaderboard.html' target='_blank'><img alt="Leaderboard" src="https://img.shields.io/badge/HERA-Leaderboard-orange"></a>
    <a href='https://hera-benchmark.github.io/' target='_blank'><img alt="Paper Forthcoming" src="https://img.shields.io/badge/Paper-Forthcoming-red"></a>
    <a href='https://huggingface.co/datasets/Metacognition-AI/hera-scenes' target='_blank'><img alt="Hugging Face Scenes" src="https://img.shields.io/badge/Hugging_Face-Scenes_%26_Assets-FFD21E"></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT"></a>
    <a href="https://developer.nvidia.com/isaac/sim"><img alt="Isaac Sim 6.0.1" src="https://img.shields.io/badge/Isaac_Sim-6.0.1-76B900"></a>
    <a href="https://developers.openai.com/codex"><img alt="OpenAI Codex" src="https://img.shields.io/badge/OpenAI-Codex-412991"></a>
    <a href="https://docs.anthropic.com/en/docs/claude-code"><img alt="Claude Code" src="https://img.shields.io/badge/Anthropic-Claude_Code-D97757"></a>
    <a href="https://antigravity.google/docs/getting-started"><img alt="Google Antigravity" src="https://img.shields.io/badge/Google-Antigravity-4285F4"></a>
</div>

</div>

## Overview

**HERA** (*Household Event-Driven Reasoning and Action*) is a benchmark for embodied agents and mobile manipulation in dynamic households where things happen while the robot works: people move, revise their minds, and interrupt, and every event is triggered by the robot's own progress rather than a wall-clock timer. Solving HERA scenarios requires active planning, preemption and resumption, common-sense reasoning, persistent memory, failure recovery, improvisation, and strict attention to safety and preconditions.

Because a single terminal pass/fail rate cannot capture unfolding storylines, HERA evaluates each episode along an event tree across **598 authored checkpoints** spanning **9 core embodied capabilities**:

| Scenarios | Episodes | Households | Checkpoints | Capabilities |
|:---:|:---:|:---:|:---:|:---:|
| **40** | **80** | **53** | **598** | **9** |

An agent interacts with a simulated home in NVIDIA Isaac Sim through [ten embodied tools](docs/INTERFACE.md) (`look`, `navigate`, `pick`, `place`, `open`, `close`, `turn_on`, `turn_off`, `wait`, `finish`), while the official scorer evaluates goals (`GCR`), process constraints (`PCR`), mandatory event responses (`ERS`), overall success (`SR`), path efficiency (`SPE`), and per-capability checkpoint scores.

## TODOs

> HERA supports layered embodied evaluation on the same **80 episodes** across **53 OpenUSD household environments**:
>
> 1. **High-level planning & learned skill interfaces**: Evaluates frontier agent harnesses (Codex, Claude Code, Antigravity) with assisted action primitives (Magic Grasp), as well as learned VLA manipulation policies (`pi0.5`, `GR00T`, `Cosmos3`), VLN navigation policies (`NavGPT-3`, `Uni-NaVid`, `OmniNav`, `NaVid`, `StreamVLN`), or direct control behind individual tools.
> 2. **Full physical manipulation**: Zero-magic contact-based grasping and mobile manipulation in the same OpenUSD household scenes.
>
> This repository releases the HERA evaluation harness, the 80 benchmark episodes, the official scorer, paired reference trajectories, the offline trajectory viewer, and one-command scene downloads from [Hugging Face](https://huggingface.co/datasets/Metacognition-AI/hera-scenes). Full physical manipulation mode and physics-refined scene updates will be released directly in this repository and the same Hugging Face scene dataset without changing the installation workflow.

- [x] Release the HERA evaluation harness (`hera-eval`) with Codex, Claude Code, and Antigravity agent drivers.
- [x] Release all 80 benchmark episodes, the official event-tree scorer (`SR`, `GCR`, `PCR`, `ERS`, `SPE`, and capability checkpoints), and paired reference trajectories.
- [x] Release the offline HTML trajectory viewer (`hera-eval export-viewer`).
- [x] Upload self-contained OpenUSD scenes & assets to Hugging Face ([`Metacognition-AI/hera-scenes`](https://huggingface.co/datasets/Metacognition-AI/hera-scenes)) with one-command `hera-eval download-assets`.
- [ ] Release full physical manipulation mode (`--mode physical`) and physics-refined scene updates.
- [ ] Release the HERA paper preprint on arXiv.

## Prerequisites

### Installation

Use Python 3.12 or later. From the repository root, install `hera-eval` in editable mode so the CLI resolves the bundled simulator and episode definitions:

```bash
python -m pip install -e .
hera-eval --help
hera-eval splits
hera-eval list --split magic
```

You can also invoke `python -m hera_eval` directly from the repository root without installing the console script. Listing episodes, verifying `LOCK.json`, scoring runs, exporting the offline trajectory viewer, and previewing commands with `--dry-run` require no GPU or simulator.

### Offline Reference Verification & Trajectory Viewer

The repository includes [80 paired reference trajectories](reference_trajectories/README.md) with tool observations, authored step traces, measured base path lengths (`2.505–182.819 m`), and official score evidence, enabling immediate offline `SPE` and capability-checkpoint computation without downloading scenes:

```bash
hera-eval lock verify
python3 -B -m hera_eval.scoring.paper_metrics reference_trajectories
python3 -B -m hera_eval.scoring.checkpoint_counts reference_trajectories
hera-eval export-viewer outputs/viewer reference_trajectories
```

Open `outputs/viewer/index.html` in a browser to inspect the trajectories offline.

### Scene & Asset Preparation

Live simulation requires a Linux machine with an NVIDIA GPU, Isaac Sim 6.0.1, `tar`, and `zstd`. Scenes and assets are hosted on Hugging Face at [`Metacognition-AI/hera-scenes`](https://huggingface.co/datasets/Metacognition-AI/hera-scenes) (`24.8 GB` compressed across 54 archives) and install into `data/assets` by default (set `HERA_ASSET_ROOT` or pass `--dest` to use another directory):

```bash
# Download only the assets needed for a single episode (~1.5–2.0 GB)
hera-eval download-assets --episode E08_thick_book@kujiale_0075
hera-eval download-assets --verify

# Or download all 53 household layouts for the full 80-episode benchmark
hera-eval download-assets --all
```

## Running the Benchmark

The launcher resolves `HERA_PYTHON` if set to an Isaac Sim Python executable, then `HERA_CONDA_ENV` if set to a Conda environment name; otherwise activate your Isaac Sim Python environment first so `python3` / `python` is on `PATH`. Set `export OMNI_KIT_ACCEPT_EULA=YES` on headless machines. The first launch compiles RTX shaders and may take several minutes.

### Replay a Reference

Scripted reference replays verify your simulator installation (defaulting to sighted entity registration with known fixtures; every reference episode scores `SR = 1.0`):

```bash
export OMNI_KIT_ACCEPT_EULA=YES
episode=E08_thick_book@kujiale_0075

hera-eval replay "$episode" --out "runs/reference/$episode" --dry-run
hera-eval replay "$episode" --out "runs/reference/$episode"
```

Check `sim.log` for simulator logs and `score/episode_metrics.jsonl` for the official verdict.

### Run an Agent

Agent evaluation starts in blind entity-registration mode. Start the episode server in one terminal with a fresh output folder:

```bash
export OMNI_KIT_ACCEPT_EULA=YES
hera-eval serve E08_thick_book@kujiale_0075 --port 19010 --delivery steer \
  --out runs/agent/E08_thick_book@kujiale_0075
```

Once `sim.log` prints `[serve] listening on 19010`, launch the agent driver in a second terminal with the matching port, delivery mode (`steer` or `queue`), and output directory:

```bash
hera-eval run-agent --harness codex --model "$MODEL" --effort high \
  --port 19010 --delivery steer \
  --out runs/agent/E08_thick_book@kujiale_0075
```

With `steer`, newly triggered household speech is injected into the running turn; with `queue`, it is delivered at the start of the next turn. See the [Agent Driver Guide](docs/AGENT_DRIVER.md) for Codex, Claude Code, and Antigravity authentication and sandboxing options, and the [Reproduction Guide](docs/REPRODUCING.md) for full benchmark runs.

### Score and Compare Runs

After the episode server exits, score the run from its `runs.json` manifest and generate summary tables (`SR`, `GCR`, `PCR`, `ERS`, `SPE`, and capability breakdowns). When no explicit reference directory is supplied, `report`, `paper_metrics`, and `checkpoint_counts` automatically compare against the bundled `reference_trajectories/`:

```bash
out=runs/agent/E08_thick_book@kujiale_0075
hera-eval score --runs "$out/runs.json" --out "$out/score"

hera-eval report runs/agent --out reports/agent_summary
python3 -B -m hera_eval.scoring.paper_metrics runs/agent
python3 -B -m hera_eval.scoring.checkpoint_counts runs/agent
```

See [docs/REPORTING.md](docs/REPORTING.md) for details on `tables.md`, `numbers.json`, and the 20 generated CSV tables.

### Optional Learned Models (VLA & VLN)

Individual skills can be delegated to learned policy servers in [`servers/`](servers/README.md):

| Task | Simulator environment variable | Server endpoint override |
|---|---|---|
| Vision-language-action (VLA) manipulation | `HERA_MANIPULATOR=pi05`, `gr00t`, or `cosmos3` | `HERA_MANIPULATOR_URL` |
| Vision-language navigation (VLN) | `HERA_NAVIGATOR=navgpt3`, `uninavid`, `omninav`, `navid`, or `streamvln` | `HERA_NAVIGATOR_URL` |

Start the policy server in its own environment (e.g., `bash servers/server.sh run pi05`), then pass `HERA_MANIPULATOR=pi05` to `hera-eval serve` or `hera-eval replay`. See [docs/INTERFACE.md](docs/INTERFACE.md) and [docs/EXTENDING.md](docs/EXTENDING.md) to integrate custom models.

## Repository Layout

```text
hera_eval/               CLI, episode service, MCP bridge, agent drivers, model clients, scoring, and HTML viewer
simulator/               HERA Isaac Sim runtime, 80 episode definitions (53 layouts), and official scorer
reference_trajectories/  80 paired reference logs, measured path lengths, score evidence, and SHA-256 manifest
servers/                 Optional VLA manipulation and VLN navigation model servers
docs/                    INTERFACE.md, SCENARIOS.md, AGENT_DRIVER.md, REPORTING.md, EXTENDING.md, REPRODUCING.md
LOCK.json                Cryptographic content hashes and benchmark episode manifest
LICENSE                  MIT License
pyproject.toml           Package metadata and `hera-eval` CLI entry point
```

Run `hera-eval lock verify` before comparing benchmark results.

## License

The HERA source code is released under the [MIT License](LICENSE). The HERA OpenUSD scenes and assets in [`Metacognition-AI/hera-scenes`](https://huggingface.co/datasets/Metacognition-AI/hera-scenes) are distributed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).

## Citation

If you find HERA useful in your research, please consider citing:

```bibtex
@misc{hera2026benchmark,
  title  = {HERA: Benchmarking Household Event-Driven Reasoning and Action for Mobile Manipulation},
  author = {HERA Benchmark Team},
  year   = {2026},
  url    = {https://hera-benchmark.github.io/},
  note   = {Preprint forthcoming}
}
```
