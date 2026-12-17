# Reproducing HERA with Magic Grasp

Use Python 3.12 or later. Run the commands from the repository root. An editable
install keeps the CLI beside the scene definitions and the bundled evidence.

```sh
git clone https://github.com/metacognitionai/Hera.git
cd hera
python3 -m pip install -e .
hera-eval lock verify
hera-eval list --split magic
```

## Check the published results offline

Lock verification checks the benchmark files, the reference manifest and all seven
files for each of the 80 episodes. The following checks use only the standard library.

```sh
python3 -B -m hera_eval.scoring.paper_metrics reference_trajectories
python3 -B -m hera_eval.scoring.checkpoint_counts reference_trajectories
python3 -B -m hera_eval.scoring.checkpoints reference_trajectories --episodes
hera-eval report reference_trajectories --out outputs/reference-report
```

Expect 80 solved episodes and 1,828 authored calls. Mean SR, GCR, PCR and SPE
are 1.0 over 40 scenarios. ERS is 1.0 over the 31 scenarios with observed
event opportunities. Goal, process, event handling and navigation checkpoints
pass 256/256, 390/390, 191/191 and 130/138 respectively. Success can include
off-route room visits. Reference logs omit agent usage and raw simulator events,
so some diagnostics in the report are unavailable.

## Install baked scenes

A fresh simulation needs Linux, a compatible GPU, Isaac Sim 6.0.1, tar and zstd.
Set `HERA_PYTHON` to the Isaac Python executable or activate that environment.
The downloader reads the [scene dataset](https://huggingface.co/datasets/Metacognition-AI/hera-scenes)
release manifest and verifies each archive before unpacking it under `data/assets`.

```sh
hera-eval download-assets --dry-run --offline --scene kujiale_0075
hera-eval download-assets --episode E08_thick_book@kujiale_0075
hera-eval download-assets --all
hera-eval download-assets --verify
```

Each selection includes shared objects and robots. To change storage, set
`HERA_ASSET_ROOT` before downloading and keep it set for simulation. A one-off
`--dest` overrides the download destination. Receipts let repeated downloads
skip installed archives. Use `--keep-archives` to retain compressed files.
Verification checks local file hashes from `FILES_SHA256.json` or installation
receipts. Use `--repo` or `HERA_HF_DATASET` for another dataset and `--base-url`
for a trusted mirror. If set, `HF_TOKEN` is sent with download requests.

## Replay the 80 scripts in Isaac Sim

Start with a fresh output directory. Leave `HERA_BLIND_ENTITIES` and
`HERA_KNOWN_FIXTURES` unset for benchmark defaults. Replay sets them to 0 and 1
respectively so the script can identify authored targets. Serve sets them to 1
and 0 for blind registration. Explicit environment settings override each flag.

```bash
set -eo pipefail
hera-eval list --split magic | cut -f1 | while read -r episode; do
  hera-eval replay "$episode" --out "outputs/replays/$episode" </dev/null
done
python3 -B -m hera_eval.scoring.paper_metrics outputs/replays
```

Replay scores each new full case log. Inspect the per-episode `sim.log`,
`replay.jsonl` and `score/episode_metrics.jsonl` if results differ. The bundled
case logs retain only the terminal path measurement and cannot be rescored.

## Evaluate an agent

Install and authenticate a supported [agent harness](AGENT_DRIVER.md). Start
the service in one terminal. Choose the same episode and delivery mode in both.

```sh
ep=E08_thick_book@kujiale_0075
delivery=steer
hera-eval serve "$ep" --delivery "$delivery" --port 19010 --out "outputs/$delivery/$ep"
```

When the service is listening, run the driver in a second terminal. Set `MODEL`
to the desired model ID. Keep the agent isolated from evaluator and reference files.

```sh
ep=E08_thick_book@kujiale_0075
delivery=steer
hera-eval run-agent --harness codex --model "$MODEL" --delivery "$delivery" \
  --port 19010 --out "outputs/$delivery/$ep"
```

After the service exits, score the episode using its full case log.

```sh
out="outputs/$delivery/$ep"
hera-eval score --runs "$out/runs.json" --out "$out/score"
```

Repeat for each episode, then use `delivery=queue` in both terminals for a
second run. Steer can deliver new speech during a turn. Queue delivers it at
the next turn boundary.

## Compute scores and inspect trajectories

```sh
python3 -B -m hera_eval.scoring.paper_metrics outputs/steer
python3 -B -m hera_eval.scoring.checkpoint_counts outputs/steer
hera-eval report outputs/steer outputs/queue --out outputs/comparison
hera-eval export-viewer outputs/viewer reference_trajectories outputs/steer outputs/queue
```

The scoring modules accept an optional second positional replay directory or
`--reference-dir DIR`. Report accepts multiple run directories. A final run containing
episode `replay.json` files also serves as the baseline. Use `--reference-dir DIR`
to select a baseline independently of the compared runs. Otherwise the bundled
references are used.

Paper metrics average layouts within a scenario, then scenarios equally.
SR measures success, GCR the fraction of goals achieved and PCR process compliance.
ERS averages handled fractions by event family within each scenario, excluding
unobserved opportunities. SPE multiplies success by the reference base distance
divided by the larger of actual and reference distance.

For Rule-A, a scored checkpoint passes when every applicable contributing unit
is full. Recorded choices and counts are compared with the paired replay.
Room and time checks use the navigation rules in `checkpoints.py`. Path length
contributes to SPE separately. For each capability, average decided checkpoints
within an episode, then layouts and scenarios. JSON metric pairs give the value
and contributing scenario count. The [report](REPORTING.md) also shows episode
means and missing coverage across the full grid.

Open `outputs/viewer/index.html` directly in a browser. Select runs and click an
episode to compare calls, observations and messages. Keep the exported directory
together when moving it. Review agent transcripts and frames before sharing.
