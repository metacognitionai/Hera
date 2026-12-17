# Scoring and reporting runs

## Score an episode

The official scorer reads a simulator case log and the episode definition. After
`hera-eval serve` finishes, use its run list to produce the episode's `score/` directory.
`hera-eval replay` runs this step automatically unless you pass `--no-score`.

```sh
out=runs/steer/E08_thick_book@kujiale_0075
hera-eval score --runs "$out/runs.json" --out "$out/score"
```

The run list is a JSON array. Each entry identifies a case and layout through `case_id`
and `scene_id`, and supplies paths in `case_log` and `episode_json`. If you move the logs
before scoring, update the paths. Absolute paths work independently of your working
directory. Each episode's score includes `episode_metrics.jsonl`, `unit_results.jsonl`
and `criterion_evidence.jsonl`, with detailed explanations under `score/reports/`.

## Compare runs

Group episodes from one policy under a parent directory, with a `<case>@<scene>`
subdirectory for each episode. A single episode directory also works. If you evaluated the
same episode with several policies, provide separate inputs. Each run can contain at most
one result per episode.

```sh
hera-eval report runs/steer --out reports/steer
hera-eval report runs/steer runs/queue --out reports/comparison
```

Reporting reads the existing evidence and requires only Python's standard library.
It leaves the inputs unchanged. Run labels use directory names. Duplicate names receive
numeric suffixes and the full paths are recorded in `numbers.json`.

| Output | What to look for |
|---|---|
| `tables.md` | Readable tables of results and coverage |
| `comparison.csv` | The five metrics side by side for each run |
| `numbers.json` | Planned episodes, scorer hashes, scoring units, evidence, grouped statistics and tables |
| Other CSV files | One file per table, including usage, checkpoints, event opportunities and missing evidence |

## Coverage and metrics

The full plan in `LOCK.json` has 80 episodes across 40 cases, with two layouts per case.
The report includes planned slots even for a single-episode input. Groups use canonical
scorer IDs. The `repo_case` field preserves E21 and E22 as aliases for E07 and E09.
Layout groups use scene IDs.

Means use measured episodes only. Each includes `n`, `planned`, `missing`, `total` (the sum
behind the mean) and reasons for missing values. For example, SR of 1 with `n=1` and
`planned=80` means one measured success and 79 unavailable outcomes. No score is inferred
for the missing episodes.

- `scored` counts episodes with usable scores. Unknown metrics stay missing individually.
- `failed_to_run` includes missing episode directories (`not_started`) and directories
  with neither a usable score nor a successful exit.
- `unscorable` covers completed executions with missing or broken scores, and explicitly
  invalid scores.
- `execution_failed` separately counts nonzero exits, including those with usable scores.

The five metrics are success rate (SR), goal completion (GCR), process compliance (PCR),
event response (ERS) and path efficiency (SPE). For ERS, the report averages measured
family rates within an episode, then averages the measured episodes. Each family rate
is handled divided by handled plus missed. An unknown family verdict makes that episode's
ERS missing. Unreached or validly avoided opportunities contribute to neither count.
Episode means can differ from the scorer's hierarchical case and family averages.
`numbers.json` retains the original aggregate and episode metrics.

## Interpreting diagnostics

Event summaries use valid scored episodes. Individual opportunity rows include scoring
status, handling evidence, trigger, availability and action timestamps. Request latency
is the first relevant action time minus the time the request was spoken (`issued_s`).
Missing timestamps and censored requests remain visible. The observation may become
available later than the speech itself.

There are 300 scored units and 299 diagnostic items. Checkpoint and aspect shares use
all planned unit and episode slots as their denominator, with two per checkpoint.
Full, partial, fail, not applicable, pending, unknown and missing remain separate.
Navigation diagnostics include room entries, route rooms, off-route entries, path
lengths and timing. The path length ratio divides actual by reference length when the
paired logs provide positive distances. The report computes SPE from those logs
using the bundled references or `--reference-dir DIR`. It retains the scorer's SPE
when paired distances are unavailable.

Process classes use each unit's label, full condition and partial condition. Each
unit belongs to the first matching class in this order.

1. Floor contact
2. Tilt, tip, topple or upright
3. Other touching, contact, collision, bumping or knocking
4. Other

The report includes the full unit text and class for review. One source criterion can
cover several units, so the classifier uses unit text. The capability table uses the Rule-A mapping in
`simulator/scoring_spec/checkpoint_capabilities.json`. See [Reproducing](REPRODUCING.md)
for aggregation and checkpoint rules.

## Usage and tool calls

The report reads per-episode `usage.json` for input, cached and output tokens, reported
cost, wall time, turns and tool calls. It tracks cached input separately without adding
it to input tokens. Missing prices remain unknown. If usage lacks wall time, an available
`exit.json` can supply whole-episode wall time including startup and scoring. The report
identifies the timing source. Simulated duration comes from official episode metrics.

Each usage quantity includes its mean, median, observed total, coverage and
`total_complete`. A missing total is null and a measured zero stays zero. Action logs
take precedence for tool counts, and the report flags disagreements with usage counts.
It uses `result.ok == false` and the recorded reason to classify failures. Unknown
outcomes stay separate and missing logs leave call counts unknown.
