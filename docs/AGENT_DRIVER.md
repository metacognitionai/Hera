# Running an agent conversation

`hera-eval run-agent` connects to one episode server, starts a local harness and delivers
messages from people in the simulation. The driver and its MCP bridge use the Python standard
library. Install the harness executable separately and make sure it is on `PATH`, or give
the driver its path with `--executable`.

| `--harness` | Executable and protocol | Default API key variable |
|---|---|---|
| `codex` | `codex app-server` over JSON-RPC | `OPENAI_API_KEY` |
| `claude` | `claude -p` with streaming JSON | `ANTHROPIC_API_KEY` |
| `agy` | `agy acp` using Agent Client Protocol | `GEMINI_API_KEY` |

## Start an episode

Follow the [simulator setup](../README.md#replay-a-reference) first. Start the service in
one terminal with a fresh episode folder. The server listens on `127.0.0.1`.

```sh
hera-eval serve E06_seat_swap@kujiale_0122 --port 19010 --delivery queue \
  --max-actions 400 --out runs/queue/E06_seat_swap@kujiale_0122
```

Wait for `[serve] listening on 19010` in the episode's `sim.log`. From a second terminal
in the same directory, run the driver with the same port, delivery option and episode folder.
Set `MODEL` to a model ID available through your chosen harness.

```sh
hera-eval run-agent --host 127.0.0.1 --port 19010 --harness codex \
  --model "$MODEL" --effort high --delivery queue --out runs/queue/E06_seat_swap@kujiale_0122
```

After the server finishes, use [the scoring command](../README.md#score-and-compare-runs).
To compare delivery modes, repeat the commands with `--delivery steer` in both terminals
and a separate run directory.

## Authentication and isolation

`--auth subscription` uses the harness's own login by default. The driver removes the
supported API key variables from the harness environment. For Codex, it checks that
`account/read` reports a ChatGPT account before starting a thread.

For API access, set the appropriate key variable in your environment and use
`--auth apikey`. To use a different variable, pass its name via `--api-key-env`. The driver
passes the value to the harness under its expected name and fails if the binding is
missing. With Claude Code, `--base-url` can select an Anthropic-compatible provider
when using API authentication.

The driver starts the harness directly by default. For filesystem isolation, supply
`--prefix-file` with a JSON array of sandbox command arguments. Make the harness,
its authentication files, Python and the MCP bridge accessible inside the sandbox.
Use `--bridge` and `--bridge-log` to specify paths visible from there. The harness must
be able to reach the episode and checkpoint sockets. Keep the benchmark files and
scoring evidence outside the agent's view.

## Message delivery

The initial speech is the first user input. Each line includes a speaker, simulated time
and quoted text, as in `[A, 82 s] "These aren't mine."`. The harness receives the
[tool instructions](INTERFACE.md) separately. Speech stays out of tool results.

- **Steer** submits messages to the running turn after each tool call, before the bridge
  releases the result. Submission cannot change an action the model has already chosen.
- **Queue** waits for the current turn to finish, then submits the messages in a new turn.

The driver acknowledges messages after submitting them. Until then, pending messages
prevent `finish`. If the harness ends a turn with no speech pending, the driver uses
`idle` to advance the simulation until someone speaks or the episode ends. The driver
waits up to `--timeout` seconds for a harness event (default 3600).

## Service and bridge

The driver uses a control connection and the MCP bridge opens a separate connection for
the ten tools. The service processes requests on the simulator thread. Control requests
that arrive during an action wait for it to return. The bridge can reconnect without
ending the episode. A controller disconnect abandons an unfinished episode. After a
terminal action, the service stays available for the driver to collect final messages
and status, then exits when the driver disconnects.

The implementation lives in `hera_eval/agents/`. The conversation loop in `driver.py`
uses the protocol adapters in `harnesses/`. The bridge in `mcp_bridge.py` checks in with
`checkpoints.py` before and after every tool call. These checks keep calls from racing
message acknowledgements and hold results during steering.

## Episode evidence

The driver writes these files alongside the simulator's `actions.jsonl` and `case_log.jsonl`.

| File | Contents |
|---|---|
| `agent.jsonl`, `agent.err` | Harness event stream and standard error |
| `messages.jsonl` | Speech, simulated times of speech and submission, wall timestamp, driver turn and delivery mode |
| `usage.json` | Tokens, reported cost if available, duration, turns, tool calls, model, effort, harness version and status |
| `tools.jsonl` | Tool calls and results recorded by the bridge, without images |

Antigravity can read its own stored tool images and tool definitions. The driver counts
these accesses in `usage.json` under `harness_image_reads` and `harness_schema_reads`.
