# Extending the evaluation

Choose the component whose behavior you need to change. A different model in a supported
agent harness usually needs only command-line arguments. A new harness or simulator-side
policy needs an adapter and a registry entry.

## Use another model in an existing harness

Pass `--model` and `--effort` to `hera-eval run-agent`. For an Anthropic-compatible provider
behind Claude Code, use `--harness claude --auth apikey --base-url "$ENDPOINT"` and set
`--api-key-env` to the name of the variable holding the key. See the
[agent driver guide](AGENT_DRIVER.md).

## Add an agent harness

Write `hera_eval/agents/harnesses/<name>.py` as a subclass of `base.Harness` and register it
in `hera_eval/agents/harnesses/__init__.py`. The driver starts a subprocess that exchanges
JSON lines and uses the same conversation loop for every harness.

| Member | Responsibility |
|---|---|
| `name`, `key_variable`, `default_executable` | Define the `--harness` value, API key variable and program name |
| `envelope` | Set any fields shared by all protocol messages |
| `command(bridge)` | Start the harness with the bridge as its only tool server and disable its own tools |
| `environment(env)` | Adjust the subprocess environment |
| `start()` | Check authentication, model and effort, and set `driver.thread_id` |
| `deliver(content)` | Start or steer a turn and update `driver.turn`, `driver.active` and `driver.turn_id` |
| `handle(event)` | Reject foreign tool calls, record usage and clear `driver.active` when a turn ends |
| `finish()` | Collect any final fields for `usage.json` |

Expose only the ten HERA tools. If the harness cannot hide other tools, fail the episode on
an unauthorized call. See `antigravity.py` for the handling of stored images and tool schemas.
During steering, the bridge holds the tool result until `deliver` returns. Submit the message
to the running turn before returning. Exercise both delivery modes with a fake service
and a subprocess that speaks the new protocol.

## Add a navigation model

`ModelNavigator` in `hera_eval/models/navigation/navigator.py` handles the movement budget,
arrival test, collision checks and logging for each leg.

1. Define a `Model` in `hera_eval/models/navigation/<name>.py`. Specify the camera views,
   history, server request and conversion from the server's reply into base moves.
   See `omninav.py` for an example.
2. Add it to `models()` in `navigator.py`.
3. Add an HTTP server in `servers/navigation/<name>/serve.py`, with `setup.sh` for its
   environment and `download.sh` for its checkpoint. Register it in `servers/server.sh`.
4. Test request formatting, returned moves and one complete leg using a fake server.
   Select the model with `HERA_NAVIGATOR=<name>` when starting the simulator.

## Add a manipulation model

`Manipulator` in `hera_eval/models/manipulation/manipulator.py` handles the start posture,
budget, success measurement and logging for each skill attempt.

1. Define a `Model` in `hera_eval/models/manipulation/<name>.py`. Supply its environment
   settings, action mode, `request` function for observations and instructions, and
   `rows` function for converting replies into controls. See `pi05.py`, `cosmos3.py` and
   `gr00t.py`.
2. Add it to `models()` in `manipulator.py`.
3. Add the model server and setup scripts under `servers/manipulation/<name>/` and register
   it in `servers/server.sh`. Manipulation servers use the OpenPI WebSocket protocol.
4. Select the model with `HERA_MANIPULATOR=<name>`. Test control rows and success measurements
   on representative skills.

## Change a tool, the scorer or an episode

On a full checkout, use `hera-eval lock verify` to review changes. When publishing a new
benchmark revision, run `hera-eval lock freeze` and commit the new `LOCK.json` with the
changes. Use `hera-eval list --split magic` to enumerate all 80 references and
`hera-eval replay` to check that each still scores SR 1.0 with the default assisted skills.
Compare results under the same lock.
