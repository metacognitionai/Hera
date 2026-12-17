"""The agent side of an episode: a model in an agent harness, talking to the simulator's service.

    run.py          command line: drive one episode's conversation (`python -m hera_eval.agents.run`)
    driver.py       the conversation loop, the same for every harness: deliver what people say
                    (steer or queue), watch the harness's events, write messages.jsonl and usage.json
    harnesses/      one file per agent harness: how it is started, spoken to and listened to
    process.py      the harness subprocess and its event stream (agent.jsonl, agent.err)
    checkpoints.py  the barrier that holds every tool result until steering has been delivered
    mcp_bridge.py   the MCP server a harness starts to reach the ten tools (standard library only;
                    it is copied into the harness's sandbox, so it imports nothing from this package)

Nothing here imports the simulator or a third-party package.
"""
