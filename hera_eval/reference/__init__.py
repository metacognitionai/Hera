"""The scripted reference solution of every episode (evaluator side; nothing here reaches an agent).

    conversion.py                 an episode's scripted reference as calls of the ten tools
    known.py                      what the episode's own reference has already established about its geometry
    replay.py                     runs in the simulator: replays a reference through the tools (no model)
    route_instructions.py         route facts and route instructions for the navigate calls of reference replays
    manipulation_instructions.py  the fixed list of manipulation instructions models are measured on
                                  (manipulation_instructions.jsonl is its committed output)

Replaying all 80 references is the check that the benchmark is solvable through the tools.
"""
