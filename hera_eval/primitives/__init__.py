"""Action primitives: a tool carried out for the agent whenever it is physically possible.

    navigation.py   `navigate`: plan a shortest path on a live occupancy map, then follow it step by step

The manipulation primitives (`pick`, `place`, `open`, `close`, `turn_on`, `turn_off`) are short and
live with the tools themselves, in `hera_eval/interface/session.py`. A learned model takes a
primitive's place through `hera_eval/models`.
"""
