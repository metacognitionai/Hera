"""Learned models, and the agent itself, in the place of an action primitive.

    navigation/     a navigation model behind `navigate`        (HERA_NAVIGATOR=<model>)
    manipulation/   a manipulation model behind the six skills  (HERA_MANIPULATOR=<model>)
    direct.py       direct control: the agent drives the base (`drive`) or moves the hand (`move_hand`) itself

Each model's server and environment are in `servers/`. To add a model: docs/EXTENDING.md.
"""
