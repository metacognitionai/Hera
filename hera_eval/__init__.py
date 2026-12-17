"""HERA evaluation: an agent controls a household robot through ten tools, and an official scorer
checks what happened against authored checkpoints.

    interface/    what an agent can do and see: the ten tools, their results, the session
    primitives/   action primitives behind the tools
    models/       learned models (and direct control) in the place of a primitive
    agents/       the agent side: the conversation driver and one file per agent harness
    episode/      programs that run inside the simulator, one episode each
    reference/    the scripted reference solutions and their replay
    scoring/      numbers from scored episodes
    reporting/    tables from scored runs
    lock.py       freezes and verifies everything that defines a result

Run `python -m hera_eval --help` or `hera-eval --help` for the commands.
See docs/INTERFACE.md for the agent's tools and observations.
"""
from hera_eval.interface.entities import Entity, EntityRegistry
from hera_eval.interface.results import ACTIONS, REASONS, RELATIONS, failure, result
from hera_eval.interface.session import PlanningSession, environment_settings

__all__ = ["ACTIONS", "REASONS", "RELATIONS", "Entity", "EntityRegistry", "PlanningSession",
           "environment_settings", "failure", "result"]
