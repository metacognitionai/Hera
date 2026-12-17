"""The agent harnesses, by the name `--harness` chooses them with.

To add a harness, write a subclass of `base.Harness` in a file of its own and list it here.
"""
from hera_eval.agents.harnesses.antigravity import Antigravity
from hera_eval.agents.harnesses.base import Harness
from hera_eval.agents.harnesses.claude_code import ClaudeCode
from hera_eval.agents.harnesses.codex import Codex

HARNESSES = {harness.name: harness for harness in (Codex, ClaudeCode, Antigravity)}

__all__ = ["HARNESSES", "Harness", "Codex", "ClaudeCode", "Antigravity"]
