"""What the driver needs from an agent harness.

A harness is a vendor's agent program (Codex, Claude Code, Antigravity) run as a subprocess that
speaks JSON lines. The conversation loop in `driver.py` is the same for all of them; a subclass
says how its harness is started, how a message is put to it, and what its events mean.

The driver's state a harness reads and writes (`driver` below):
    driver.args        the command line (model, effort, auth, base_url, executable, ...)
    driver.surface     what the service describes: {'tools': [...], 'instructions': str, 'delivery': str}
    driver.process     the `HarnessProcess`; `driver.rpc(method, params)` sends and waits for the reply
    driver.thread_id   the harness's conversation id        driver.turn_id   its running turn
    driver.turn        number of turns begun                driver.active    True while a turn runs
    driver.usage       the dictionary written to usage.json (token counts are kept here)
"""
from __future__ import annotations


class Harness:
    name = ''               # the value of --harness
    key_variable = ''       # the environment variable this harness reads its API key from
    envelope = None         # fields every message of its protocol carries
    default_executable = '' # the program's name on PATH

    def __init__(self, driver):
        self.driver = driver

    @property
    def args(self):
        return self.driver.args

    def allowed_tools(self, prefix=''):
        """The names of the ten tools as this harness spells them."""
        return {prefix + tool['name'] for tool in self.driver.surface['tools']}

    def command(self, bridge):
        """The argument list that starts the harness. `bridge` is the MCP bridge's command line."""
        raise NotImplementedError

    def environment(self, env):
        """Adjust the process environment (after the API key has been bound)."""
        if self.args.base_url:
            raise ValueError('--base-url needs the claude harness on an API key')

    def start(self):
        """Open the conversation: handshake, authentication check, model and effort."""
        raise NotImplementedError

    def deliver(self, content):
        """Hand `content` (what people said) to the model: start a turn, or steer the running one."""
        raise NotImplementedError

    def handle(self, event):
        """React to one event of the harness: refuse foreign tools, count tokens, note a turn's end."""
        raise NotImplementedError

    def finish(self):
        """Add harness-specific fields to driver.usage when the episode is over."""
