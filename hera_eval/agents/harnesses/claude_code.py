"""Claude Code, driven through `claude -p` with stream-json input and output.

Steer and queue use the same call: a user message written to the input stream is taken up by the
running turn after the tool call in progress, or starts a turn when none is running.
The built-in tools are switched off (`--tools ''`) and the tool inventory the harness reports
must be exactly the ten hera tools.

`--base-url` puts another provider's model behind the same harness, through an endpoint that
speaks the Anthropic protocol (used for Qwen 4 Max in the paper).
"""
from __future__ import annotations

import json
import uuid

from hera_eval.agents.harnesses.base import Harness

MODEL_ROLES = ('ANTHROPIC_MODEL', 'ANTHROPIC_DEFAULT_HAIKU_MODEL', 'ANTHROPIC_DEFAULT_SONNET_MODEL',
               'ANTHROPIC_DEFAULT_OPUS_MODEL', 'CLAUDE_CODE_SUBAGENT_MODEL')


class ClaudeCode(Harness):
    name = 'claude'
    key_variable = 'ANTHROPIC_API_KEY'
    default_executable = 'claude'

    def command(self, bridge):
        args = self.args
        tools = ','.join('mcp__hera__' + tool['name'] for tool in self.driver.surface['tools'])
        config = {'mcpServers': {'hera': {'command': 'python3', 'args': bridge}}}
        return [args.executable or self.default_executable, '-p', '--model', args.model, '--effort', args.effort,
                '--input-format', 'stream-json', '--output-format', 'stream-json', '--verbose',
                '--replay-user-messages', '--include-partial-messages', '--no-session-persistence',
                '--mcp-config', json.dumps(config), '--strict-mcp-config', '--setting-sources', '',
                '--tools', '', '--allowedTools', tools, '--permission-mode', 'dontAsk',
                '--disable-slash-commands', '--system-prompt', self.driver.surface['instructions']]

    def environment(self, env):
        args = self.args
        if args.base_url:
            # Another provider's model behind the harness's own protocol. Every model role of
            # the harness is the one model, so nothing is asked of a model the provider lacks.
            if args.auth != 'apikey':
                raise ValueError('--base-url needs the claude harness on an API key')
            env['ANTHROPIC_BASE_URL'] = args.base_url
            for role in MODEL_ROLES:
                env[role] = args.model
            env['CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC'] = '1'

    def start(self):
        self.driver.thread_id = str(uuid.uuid4())

    def deliver(self, content):
        driver = self.driver
        if not driver.active:
            driver.turn += 1
            driver.active = True
        driver.process.send({'type': 'user', 'message': {'role': 'user', 'content': content},
                             'session_id': driver.thread_id, 'parent_tool_use_id': None,
                             'uuid': str(uuid.uuid4())})

    def handle(self, event):
        driver = self.driver
        if event.get('type') == 'system' and event.get('subtype') == 'init':
            if set(event.get('tools', [])) != self.allowed_tools('mcp__hera__'):
                raise RuntimeError('Claude tool inventory differs from the ten hera tools')
            driver.usage['resolved_model'] = event.get('model')
        if event.get('type') == 'result':
            if event.get('is_error'):
                # The reason is in `result` (a usage limit, an expired login), `errors` is often empty.
                raise RuntimeError(f'Claude turn failed: {event.get("terminal_reason")}: '
                                   f'{str(event.get("result") or "")[:300]} {event.get("errors") or ""}'.rstrip())
            driver.active = False
            # result.usage is per SDK turn and includes every model continuation.
            usage = event.get('usage') or {}
            driver.usage['input_tokens'] += (usage.get('input_tokens', 0)
                + usage.get('cache_read_input_tokens', 0) + usage.get('cache_creation_input_tokens', 0))
            driver.usage['cached_input_tokens'] += usage.get('cache_read_input_tokens', 0)
            driver.usage['output_tokens'] += usage.get('output_tokens', 0)
            if event.get('total_cost_usd') is not None:
                driver.usage['cost_usd'] = event['total_cost_usd']
