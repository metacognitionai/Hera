"""Antigravity, driven through `agy acp` (Agent Client Protocol: JSON-RPC 2.0 over stdio).

The session (tools, instructions, model) is set up by RPC. Steer and queue use the same call:
a `session/prompt` sent into a running turn is taken up after the tool call in progress; the
earlier prompt's reply then closes at once and the turn goes on under the new one.

Two things are particular to this harness:
- It keeps its own tools visible to the model. A call to any of them fails the episode, with
  one exception: it hands the model an image of a tool result as a file of its own session
  store, which the model opens with the harness's file reader. Reads of that store are allowed
  and counted (`harness_image_reads` in usage.json). From agy 1.5.20 on it also writes each MCP
  tool's definition to a separate JSON file under `~/.gemini/antigravity-cli/mcp/hera`, which
  the model may read instead of calling the tool; these hold nothing the model was not already
  given, so their reads are allowed and counted too (`harness_schema_reads`). The same versions
  call an MCP tool through a wrapper of their own, `call_mcp_tool(ServerName, ToolName, Arguments)`;
  a call of it on the hera server naming one of the ten tools is that tool (see `tool_name`).
- It reports a model request it gave up on (rate limit, outage, a subscription's quota reached) as a line of the reply and then
  ends the turn normally. That line fails the episode: the agent did not choose to stop there.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from hera_eval.agents.harnesses.base import Harness


class Antigravity(Harness):
    name = 'agy'
    key_variable = 'GEMINI_API_KEY'
    envelope = {'jsonrpc': '2.0'}
    default_executable = 'agy'

    def __init__(self, driver):
        super().__init__(driver)
        self.media, self.image_reads = None, 0      # its store of result images, reads of it
        self.schemas, self.schema_reads = None, 0   # its copy of the hera tools' definitions, reads of it

    def command(self, bridge):
        self.bridge = bridge
        return [self.args.executable or self.default_executable, 'acp']

    def start(self):
        driver, args = self.driver, self.args
        driver.rpc('initialize', {'protocolVersion': 1, 'clientCapabilities': {
            'fs': {'readTextFile': False, 'writeTextFile': False}, 'terminal': False}})
        # subscription: the Google login agy keeps in ~/.gemini/antigravity-cli (bound in by agent.sh)
        driver.rpc('authenticate', {'methodId': 'gemini-api-key' if args.auth == 'apikey' else 'oauth-personal'})
        session = driver.rpc('session/new', {'cwd': os.getcwd(), 'mcpServers': [{
            'name': 'hera', 'command': 'python3', 'env': [], 'args': self.bridge}],
            '_meta': {'antigravity': {'systemPrompt': {'append': driver.surface['instructions']}}}})
        driver.thread_id = session['sessionId']
        # (The whole store, not this session's folder: the home directory is new for each
        # episode, and a model that mistypes the long session id gets the harness's own error.)
        self.media = str(Path.home() / '.gemini/antigravity-cli/brain') + '/'
        self.schemas = str(Path.home() / '.gemini/antigravity-cli/mcp/hera') + '/'
        choice = f'{args.model}-{args.effort}'       # a model and its effort are one id here
        offered = [m['modelId'] for m in (session.get('models') or {}).get('availableModels', [])]
        if choice not in offered:
            raise RuntimeError(f'{choice} is not offered: {offered}')
        driver.rpc('session/set_model', {'sessionId': driver.thread_id, 'modelId': choice})
        driver.usage['resolved_model'], driver.usage['resolved_effort'] = args.model, args.effort

    @staticmethod
    def tool_name(call):
        """The tool a call is for: `call_mcp_tool` on the hera server stands for the hera tool it names."""
        name, given = call.get('name'), call.get('rawInput') or {}
        if name == 'call_mcp_tool' and given.get('ServerName') == 'hera' and isinstance(given.get('ToolName'), str):
            return 'mcp_hera_' + given['ToolName']
        return name

    def deliver(self, content):
        driver = self.driver
        if not driver.active:
            driver.turn += 1
            driver.active = True
        driver.turn_id = driver.process.rpc('session/prompt', {'sessionId': driver.thread_id,
                                            'prompt': [{'type': 'text', 'text': content}]})

    def handle(self, event):
        driver = self.driver
        method, params = event.get('method'), event.get('params') or {}
        allowed = self.allowed_tools('mcp_hera_')
        if 'id' in event and method:
            call = params.get('toolCall') or {}
            grant = [o['optionId'] for o in params.get('options') or [] if o.get('kind') == 'allow_once']
            if method == 'session/request_permission' and self.tool_name(call) in allowed and grant:
                driver.process.send({'id': event['id'], 'result': {
                    'outcome': {'outcome': 'selected', 'optionId': grant[0]}}})
                return
            driver.process.send({'id': event['id'], 'error': {'code': -32601,
                                 'message': 'only the ten hera tools are allowed'}})
            raise RuntimeError(f'unexpected harness request: {method} {self.tool_name(call)}')
        update = params.get('update') or {}
        if method == 'session/update' and update.get('sessionUpdate') == 'tool_call':
            path = os.path.normpath(str((update.get('rawInput') or {}).get('Path', '')))
            name = self.tool_name(update)
            reading = name == 'read_file'
            own = reading and path.startswith(self.media)
            schema = reading and path.startswith(self.schemas)
            if name not in allowed and not own and not schema:
                raise RuntimeError(f'harness attempted a tool outside the ten hera tools: {name}'
                                   f' {json.dumps(update.get("rawInput"))[:200]}')
            self.image_reads += own
            self.schema_reads += schema
        if method == 'session/update' and update.get('sessionUpdate') == 'agent_message_chunk':
            said = str((update.get('content') or {}).get('text', ''))
            # a request it gave up on, or a subscription's quota running out ("Individual quota reached")
            if 'agent executor error' in said or 'quota reached' in said.lower():
                raise RuntimeError('harness gave up on a model request: ' + ' '.join(said.split())[:300])
        if 'id' in event and not method:            # the reply to a prompt: that prompt's part of the turn
            if 'error' in event:
                raise RuntimeError(f'turn failed: {event["error"]}')
            usage = (event.get('result') or {}).get('usage') or {}
            driver.usage['input_tokens'] += usage.get('inputTokens', 0) + usage.get('cachedReadTokens', 0)
            driver.usage['cached_input_tokens'] += usage.get('cachedReadTokens', 0)
            driver.usage['output_tokens'] += usage.get('outputTokens', 0)      # thinking included
            if event['id'] == driver.turn_id:
                driver.active = False

    def finish(self):
        self.driver.usage['harness_image_reads'] = self.image_reads
        self.driver.usage['harness_schema_reads'] = self.schema_reads
