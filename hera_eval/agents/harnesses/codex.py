"""Codex, driven through `codex app-server` (JSON-RPC over stdio).

Steer: `turn/steer` adds input to the running turn. Queue: the next `turn/start`.
Every Codex feature other than the ten tools is switched off by configuration, and any request
or item that is not a hera tool call fails the episode.
"""
from __future__ import annotations

import json

from hera_eval.agents.harnesses.base import Harness

DISABLED = (
    'shell_tool', 'unified_exec', 'view_image', 'multi_agent', 'multi_agent_v2',
    'apps', 'plugins', 'plugin_discovery_prefetch', 'skill_search', 'memories',
    'goals', 'sleep_tool', 'image_generation', 'browser_use', 'computer_use',
    'in_app_browser', 'workspace_dependencies', 'code_mode',
    'browser_use_external', 'remote_plugin', 'skill_mcp_dependency_install',
    'code_mode_tool_search', 'hooks', 'tool_suggest', 'recommended_plugins',
)
FOREIGN_ITEMS = ('commandExecution', 'fileChange', 'webSearch', 'imageGeneration', 'dynamicToolCall',
                 'collabAgentToolCall')


class Codex(Harness):
    name = 'codex'
    key_variable = 'OPENAI_API_KEY'
    default_executable = 'codex'

    def command(self, bridge):
        args = self.args
        config = {
            'model_reasoning_effort': args.effort, 'web_search': 'disabled',
            'project_doc_max_bytes': 0, 'skills.bundled.enabled': False,
            'features.skip_host_skill_discovery': True,
            'tools.update_plan.enabled': False,
            'tools.experimental_request_user_input.enabled': False,
            'agents.enabled': False, 'orchestrator.mcp.enabled': False,
            'mcp_servers.hera.command': 'python3', 'mcp_servers.hera.args': bridge,
            'mcp_servers.hera.tool_timeout_sec': 3600,
            'mcp_servers.hera.default_tools_approval_mode': 'approve',
        }
        config.update({f'features.{name}': False for name in DISABLED})
        if args.auth == 'apikey':
            config.update({'model_provider': 'hera_api',
                           'model_providers.hera_api.name': 'OpenAI API',
                           'model_providers.hera_api.base_url': 'https://api.openai.com/v1',
                           'model_providers.hera_api.env_key': 'OPENAI_API_KEY',
                           'model_providers.hera_api.wire_api': 'responses'})
        result = [args.executable or self.default_executable, 'app-server', '--strict-config']
        for key, value in config.items():
            result += ['-c', f'{key}={json.dumps(value)}']
        return result

    def start(self):
        driver, args = self.driver, self.args
        driver.rpc('initialize', {'clientInfo': {'name': 'hera', 'version': '1'},
                                  'capabilities': {'experimentalApi': True}})
        driver.process.send({'method': 'initialized'})
        if args.auth == 'subscription':
            account = driver.rpc('account/read', {'refreshToken': False})
            actual = (account.get('account') or {}).get('type')
            if actual != 'chatgpt':
                raise RuntimeError(f'expected chatgpt authentication, got {actual}')
        response = driver.rpc('thread/start', {'model': args.model, 'ephemeral': True,
            'baseInstructions': driver.surface['instructions'],
            'approvalPolicy': 'never', 'sandbox': 'read-only'})
        driver.thread_id = response['thread']['id']
        driver.usage['resolved_model'] = response.get('model')
        driver.usage['resolved_effort'] = response.get('reasoningEffort')
        if response.get('model', args.model) != args.model:
            raise RuntimeError('Codex resolved a different model')
        if response.get('reasoningEffort', args.effort) != args.effort:
            raise RuntimeError('Codex resolved a different reasoning effort')

    def deliver(self, content):
        driver = self.driver
        inputs = [{'type': 'text', 'text': content}]
        if driver.active:
            driver.rpc('turn/steer', {'threadId': driver.thread_id,
                       'expectedTurnId': driver.turn_id, 'input': inputs})
        else:
            driver.turn += 1
            response = driver.rpc('turn/start', {'threadId': driver.thread_id, 'input': inputs,
                                  'model': self.args.model, 'effort': self.args.effort})
            driver.turn_id = response['turn']['id']
            driver.active = True

    def handle(self, event):
        driver = self.driver
        method, params = event.get('method'), event.get('params') or {}
        if 'id' in event and method:
            # No approval UI or auxiliary tools are part of this benchmark.
            driver.process.send({'id': event['id'], 'error': {'code': -32601,
                                 'message': 'only the ten hera tools are allowed'}})
            raise RuntimeError(f'unexpected harness request: {method}')
        if method == 'item/started':
            item = params.get('item') or {}
            if item.get('type') == 'mcpToolCall':
                if item.get('server') != 'hera' or item.get('tool') not in self.allowed_tools():
                    raise RuntimeError('harness attempted a tool outside the ten hera tools')
            elif item.get('type') in FOREIGN_ITEMS:
                raise RuntimeError('harness attempted a non-hera tool')
        if method == 'thread/tokenUsage/updated':
            total = params['tokenUsage']['total']
            driver.usage.update(input_tokens=total['inputTokens'],
                                cached_input_tokens=total['cachedInputTokens'],
                                output_tokens=total['outputTokens'])
        if method == 'turn/completed':
            if params['turn']['status'] != 'completed':
                raise RuntimeError(f'turn failed: {params["turn"]}')
            driver.active = False
