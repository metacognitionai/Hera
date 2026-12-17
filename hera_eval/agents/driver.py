"""The conversation of one episode, the same for every harness.

The driver connects to the simulator's service as the controller, starts the harness, and then
loops: it hands the harness what people have said, and watches two streams of events, the
harness's own (through `Harness.handle`) and the tool-call checkpoints of the MCP bridge.

Delivery of what people say:
    steer   after every tool call, before its result is released to the model, anything said
            meanwhile is put into the running turn
    queue   a message is delivered only when no turn is running

It writes, in the episode's folder: agent.jsonl and agent.err (the harness's streams),
messages.jsonl (every message with the simulated time it was said and delivered) and usage.json.
"""
from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import time

from hera_eval.agents.checkpoints import Checkpoints
from hera_eval.agents.harnesses import HARNESSES
from hera_eval.agents.mcp_bridge import Service
from hera_eval.agents.process import HarnessProcess


def text_input(messages):
    """What people said, as the text the model reads: one line per message, speaker and time first."""
    return '\n'.join(f'[{m["speaker"]}, {m["time"]:g} s] {json.dumps(m["text"], ensure_ascii=False)}'
                     for m in messages)


class Driver:
    def __init__(self, args):
        self.args = args
        self.events = queue.Queue()
        self.checkpoints = Checkpoints(self.events)
        self.harness = HARNESSES[args.harness](self)
        self.service = None
        self.process = None
        self.surface = None
        self.turn = 0
        self.active = False
        self.thread_id = self.turn_id = None
        self.done = False
        self.sim_time = 0
        self.tool_calls = 0
        self.deferred = []
        self.message_log = (args.out / 'messages.jsonl').open('w')
        (args.out / 'agent.jsonl').touch()
        (args.out / 'agent.err').touch()
        self.usage = {'input_tokens': 0, 'cached_input_tokens': 0, 'output_tokens': 0,
                      'cost_usd': None, 'harness_version': None,
                      'model': args.model, 'effort': args.effort,
                      'harness': args.harness, 'delivery': args.delivery, 'auth': args.auth,
                      'base_url': args.base_url}

    # ---- events -------------------------------------------------------------------------------

    def next_event(self):
        try:
            kind, event = self.events.get(timeout=self.args.timeout)
        except queue.Empty:
            raise TimeoutError('harness produced no events before the timeout') from None
        if kind == 'error':
            raise RuntimeError(event)
        if kind == 'exit':
            raise RuntimeError('harness exited before the episode ended; see agent.err')
        return kind, event

    def rpc(self, method, params):
        """A JSON-RPC request to the harness; returns its result. Other events are kept for the loop."""
        ident = self.process.rpc(method, params)
        while True:
            kind, event = self.next_event()
            if kind == 'harness' and event.get('id') == ident and 'method' not in event:
                if 'error' in event:
                    raise RuntimeError(f'{method}: {event["error"]}')
                return event.get('result') or {}
            # Do not lose turn/completed or tool checkpoints racing an RPC response.
            self.deferred.append((kind, event))

    # ---- what people say ----------------------------------------------------------------------

    def messages(self):
        reply = self.service.request('messages', {'acknowledge': False})
        self.sim_time = reply['time']
        self.done = reply['done']
        return reply['messages']

    def acknowledge(self, messages):
        delivered = time.time()
        self.service.request('messages', {'count': len(messages)})
        for message in messages:
            self.message_log.write(json.dumps({**message, 'said_sim_time': message['time'],
                'delivered_sim_time': self.sim_time, 'delivered_wall_time': delivered,
                'turn_index': self.turn, 'delivery': self.args.delivery}) + '\n')
        self.message_log.flush()

    def deliver(self, messages):
        self.harness.deliver(text_input(messages))
        self.acknowledge(messages)

    # ---- the episode --------------------------------------------------------------------------

    def bridge_command(self):
        args = self.args
        return [args.bridge, '--host', args.host, '--port', str(args.port),
                '--log', args.bridge_log, '--checkpoint-port', str(self.checkpoints.port)]

    def environment(self):
        """The harness's environment: an API credential is supplied only through an explicit binding."""
        env = os.environ.copy()
        keys = {harness.key_variable for harness in HARNESSES.values()}
        source = self.args.api_key_env or self.harness.key_variable
        key = env.get(source)
        for name in (*keys, 'CODEX_API_KEY', source):
            env.pop(name, None)
        if self.args.auth == 'apikey':
            if not key:
                raise ValueError(f'{source} is not configured')
            env[self.harness.key_variable] = key
        self.harness.environment(env)
        env['MCP_TOOL_TIMEOUT'] = '3600000'
        return env

    def start(self):
        args = self.args
        self.service = Service(args.host, args.port)
        connected = self.service.request('connect', {'role': 'controller'})
        if not connected.get('ok'):
            raise RuntimeError('service refused the controller connection')
        self.surface = self.service.request('describe')
        if self.surface['delivery'] != args.delivery:
            raise ValueError('driver and service delivery modes differ')
        version = subprocess.run(args.prefix + [args.executable or self.harness.default_executable, '--version'],
                                 capture_output=True, text=True, timeout=20, check=True)
        self.usage['harness_version'] = version.stdout.strip()
        env = self.environment()
        command = args.prefix + self.harness.command(self.bridge_command())
        self.process = HarnessProcess(command, self.events, args.out, env, self.harness.envelope)
        self.harness.start()

    def loop(self):
        while True:
            if not self.active and not self.deferred:
                messages = self.messages()
                if self.done:
                    break
                if messages:
                    self.deliver(messages)
                else:
                    reply = self.service.request('idle')
                    self.sim_time, self.done = reply['time'], reply['done']
                    continue
            kind, event = self.deferred.pop(0) if self.deferred else self.next_event()
            if kind == 'checkpoint':
                data, release = event
                if data['phase'] == 'before':
                    release.set()
                    continue
                self.tool_calls += 1
                self.sim_time, self.done = data['time'], data['done']
                try:
                    if self.args.delivery == 'steer':
                        messages = self.messages()
                        if messages:
                            self.deliver(messages)
                finally:
                    release.set()
            else:
                self.harness.handle(event)

    def run(self):
        started = time.monotonic()
        try:
            self.start()
            self.loop()
            self.usage['status'] = 'completed'
            return 0
        except Exception as exc:
            self.usage['status'] = 'failed'
            self.usage['error'] = str(exc)
            print(f'run_agent: {exc}', file=sys.stderr)
            return 1
        finally:
            self.checkpoints.close()
            if self.process:
                self.process.close()
            if self.service:
                self.service.stream.close()
            self.message_log.close()
            self.harness.finish()
            self.usage.update(wall_s=round(time.monotonic() - started, 3), turns=self.turn,
                              tool_calls=self.tool_calls, sim_time=self.sim_time)
            (self.args.out / 'usage.json').write_text(json.dumps(self.usage, indent=2) + '\n')
