"""The harness as one long-lived subprocess that speaks JSON lines on its standard streams."""
from __future__ import annotations

import json
import subprocess
import threading


class HarnessProcess:
    """One long-lived subprocess; a reader thread preserves every native event.

    Every line the harness prints is appended to `agent.jsonl` and put on `events` as
    ('harness', event). When the stream ends, ('exit', None) follows.
    """
    def __init__(self, command, events, out, env=None, envelope=None):
        self.events, self.serial = events, 0
        self.envelope = envelope or {}          # fields every message of the protocol carries
        self.log = (out / 'agent.jsonl').open('w')
        self.err = (out / 'agent.err').open('w')
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=self.err, text=True, bufsize=1, env=env)
        self.reader = threading.Thread(target=self.read, daemon=True)
        self.reader.start()

    def read(self):
        try:
            for line in self.process.stdout:
                self.log.write(line)
                self.log.flush()
                try:
                    self.events.put(('harness', json.loads(line)))
                except ValueError:
                    self.events.put(('error', 'harness emitted non-JSON stdout'))
        finally:
            self.events.put(('exit', None))

    def send(self, message):
        self.process.stdin.write(json.dumps({**self.envelope, **message}) + '\n')
        self.process.stdin.flush()

    def rpc(self, method, params):
        """Send a JSON-RPC request and return its id; the reply arrives on the event stream."""
        self.serial += 1
        self.send({'id': self.serial, 'method': method, 'params': params})
        return self.serial

    def close(self):
        self.process.stdin.close()
        try:
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.reader.join(timeout=5)
        self.process.stdout.close()
        self.log.close()
        self.err.close()
