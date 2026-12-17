"""The barrier between a tool result and the model: what makes steer delivery possible.

The MCP bridge reports here before and after every tool call and waits for `ok`. The driver
releases the result only after it has handed the harness whatever people said during the call,
so under steer the model reads the message before it decides on its next tool call.
"""
from __future__ import annotations

import json
import socket
import threading


class Checkpoints:
    """MCP-result barrier. Its threads never access the simulator connection."""
    def __init__(self, events):
        self.events = events
        self.socket = socket.socket()
        self.socket.bind(('127.0.0.1', 0))
        self.socket.listen()
        self.socket.settimeout(0.5)
        self.port = self.socket.getsockname()[1]
        self.closed = threading.Event()
        self.waiting = []
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def run(self):
        while not self.closed.is_set():
            try:
                connection, _ = self.socket.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            stream = connection.makefile('rwb')
            try:
                data = json.loads(stream.readline())
                release = threading.Event()
                self.waiting.append(release)
                self.events.put(('checkpoint', (data, release)))
                release.wait()
                stream.write(b'ok\n')
                stream.flush()
            except (OSError, ValueError):
                self.events.put(('error', 'bridge checkpoint disconnected'))
            finally:
                stream.close()
                connection.close()

    def close(self):
        self.closed.set()
        for release in self.waiting:
            release.set()
        self.socket.close()
        self.thread.join(timeout=2)
