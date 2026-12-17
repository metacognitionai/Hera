"""Serve a `HeraEnv` over websockets: the MODEL process connects and drives the episode loop.

    server = HeraEnvServer(env, metadata={'episode': 'E08_thick_book@kujiale_0075'})
    server.serve('0.0.0.0', 8765)      # blocks; the calling thread runs every env call

Protocol: `vla.protocol` (metadata frame on connect, then one msgpack request -> one reply;
``spec`` / ``reset`` / ``step`` / ``close`` / ``ping``). The matching client is `vla.client.HeraEnvClient`.

Threading. Isaac Sim must be driven from the thread that booted it, and one env step can take far
longer than a websocket keepalive interval (the first ``reset`` boots Isaac: minutes). So the socket
I/O runs on background threads (websockets' sync server: one thread per connection, pings answered by
the connection's own reader thread) and hands each env request to the thread that called `serve()` /
`run()` through a queue; that thread executes it and hands the reply back. The env is therefore only
ever touched by that one thread, and a slow step never starves the connection.

Sessions. One client drives the env at a time; a second connection gets a ``ServerBusy`` error frame
instead of the metadata and is closed (code 1013). ``close`` ends the session and keeps the env (the
next client continues with the same, booted env and should ``reset``); ``close`` with
``shutdown: true`` also stops the server and closes the env when the server was built with
``allow_client_shutdown=True``. An opt-in end_reason='agent_stop' on a shutdown seals the native case trajectory at its
current clock (no physics/render); the reply reports the actual end_reason, already_ended and
native termination. Existing native ends win. Other requested end reasons are rejected.
Plain close remains a session disconnect.
A dropped connection only ends the session: an in-flight request still
completes (its reply is discarded) and the server waits for the next client.

Errors never take the server down: a malformed frame, an unknown command, a ``step`` before the first
``reset`` (``ResetRequired``) or after the episode terminated / was truncated (``EpisodeOver``: reset
first), or any exception raised by the env becomes an error reply (``ok: False``, error type,
message; the server-side traceback only with ``debug_errors=True``, it is always logged here) and the
connection stays open. Only KeyboardInterrupt / SystemExit stop `run()`.

Episode bookkeeping: ``on_episode_end(env, record)`` (optional) runs on the env thread whenever an
episode ends (a step returned terminated / truncated, or a new ``reset`` / ``close`` / shutdown cut it
short), e.g. to write the privileged evaluator summary server-side; nothing privileged is ever added
to a reply by the server itself.
"""

from __future__ import annotations

import concurrent.futures
import http
import logging
import queue
import threading
import time
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

import websockets
import websockets.sync.server

from . import protocol as P

logger = logging.getLogger(__name__)


def _http_response(connection, status: http.HTTPStatus, text: str):
    """A plain HTTP response from ``process_request`` (websockets >= 13 ``respond``, 11/12 ``protocol.reject``)."""
    respond = getattr(connection, 'respond', None)
    if callable(respond):
        return respond(status, text)
    return connection.protocol.reject(status, text)


def _wait_for_peer_close(connection, timeout: float) -> None:
    """Wait up to `timeout` s for the peer to close (discarding anything it sends meanwhile)."""
    deadline = time.monotonic() + timeout
    try:
        while time.monotonic() < deadline:
            connection.recv(timeout=max(0.01, deadline - time.monotonic()))
    except Exception:  # noqa: BLE001 - ConnectionClosed (what we wait for) or TimeoutError
        pass


def _request_path(request) -> str:
    return str(getattr(request, 'path', '') or '').split('?', 1)[0]


class HeraEnvServer:
    """Websocket server around one env (module docstring).

    ``env``: anything with the HeraEnv interface (``spec()``, ``reset(seed, options)``,
    ``step(action)``, ``close()``). ``metadata``: extra keys for the metadata frame.
    ``api_key``: when set, the websocket handshake must carry ``Authorization: Api-Key <key>``
    (OpenPI's header). ``close_env_on_exit``: `run()` closes the env when it returns.
    ``idle_fn``: called on the env thread every ``idle_interval`` s without requests (None: nothing;
    note that updating a Kit app while the timeline plays steps physics). ``debug_errors``: error
    replies carry the server traceback (off by default: it discloses server paths; the server logs it)."""

    def __init__(self, env, *, metadata: Optional[Mapping[str, Any]] = None, api_key: Optional[str] = None,
                 allow_client_shutdown: bool = True, close_env_on_exit: bool = True,
                 on_episode_end: Optional[Callable[[Any, Dict[str, Any]], None]] = None,
                 idle_fn: Optional[Callable[[], None]] = None, idle_interval: float = 0.25,
                 max_message_bytes: Optional[int] = None, debug_errors: bool = False):
        self.env = env
        self.debug_errors = bool(debug_errors)
        self.extra_metadata = dict(metadata or {})
        self.api_key = api_key
        self.allow_client_shutdown = bool(allow_client_shutdown)
        self.close_env_on_exit = bool(close_env_on_exit)
        self.on_episode_end = on_episode_end
        self.idle_fn = idle_fn
        self.idle_interval = float(idle_interval)
        self.max_message_bytes = max_message_bytes
        self._requests: 'queue.Queue[Tuple[dict, concurrent.futures.Future]]' = queue.Queue()
        self._stop = threading.Event()
        self._finished = threading.Event()
        self._session = threading.Lock()
        self._busy = threading.Event()
        self._connection = None
        self._inflight = 0
        self._inflight_lock = threading.Lock()
        self._ws_server = None
        self._io_thread: Optional[threading.Thread] = None
        self._address: Optional[Tuple[str, int]] = None
        self._env_closed = False
        # counters (env thread writes, I/O threads read: plain ints/bools are fine under the GIL)
        self.sessions = 0
        self.resets = 0
        self.steps = 0
        self.episode_active = False
        self._has_reset = False
        self._last_end: Optional[Dict[str, Any]] = None
        self._episode = self._new_episode_record()

    # ------------------------------------------------------------------ lifecycle
    @property
    def address(self) -> Optional[Tuple[str, int]]:
        """(host, port) actually bound (port 0 -> the ephemeral port), once `start` ran."""
        return self._address

    @property
    def uri(self) -> Optional[str]:
        if self._address is None:
            return None
        host, port = self._address
        host = '127.0.0.1' if host in ('0.0.0.0', '') else ('::1' if host == '::' else host)
        return f'ws://{f"[{host}]" if ":" in host else host}:{port}'

    def start(self, host: str = '0.0.0.0', port: int = P.DEFAULT_ENV_PORT) -> Tuple[str, int]:
        """Bind and start the socket I/O thread (env requests queue up until `run` executes them)."""
        if self._ws_server is not None:
            return self._address
        self._ws_server = websockets.sync.server.serve(
            self._handle_connection, host, int(port), compression=None, max_size=self.max_message_bytes,
            process_request=self._process_request)
        sockname = self._ws_server.socket.getsockname()
        self._address = (str(sockname[0]), int(sockname[1]))
        self._io_thread = threading.Thread(target=self._ws_server.serve_forever, name='hera-env-server-io',
                                           daemon=True)
        self._io_thread.start()
        logger.info('HERA env server listening on %s', self.uri)
        return self._address

    def serve(self, host: str = '0.0.0.0', port: int = P.DEFAULT_ENV_PORT,
              ready: Optional[Callable[['HeraEnvServer'], None]] = None) -> None:
        """`start` + `run`: blocks until a client shutdown, `shutdown()` or Ctrl-C."""
        self.start(host, port)
        if ready is not None:
            ready(self)
        self.run()

    def run(self) -> None:
        """Execute queued env requests on the calling thread until the server stops."""
        try:
            while not self._stop.is_set():
                try:
                    request, future = self._requests.get(timeout=self.idle_interval)
                except queue.Empty:
                    if self.idle_fn is not None:
                        try:
                            self.idle_fn()
                        except Exception:  # noqa: BLE001
                            logger.exception('idle_fn failed')
                    continue
                if not future.set_running_or_notify_cancel():
                    continue
                self._busy.set()
                try:
                    future.set_result(self.handle(request))
                except BaseException as exc:  # KeyboardInterrupt / SystemExit escape handle()
                    future.set_result(P.make_error(request, P.SHUTTING_DOWN, f'server stopped: {exc!r}'))
                    raise
                finally:
                    self._busy.clear()
        except KeyboardInterrupt:
            logger.info('HERA env server interrupted')
        finally:
            self._finish()

    def shutdown(self) -> None:
        """Ask `run` to return (thread-safe)."""
        self._stop.set()

    def _finish(self):
        self._stop.set()
        self._drain()
        self._finished.set()   # from now on an I/O thread cancels what it queues
        self._drain()
        # let the active session send its last reply (e.g. the close ack) before the socket goes away
        deadline = time.monotonic() + 5.0
        while self._inflight > 0 and time.monotonic() < deadline:
            time.sleep(0.01)
        connection = self._connection
        if connection is not None:
            try:
                connection.close(1001, 'server shutting down')
            except Exception:  # noqa: BLE001
                pass
        if self._ws_server is not None:
            try:
                self._ws_server.shutdown()
            except Exception:  # noqa: BLE001
                logger.exception('websocket server shutdown failed')
        if self._io_thread is not None:
            self._io_thread.join(timeout=5.0)
        self._end_episode('server_shutdown')
        if self.close_env_on_exit and not self._env_closed:
            self._env_closed = True
            try:
                self.env.close()
            except Exception:  # noqa: BLE001
                logger.exception('env.close() failed')

    def _drain(self):
        """Fail whatever is still queued."""
        while True:
            try:
                request, future = self._requests.get_nowait()
            except queue.Empty:
                return
            if future.set_running_or_notify_cancel():
                future.set_result(P.make_error(request, P.SHUTTING_DOWN, 'the server is shutting down'))

    # ------------------------------------------------------------------ metadata / handshake
    def metadata(self) -> Dict[str, Any]:
        meta = {
            'protocol': P.PROTOCOL, 'protocol_version': P.PROTOCOL_VERSION, 'server': type(self).__name__,
            'commands': list(P.ENV_COMMANDS), 'env': type(self.env).__name__, 'session': self.sessions,
            'episode_active': bool(self.episode_active), 'resets': int(self.resets), 'steps': int(self.steps),
            'allow_client_shutdown': self.allow_client_shutdown,
        }
        meta.update(self.extra_metadata)
        return P.to_wire(meta)

    def _process_request(self, connection, request):
        if _request_path(request) == P.HEALTH_PATH:
            return _http_response(connection, http.HTTPStatus.OK, 'OK\n')
        if self.api_key:
            header = request.headers.get('Authorization', '') if getattr(request, 'headers', None) else ''
            if header != f'Api-Key {self.api_key}':
                return _http_response(connection, http.HTTPStatus.UNAUTHORIZED, 'missing or wrong API key\n')
        return None

    # ------------------------------------------------------------------ I/O threads
    def _handle_connection(self, connection) -> None:
        peer = getattr(connection, 'remote_address', None)
        if not self._session.acquire(blocking=False):
            logger.info('rejecting %s: a client is already connected', peer)
            try:
                connection.send(P.packb({'ok': False, 'protocol': P.PROTOCOL, 'protocol_version': P.PROTOCOL_VERSION,
                                         'error': {'type': P.SERVER_BUSY, 'traceback': None,
                                                   'message': 'another client is driving this env; retry later'}}))
                # let the client read the frame and hang up first: a websockets-12 sync client drops frames
                # still queued when the peer's close arrives
                _wait_for_peer_close(connection, 2.0)
                connection.close(P.CLOSE_BUSY, 'busy')
            except Exception:  # noqa: BLE001
                pass
            return
        try:
            self.sessions += 1
            self._connection = connection
            logger.info('session %d: client %s connected', self.sessions, peer)
            connection.send(P.packb(self.metadata()))
            while not self._stop.is_set():
                try:
                    frame = connection.recv()
                except websockets.exceptions.ConnectionClosed:
                    break
                with self._inflight_lock:
                    self._inflight += 1
                try:
                    reply = self._reply_to(frame)
                    try:
                        encode_started = time.perf_counter()
                        payload = self._encode(reply)
                        encoded_ms = (time.perf_counter()-encode_started)*1000
                        send_started = time.perf_counter()
                        connection.send(payload)
                        self._record_transport_timing(reply, encoded_ms, (time.perf_counter()-send_started)*1000, len(payload))
                    except websockets.exceptions.ConnectionClosed:
                        logger.info('client %s left before the reply to %r', peer, reply.get('cmd'))
                        break
                finally:
                    with self._inflight_lock:
                        self._inflight -= 1
                if reply.get('cmd') == 'close' and reply.get('ok'):
                    connection.close(1000, 'session closed')
                    break
        except websockets.exceptions.ConnectionClosed:
            pass
        except Exception:  # noqa: BLE001 - never let a connection thread kill the server
            logger.exception('connection handler failed')
        finally:
            logger.info('session %d: client %s disconnected', self.sessions, peer)
            self._connection = None
            self._session.release()

    def _record_transport_timing(self, reply, encode_ms, send_ms, wire_bytes):
        """Record final encoding/send durations outside the wire frame being measured."""
        log_file = getattr(self.env, 'log_file', None)
        if not log_file:
            return
        from pathlib import Path
        import json
        path = Path(log_file).with_name(Path(log_file).stem+'_rpc-timing.jsonl')
        path.parent.mkdir(parents=True, exist_ok=True)
        record = {'schema': 'hera.rpc-timing/v1', 'cmd': reply.get('cmd'), 'id': reply.get('id'),
                  'wall_time': time.time(), 'encode_ms': round(encode_ms, 3),
                  'send_ms': round(send_ms, 3), 'wire_bytes': wire_bytes,
                  'server_timing': reply.get('server_timing', {})}
        if reply.get('cmd') == 'navigate':
            record['navigation_row_timing'] = self._navigation_row_timing(reply)
        with path.open('a') as stream:
            stream.write(json.dumps(record, separators=(',', ':'))+'\n')

    @staticmethod
    def _navigation_row_timing(reply):
        """Summarize existing row measurements for the sidecar only; never mutate the reply.

        Each row total_ms includes its named components. All row durations are
        nested in server_timing.env_ms (and server_timing.total_ms when present).
        Only returned rows are observable here: an error without rows may have
        executed work, so missing rows must not be reported as zero executed work.
        """
        import math
        rows = reply.get('rows')
        available = isinstance(rows, (list, tuple))
        samples, counts, invalid, covered = {}, {}, [], 0
        for index, row in enumerate(rows if available else ()):
            info = row.get('info') if isinstance(row, Mapping) else None
            timing = info.get('runtime_timing_ms') if isinstance(info, Mapping) else None
            if not isinstance(timing, Mapping):
                continue
            valid_row = False
            for component, value in timing.items():
                if (isinstance(value, bool) or not isinstance(value, (int, float))
                        or not math.isfinite(value) or value < 0):
                    invalid.append({'row_index': index, 'component': str(component),
                                    'reason': 'not_finite_nonnegative_number'})
                    continue
                samples.setdefault(component, []).append(value)
                counts[component] = counts.get(component, 0) + 1
                valid_row = True
            covered += int(valid_row)
        return {'schema': 'hera.navigation-row-timing/v1',
                'aggregation': 'sum_of_returned_rows_only',
                'rows_available': available,
                'rows_returned': len(rows) if available else None,
                'rows_with_timing': covered,
                'runtime_ms_sum': {key: round(math.fsum(values), 3) for key, values in samples.items()},
                'component_row_counts': counts, 'invalid_values': invalid,
                'total_ms_includes_components': True,
                'included_in_server_env_ms': True}

    def _encode(self, reply: Mapping) -> bytes:
        try:
            return P.packb(reply)
        except Exception as exc:  # noqa: BLE001
            logger.exception('could not encode the reply to %r', reply.get('cmd'))
            return P.packb(P.make_error(reply, P.ENCODE_ERROR, f'the reply could not be encoded: {exc!r}'))

    def _reply_to(self, frame) -> Dict[str, Any]:
        if isinstance(frame, str):
            return P.make_error(None, P.BAD_REQUEST, 'expected a binary msgpack frame, got a text frame')
        try:
            request = P.unpackb(frame)
        except Exception as exc:  # noqa: BLE001
            return P.make_error(None, P.BAD_REQUEST, f'the frame is not valid msgpack: {exc!r}')
        invalid = P.validate_request(request)
        if invalid is not None:
            return invalid
        if request['cmd'] == 'ping':
            return P.make_reply(request, episode_active=bool(self.episode_active), resets=int(self.resets),
                                steps=int(self.steps), busy=self._busy.is_set(), session=self.sessions)
        if self._stop.is_set():
            return P.make_error(request, P.SHUTTING_DOWN, 'the server is shutting down')
        future: concurrent.futures.Future = concurrent.futures.Future()
        queued = time.monotonic()
        self._requests.put((dict(request), future))
        while True:
            try:
                reply = future.result(timeout=0.5)
                break
            except concurrent.futures.TimeoutError:
                if self._finished.is_set() and future.cancel():
                    return P.make_error(request, P.SHUTTING_DOWN, 'the server is shutting down')
        timing = reply.setdefault('server_timing', {})
        if isinstance(timing, dict):
            timing['total_ms'] = round((time.monotonic() - queued) * 1000.0, 3)
        return reply

    # ------------------------------------------------------------------ env thread
    def handle(self, request: Mapping) -> Dict[str, Any]:
        """Execute one (validated) env request and return its reply; never raises for env errors."""
        invalid = P.validate_request(request)
        if invalid is not None:
            return invalid
        cmd = request['cmd']
        started = time.monotonic()
        try:
            if cmd == 'spec':
                reply = P.make_reply(request, spec=P.to_wire(self.env.spec()))
            elif cmd == 'reset':
                reply = self._reset(request)
            elif cmd == 'step':
                reply = self._step(request)
            elif cmd == 'observe':
                reply = self._observe(request)
            elif cmd == 'navigate':
                reply = self._navigate(request)
            elif cmd == 'cancel_navigation':
                reply = self._cancel_navigation(request)
            elif cmd == 'close':
                reply = self._close(request)
            else:  # ping, answered here too when handle() is called directly
                reply = P.make_reply(request, episode_active=bool(self.episode_active), resets=int(self.resets),
                                     steps=int(self.steps), busy=False, session=self.sessions)
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception as exc:  # noqa: BLE001 - reported to the client, the server lives on
            logger.warning('%s failed: %r', cmd, exc, exc_info=True)
            reply = P.error_from_exception(request, exc, include_traceback=self.debug_errors)
        reply['server_timing'] = {'env_ms': round((time.monotonic() - started) * 1000.0, 3),
                                  'runtime_ms': (reply.get('info') or {}).get('runtime_timing_ms', {})}
        return reply

    def _reset(self, request):
        if self.episode_active:
            self._end_episode('reset')
        obs, info = self.env.reset(seed=request.get('seed'), options=request.get('options'))
        self._has_reset = True
        self.resets += 1
        self.episode_active = True
        self._episode = self._new_episode_record(seed=request.get('seed'), options=request.get('options'))
        self._episode['last_info'] = info
        return P.make_reply(request, obs=P.to_wire(obs), info=P.to_wire(info))

    def _step(self, request):
        if not self._has_reset:
            return P.make_error(request, P.RESET_REQUIRED, 'call reset before step')
        if not self.episode_active:
            reason = (self._last_end or {}).get('end_reason')
            return P.make_error(request, P.EPISODE_OVER, f'the episode ended ({reason}): call reset before stepping again')
        if 'capture' in request:
            obs, reward, terminated, truncated, info = self.env.step(request['action'], capture=request['capture'])
        else:
            obs, reward, terminated, truncated, info = self.env.step(request['action'])
        self._account_step(reward, terminated, truncated, info)
        return P.make_reply(request, obs=P.to_wire(obs), reward=float(reward), terminated=bool(terminated),
                            truncated=bool(truncated), info=P.to_wire(info))

    def _account_step(self, reward, terminated, truncated, info):
        self.steps += 1
        record = self._episode
        record['steps'] += 1
        record['return'] += float(reward)
        record['last_info'] = info
        if terminated or truncated:
            record['terminated'], record['truncated'] = bool(terminated), bool(truncated)
            if isinstance(info, Mapping) and info.get('end_reason') is not None:
                record['env_end_reason'] = info.get('end_reason')
            self._end_episode('terminated' if terminated else 'truncated')

    def _navigate(self, request):
        if not self._has_reset:
            return P.make_error(request, P.RESET_REQUIRED, 'call reset before navigate')
        if not self.episode_active and request.get('navigation_id') is None:
            return P.make_error(request, P.EPISODE_OVER, 'episode ended; cannot start navigation')
        def accounted(row):
            self._account_step(row['reward'], row['terminated'], row['truncated'], row['info'])
        result = self.env.navigate(_on_step=accounted,
            **{k: request[k] for k in ('x', 'y', 'theta', 'navigation_id', 'max_steps') if k in request})
        return P.make_reply(request, **P.to_wire(result))

    def _cancel_navigation(self, request):
        if not self._has_reset:
            return P.make_error(request, P.RESET_REQUIRED, 'call reset before cancel_navigation')
        return P.make_reply(request, **P.to_wire(self.env.cancel_navigation(request['navigation_id'])))

    def _observe(self, request):
        if not self._has_reset:
            return P.make_error(request, P.RESET_REQUIRED, 'call reset before observe')
        if not self.episode_active:
            return P.make_error(request, P.EPISODE_OVER, 'the episode ended: no further camera capture')
        obs, info = self.env.observe()
        return P.make_reply(request, obs=P.to_wire(obs), info=P.to_wire(info))

    def _close(self, request):
        shutdown = bool(request.get('shutdown')) and self.allow_client_shutdown
        final = {}
        if 'end_reason' in request:
            if request['end_reason'] != 'agent_stop':
                return P.make_error(request, P.BAD_REQUEST, 'the only supported requested end_reason is agent_stop')
            if not shutdown:
                return P.make_error(request, P.BAD_REQUEST, 'agent_stop requires an authorized shutdown')
            if not self._has_reset:
                return P.make_error(request, P.RESET_REQUIRED, 'call reset before finishing an episode')
            finish = getattr(self.env, 'finish_episode', None)
            if not callable(finish):
                raise RuntimeError('the environment does not support explicit trajectory finalization')
            final = dict(finish(reason='agent_stop'))
            if not final.get('end_reason') or not final.get('termination', {}).get('done'):
                raise RuntimeError('the environment did not confirm trajectory finalization')
            if self.episode_active:
                self._episode['env_end_reason'] = final['end_reason']
                info = dict(self._episode.get('last_info') or {})
                info['end_reason'] = final['end_reason']
                self._episode['last_info'] = info
                self._end_episode(final['end_reason'])
        if shutdown:
            self._stop.set()  # run() returns after this request, then closes the env
        return P.make_reply(request, shutdown=shutdown,
                            shutdown_refused=bool(request.get('shutdown')) and not shutdown, **final)

    # ------------------------------------------------------------------ episode records
    def _new_episode_record(self, seed=None, options=None) -> Dict[str, Any]:
        return {'index': self.resets, 'seed': seed, 'options': options, 'steps': 0, 'return': 0.0,
                'terminated': False, 'truncated': False, 'started_wall': time.time(), 'last_info': None}

    def _end_episode(self, reason: str) -> None:
        if not self.episode_active:
            return
        self.episode_active = False
        record = dict(self._episode)
        record['end_reason'] = reason
        record['wall_s'] = round(time.time() - record.pop('started_wall', time.time()), 3)
        self._last_end = {'end_reason': record.get('env_end_reason') or reason}
        if self.on_episode_end is not None:
            try:
                self.on_episode_end(self.env, record)
            except Exception:  # noqa: BLE001
                logger.exception('on_episode_end failed')


def serve_in_thread(server: HeraEnvServer, host: str = '127.0.0.1', port: int = 0) -> threading.Thread:
    """Start `server` with its env thread on a daemon thread (tests / pure-Python envs only: Isaac
    must run on the thread that booted it, so a HeraEnv is served with `HeraEnvServer.serve`)."""
    server.start(host, port)
    thread = threading.Thread(target=server.run, name='hera-env-server-env', daemon=True)
    thread.start()
    return thread
