# SPDX-License-Identifier: MIT OR Apache-2.0
"""The service: takes the unit's requests over TCP, separates one sample at a time, sends the stems back.

While a sample waits or is separated, a progress record goes out every few seconds: the unit gives up after 20 s
without one. While it is separated, the record says how far it is ("separating, 42%, 12 s") each time that changes,
at most once a second. One request at a time is separated (a GPU has room for one), the others wait their turn. The
samples to split ahead of time (ahead.py) are separated while nobody waits.
"""
import contextlib
import hmac
import inspect
import socketserver
import threading
import time

from . import protocol, wav
from .ahead import key_of

KEEPALIVE = 5.0             # seconds between progress records while working
STEP = 1.0                  # the least time between records that say a new percentage
READ_TIMEOUT = 30.0         # the longest the unit may pause while it sends its request
UPLOADS = 4                 # requests taken at once, from their file to their answer: more are refused before their file


LOG_FILE = None             # also written there when set (--log), for a service that runs without a window


def log(message):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + message
    print(line, flush=True)
    if LOG_FILE:
        try:
            with open(LOG_FILE, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError:
            pass


class Service:
    def __init__(self, separator, token, max_seconds=64.0, ahead=None):
        """`ahead` keeps the samples split ahead of time, None for a service that does not."""
        self.separator, self.token, self.max_seconds = separator, token, max_seconds
        self.ahead = ahead
        self.busy = threading.Lock()
        self.uploads = threading.BoundedSemaphore(UPLOADS)
        try:
            self.told = "on_progress" in inspect.signature(separator).parameters
        except (TypeError, ValueError):
            self.told = False
        # the largest file a sample of max_seconds can be: 96 kHz, stereo, 32 bits, and room for the WAV's chunks
        self.max_bytes = int(max_seconds * 96000 * 2 * 4) + (1 << 20)

    def start(self):
        if self.ahead:
            self.ahead.start(self.run)

    def stop(self):
        if self.ahead:
            self.ahead.stop()

    def allowed(self, token):
        return self.token is None or hmac.compare_digest(token.encode("utf-8"), self.token.encode("utf-8"))

    def handle(self, sock, who):
        """One connection: a request and its answer. Never raises."""
        began = time.monotonic()
        try:
            sock.settimeout(READ_TIMEOUT)
            request = protocol.read_head(sock)
        except (protocol.ProtocolError, ConnectionError, OSError) as e:
            log("%s: not a request (%s)" % (who, e))
            return self.reply(sock, protocol.error("not understood"))
        known = request.version == protocol.VERSION or (request.version == protocol.AHEAD and self.ahead is not None)
        if known and request.count == 0 and not request.size:
            if not self.allowed(request.token):
                log("%s: a check, wrong token" % who)
                return self.reply(sock, protocol.error("wrong token"))
            if request.version == protocol.AHEAD:
                self.ahead.forget(request.name)
            return self.reply(sock, protocol.DONE)
        label = "%s: %r, %d stems" % (who, request.name[:80], request.count)
        # Everything is checked before the file is read, and a refused file is read only to be thrown away, so that the
        # unit hears why. One too large for the service is not read at all.
        if request.size > self.max_bytes:
            log("%s: refused, a file of %d bytes" % (label, request.size))
            return self.reply(sock, protocol.error("over %g seconds" % self.max_seconds))
        if request.version == protocol.AHEAD and not known:
            log("%s: refused, it does not split ahead" % label)
            return self.refuse(sock, request, "not split ahead here")
        if not known or request.count not in protocol.NAMES:
            log("%s: refused, version %d" % (label, request.version))
            return self.refuse(sock, request, "not understood (version %d)" % request.version)
        if not self.allowed(request.token):
            log("%s: refused, wrong token" % label)
            return self.refuse(sock, request, "wrong token")
        if not self.uploads.acquire(blocking=False):
            log("%s: refused, too many samples are in" % label)
            return self.refuse(sock, request, "busy, try again")
        try:                            # its place is held until it is answered: no more samples than that in memory
            self.take(sock, request, label, began)
        finally:
            self.uploads.release()

    def take(self, sock, request, label, began):
        """A request that may come in: its file read, separated, and its stems sent."""
        try:
            request.data = protocol.exact(sock, request.size)
        except (ConnectionError, OSError) as e:
            log("%s: the unit hung up while it sent its sample (%s)" % (label, e))
            return
        try:
            samples, fmt = wav.read(request.data)
        except wav.WavError as e:
            log("%s: refused, %s" % (label, e))
            return self.reply(sock, protocol.error("not a WAV it can read: %s" % e))
        seconds = len(samples) / fmt.rate
        if seconds > self.max_seconds:
            log("%s: refused, %.1f s" % (label, seconds))
            return self.reply(sock, protocol.error("over %g seconds" % self.max_seconds))
        log("%s: %.1f s at %d Hz, %d bits, %d channels" % (label, seconds, fmt.rate, fmt.bits, fmt.channels))
        if request.version == protocol.AHEAD:
            try:
                key = self.ahead.put(request.count, request.data)
            except OSError as e:
                log("%s: not kept, %s" % (label, e))
                return self.reply(sock, protocol.error("no room to keep it"))
            log("%s: to split ahead, %s" % (label, key[:8]))
            return self.reply(sock, protocol.key(key) + protocol.DONE)
        key = key_of(request.count, request.data)
        try:
            stems = self.separate(sock, samples, fmt, request.count, key)
        except (ConnectionError, OSError) as e:
            log("%s: the unit hung up (%s)" % (label, e))
            return
        except Exception as e:                              # a model that fails says so to the unit
            log("%s: failed, %s: %s" % (label, type(e).__name__, e))
            return self.reply(sock, protocol.error(("separation failed: %s" % e)[:120]))
        try:
            for name in protocol.NAMES[request.count]:
                sock.sendall(protocol.stem(name, stems[name]))
            sock.sendall(protocol.DONE)
        except OSError as e:
            log("%s: the unit hung up while the stems were sent (%s)" % (label, e))
            return
        if self.ahead:
            self.ahead.forget(key)          # the unit has them
        log("%s: done in %.1f s" % (label, time.monotonic() - began))

    def run(self, samples, rate, count, on_progress):
        """The stems' samples, once it is this sample's turn."""
        with self.busy:
            on_progress(None)
            self.separator.load()
            if self.told:
                return self.separator(samples, rate, count, on_progress=on_progress)
            return self.separator(samples, rate, count)

    def separate(self, sock, samples, fmt, count, key):
        """The stems as WAV files, with progress records sent every few seconds while it waits its turn and while it
        works. The ones split ahead are used when they are there."""
        result, failure = {}, []
        state = {"step": "waiting for another sample to be done", "done": None}

        def progressed(part):
            state.setdefault("since", time.monotonic())
            state["done"] = part
            state["step"] = "separating"

        def work():
            try:
                with self.ahead.requested(key) if self.ahead else contextlib.nullcontext():
                    stems = self.ahead.take(key, progressed) if self.ahead else None
                    if stems is None:
                        parts = self.run(samples, fmt.rate, count, progressed)
                        stems = {name: wav.write(parts[name], fmt) for name in protocol.NAMES[count]}
                    result.update(stems)
            except BaseException as e:
                failure.append(e)
        worker = threading.Thread(target=work, daemon=True)
        sock.sendall(protocol.progress("separating"))
        worker.start()
        sent_at, sent_percent = time.monotonic(), None
        while True:
            worker.join(min(STEP, KEEPALIVE))
            if not worker.is_alive():
                break
            now = time.monotonic()
            percent = None if state["done"] is None else int(100 * state["done"])
            if state["step"] == "separating" and percent is not None and percent != sent_percent and now - sent_at >= STEP:
                message = "separating, %d%%, %d s" % (percent, now - state["since"])
            elif now - sent_at >= KEEPALIVE:
                if state["step"] != "separating":
                    message = state["step"]
                elif percent is None:
                    message = "separating, %d s" % (now - state["since"])
                else:
                    message = "separating, %d%%, %d s" % (percent, now - state["since"])
            else:
                continue
            sock.sendall(protocol.progress(message))
            sent_at, sent_percent = now, percent
        if failure:
            raise failure[0]
        return result

    @classmethod
    def refuse(cls, sock, request, why):
        """Refused once its head is read: its file is read and thrown away, then the unit is told why."""
        try:
            protocol.skip(sock, request.size)
        except (ConnectionError, OSError):
            return
        cls.reply(sock, protocol.error(why))

    @staticmethod
    def reply(sock, data):
        try:
            sock.sendall(data)
        except OSError:
            pass


class Server(socketserver.ThreadingTCPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address, service):
        self.service = service

        class Handler(socketserver.BaseRequestHandler):
            def handle(handler):
                service.handle(handler.request, "%s:%d" % handler.client_address[:2])
        super().__init__(address, Handler)
