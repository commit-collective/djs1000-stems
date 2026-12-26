# SPDX-License-Identifier: MIT OR Apache-2.0
"""Samples split ahead of time: the unit sends one before anybody asked for its stems, and they are kept here until it
does. Then they are sent and freed.

A sample waits its turn in a file, and so do its stems, in a folder of the service's own. Its key is a digest of the
file, so the usual request for its stems finds them by itself. A request goes first: what is being split ahead steps
aside for it and starts again later.

What nobody asks for is freed: when the unit forgets it, when it has not been used for `max_age` seconds, and the
least recently used first when all of it takes more than `max_bytes`. What a stopped service left is removed at the
next start. Freeing is always safe, as the unit has the sample and a request splits it again.
"""
import contextlib
import hashlib
import os
import re
import threading
import time
from pathlib import Path

from . import protocol, wav

OURS = re.compile(r"[0-9a-f]{32}\.(take|[a-z]+\.wav)")
LOOK = 30.0                 # seconds between looks at what is too old


class StepAside(Exception):
    """A requested sample goes first."""


class Kept:
    def __init__(self, count, size):
        self.count, self.size, self.used = count, size, time.monotonic()
        self.stems = False          # split, its stems in their files
        self.done = None            # how far its split is, 0 to 1


def key_of(count, data):
    return hashlib.sha256(bytes((count,)) + data).hexdigest()[:32]


class Ahead:
    """`split(samples, rate, count, on_progress)` gives the stems' samples, one call at a time."""

    def __init__(self, folder, max_bytes, max_age, log=lambda message: None):
        self.folder, self.max_bytes, self.max_age, self.log = Path(folder), max_bytes, max_age, log
        self.changed = threading.Condition()
        self.kept = {}              # by key, the least recently used first
        self.working = None         # the key being split
        self.wanted = []            # the keys of the requests being answered
        self.stopped = False
        self.thread = None

    def start(self, split):
        """Makes the folder, empties it of what an earlier run left and starts splitting."""
        self.folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        if self.folder.is_symlink() or (hasattr(os, "getuid") and self.folder.stat().st_uid != os.getuid()):
            raise OSError("%s is not this user's own folder" % self.folder)
        for path in self.folder.iterdir():
            if OURS.fullmatch(path.name):
                path.unlink()
        self.thread = threading.Thread(target=self.run, args=(split,), daemon=True)
        self.thread.start()

    def stop(self):
        with self.changed:
            self.stopped = True
            for key in list(self.kept):
                self.free(key)
            self.changed.notify_all()
        with contextlib.suppress(OSError):
            self.folder.rmdir()

    def put(self, count, data):
        """Keeps a sample to be split. Its key."""
        key = key_of(count, data)
        with self.changed:
            if key in self.kept:
                self.touch(key)
                return key
            self.write(self.path(key, "take"), data)
            self.kept[key] = Kept(count, len(data))
            self.tidy()
            self.changed.notify_all()
        return key

    def forget(self, key):
        """Frees a sample and its stems. One being split is given up."""
        with self.changed:
            self.free(key)
            self.changed.notify_all()

    @contextlib.contextmanager
    def requested(self, key):
        """While a request for `key` is answered, no other sample is split ahead."""
        with self.changed:
            self.wanted.append(key)
        try:
            yield
        finally:
            with self.changed:
                self.wanted.remove(key)
                self.changed.notify_all()

    def take(self, key, on_progress):
        """The stems of a requested sample as WAV files, waited for when it is being split: {name: bytes}. None when
        they are not here, and it is not split ahead any more either. They stay until forget()."""
        with self.changed:
            while self.working == key and key in self.kept:
                on_progress(self.kept[key].done)
                self.changed.wait(1.0)
            kept = self.kept.get(key)
            if kept is None:
                return None
            if kept.stems:
                try:
                    stems = {name: self.path(key, name + ".wav").read_bytes() for name in protocol.NAMES[kept.count]}
                    self.touch(key)
                    return stems
                except OSError as e:
                    self.log("the stems split ahead cannot be read: %s" % e)
            self.free(key)
            return None

    # The rest is called with `changed` held, apart from run() and its split

    def path(self, key, what):
        return self.folder / (key + "." + what)

    def write(self, path, data):
        try:
            path.write_bytes(data)
        except OSError:
            with contextlib.suppress(OSError):
                path.unlink()
            raise

    def touch(self, key):
        kept = self.kept.pop(key)
        kept.used = time.monotonic()
        self.kept[key] = kept

    def free(self, key):
        if self.kept.pop(key, None) is not None:
            for path in self.folder.glob(key + ".*"):
                with contextlib.suppress(OSError):
                    path.unlink()

    def tidy(self):
        now = time.monotonic()
        for key in [k for k, kept in self.kept.items() if now - kept.used > self.max_age]:
            self.log("freed %s, not asked for" % key[:8])
            self.free(key)
        while self.kept and sum(kept.size for kept in self.kept.values()) > self.max_bytes:
            key = next(iter(self.kept))
            self.log("freed %s, to make room" % key[:8])
            self.free(key)

    def next(self):
        if self.wanted:
            return None
        return next((key for key, kept in self.kept.items() if not kept.stems), None)

    def run(self, split):
        while True:
            with self.changed:
                while not self.stopped and self.next() is None:
                    self.changed.wait(LOOK)
                    self.tidy()
                if self.stopped:
                    return
                key = self.next()
                kept = self.kept[key]
                kept.done, self.working = None, key
            try:
                self.split(split, key, kept)
            except StepAside:
                pass                        # still kept if nobody forgot it: its turn comes again
            except Exception as e:          # it is not tried again. A request for it says what is wrong
                with self.changed:
                    if self.kept.get(key) is kept:
                        self.log("split ahead %s: failed, %s: %s" % (key[:8], type(e).__name__, e))
                        self.free(key)
            finally:
                with self.changed:
                    self.working = None
                    self.changed.notify_all()

    def split(self, split, key, kept):
        def progressed(part):
            with self.changed:
                kept.done = part
                if self.stopped or self.kept.get(key) is not kept or any(k != key for k in self.wanted):
                    raise StepAside()

        began = time.monotonic()
        samples, fmt = wav.read(self.path(key, "take").read_bytes())
        progressed(None)
        stems = split(samples, fmt.rate, kept.count, progressed)
        files = {name: wav.write(stems[name], fmt) for name in protocol.NAMES[kept.count]}
        with self.changed:
            if self.kept.get(key) is not kept:
                return
            for name, data in files.items():
                self.write(self.path(key, name + ".wav"), data)
            with contextlib.suppress(OSError):
                self.path(key, "take").unlink()
            kept.stems, kept.size = True, sum(len(data) for data in files.values())
            self.tidy()
        self.log("split ahead %s: done in %.1f s" % (key[:8], time.monotonic() - began))
