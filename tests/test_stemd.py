# SPDX-License-Identifier: MIT OR Apache-2.0
"""The WAV files, the exchange with the unit and the service, with the fake separator (no model needed).

    python -m unittest discover -s tests -v

STEMD_TEST_DEMUCS=1 also runs a sample through Demucs (it needs it installed, and downloads its weights once).
"""
import importlib.util
import os
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stemd import cli, protocol, server, wav  # noqa: E402
from stemd.ahead import Ahead  # noqa: E402
from stemd.separate import Fake  # noqa: E402


def tone(rate=44100, seconds=1.0, channels=2):
    t = np.arange(int(rate * seconds)) / rate
    left = 0.5 * np.sin(2 * np.pi * 110 * t) + 0.2 * np.sin(2 * np.pi * 3000 * t)
    return np.stack([left * (0.9 ** c) for c in range(channels)], axis=1).astype(np.float32)


class Wav(unittest.TestCase):
    def test_each_format_comes_back_as_it_went(self):
        samples = tone(seconds=0.1)
        for fmt, tol in ((wav.Format(44100, 2, 16), 1 / 32768), (wav.Format(44100, 2, 24), 1 / (1 << 23)),
                         (wav.Format(48000, 2, 32), 1e-6), (wav.Format(44100, 2, 32, float=True), 0)):
            with self.subTest(fmt=fmt):
                back, got = wav.read(wav.write(samples, fmt))
                self.assertEqual(got, fmt)
                self.assertEqual(back.shape, samples.shape)
                self.assertLessEqual(float(np.abs(back - samples).max()), tol + 1e-7)

    def test_full_scale_and_beyond_are_clipped_not_wrapped(self):
        samples = np.array([[1.5, -1.5], [1.0, -1.0]], dtype=np.float32)
        back, _ = wav.read(wav.write(samples, wav.Format(44100, 2, 24)))
        self.assertTrue((back[:, 0] > 0.99).all() and (back[:, 1] < -0.99).all())

    def test_extensible_files_and_other_chunks_are_read(self):
        plain = wav.write(tone(seconds=0.05, channels=1), wav.Format(44100, 1, 24))
        fmt_body = struct.pack("<HHIIHH", 0xFFFE, 1, 44100, 44100 * 3, 3, 24) + struct.pack("<HHI", 22, 24, 4)
        fmt_body += struct.pack("<H", 1) + b"\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"
        data_at = plain.index(b"data")
        extra = b"LIST" + struct.pack("<I", 5) + b"INFO!" + b"\0"           # an odd length, padded
        body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt_body)) + fmt_body + extra + plain[data_at:]
        samples, fmt = wav.read(b"RIFF" + struct.pack("<I", len(body)) + body)
        self.assertEqual((fmt.bits, fmt.channels, fmt.float), (24, 1, False))
        self.assertEqual(len(samples), int(44100 * 0.05))

    def test_what_is_not_a_wav_is_refused(self):
        for data in (b"", b"RIFF\0\0\0\0AVI ", wav.write(tone(seconds=0.01), wav.Format(44100, 2, 16)).replace(b"fmt ", b"xxxx")):
            with self.assertRaises(wav.WavError):
                wav.read(data)

    def test_fit_cuts_or_pads_to_the_frame(self):
        samples = tone(seconds=0.01)
        self.assertEqual(len(wav.fit(samples, 100)), 100)
        padded = wav.fit(samples, len(samples) + 7)
        self.assertEqual(len(padded), len(samples) + 7)
        self.assertFalse(padded[-7:].any())


class Slow:
    """A separator that takes its time, to see the progress records."""
    name = "slow"

    def __init__(self, seconds):
        self.seconds = seconds

    def load(self):
        pass

    def __call__(self, samples, rate, count):
        time.sleep(self.seconds)
        return Fake()(samples, rate, count)


class Counting(Slow):
    """A separator that says how far it is, in four steps."""
    def __call__(self, samples, rate, count, on_progress=None):
        for i in range(4):
            time.sleep(self.seconds / 4)
            on_progress(i / 4)
        return Fake()(samples, rate, count)


class Broken(Slow):
    def __call__(self, samples, rate, count):
        raise RuntimeError("out of memory")


class Service(unittest.TestCase):
    def start(self, separator=None, token="t1", max_seconds=64.0):
        srv = server.Server(("127.0.0.1", 0), server.Service(separator or Fake(), token, max_seconds))
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        return srv.server_address[1]

    def send(self, port, data, token="t1", count=2, progress=None):
        return protocol.send_request("127.0.0.1", port, token, "Kick (1)", data, count, timeout=10,
                                     on_progress=progress)

    def test_stems_have_the_sources_format_and_length_and_add_up_to_it(self):
        port = self.start()
        source = tone(seconds=0.5)
        for count, fmt in ((2, wav.Format(44100, 2, 24)), (4, wav.Format(48000, 1, 16))):
            with self.subTest(count=count):
                samples = source[:, :fmt.channels]
                stems = self.send(port, wav.write(samples, fmt), count=count)
                self.assertEqual([name for name, _ in stems], list(protocol.NAMES[count]))
                total = 0
                for _, data in stems:
                    back, got = wav.read(data)
                    self.assertEqual((got, back.shape), (fmt, samples.shape))
                    total = total + back
                self.assertLess(float(np.abs(total - samples).max()), 4 / (1 << (fmt.bits - 1)))

    def test_a_wrong_token_an_unknown_version_and_a_long_sample_are_refused(self):
        port = self.start(max_seconds=1.0)
        short = wav.write(tone(seconds=0.2), wav.Format(44100, 2, 16))
        with self.assertRaisesRegex(protocol.ProtocolError, "wrong token"):
            self.send(port, short, token="nope")
        with self.assertRaisesRegex(protocol.ProtocolError, "over 1 seconds"):
            self.send(port, wav.write(tone(seconds=1.5), wav.Format(44100, 2, 16)))
        with self.assertRaisesRegex(protocol.ProtocolError, "not a WAV"):
            self.send(port, b"RIFF0000WAVEjunk")
        with self.assertRaisesRegex(protocol.ProtocolError, "not understood"):
            self.send(port, short, count=3)
        with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
            sock.sendall(b"HTTP/1.1 GET /\r\n\r\n")
            self.assertEqual(sock.recv(1), b"E")

    def test_a_request_is_refused_before_its_file_is_taken(self):
        port = self.start(max_seconds=1.0)
        # a file larger than the service takes: refused on its head, with nothing of the file sent
        with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
            sock.sendall(protocol.MAGIC + bytes((1, 2)) + protocol.text("t1") + protocol.text("x")
                         + struct.pack(">I", 200 * 1024 * 1024))
            self.assertEqual(sock.recv(1), b"E")
            self.assertIn("over 1 seconds", protocol.text_in(sock))
        # a wrong token: the file is read and thrown away, then the answer comes
        data = wav.write(tone(seconds=0.2), wav.Format(44100, 2, 16))
        with self.assertRaisesRegex(protocol.ProtocolError, "wrong token"):
            self.send(port, data, token="nope")
        self.assertEqual(len(self.send(port, data)), 2)

    def test_uploads_past_the_limit_are_refused(self):
        self.addCleanup(setattr, server, "UPLOADS", server.UPLOADS)
        server.UPLOADS = 1
        port = self.start()
        data = wav.write(tone(seconds=0.1), wav.Format(44100, 2, 16))
        with socket.create_connection(("127.0.0.1", port), timeout=5) as held:
            held.sendall(protocol.MAGIC + bytes((1, 2)) + protocol.text("t1") + protocol.text("x")
                         + struct.pack(">I", len(data)) + data[:10])     # its file still coming
            time.sleep(0.3)
            with self.assertRaisesRegex(protocol.ProtocolError, "busy"):
                self.send(port, data)
        time.sleep(0.3)
        self.assertEqual(len(self.send(port, data)), 2)

    def test_a_sample_waiting_for_the_model_keeps_its_place(self):
        self.addCleanup(setattr, server, "UPLOADS", server.UPLOADS)
        server.UPLOADS = 1
        port = self.start(Slow(1.0))
        data = wav.write(tone(seconds=0.1), wav.Format(44100, 2, 16))
        first = threading.Thread(target=self.send, args=(port, data))
        first.start()
        time.sleep(0.3)                 # sent, and being separated
        with self.assertRaisesRegex(protocol.ProtocolError, "busy"):
            self.send(port, data)
        first.join()
        self.assertEqual(len(self.send(port, data)), 2)

    def test_send_writes_only_the_stems_it_asked_for(self):
        out = ROOT / "build" / "send-out"
        source = ROOT / "build" / "Loop.wav"
        source.parent.mkdir(exist_ok=True)
        source.write_bytes(wav.write(tone(seconds=0.1), wav.Format(44100, 2, 16)))
        answers = [("../../evil", b"x"), ("instrumental", b"y")]
        real = protocol.send_request
        self.addCleanup(setattr, protocol, "send_request", real)
        protocol.send_request = lambda *a, **k: answers
        with self.assertRaises(SystemExit):
            cli.main(["send", "127.0.0.1", str(source), "--token", "t1", "--count", "2", "--out", str(out)])
        self.assertFalse(out.exists())

    def test_a_check_says_whether_the_token_is_taken(self):
        port = self.start()
        protocol.check("127.0.0.1", port, "t1")
        with self.assertRaisesRegex(protocol.ProtocolError, "wrong token"):
            protocol.check("127.0.0.1", port, "nope")
        protocol.check("127.0.0.1", self.start(token=None), "anything")

    def test_no_token_takes_any(self):
        port = self.start(token=None)
        self.assertEqual(len(self.send(port, wav.write(tone(seconds=0.1), wav.Format(44100, 2, 16)), token="")), 2)

    def test_progress_comes_while_it_works_and_while_it_waits_its_turn(self):
        self.addCleanup(setattr, server, "KEEPALIVE", server.KEEPALIVE)
        server.KEEPALIVE = 0.2
        port = self.start(Slow(1.0))
        data = wav.write(tone(seconds=0.1), wav.Format(44100, 2, 16))
        heard = {1: [], 2: []}
        results = {}

        def one(n):
            results[n] = self.send(port, data, progress=heard[n].append)
        first = threading.Thread(target=one, args=(1,))
        first.start()
        time.sleep(0.3)
        one(2)
        first.join()
        self.assertEqual(len(results[1]), 2)
        self.assertEqual(len(results[2]), 2)
        self.assertTrue(any(m.startswith("separating, ") for m in heard[1]), heard[1])
        self.assertIn("waiting for another sample to be done", heard[2])

    def test_progress_says_how_far_the_separation_is(self):
        self.addCleanup(setattr, server, "STEP", server.STEP)
        server.STEP = 0.05
        port = self.start(Counting(1.0))
        heard = []
        self.assertEqual(len(self.send(port, wav.write(tone(seconds=0.1), wav.Format(44100, 2, 16)),
                                       progress=heard.append)), 2)
        percents = [m.split(", ")[1] for m in heard if m.startswith("separating, ") and "%" in m]
        self.assertGreaterEqual(len(percents), 2, heard)
        self.assertIn("50%", percents, heard)

    def test_a_separator_that_fails_says_so(self):
        port = self.start(Broken(0))
        with self.assertRaisesRegex(protocol.ProtocolError, "separation failed: out of memory"):
            self.send(port, wav.write(tone(seconds=0.1), wav.Format(44100, 2, 16)))

    def test_the_log_can_go_to_a_file_as_well(self):
        path = ROOT / "build" / "test.log"
        path.parent.mkdir(exist_ok=True)
        path.unlink(missing_ok=True)
        self.addCleanup(setattr, server, "LOG_FILE", None)
        server.LOG_FILE = str(path)
        port = self.start()
        with self.assertRaises(protocol.ProtocolError):
            self.send(port, b"junk", token="nope")
        self.assertIn("refused, wrong token", path.read_text(encoding="utf-8"))

    def test_a_unit_that_hangs_up_leaves_the_service_running(self):
        port = self.start(Slow(0.3))
        with socket.create_connection(("127.0.0.1", port)) as sock:
            sock.sendall(protocol.MAGIC + bytes((1, 2)) + protocol.text("t1"))     # and gone
        data = wav.write(tone(seconds=0.1), wav.Format(44100, 2, 16))
        with socket.create_connection(("127.0.0.1", port)) as sock:
            sock.sendall(protocol.MAGIC + bytes((1, 2)) + protocol.text("t1") + protocol.text("x")
                         + struct.pack(">I", len(data)) + data)
        self.assertEqual(len(self.send(port, data)), 2)


MODS_FAKE = ROOT.parent / "djs1000-mods" / "tests" / "stems_fake_pc.py"


@unittest.skipUnless(MODS_FAKE.exists(), "the mods' stand-in is not beside this repository")
class Told(Fake):
    """A separator that keeps count of what it was given, and takes as long as `hold` says."""
    def __init__(self):
        self.began, self.done, self.hold = [], [], threading.Event()
        self.hold.set()

    def __call__(self, samples, rate, count, on_progress=None):
        self.began.append(len(samples))
        on_progress(0.25)
        while not self.hold.wait(0.02):
            on_progress(0.5)
        self.done.append(len(samples))
        return Fake()(samples, rate, count)


class SplitAhead(unittest.TestCase):
    def setUp(self):
        self.folder = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.folder, ignore_errors=True)
        self.separator = Told()

    def start(self, max_bytes=1 << 30, max_age=3600.0, ahead=True):
        self.ahead = Ahead(self.folder, max_bytes, max_age) if ahead else None
        service = server.Service(self.separator, "t1", 64.0, self.ahead)
        service.start()
        srv = server.Server(("127.0.0.1", 0), service)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(service.stop)
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        self.port = srv.server_address[1]

    def sample(self, frames):
        return wav.write(tone(seconds=1.0)[:frames], wav.Format(44100, 2, 16))

    def put(self, data, token="t1"):
        return protocol.split_ahead("127.0.0.1", self.port, token, "TAKE 1", data)

    def ask(self, data):
        return protocol.send_request("127.0.0.1", self.port, "t1", "TAKE 1", data, 4, timeout=10)

    def until(self, what):
        end = time.monotonic() + 10
        while not what():
            self.assertLess(time.monotonic(), end)
            time.sleep(0.01)

    def files(self):
        return sorted(p.name.split(".", 1)[1] for p in self.folder.iterdir())

    def test_the_stems_wait_for_the_request_and_are_freed_by_it(self):
        self.start()
        data = self.sample(3000)
        self.put(data)
        self.until(lambda: self.files() == ["bass.wav", "drums.wav", "other.wav", "vocals.wav"])
        stems = self.ask(data)
        self.assertEqual(self.separator.done, [3000])           # split once
        self.assertEqual([name for name, _ in stems], list(protocol.NAMES[4]))
        self.until(lambda: not self.files())
        self.assertEqual(self.ask(data), stems)                 # freed, so split again, the same
        self.assertEqual(self.separator.done, [3000, 3000])

    def test_a_request_goes_before_what_is_split_ahead(self):
        self.start()
        self.separator.hold.clear()
        first, second = self.sample(3000), self.sample(2000)
        self.put(first)
        self.until(lambda: self.separator.began == [3000])
        asked = threading.Thread(target=self.ask, args=(second,))
        asked.start()
        self.until(lambda: self.separator.began == [3000, 2000])
        self.separator.hold.set()
        asked.join()
        self.until(lambda: self.separator.done == [2000, 3000])

    def test_a_request_for_the_one_being_split_waits_for_it(self):
        self.start()
        self.separator.hold.clear()
        data = self.sample(3000)
        self.put(data)
        self.until(lambda: self.separator.began == [3000])
        asked = threading.Thread(target=self.ask, args=(data,))
        asked.start()
        self.until(lambda: self.ahead.wanted)
        self.separator.hold.set()
        asked.join()
        self.assertEqual(self.separator.began, [3000])

    def test_a_forgotten_sample_is_given_up_and_freed(self):
        self.start()
        self.separator.hold.clear()
        keys = [self.put(self.sample(n)) for n in (3000, 2000, 1000)]
        self.until(lambda: self.separator.began == [3000])
        for key in keys[:2] + ["../nothing"]:
            protocol.forget("127.0.0.1", self.port, "t1", key)
        self.until(lambda: self.separator.began == [3000, 1000])
        self.separator.hold.set()
        self.until(lambda: len(self.files()) == 4)
        self.assertEqual(self.separator.done, [1000])

    def test_the_least_recently_used_are_freed_to_make_room(self):
        data = [self.sample(n) for n in (3000, 2900, 2800)]
        self.start(max_bytes=9 * len(data[0]))                  # two samples' stems
        keys = []
        for one in data:
            keys.append(self.put(one))
            self.until(lambda: self.ahead.working is None and len(self.separator.done) == len(keys))
        self.until(lambda: list(self.ahead.kept) == keys[1:])
        self.assertEqual(len(self.files()), 8)

    def test_what_is_too_old_and_what_a_stopped_service_left_are_freed(self):
        (self.folder / ("0" * 32 + ".take")).write_bytes(b"x")
        (self.folder / "somebody.txt").write_bytes(b"x")
        self.start(max_age=0.2)
        self.assertEqual([p.name for p in self.folder.iterdir()], ["somebody.txt"])
        self.put(self.sample(3000))
        self.until(lambda: self.separator.done and self.ahead.working is None)
        time.sleep(0.3)
        kept = self.put(self.sample(2000))
        self.until(lambda: list(self.ahead.kept) == [kept])

    def test_it_is_refused_with_a_wrong_token_or_when_off(self):
        self.start()
        with self.assertRaisesRegex(protocol.ProtocolError, "wrong token"):
            self.put(self.sample(1000), token="nope")
        with self.assertRaisesRegex(protocol.ProtocolError, "not a WAV"):
            self.put(b"RIFF0000WAVEjunk")
        self.assertEqual(self.files(), [])
        self.start(ahead=False)
        with self.assertRaisesRegex(protocol.ProtocolError, "not split ahead here"):
            self.put(self.sample(1000))
        with self.assertRaisesRegex(protocol.ProtocolError, "not split ahead here"):
            protocol.forget("127.0.0.1", self.port, "t1", "x")


class SameAsTheMods(unittest.TestCase):
    """The mods' tests use a stand-in for this service: this client (built as the unit's side) gets the same answers
    from it, so the two speak the same exchange."""

    def test_the_mods_stand_in_answers_this_client(self):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        log = ROOT / "build" / "fake-pc.log"
        log.parent.mkdir(exist_ok=True)
        process = subprocess.Popen([sys.executable, str(MODS_FAKE), "--port", str(port), "--token", "t1", "--log", str(log)])
        self.addCleanup(process.wait)
        self.addCleanup(process.terminate)
        data = wav.write(tone(seconds=0.1), wav.Format(44100, 2, 16))
        for _ in range(50):
            try:
                stems = protocol.send_request("127.0.0.1", port, "t1", "Kick", data, 4, timeout=5)
                break
            except ConnectionRefusedError:
                time.sleep(0.1)
        self.assertEqual([n for n, _ in stems], list(protocol.NAMES[4]))
        with self.assertRaisesRegex(protocol.ProtocolError, "wrong token"):
            protocol.send_request("127.0.0.1", port, "t2", "Kick", data, 2, timeout=5)
        protocol.check("127.0.0.1", port, "t1")
        with self.assertRaisesRegex(protocol.ProtocolError, "wrong token"):
            protocol.check("127.0.0.1", port, "t2")


@unittest.skipUnless(os.environ.get("STEMD_TEST_DEMUCS"), "STEMD_TEST_DEMUCS=1 runs Demucs")
class RealModel(unittest.TestCase):
    def test_demucs_gives_stems_that_fit_the_source(self):
        from stemd.separate import Demucs
        separator = Demucs()
        for fmt in (wav.Format(44100, 2, 24), wav.Format(48000, 1, 16)):
            samples = tone(fmt.rate, 3.0, fmt.channels)
            for count in (2, 4):
                with self.subTest(fmt=fmt, count=count):
                    stems = separator(samples, fmt.rate, count)
                    self.assertEqual(list(stems), list(protocol.NAMES[count]))
                    self.assertTrue(all(s.shape == samples.shape for s in stems.values()))
                    total = sum(stems.values())
                    self.assertLess(float(np.sqrt(((total - samples) ** 2).mean())), 0.05)

    def test_demucs_says_how_far_it_is(self):
        from stemd.separate import Demucs
        samples = tone(44100, 20.0, 2)
        parts = []
        Demucs()(samples, 44100, 2, on_progress=parts.append)
        self.assertGreaterEqual(len(parts), 3, parts)
        self.assertEqual(parts, sorted(parts))
        self.assertGreater(parts[-1], 0.6, parts)
        self.assertLessEqual(parts[-1], 0.99, parts)



def fake_stem_fission(torch):
    """A stand-in for the stem_fission package: its chunks, and stems that are quarters of the source"""
    pipeline = types.ModuleType("stem_fission.pipeline")
    pipeline.SAMPLE_RATE, pipeline.CHUNK_LENGTH = 44100, 8 * 44100

    class StemSeparator:
        overlap = 2

        def __init__(self):
            self.encoder = torch.nn.Identity()
            self.chunks = 0

        @classmethod
        def from_pretrained(cls, model, device=None, dtype=None):
            cls.asked = (model, device, dtype)
            return cls()

        def separate(self, waveform, sample_rate):
            assert waveform.shape[0] == 2 and waveform.dtype == torch.float32
            length = waveform.shape[1] * 44100 // sample_rate
            hop = pipeline.CHUNK_LENGTH // 2
            for _ in range(0, length + (hop if length > 2 * hop else 0), hop):
                self.encoder(waveform)
                self.chunks += 1
            return {n: waveform / 4 for n in ("vocals", "drums", "bass", "other")}
    package = types.ModuleType("stem_fission")
    package.StemSeparator = StemSeparator
    return {"stem_fission": package, "stem_fission.pipeline": pipeline}


class Models(unittest.TestCase):
    def test_the_name_picks_the_engine(self):
        from stemd.separate import Demucs, StemFission, separator_for
        self.assertIsInstance(separator_for("stem-fission-small"), StemFission)
        for name in ("htdemucs", "htdemucs_ft"):
            self.assertIsInstance(separator_for(name, "cpu", 2), Demucs)
        self.assertEqual(separator_for("htdemucs", "cpu", 2).shifts, 2)

    def test_a_missing_package_points_to_the_install_steps(self):
        self.assertIn("README", cli.load_hint(ModuleNotFoundError("No module named 'stem_fission'")))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "needs PyTorch")
    def test_stem_fission_gives_stems_that_fit_the_source(self):
        import torch
        from stemd.separate import separator_for
        with mock.patch.dict(sys.modules, fake_stem_fission(torch)):
            for rate, channels, seconds in ((44100, 2, 20.0), (48000, 1, 3.0)):
                separator = separator_for("stem-fission-small", "cpu")
                samples = tone(rate, seconds, channels)
                for count in (2, 4):
                    with self.subTest(rate=rate, channels=channels, count=count):
                        told = []
                        stems = separator(samples, rate, count, on_progress=told.append)
                        self.assertEqual(list(stems), list(protocol.NAMES[count]))
                        self.assertTrue(all(s.shape == samples.shape for s in stems.values()))
                        np.testing.assert_allclose(sum(stems.values()), samples, atol=1e-5)
                        self.assertEqual(told, sorted(told))
                        self.assertEqual(told[-1], 0.99)
                        self.assertEqual(len(told), separator.model.chunks // (1 if count == 2 else 2))
                self.assertEqual(separator.model.asked, ("v1-Small", "cpu", None))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "needs PyTorch")
    def test_stem_fission_uses_float16_on_a_gpu_without_bfloat16(self):
        import torch
        from stemd.separate import separator_for
        for supported, dtype in ((True, None), (False, torch.float16)):
            with self.subTest(supported=supported), mock.patch.dict(sys.modules, fake_stem_fission(torch)), \
                    mock.patch("torch.cuda.is_bf16_supported", return_value=supported):
                separator = separator_for("stem-fission-small", "cuda")
                separator.load()
                self.assertEqual(separator.model.asked, ("v1-Small", "cuda", dtype))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "needs PyTorch")
    def test_a_broken_stem_is_an_error(self):
        import torch
        from stemd.separate import separator_for
        with mock.patch.dict(sys.modules, fake_stem_fission(torch)):
            samples = tone(44100, 1.0, 2)
            samples[100] = np.nan
            with self.assertRaisesRegex(ValueError, "broken"):
                separator_for("stem-fission-small", "cpu")(samples, 44100, 4)


class LoadHint(unittest.TestCase):
    def test_names_the_certificate_step(self):
        failed = OSError("[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed")
        self.assertIn("Install Certificates", cli.load_hint(failed))
        self.assertEqual(cli.load_hint(OSError("no space left")), "")


class Token(unittest.TestCase):
    def token(self, file_text=None, env=None, token=None):
        folder = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, folder)
        path = folder / "token.txt"
        if file_text is not None:
            path.write_text(file_text, encoding="utf-8")
        environ = {k: v for k, v in os.environ.items() if k != "STEMD_TOKEN"}
        if env is not None:
            environ["STEMD_TOKEN"] = env
        args = cli.argparse.Namespace(token=token, token_file=str(path))
        with mock.patch.dict(os.environ, environ, clear=True):
            return cli.token_of(args), path

    def test_the_file_comes_before_the_environment(self):
        self.assertEqual(self.token("﻿word1\r\n", env="word2")[0], "word1")
        self.assertEqual(self.token("word1", env="word2", token="word3")[0], "word3")

    def test_an_empty_or_missing_file_falls_back_to_the_environment(self):
        self.assertEqual(self.token(" \n", env="word2")[0], "word2")
        found, path = self.token(env="word2")
        self.assertEqual(found, "word2")
        self.assertEqual(path.read_text(encoding="utf-8"), "")
        self.assertIsNone(self.token()[0])


if __name__ == "__main__":
    unittest.main()
