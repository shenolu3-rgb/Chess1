#!/usr/bin/env python3
"""Focused UCI regressions for root-stop and search-clock handling.

Run against a built engine (no third-party Python packages required):
    python3 tests/search_clock_regression.py /path/to/engine

The engine is copied to an empty temporary directory so a local book.bin or NNUE
file cannot change these tests.  All positions are startpos and classical eval is
selected explicitly; the node-limit cases are therefore deterministic.
"""

import os
from pathlib import Path
import queue
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest


STARTPOS_MOVES = {
    *(f"{file}2{file}3" for file in "abcdefgh"),
    *(f"{file}2{file}4" for file in "abcdefgh"),
    "b1a3", "b1c3", "g1f3", "g1h3",
}


class UCIProcess:
    """Small unbuffered UCI client; unlike select+text I/O, this cannot strand lines."""

    def __init__(self, binary, cwd):
        env = os.environ.copy()
        env.pop("SYZYGY_PATH", None)
        self.process = subprocess.Popen(
            [str(binary), "uci"],
            cwd=str(cwd),
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=0,
        )
        self.lines = []
        self.queue = queue.Queue()
        self.reader = threading.Thread(target=self._read_output, daemon=True)
        self.reader.start()

    def _read_output(self):
        for raw in self.process.stdout:
            line = raw.decode("utf-8", "replace").rstrip("\r\n")
            item = (time.monotonic(), line)
            self.lines.append(item)
            self.queue.put(item)

    def send(self, command):
        self.process.stdin.write((command + "\n").encode())
        self.process.stdin.flush()

    def wait_for(self, predicate, timeout):
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise AssertionError(
                    "timed out waiting for UCI output; tail={!r}".format(
                        [line for _, line in self.lines[-8:]]
                    )
                )
            try:
                stamp, line = self.queue.get(timeout=remaining)
            except queue.Empty:
                continue
            if predicate(line):
                return stamp, line

    def start_search(self):
        self.send("uci")
        self.wait_for(lambda line: line == "uciok", 5)
        self.send("setoption name UseNNUE value false")
        self.send("setoption name Threads value 1")
        self.send("setoption name Hash value 1")
        self.send("position startpos")

    def bestmove(self, timeout=4):
        stamp, line = self.wait_for(lambda line: line.startswith("bestmove "), timeout)
        fields = line.split()
        if len(fields) != 2:
            raise AssertionError("malformed bestmove line: " + line)
        return stamp, fields[1]

    def close(self):
        try:
            self.send("stop")
            self.send("quit")
        except (BrokenPipeError, OSError):
            pass
        try:
            self.process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.reader.join(timeout=1)
        if self.process.stdin is not None:
            self.process.stdin.close()
        if self.process.stdout is not None:
            self.process.stdout.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


class SearchClockRegression(unittest.TestCase):
    binary = None
    workdir = None
    temporary_directory = None

    @classmethod
    def setUpClass(cls):
        if not hasattr(cls, "source_binary"):
            raise RuntimeError("pass the engine binary as the first argument")
        cls.temporary_directory = tempfile.TemporaryDirectory(prefix="chess1-clock-")
        cls.workdir = Path(cls.temporary_directory.name)
        cls.binary = cls.workdir / "engine"
        shutil.copy2(Path(cls.source_binary), cls.binary)
        cls.binary.chmod(0o755)

    @classmethod
    def tearDownClass(cls):
        if cls.temporary_directory is not None:
            cls.temporary_directory.cleanup()

    def session(self):
        process = UCIProcess(self.binary, self.workdir)
        process.start_search()
        return process

    def assert_startpos_move(self, move):
        self.assertIn(move, STARTPOS_MOVES, "illegal or empty root fallback: " + move)

    def search_nodes(self, nodes):
        with self.session() as process:
            process.send("go nodes {}".format(nodes))
            _, move = process.bestmove()
            lines = [line for _, line in process.lines]
        self.assert_startpos_move(move)
        return move, lines

    def test_book_probe_uses_the_go_deadline(self):
        # Standard Polyglot startpos key and this engine's d2d4 encoding.  Two
        # million equal entries make the candidate scan take measurably longer
        # than 1 ms, while the file remains temporary and is never added to Git.
        key = 0x463B96181691FC9C
        d2d4 = (11 << 6) | 27
        entry = struct.pack(">QHH I", key, d2d4, 1, 0)
        book_path = self.workdir / "book.bin"
        with book_path.open("wb") as book:
            chunk = entry * 100000
            for _ in range(20):
                book.write(chunk)
        try:
            with self.session() as process:
                started = time.monotonic()
                process.send("go movetime 1")
                finished, move = process.bestmove(timeout=4)
                elapsed = finished - started
        finally:
            book_path.unlink()

        self.assert_startpos_move(move)
        self.assertNotEqual(move, "d2d4", "book probing ignored the 1 ms deadline")
        self.assertLess(elapsed, 3.0)

    def test_partial_root_move_and_completed_score_are_distinct(self):
        fallback, fallback_lines = self.search_nodes(1)
        partial, partial_lines = self.search_nodes(20)

        # With classical eval and one thread, 20 nodes interrupt depth 1.  The
        # old code returned the first legal move; the fix retains d2d4, whose
        # child returned before the node-limit stop.  No partial score is printed.
        self.assertEqual(fallback, "a2a3")
        self.assertEqual(partial, "d2d4")
        self.assertFalse(any(line.startswith("info depth ") for line in fallback_lines))
        self.assertFalse(any(line.startswith("info depth ") for line in partial_lines))
        self.assertTrue(any(line.startswith("info nodes 20") for line in partial_lines))

        completed, completed_lines = self.search_nodes(50)
        self.assert_startpos_move(completed)
        self.assertTrue(
            any(line.startswith("info depth ") and " score " in line for line in completed_lines),
            "a completed iteration must still report its own score",
        )

    def test_short_movetime_values_finish_with_legal_moves(self):
        for milliseconds in (1, 5, 20, 100, 1000):
            with self.subTest(movetime=milliseconds):
                with self.session() as process:
                    started = time.monotonic()
                    process.send("go movetime {}".format(milliseconds))
                    finished, move = process.bestmove(timeout=4)
                    elapsed = finished - started
                self.assert_startpos_move(move)
                # The timeout above is the primary hang/runaway-check.  Keep a
                # generous wall-clock bound for heavily loaded CI and Termux.
                self.assertLess(elapsed, max(3.0, milliseconds / 1000.0 + 2.0))

    def test_immediate_and_delayed_stop_return_legal_move(self):
        for delay in (0, 0.001, 0.01, 0.05):
            with self.subTest(stop_delay=delay):
                with self.session() as process:
                    process.send("go movetime 10000")
                    time.sleep(delay)
                    stopped = time.monotonic()
                    process.send("stop")
                    finished, move = process.bestmove(timeout=3)
                self.assert_startpos_move(move)
                self.assertLess(finished - stopped, 2.0)

    def test_ponderhit_during_startup_and_after_delay(self):
        for delay in (0, 0.05):
            for iteration in range(4):
                with self.subTest(ponderhit_delay=delay, iteration=iteration):
                    with self.session() as process:
                        process.send("go ponder movetime 30")
                        time.sleep(delay)
                        hit = time.monotonic()
                        process.send("ponderhit")
                        finished, move = process.bestmove(timeout=3)
                    self.assert_startpos_move(move)
                    self.assertLess(finished - hit, 2.0)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python3 tests/search_clock_regression.py /path/to/engine")
    SearchClockRegression.source_binary = str(Path(sys.argv[1]).resolve())
    unittest.main(argv=[sys.argv[0]], verbosity=2)
