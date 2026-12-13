#!/usr/bin/env python3
"""Minimal UCI client shared by the tools in this directory.

A reader thread feeds a queue rather than using select() on the pipe: select() watches the file
descriptor, but a buffered text stream swallows whole chunks into its Python-level buffer, so after
the first readline() the fd can look idle forever while unread lines sit in memory. That failure
mode looks exactly like a hung engine, so it is worth stating once, here.
"""
import queue, subprocess, threading, time


class UCI:
    def __init__(self, path, options=None, av=None, startup_timeout=60.0, ready_timeout=120.0):
        self.path = path
        # No arguments by default: the protocol handshake below sends "uci" over stdin, and Stockfish
        # reads argv[1] as a NNUE file name -- passing "uci" made it exit at startup.
        args = [path] + (av or [])
        self.p = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self.q = queue.Queue()
        self.eof = False
        self.banner = []
        self.reader = threading.Thread(target=self._pump, daemon=True)
        self.reader.start()
        self.send("uci")
        _, seen = self.read_until("uciok", startup_timeout)
        self.banner = seen
        for name, value in (options or {}).items():
            self.send(f"setoption name {name} value {value}")
        self.send("isready")
        self.read_until("readyok", ready_timeout)

    def _pump(self):
        try:
            for line in self.p.stdout:
                self.q.put(line.rstrip("\r\n"))
        except Exception:                              # noqa: BLE001
            pass
        finally:
            self.eof = True
            self.q.put(None)

    def send(self, line):
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()

    def read_until(self, prefix, timeout):
        """Collect lines until one starts with `prefix`; returns (that line, all lines seen)."""
        deadline = time.time() + timeout
        seen = []
        while True:
            remaining = deadline - time.time()
            if remaining <= 0:
                raise TimeoutError(f"no '{prefix}' within {timeout:.0f}s")
            try:
                line = self.q.get(timeout=remaining)
            except queue.Empty:
                raise TimeoutError(f"no '{prefix}' within {timeout:.0f}s") from None
            if line is None:
                raise EOFError(f"engine exited unexpectedly ({self.path})")
            seen.append(line)
            if line.startswith(prefix):
                return line, seen

    def quit(self):
        try:
            self.send("quit")
            self.p.wait(timeout=5)
        except Exception:                              # noqa: BLE001
            try:
                self.p.kill()
            except Exception:                          # noqa: BLE001
                pass
