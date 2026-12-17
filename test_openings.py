import json
import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import chess.polyglot
import match_nnue as m


class OpeningTests(unittest.TestCase):
    def test_pool(self):
        lines = [s.split() for s in ('g1f3 g8f6 d2d4 d7d5', 'd2d4 d7d5 g1f3 g8f6',
                                    'e2e4 e7e5 g1f3 b8c6', 'c2c4 e7e5', 'e2e4 c7c5 g1f3 d7d6')]
        records = set()
        for line in lines:
            b = chess.Board()
            for token in line:
                move = b.parse_uci(token)
                records.add((chess.polyglot.zobrist_hash(b), move.from_square*64 + move.to_square))
                b.push(move)
        with tempfile.TemporaryDirectory() as tmp, patch.object(m, 'find_book', return_value=Path(tmp)/'book'):
            m.find_book().write_bytes(b''.join(struct.pack('>QHHI', k, v, 1, 0) for k, v in sorted(records)))
            cfg = Path(tmp)/'config.json'
            opts = SimpleNamespace(unique_positions=True, seed=3001, book_plies=4, exclude_openings=[cfg])
            for field in ['lines', 'openings']:
                cfg.write_text(json.dumps({field: lines[:2]}))
                selected, meta = m.select_openings(2, opts)
                self.assertEqual(meta['reachable'], 3)
                self.assertEqual(meta['overlap'], 1)
                self.assertCountEqual([[x.uci() for x in moves] for moves in selected], [lines[2], lines[4]])
                self.assertEqual(selected, m.select_openings(2, opts)[0])
                with self.assertRaises(SystemExit):
                    m.select_openings(3, opts)
            cfg.write_text('{"lines":[["e2e5"]]}')
            with self.assertRaises(SystemExit):
                m.select_openings(1, opts)
