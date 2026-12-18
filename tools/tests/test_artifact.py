"""Pin the byte formats used by saved research artifacts."""

import hashlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from janus_tools import artifact


class ArtifactTest(unittest.TestCase):
    def test_compact_json_preserves_sorted_ascii_and_terminal_newline_policy(self):
        value = {"z": "♟", "a": [2, 1]}
        expected = b'{"a":[2,1],"z":"\\u265f"}'
        self.assertEqual(artifact.canonical_bytes(value), expected)
        self.assertEqual(artifact.canonical_bytes(value, newline=True), expected + b"\n")
        with self.assertRaises(ValueError):
            artifact.canonical_bytes(float("nan"))
        self.assertEqual(artifact.canonical_bytes(float("nan"), allow_nan=True), b"NaN")

    def test_failed_atomic_write_preserves_previous_record(self):
        with TemporaryDirectory() as scratch:
            path = Path(scratch) / "record.json"
            artifact.write_json_atomic(path, {"saved": 7})
            expected = b'{\n  "saved": 7\n}\n'
            self.assertEqual(path.read_bytes(), expected)
            with self.assertRaises(ValueError):
                artifact.write_json_atomic(path, {"bad": float("inf")})
            self.assertEqual(path.read_bytes(), expected)
            self.assertEqual(list(path.parent.iterdir()), [path])
            self.assertEqual(artifact.sha256_file(path), hashlib.sha256(expected).hexdigest())

    def test_stream_digest_respects_current_position_and_ownership(self):
        stream = io.BytesIO(b"0123456789")
        stream.seek(4)
        self.assertEqual(artifact.sha256_stream(stream, chunk=2), hashlib.sha256(b"456789").hexdigest())
        self.assertFalse(stream.closed)
