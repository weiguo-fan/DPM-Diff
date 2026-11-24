"""CPU tests for checkpoint selection and command-line validation."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import entrypoints


class CheckpointTests(unittest.TestCase):
    def check_weight(self, content, expected_error=None, write=True):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "trained_models/seed42/gtea/S1.model"
            path.parent.mkdir(parents=True)
            if write:
                path.write_bytes(content)
            record = dict(dataset="gtea", seed=42, split=1, status="available",
                          path=path.relative_to(root).as_posix(), sha256=hashlib.sha256(b"checkpoint").hexdigest())
            with patch.object(entrypoints, "ROOT", root), patch.object(entrypoints, "model_record", return_value=record):
                if expected_error:
                    with self.assertRaisesRegex(ValueError, expected_error):
                        entrypoints.pretrained("gtea", 42, 1)
                else:
                    self.assertEqual(entrypoints.pretrained("gtea", 42, 1), path)

    def test_matching_weight(self):
        self.check_weight(b"checkpoint")

    def test_missing_weight(self):
        self.check_weight(b"", "checkpoint missing", write=False)

    def test_lfs_pointer(self):
        self.check_weight(b"version https://git-lfs.github.com/spec/v1\n", "LFS pointer")

    def test_corrupt_weight(self):
        self.check_weight(b"corrupt", "SHA256")

    def test_metadata_without_weights(self):
        result = subprocess.run([sys.executable, str(ROOT / "verify_archive.py"), "--metadata-only"],
                                capture_output=True, text=True, check=True)
        self.assertEqual(json.loads(result.stdout), {"models": 65, "mode": "metadata"})

    def test_invalid_split(self):
        result = subprocess.run([sys.executable, str(ROOT / "verify_archive.py"), "--dataset", "gtea",
                                 "--split", "5", "--metadata-only"], capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn("expects split 1 to 4", result.stderr)


if __name__ == "__main__":
    unittest.main()
