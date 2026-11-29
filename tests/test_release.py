"""Check the exact bytes delivered by a fresh Git checkout."""
import hashlib
import json
from pathlib import Path
import unittest


class ReleaseIntegrityTests(unittest.TestCase):
    def test_release_checksums(self):
        root = Path(__file__).resolve().parents[1]
        manifest = json.loads((root / "release_manifest.json").read_bytes())
        for entry in manifest["files"]:
            with self.subTest(path=entry["path"]):
                data = (root / entry["path"]).read_bytes()
                self.assertEqual(hashlib.sha256(data).hexdigest(), entry["sha256"])
