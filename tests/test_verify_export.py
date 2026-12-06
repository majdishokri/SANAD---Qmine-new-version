import hashlib
import tempfile
import unittest
from pathlib import Path
from scripts.verify_export import verify

class VerifyExportTests(unittest.TestCase):
    def test_exact_and_tampered(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            p = folder / "model.safetensors"
            p.write_bytes(b"test")
            m = {"candidate_files": {p.name: hashlib.sha256(b"test").hexdigest()}, "candidate_total_bytes": 4}
            self.assertEqual(verify(folder, m), 4)
            p.write_bytes(b"bad!")
            with self.assertRaises(ValueError):
                verify(folder, m)
            p.write_bytes(b"test")
            (folder / "extra").write_text("extra")
            with self.assertRaises(ValueError):
                verify(folder, m)
            (folder / "extra").unlink()
            p.unlink()
            with self.assertRaises(ValueError):
                verify(folder, m)

if __name__ == "__main__":
    unittest.main()
