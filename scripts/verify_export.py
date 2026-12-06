"""Verify the original frozen export's complete file inventory (standard library only)."""
import argparse
import hashlib
import json
from pathlib import Path

MANIFEST = Path(__file__).resolve().parents[1] / "release" / "frozen_model.json"

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def verify(folder, manifest):
    folder = Path(folder)
    if not folder.is_dir():
        raise ValueError(f"Not a model directory: {folder}")
    expected = manifest["candidate_files"]
    if not expected:
        raise ValueError("Empty reference inventory")
    actual = {}
    for p in folder.rglob("*"):
        if p.is_symlink():
            raise ValueError(f"Unexpected symlink: {p}")
        if p.is_file():
            actual[p.relative_to(folder).as_posix()] = digest(p)
    missing = sorted(set(expected) - set(actual))
    extra = sorted(set(actual) - set(expected))
    changed = sorted(k for k in expected.keys() & actual.keys() if expected[k] != actual[k])
    if missing or extra or changed:
        raise ValueError(f"Inventory mismatch: missing={missing}; extra={extra}; changed={changed}")
    total = sum((folder / k).stat().st_size for k in expected)
    if total != manifest["candidate_total_bytes"]:
        raise ValueError(f"Byte count mismatch: {total}")
    return total

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model_dir", type=Path, help="Original exported model directory, not public snapshot with updated README")
    args = ap.parse_args()
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    total = verify(args.model_dir, manifest)
    print(f"PASS: {manifest['selected_variant']}, {len(manifest['candidate_files'])} files, {total} bytes")

if __name__ == "__main__":
    main()
