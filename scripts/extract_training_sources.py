"""Recover embedded scripts from the original V5 notebook, without executing it."""
import argparse
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "release" / "source_manifest.json"

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("notebook", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    manifest = json.loads(MANIFEST.read_text())
    key = "notebooks/SANAD_Qmine_V5_Colab_Pro_Plus.ipynb"
    data = args.notebook.read_bytes()
    if hashlib.sha256(data).hexdigest() != manifest["notebooks"][key]:
        raise ValueError("Notebook hash differs from original frozen training source")
    expected = manifest["embedded_training_scripts"]
    scripts = {}
    for cell in json.loads(data)["cells"]:
        if cell["cell_type"] != "code":
            continue
        for node in ast.walk(ast.parse("".join(cell["source"]))):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            target = node.func.value
            if node.func.attr != "write_text" or not isinstance(target, ast.BinOp):
                continue
            if not isinstance(target.right, ast.Constant) or target.right.value not in expected:
                continue
            if not node.args or not isinstance(node.args[0], ast.Constant) or not isinstance(node.args[0].value, str):
                continue
            name = target.right.value
            code = node.args[0].value
            if name in scripts and scripts[name] != code:
                raise ValueError(f"Conflicting embedded source: {name}")
            scripts[name] = code
    if set(scripts) != set(expected):
        raise ValueError("Embedded source list differs")
    for name, code in scripts.items():
        if hashlib.sha256(code.encode()).hexdigest() != expected[name]:
            raise ValueError(f"Hash mismatch: {name}")
        compile(code, name, "exec")
    args.output.mkdir(parents=True, exist_ok=True)
    for name, code in scripts.items():
        p = args.output / name
        if p.exists() and p.read_bytes() != code.encode():
            raise FileExistsError(p)
        p.write_bytes(code.encode())
    print(f"PASS: extracted and compiled {len(scripts)} exact training scripts")

if __name__ == "__main__":
    main()
