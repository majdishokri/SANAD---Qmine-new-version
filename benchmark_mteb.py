"""Official MTEB frozen-encoder baseline; no target-label adaptation.
V14 preference refinement is intentionally not represented by this encoder.
"""
import argparse
import importlib.metadata
import json
from pathlib import Path
import mteb
from runtime import load_frozen

TASKS = ("NQHardNegatives", "NFCorpus")

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--adapter", required=True)
    p.add_argument("--work", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--device", default=None)
    a = p.parse_args()
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=False)
    model, _, identity = load_frozen(a.work, original_zip=a.adapter, device=a.device)
    # SentenceTransformer uses the frozen query/document prompts configured
    # by load_frozen. Do not substitute the rejected R1 checkpoint.
    tasks = mteb.get_tasks(tasks=list(TASKS))
    if {t.metadata.name for t in tasks} != set(TASKS):
        raise RuntimeError("Requested task set not available in installed MTEB")
    (out / "run_provenance.json").write_text(json.dumps({
        "model_id": identity, "variant": "V10.2 frozen encoder baseline",
        "tasks": list(TASKS), "mteb": importlib.metadata.version("mteb"),
        "sentence_transformers": importlib.metadata.version("sentence-transformers"),
        "adaptive": False, "preference_refinement": False
    }, indent=2))
    mteb.evaluate(model, tasks=tasks, cache=mteb.ResultCache(cache_path=str(out)))

if __name__ == "__main__":
    main()
