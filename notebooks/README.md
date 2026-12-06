# Exact notebooks to stage

Copy the output-free original files into this directory (see release/source_manifest.json for expected SHA-256). The training notebook is the original run provenance; the audited evaluation notebook freezes that export and prepares MTEB evidence. Neither file has yet been transferred to this branch. Do not include V5.1, intermediate checkpoints, or any notebook output containing secrets. The source extractor in scripts/extract_training_sources.py can recover and check the nine training scripts without executing the notebook.
