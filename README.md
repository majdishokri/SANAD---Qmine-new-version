# SANAD-Qmine V5

**Pre-release — MTEB evaluation and publication review pending.**

SANAD-Qmine V5 is an English text embedding candidate adapted from [MajdiA/SANAD-Qmine](https://huggingface.co/MajdiA/SANAD-Qmine), pinned to `eb9c705837149b65dc4793b8a80e356333996520`. The selected release is the **uncalibrated step-1350 checkpoint**. Training ran to step 1800; selection used internal validation, not MTEB test scores. DETECT/LOCATE-inspired diagnostics and MFR were experimental calibration candidates; none was selected. V5.1 cosine-aware calibration and checkpoint averaging were also rejected by the internal gate.

## Release identity

- Proposed Hugging Face ID: `MajdiA/SANAD-Qmine-V5` (public availability and exact revision not yet verified).
- Full SentenceTransformer pipeline; 1024-dimensional target, verify runtime dimension and parameter count before release.
- Frozen model weight SHA-256: `c06303945abb65020d9aa3f9c954a79d7aff02da8e62b0e38c0a087bee2f708f`.
- [Frozen export inventory](release/frozen_model.json) is transcribed from the completed Colab log.
- [Source inventory](release/source_manifest.json) records original notebooks and their embedded source hashes.

## Reproduction and review

| Resource | Purpose |
|---|---|
| [Training and data lineage](docs/training_data.md) | Configuration, dataset disclosure and known exposure |
| [Internal validation](docs/internal_validation.md) | Reported proxy scores, rejected experiments and limitations |
| [MTEB submission checklist](docs/mteb_submission.md) | Outstanding release and registration gates |
| [Notebook staging](notebooks/README.md) | Original training and audited evaluation notebooks (exact source included) |
| [Export verifier](scripts/verify_export.py) | Independent byte-level integrity check |

The nine exact embedded Python scripts are also in [training/](training/README.md). Verify the source with `python scripts/extract_training_sources.py notebooks/SANAD_Qmine_V5_Colab_Pro_Plus.ipynb /tmp/qmine-source`. Run `python -m unittest discover -s tests` to test the integrity checker.

Run `python scripts/verify_export.py /path/to/export/model` before evaluation. Use the full model pipeline, a single fixed query prefix, no document prefix, cosine similarity, and FP32 with maximum sequence length 512. The audited evaluation notebook pins MTEB 2.27.37, SentenceTransformers 5.2.0 and Transformers 4.57.3.

After a public immutable revision is verified, the audited notebook can run the six-task pilot or the complete MTEB English v2 benchmark. Preserve native task results and run metadata. The pilot does not establish a full leaderboard score. No results are yet claimed here.

## Release policy

No model weights, raw training samples, optimizer state, credentials, private paths, or invented scores belong in this repository. Verify upstream/model/data licenses and complete training lineage before publication. License designation is pending owner review. No claim of full zero-shot coverage or MTEB acceptance is made. Do not tune against official test results.

