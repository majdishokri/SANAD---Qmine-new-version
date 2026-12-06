# MTEB submission readiness

Status: preparation only. Follow the current [adding a model](https://docs.mteb.org/contributing/adding_a_model/) and [submitting results](https://docs.mteb.org/contributing/submitting_results/) instructions. MTEB maintainers decide eligibility and acceptance.

- [x] Frozen step-1350 candidate identified from completed training log.
- [x] Reported model inventory recorded and local byte-verifier prepared.
- [x] Known direct and inherited training sources documented.
- [x] Original output-free training and audited evaluation notebooks and nine extracted scripts staged; Git blob identities checked against original files.
- [ ] Review license and redistribution rights for the model, upstream model and data-derived material; establish code license separately.
- [ ] Finalize actual dataset revisions, training counts, teacher revision and all inherited/alias exposure mappings.
- [ ] Publish only the chosen V5 model on Hugging Face; record its immutable 40-character revision and verify files against the freeze. If the public README is legitimately updated, document this separately; all model-critical files must match.
- [ ] Complete ModelMeta with actual dimensions, parameter count, languages, framework, license, adapted_from, training_datasets, public_training_code (only once accessible), prompts and applicable loader settings. Leave unverified fields unresolved, not invented.
- [ ] Run mock tasks, retain official markdown report; verify get_model and get_model_meta using the proposed registered implementation and exact revision.
- [ ] Run representative official tasks using the same public revision; save native cache and run_settings.jsonl. Do not change the model, prompts, scoring, or checkpoint using test results.
- [ ] Choose pilot or full MTEB(eng, v2) before evaluation. Pilot = FiQA2018, ArguAna, TRECCOVID, NFCorpus, SCIDOCS and SciFact; it is not full English leaderboard coverage.
- [ ] Record actual environment, GPU, task dataset revisions, subsets and splits; audit native cache against scope.
- [ ] Open upstream model implementation PR with metadata, mock report, representative results and applicable paper reproduction evidence.
- [ ] Prepare official results submission using ResultCache; review actual revision/metadata, skipped tasks and PR content before pushing.
- [ ] Wait for upstream acceptance before claiming leaderboard inclusion.

## Submission artifacts to add after review

Public model revision, model card, verified training-data disclosure, ModelMeta registration, official mock report, task plan, environment/run settings, native result JSONs and actual results summary. Keep private logs and credentials out of Git. Do not upload fabricated placeholders as official MTEB results.

Zero-shot is evaluated by task and training lineage, not conferred by calling this a zero-shot model. Do not describe the six pilot tasks as a certified zero-shot benchmark.
