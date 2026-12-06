# Training and lineage disclosure (review pending)

Source: original V5 Colab training notebook, embedded prepare.py, config and disclosure cell. Actual runtime dataset revision hashes, row counts, data-manifest checksums and teacher revision must be obtained from the completed review archive, not re-resolved from current dataset HEAD.

| Domain | Hugging Face dataset | Configuration | Split | Construction |
|---|---|---|---|---|
| General | sentence-transformers/msmarco-distilbert-margin-mse-sym-mnrl-mean-v2 | triplet-hard | train | supplied query/positive/negative triplets |
| Biomedical | qiaojin/PubMedQA | pqa_artificial | train | question/context with partition-local lexical negatives |
| Argument | azza1625/createdebate-arguments | default | train | disputed reply versus same-side weak negative, grouped by debate URL |
| Finance | virattt/financial-qa-10K | default | train | question/context, ticker-group split, lexical negatives |
| Science | MaartenGr/arxiv_nlp | default | train | titles/abstracts from 2021 onward, lexical negatives |

Seed 42; planned maximum source examples 10000/10000/6000/5000/5000 respectively. Equal initial domain weights (0.2); adaptive group weighting; 1800 planned steps; last six encoder layers trainable; learning rate 4e-6; 384 training tokens and 512 evaluation tokens. Teacher: cross-encoder/ms-marco-MiniLM-L6-v2. Ranking, distillation and anchoring weights 1.0, 0.2, 2.0; DRO eta 0.035. Checkpoints 450, 900, 1350, 1800. Actual batch size, hardware and data counts remain to be recorded from the run.

The notebook assigns groups deterministically to train/dev and removes exact normalized text collisions; selection and confirmation are separated further. Exact deduplication does not establish absence of semantic duplicates or benchmark corpus overlap. Weak negatives and single-positive proxy labels do not reproduce official retrieval relevance judgments.

## Known inherited exposure (minimum, not complete)

The original disclosure lists MLQARetrieval, SciFact, NQHardNegatives, NQ, AmazonReviewsClassification, DuRetrieval, NQ-NL, plus MSMARCO. Reconcile these identifiers with current exact MTEB task names, upstream adapted_from lineage and teacher data. Direct source use, corpus overlap and inherited exposure must be considered independently. SciFact is known exposed. FiQA2018, ArguAna, TRECCOVID, NFCorpus and SCIDOCS are not certified unexposed. Training on an unrelated finance dataset does not by itself establish FiQA exposure or absence of exposure.

Before sign-off: attach actual data_manifest.json and teacher_revision.json (review for sensitive material), complete upstream lineage/aliases, review licenses and redistribution rights, record overlap limitations and owner approval. No blanket zero-shot claim.
