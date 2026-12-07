# SANAD-Qmine — SANAD-HOK V14 (frozen)

**Research snapshot: 2026-12-07.** This replaces the previous contents of the main branch. The exact V14 source and notebook are preserved; no new model training has been performed.

## Frozen model and decision

- Base: [MajdiA/SANAD-Qmine](https://huggingface.co/MajdiA/SANAD-Qmine), pinned revision `eb9c705837149b65dc4793b8a80e356333996520`.
- BERT-Large, 1024-dimensional normalized embeddings, 512 tokens; original accepted V10.2 Positive-Nearest adapter. All transformer and adapter parameters frozen during V14 inference.
- V10.2 FULL-R1 completed 902/902 updates. Final external selection macro nDCG@10 = 0.7598975164. No checkpoint passed its predetermined gate; independent audit not run. **Do not activate R1 weights.** R1 prepared data may be used for the optional external preference head.
- The original V10.2 local ArguAna nDCG@10 was 0.633340. The research target is 0.85 on ArguAna and TRECCOVID, not an achieved result or rank claim.

## Contents and launch

- `SANAD_HOK_V14_Full.ipynb`: self-contained Kaggle/Colab notebook; run code cells 1–9 in order (the original introductory markdown mentions 1–6 in error).
- `sanad_hok.py`, `runtime.py`, `test_sanad_hok.py`: exact source extracted from that notebook.
- `SANAD_HOK_V14_Complete.zip`: original release package, including full mathematical README, dependency list and historical test log.
- `FREEZE_MANIFEST.json`: SHA256 identities and research status.

One GPU is sufficient for frozen embeddings. Attach the private `V102_original_adapter.zip`. Extract private `SANAD_HOK_R1_Data.zip`, point `R1_DATA` to its `sanad_v102_full_r1` directory, and leave `R1_MODEL=''`. Set `ORIGINAL_ZIP` explicitly if autodiscovery is ambiguous. Supply your own `CORPUS_JSONL` (id/text), otherwise the notebook uses a six-document demonstration only. Neither archive containing private weights or R1 data is included in this public repository. Retrieve them from the owner's private backup; verify hashes in the manifest. Do not redistribute the mixed-source R1 archive, which includes data with uncertain redistribution terms.

## Method

The frozen encoder retrieves initial candidates; external preferences (if accepted by the gate) and scoped verified human feedback form ranking constraints. Convex-hull Best Proximity uses a feasible primal upper bound and dual lower bound. Query-time refinement minimizes

    J(z) = ||z-q||²/2 + sum_i w_i [m_i - <z,a_i>]_+²/2,
    T(z) = z - grad J(z)/L.

For unit document vectors, nonnegative weights summing to one and the implementation's L bound, the gradient is 1-strongly monotone and L-Lipschitz, L <= 5. The mapping contracts by at most 0.8; gradient norm bounds distance to the unique optimizer. Rank stability certifies numerical agreement with that optimizer, not semantic truth. Without reliable preference evidence or on solver failure, fall back to cosine. A hull distance of zero excludes strict linear separation of all pairs in that partition, not all possible ranking improvements.

Persistent SQLite memory records scoped query associations and predicted labels separately from explicit feedback. Only verified feedback can be transferred as evidence, via a heuristic cosine-squared weighting. It is not a proved G-monotone update. Fixed mode `adaptive=False` has no memory reads or writes; approximate graph shortlisting is opt-in. Memory namespaces are not authentication.

Mathematical inspiration: Sami Atif Shukri, *Fixed Point Theory of Nonexpansive Mappings in Hyperbolic Spaces* (2016), sections 3.2, 4.2, 4.5 and 5.3; HOK fixed-point/proximity design. The V14 implementation is standalone, not a direct import of the legacy HOK solver.

## Verification and next step

`python -m unittest -v test_sanad_hok` — 5 synthetic tests passed locally at freeze. R1 archive integrity, partition SHA256 and data/train code hashes verified. No real-model V14 GPU run or MTEB evaluation has been completed. The optional preference head is fitted on external R1 train only; its selection/audit pools have been reused in prior research and are not a fresh independent combined-system audit. Require `external_gate.json` and a real query certificate before accepting the head. Use a fresh external holdout for any independent claim; keep target benchmark labels out of training, selection and feedback. Adaptive sessions are evaluated separately from independent-query MTEB.

This is a versioned freeze of code and decisions, not a claim of benchmark superiority or permanent GitHub write protection. The prior main commit remains recoverable through Git history.
