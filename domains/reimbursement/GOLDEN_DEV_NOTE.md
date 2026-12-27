# Development Evaluation Datasets (NOT Held-Out)

The following datasets are **development sets** used for sanity checks, local debugging, and regression testing during development:

- `domains/reimbursement/golden.jsonl` — 30 reimbursement development conversations (`split: "development"`, `dev_only: true`) covering Clauses 1.1–9.2 of `policy_v1.0.md`, multi-turn follow-ups, grade-collision checks, and OOS refusal. Used by `eval_harness.py` and `run_ablations.py`.
- `tests/data/real_world_rag_eval.jsonl` — 50 single-turn development queries (`split: "development"`, `dev_only: true`) across all 7 HR policies (paraphrases, nuanced RAG, policy gaps/OOS, Hinglish/typos, safety/security).

**Reporting rule (Phase 2):**
- Neither dataset above may be presented as a blind or held-out evaluation score.
- Official held-out evaluation scores MUST come strictly from a human-authored `split: "heldout"` multi-turn dataset (at least 40 conversations) validated by `python -m hrassist.heldout_loader <path>` and run on frozen code.
- If any held-out case is ever tuned against, move it into a development dataset and stop reporting it as held-out.
