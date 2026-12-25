# Independent Evaluation Mutation Suite (Issue #31)

Standalone challenge suite that pairs positive controls with single-mutation
negative cases to verify that the evaluator, grounding verifier/cache, and
reranker metadata accurately detect broken behavior.

## Layout

- `fixtures/cases.py` — synthetic, redistributable evidence fixtures and
  hand-authored expected outcomes (unseen names, documents, and numbers).
- `adapters.py` — narrow adapters into the real `evals` and `app` interfaces,
  preserving pytest collection when #29 symbols are not yet present.
- `test_mutations.py` — independent expected-outcome assertions with explicit
  failure-layer attribution (`evaluator_capability_missing`, `evaluator_scoring_bug`,
  `product_grounding_bug`, `product_reranker_bug`).

## Running

```bash
.venv/bin/python -m pytest -q tests/evaluation
```

Against baseline `d03c7ed`, failures are expected and unmasked (no `xfail`,
`skip`, or mocked functions under test):

- Evaluator tests report missing `#29` capabilities
  (`GoldenQuery.required_evidence`, `calculate_complete_evidence_at_k`,
  `complete_evidence_at_5`, `complete_evidence_at_10`).
- Grounding tests expose accepted and cached semantic reversals and appended
  false claims.
- Reranker tests expose fallback paths reported as active.

Re-run this suite unchanged against the combined `#29 + #30 + #31` revision.

The column swap binds the expected page, row, column header and value in one
table target. A separate pair changes a single digit. Both pairs run at K=5
and K=10. Reporting checks use the retrieval runner's real observation and
reporting code from #30. A passing report check can coexist with a failing
runtime check when the product still labels a failed prediction as active.
