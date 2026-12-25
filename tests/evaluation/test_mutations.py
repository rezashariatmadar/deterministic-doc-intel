"""Independent expected-outcome assertions for the Issue #31 mutation challenge suite."""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING

import pytest

from tests.evaluation.adapters import (
    check_retrieval_capabilities,
    run_aggregate_ablation,
    run_complete_evidence_at_k,
    run_grounding_case,
    run_recall_at_k,
    run_reranker_case,
    run_reranker_report,
)
from tests.evaluation.fixtures.cases import (
    AGGREGATE_CASES,
    GROUNDING_CASES,
    RERANKER_CASES,
    RETRIEVAL_CASES,
)

if TYPE_CHECKING:
    from tests.evaluation.fixtures.cases import (
        AggregateCaseSpec,
        GroundingCaseSpec,
        RerankerCaseSpec,
        RetrievalCaseSpec,
    )

REQUIRED_MUTATION_KINDS: frozenset[str] = frozenset(
    {
        "deleted_source",
        "corrupted_number",
        "duplicate_target",
        "swapped_pages",
        "wrong_column",
        "copied_value_wrong_file",
        "unrelated_text_correct_metadata",
        "disabled_retrieval",
    }
)


def _case_context(case_id: str, pair_id: str, mutation_kind: str, is_control: bool) -> str:
    role = "control" if is_control else "mutant"
    return f"case_id={case_id}, pair_id={pair_id}, mutation_kind={mutation_kind}, role={role}"


def test_schema_supports_required_evidence() -> None:
    status = check_retrieval_capabilities()
    assert status.has_required_evidence_field is True, (
        "evaluator_capability_missing: GoldenQuery.required_evidence field is missing "
        f"(expected=True, observed={status.has_required_evidence_field})"
    )


def test_complete_evidence_fn_exists() -> None:
    status = check_retrieval_capabilities()
    assert status.has_complete_evidence_fn is True, (
        "evaluator_capability_missing: evals.metrics.calculate_complete_evidence_at_k is missing "
        f"(expected=True, observed={status.has_complete_evidence_fn})"
    )


def test_retrieval_cases_are_paired() -> None:
    assert RETRIEVAL_CASES, (
        "evaluator_capability_missing: RETRIEVAL_CASES fixture is empty "
        "(expected=non-empty, observed=0)"
    )

    by_pair: dict[str, list[RetrievalCaseSpec]] = defaultdict(list)
    for case in RETRIEVAL_CASES:
        by_pair[case.pair_id].append(case)

    failures: list[str] = []
    for pair_id, members in sorted(by_pair.items()):
        controls = [member for member in members if member.is_control]
        mutants = [member for member in members if not member.is_control]
        if len(controls) != 1:
            failures.append(
                f"pair_id={pair_id}: expected exactly 1 control (expected=1, "
                f"observed={len(controls)}, case_ids={[c.case_id for c in controls]})"
            )
        if not mutants:
            failures.append(
                f"pair_id={pair_id}: expected at least 1 mutant (expected>=1, observed=0)"
            )

    observed_mutation_kinds = {
        case.mutation_kind for case in RETRIEVAL_CASES if not case.is_control
    }
    missing_kinds = sorted(REQUIRED_MUTATION_KINDS - observed_mutation_kinds)
    if missing_kinds:
        failures.append(
            "missing required mutation kinds "
            f"(expected={sorted(REQUIRED_MUTATION_KINDS)}, "
            f"observed={sorted(observed_mutation_kinds)}, missing={missing_kinds})"
        )

    assert not failures, (
        f"evaluator_capability_missing: retrieval fixture integrity failed: {'; '.join(failures)}"
    )


@pytest.mark.parametrize("spec", RETRIEVAL_CASES, ids=lambda case: case.case_id)
def test_retrieval_recall_at_5(spec: RetrievalCaseSpec) -> None:
    observed = run_recall_at_k(spec, 5, require_explicit_evidence=True)
    ctx = _case_context(spec.case_id, spec.pair_id, spec.mutation_kind, spec.is_control)
    assert observed == pytest.approx(spec.expected_recall_at_5, abs=1e-4), (
        f"evaluator_scoring_bug: recall_at_5 mismatch for {ctx}: "
        f"expected={spec.expected_recall_at_5}, observed={observed}"
    )


@pytest.mark.parametrize("spec", RETRIEVAL_CASES, ids=lambda case: case.case_id)
def test_retrieval_recall_at_10(spec: RetrievalCaseSpec) -> None:
    observed = run_recall_at_k(spec, 10, require_explicit_evidence=True)
    ctx = _case_context(spec.case_id, spec.pair_id, spec.mutation_kind, spec.is_control)
    assert observed == pytest.approx(spec.expected_recall_at_10, abs=1e-4), (
        f"evaluator_scoring_bug: recall_at_10 mismatch for {ctx}: "
        f"expected={spec.expected_recall_at_10}, observed={observed}"
    )


@pytest.mark.parametrize("spec", RETRIEVAL_CASES, ids=lambda case: case.case_id)
def test_retrieval_complete_evidence_at_5(spec: RetrievalCaseSpec) -> None:
    observed = run_complete_evidence_at_k(spec, 5)
    ctx = _case_context(spec.case_id, spec.pair_id, spec.mutation_kind, spec.is_control)
    assert observed in (0.0, 1.0), (
        f"evaluator_scoring_bug: complete_evidence_at_5 must be binary for {ctx}: "
        f"expected in (0.0, 1.0), observed={observed}"
    )
    assert observed == pytest.approx(spec.expected_complete_at_5, abs=1e-4), (
        f"evaluator_scoring_bug: complete_evidence_at_5 mismatch for {ctx}: "
        f"expected={spec.expected_complete_at_5}, observed={observed}"
    )


@pytest.mark.parametrize("spec", RETRIEVAL_CASES, ids=lambda case: case.case_id)
def test_retrieval_complete_evidence_at_10(spec: RetrievalCaseSpec) -> None:
    observed = run_complete_evidence_at_k(spec, 10)
    ctx = _case_context(spec.case_id, spec.pair_id, spec.mutation_kind, spec.is_control)
    assert observed in (0.0, 1.0), (
        f"evaluator_scoring_bug: complete_evidence_at_10 must be binary for {ctx}: "
        f"expected in (0.0, 1.0), observed={observed}"
    )
    assert observed == pytest.approx(spec.expected_complete_at_10, abs=1e-4), (
        f"evaluator_scoring_bug: complete_evidence_at_10 mismatch for {ctx}: "
        f"expected={spec.expected_complete_at_10}, observed={observed}"
    )


@pytest.mark.parametrize("agg_spec", AGGREGATE_CASES, ids=lambda case: case.case_id)
def test_aggregate_ablation_metrics(agg_spec: AggregateCaseSpec) -> None:
    observed = run_aggregate_ablation(agg_spec)
    ctx = (
        f"case_id={agg_spec.case_id}, pair_id={agg_spec.case_id}, "
        "mutation_kind=aggregate_ablation, role=aggregate"
    )
    missing_keys = [key for key in agg_spec.expected_required_keys if key not in observed]
    assert not missing_keys, (
        f"evaluator_capability_missing: aggregate ablation missing required keys for {ctx}: "
        f"expected_keys={list(agg_spec.expected_required_keys)}, "
        f"observed_keys={sorted(observed.keys())}, missing={missing_keys}"
    )

    expected_metrics: tuple[tuple[str, float], ...] = (
        ("recall_at_5", agg_spec.expected_recall_at_5),
        ("recall_at_10", agg_spec.expected_recall_at_10),
        ("complete_evidence_at_5", agg_spec.expected_complete_at_5),
        ("complete_evidence_at_10", agg_spec.expected_complete_at_10),
    )
    mismatches = [
        f"{metric_name}: expected={expected}, observed={observed[metric_name]}"
        for metric_name, expected in expected_metrics
        if observed[metric_name] != pytest.approx(expected, abs=1e-4)
    ]
    assert not mismatches, (
        f"evaluator_scoring_bug: aggregate ablation metric mismatch for {ctx}: "
        f"{'; '.join(mismatches)}"
    )


@pytest.mark.parametrize("spec", GROUNDING_CASES, ids=lambda case: case.case_id)
def test_grounding_and_cache_containment(spec: GroundingCaseSpec) -> None:
    obs = run_grounding_case(spec)
    ctx = _case_context(spec.case_id, spec.pair_id, spec.mutation_kind, spec.is_control)
    failures: list[str] = []
    if obs.is_answerable != spec.expected_answerable:
        failures.append(
            f"is_answerable expected={spec.expected_answerable}, observed={obs.is_answerable}"
        )
    if obs.cache_replayed != spec.expected_cache_replayed:
        failures.append(
            f"cache_replayed expected={spec.expected_cache_replayed}, observed={obs.cache_replayed}"
        )
    assert not failures, (
        f"product_grounding_bug: grounding/cache containment failure for {ctx}: "
        f"{'; '.join(failures)} "
        f"(confidence_score={obs.confidence_score}, stored_in_cache={obs.stored_in_cache}, "
        f"unsupported_claims_count={obs.unsupported_claims_count})"
    )


@pytest.mark.parametrize("spec", RERANKER_CASES, ids=lambda case: case.case_id)
def test_reranker_fallback_reporting(spec: RerankerCaseSpec) -> None:
    obs = run_reranker_case(spec)
    ctx = _case_context(spec.case_id, spec.pair_id, spec.mutation_kind, spec.is_control)
    degraded_reason_present = obs.degraded_reason is not None and bool(obs.degraded_reason.strip())

    failures: list[str] = []
    if obs.is_active != spec.expected_is_active:
        failures.append(f"is_active expected={spec.expected_is_active}, observed={obs.is_active}")
    if degraded_reason_present != spec.expected_degraded_reason_present:
        failures.append(
            f"degraded_reason_present expected={spec.expected_degraded_reason_present}, "
            f"observed={degraded_reason_present} (degraded_reason={obs.degraded_reason!r})"
        )
    if obs.scores_attached != spec.expected_scores_attached:
        failures.append(
            f"scores_attached expected={spec.expected_scores_attached}, "
            f"observed={obs.scores_attached}"
        )
    if spec.expected_order_matches_logits:
        expected_order = tuple(
            hit.document_title
            for hit, _logit in sorted(
                zip(spec.hits, spec.mock_logits, strict=True),
                key=lambda pair: pair[1],
                reverse=True,
            )
        )
        if obs.returned_doc_titles != expected_order:
            failures.append(
                f"returned_doc_titles expected={expected_order}, observed={obs.returned_doc_titles}"
            )

    assert not failures, (
        f"product_reranker_bug: reranker reporting/ordering failure for {ctx}: "
        f"{'; '.join(failures)} "
        f"(is_active_before_call={obs.is_active_before_call}, "
        f"degraded_reason={obs.degraded_reason!r}, "
        f"fell_back_to_input_order={obs.fell_back_to_input_order})"
    )


@pytest.mark.parametrize("spec", RERANKER_CASES, ids=lambda case: case.case_id)
def test_evaluator_reports_effective_rerank(spec: RerankerCaseSpec) -> None:
    output = run_reranker_report(spec)
    expected = "true" if spec.expected_scores_attached else "false"
    assert f"**Reranker Execution Verified:** {expected}" in output
    assert ("inactive/RRF fallback" in output) is (not spec.expected_scores_attached)
