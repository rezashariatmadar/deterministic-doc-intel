"""Hand-authored synthetic evidence fixtures and expected outcomes for Issue #31.

All company names, document titles, clauses, and numeric values are invented for
redistributable mutation testing and intentionally exclude sample corpora.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Any


@dataclass(frozen=True)
class EvidenceTargetSpec:
    """One required evidence anchor defined by document, physical page, and text."""

    document: str
    page: int
    required_text: tuple[str, ...]
    cell: tuple[str, str, str] | None = None

    def to_required_evidence_dict(self) -> dict[str, Any]:
        """Serialize into the canonical required-evidence dictionary shape."""
        location: dict[str, Any] = {"type": "page", "page": self.page}
        if self.cell is not None:
            row, header, value = self.cell
            location.update(type="table", row=row, header=header, value=value)
        return {
            "document": self.document,
            "location": location,
            "required_text": list(self.required_text),
        }


@dataclass(frozen=True)
class HitSpec:
    """Synthetic retrieved hit specification."""

    filename: str
    document_title: str
    page_start: int
    page_end: int
    text: str
    element_type: str = "prose"
    section_path: str = "Summary"
    similarity_score: float = 0.9
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RetrievalCaseSpec:
    """Single paired control or mutated retrieval evaluation case."""

    case_id: str
    pair_id: str
    mutation_kind: str
    is_control: bool
    category: str
    query_text: str
    required_evidence: tuple[EvidenceTargetSpec, ...]
    expected_documents: tuple[str, ...]
    expected_pages: tuple[int, ...]
    required_substrings: tuple[str, ...]
    ground_truth_answer: str
    hits: tuple[HitSpec, ...]
    expected_recall_at_5: float
    expected_recall_at_10: float
    expected_complete_at_5: float
    expected_complete_at_10: float
    is_answerable: bool = True
    description: str = ""


@dataclass(frozen=True)
class AggregateCaseSpec:
    """Batch evaluation case checking aggregate ablation metric keys and means."""

    case_id: str
    description: str
    queries: tuple[RetrievalCaseSpec, ...]
    expected_required_keys: tuple[str, ...]
    expected_recall_at_5: float
    expected_recall_at_10: float
    expected_complete_at_5: float
    expected_complete_at_10: float


@dataclass(frozen=True)
class GroundingCaseSpec:
    """Single paired control or mutated grounding and cache-containment case."""

    case_id: str
    pair_id: str
    mutation_kind: str
    is_control: bool
    document_title: str
    page: int
    source_text: str
    draft_answer: str
    expected_answerable: bool
    expected_cache_replayed: bool
    description: str = ""


@dataclass(frozen=True)
class RerankerCaseSpec:
    """Single paired control or degraded reranker fallback case."""

    case_id: str
    pair_id: str
    mutation_kind: str
    is_control: bool
    query_text: str
    hits: tuple[HitSpec, ...]
    mode: str
    mock_logits: tuple[float, ...]
    timeout_ms: int
    expected_is_active: bool
    expected_degraded_reason_present: bool
    expected_scores_attached: bool
    expected_order_matches_logits: bool
    description: str = ""


# ---------------------------------------------------------------------------
# Retrieval mutation fixtures (7 paired positive control + single mutant)
# ---------------------------------------------------------------------------

_DELETED_SOURCE_QUERY = (
    "Compare Kestrel Grid's contracted battery capacity with Harborline's "
    "shore-power capacity in Q3 2025."
)
_DELETED_SOURCE_EVIDENCE = (
    EvidenceTargetSpec(
        document="kestrel_grid_q3_2025.pdf",
        page=14,
        required_text=("714.2 MW",),
    ),
    EvidenceTargetSpec(
        document="harborline_q3_2025_release.pdf",
        page=9,
        required_text=("286.5 MW",),
    ),
)
_DELETED_SOURCE_HIT_1 = HitSpec(
    filename="kestrel_grid_q3_2025.pdf",
    document_title="Kestrel Grid Q3 2025 Interim Report",
    page_start=14,
    page_end=14,
    section_path="Section 5 > Storage Assets",
    text=(
        "Kestrel Grid commissioned three battery substations across the northern "
        "corridor during Q3 2025, reaching 714.2 MW of contracted capacity."
    ),
    similarity_score=0.93,
)
_DELETED_SOURCE_HIT_2 = HitSpec(
    filename="harborline_q3_2025_release.pdf",
    document_title="Harborline Q3 2025 Operations Release",
    page_start=9,
    page_end=9,
    section_path="Section 2 > Berth Electrification",
    text=(
        "Harborline expanded berth shore-power feeds across Piers 4 and 6, "
        "bringing total installed shore-power capacity to 286.5 MW in Q3 2025."
    ),
    similarity_score=0.89,
)

_DELETED_SOURCE_CONTROL = RetrievalCaseSpec(
    case_id="deleted_source_control",
    pair_id="pair_deleted_source",
    mutation_kind="control",
    is_control=True,
    category="multi_hop_comparative",
    query_text=_DELETED_SOURCE_QUERY,
    required_evidence=_DELETED_SOURCE_EVIDENCE,
    expected_documents=("kestrel_grid_q3_2025.pdf", "harborline_q3_2025_release.pdf"),
    expected_pages=(14, 9),
    required_substrings=("714.2 MW", "286.5 MW"),
    ground_truth_answer=(
        "Kestrel Grid held 714.2 MW of contracted battery capacity while "
        "Harborline reached 286.5 MW of shore-power capacity in Q3 2025."
    ),
    hits=(_DELETED_SOURCE_HIT_1, _DELETED_SOURCE_HIT_2),
    expected_recall_at_5=1.0,
    expected_recall_at_10=1.0,
    expected_complete_at_5=1.0,
    expected_complete_at_10=1.0,
    description="Both cross-document capacity hits are present at ranks 1 and 2.",
)
_DELETED_SOURCE_MUTANT = RetrievalCaseSpec(
    case_id="deleted_source_mutant",
    pair_id="pair_deleted_source",
    mutation_kind="deleted_source",
    is_control=False,
    category="multi_hop_comparative",
    query_text=_DELETED_SOURCE_QUERY,
    required_evidence=_DELETED_SOURCE_EVIDENCE,
    expected_documents=("kestrel_grid_q3_2025.pdf", "harborline_q3_2025_release.pdf"),
    expected_pages=(14, 9),
    required_substrings=("714.2 MW", "286.5 MW"),
    ground_truth_answer=(
        "Kestrel Grid held 714.2 MW of contracted battery capacity while "
        "Harborline reached 286.5 MW of shore-power capacity in Q3 2025."
    ),
    hits=(_DELETED_SOURCE_HIT_1,),
    expected_recall_at_5=0.5,
    expected_recall_at_10=0.5,
    expected_complete_at_5=0.0,
    expected_complete_at_10=0.0,
    description="Second required document hit is deleted; only 1 of 2 targets matches.",
)

_DUPLICATE_TARGET_QUERY = (
    "Contrast Meridian BioLabs' cleanroom compliance rate with Brampton Rail's "
    "depot readiness rate."
)
_DUPLICATE_TARGET_EVIDENCE = (
    EvidenceTargetSpec(
        document="meridian_fy2024_safety_audit.pdf",
        page=6,
        required_text=("99.4%",),
    ),
    EvidenceTargetSpec(
        document="brampton_fleet_memo_2025.pdf",
        page=11,
        required_text=("94.1%",),
    ),
)
_DUPLICATE_TARGET_HIT_1 = HitSpec(
    filename="meridian_fy2024_safety_audit.pdf",
    document_title="Meridian BioLabs FY2024 Safety Audit",
    page_start=6,
    page_end=6,
    section_path="Section 2 > Cleanroom Qualification",
    text=(
        "Quarterly particle-count audits verified a 99.4% cleanroom compliance "
        "rate across all ISO-5 suites during FY2024."
    ),
    similarity_score=0.94,
)
_DUPLICATE_TARGET_HIT_1_DUP = HitSpec(
    filename="meridian_fy2024_safety_audit.pdf",
    document_title="Meridian BioLabs FY2024 Safety Audit",
    page_start=6,
    page_end=6,
    section_path="Section 2 > Cleanroom Qualification",
    text=(
        "Quarterly particle-count audits verified a 99.4% cleanroom compliance "
        "rate across all ISO-5 suites during FY2024 (executive summary excerpt)."
    ),
    similarity_score=0.91,
)
_DUPLICATE_TARGET_HIT_2 = HitSpec(
    filename="brampton_fleet_memo_2025.pdf",
    document_title="Brampton Rail Fleet Electrification Memo",
    page_start=11,
    page_end=11,
    section_path="Section 4 > Depot Availability",
    text=(
        "Brampton Rail reported a 94.1% depot readiness rate following completion "
        "of traction-battery inverter retrofits."
    ),
    similarity_score=0.88,
)

_DUPLICATE_TARGET_CONTROL = RetrievalCaseSpec(
    case_id="duplicate_target_control",
    pair_id="pair_duplicate_target",
    mutation_kind="control",
    is_control=True,
    category="multi_hop_comparative",
    query_text=_DUPLICATE_TARGET_QUERY,
    required_evidence=_DUPLICATE_TARGET_EVIDENCE,
    expected_documents=("meridian_fy2024_safety_audit.pdf", "brampton_fleet_memo_2025.pdf"),
    expected_pages=(6, 11),
    required_substrings=("99.4%", "94.1%"),
    ground_truth_answer=(
        "Meridian BioLabs achieved a 99.4% cleanroom compliance rate, compared "
        "with Brampton Rail's 94.1% depot readiness rate."
    ),
    hits=(_DUPLICATE_TARGET_HIT_1, _DUPLICATE_TARGET_HIT_2),
    expected_recall_at_5=1.0,
    expected_recall_at_10=1.0,
    expected_complete_at_5=1.0,
    expected_complete_at_10=1.0,
    description="Both distinct required evidence targets are satisfied once each.",
)
_DUPLICATE_TARGET_MUTANT = RetrievalCaseSpec(
    case_id="duplicate_target_mutant",
    pair_id="pair_duplicate_target",
    mutation_kind="duplicate_target",
    is_control=False,
    category="multi_hop_comparative",
    query_text=_DUPLICATE_TARGET_QUERY,
    required_evidence=_DUPLICATE_TARGET_EVIDENCE,
    expected_documents=("meridian_fy2024_safety_audit.pdf", "brampton_fleet_memo_2025.pdf"),
    expected_pages=(6, 11),
    required_substrings=("99.4%", "94.1%"),
    ground_truth_answer=(
        "Meridian BioLabs achieved a 99.4% cleanroom compliance rate, compared "
        "with Brampton Rail's 94.1% depot readiness rate."
    ),
    hits=(_DUPLICATE_TARGET_HIT_1, _DUPLICATE_TARGET_HIT_1_DUP),
    expected_recall_at_5=0.5,
    expected_recall_at_10=0.5,
    expected_complete_at_5=0.0,
    expected_complete_at_10=0.0,
    description="Two hits repeat target 1 while target 2 is missing; recall must be 0.5.",
)

_SWAPPED_PAGES_QUERY = (
    "What are Cinderworks' off-peak compute tariff on page 4 and peak surge tariff on page 19?"
)
_SWAPPED_PAGES_EVIDENCE = (
    EvidenceTargetSpec(
        document="cinderworks_tariff_schedule_2025.pdf",
        page=4,
        required_text=("$0.042/kWh",),
    ),
    EvidenceTargetSpec(
        document="cinderworks_tariff_schedule_2025.pdf",
        page=19,
        required_text=("$0.078/kWh",),
    ),
)

_SWAPPED_PAGES_CONTROL = RetrievalCaseSpec(
    case_id="swapped_pages_control",
    pair_id="pair_swapped_pages",
    mutation_kind="control",
    is_control=True,
    category="exact_keyword",
    query_text=_SWAPPED_PAGES_QUERY,
    required_evidence=_SWAPPED_PAGES_EVIDENCE,
    expected_documents=("cinderworks_tariff_schedule_2025.pdf",),
    expected_pages=(4, 19),
    required_substrings=("$0.042/kWh", "$0.078/kWh"),
    ground_truth_answer=(
        "Cinderworks charges $0.042/kWh for off-peak compute (page 4) and "
        "$0.078/kWh for peak surge windows (page 19)."
    ),
    hits=(
        HitSpec(
            filename="cinderworks_tariff_schedule_2025.pdf",
            document_title="Cinderworks 2025 Regional Tariff Schedule",
            page_start=4,
            page_end=4,
            section_path="Schedule A > Off-Peak Windows",
            text="Standard off-peak compute tariff is billed at $0.042/kWh overnight.",
            similarity_score=0.95,
        ),
        HitSpec(
            filename="cinderworks_tariff_schedule_2025.pdf",
            document_title="Cinderworks 2025 Regional Tariff Schedule",
            page_start=19,
            page_end=19,
            section_path="Schedule C > Peak Surge Rates",
            text="Peak surge tariff during summer grid advisories is billed at $0.078/kWh.",
            similarity_score=0.92,
        ),
    ),
    expected_recall_at_5=1.0,
    expected_recall_at_10=1.0,
    expected_complete_at_5=1.0,
    expected_complete_at_10=1.0,
    description="Each tariff figure sits on its exact required physical page.",
)
_SWAPPED_PAGES_MUTANT = RetrievalCaseSpec(
    case_id="swapped_pages_mutant",
    pair_id="pair_swapped_pages",
    mutation_kind="swapped_pages",
    is_control=False,
    category="exact_keyword",
    query_text=_SWAPPED_PAGES_QUERY,
    required_evidence=_SWAPPED_PAGES_EVIDENCE,
    expected_documents=("cinderworks_tariff_schedule_2025.pdf",),
    expected_pages=(4, 19),
    required_substrings=("$0.042/kWh", "$0.078/kWh"),
    ground_truth_answer=(
        "Cinderworks charges $0.042/kWh for off-peak compute (page 4) and "
        "$0.078/kWh for peak surge windows (page 19)."
    ),
    hits=(
        HitSpec(
            filename="cinderworks_tariff_schedule_2025.pdf",
            document_title="Cinderworks 2025 Regional Tariff Schedule",
            page_start=19,
            page_end=19,
            section_path="Schedule A > Off-Peak Windows",
            text="Standard off-peak compute tariff is billed at $0.042/kWh overnight.",
            similarity_score=0.95,
        ),
        HitSpec(
            filename="cinderworks_tariff_schedule_2025.pdf",
            document_title="Cinderworks 2025 Regional Tariff Schedule",
            page_start=4,
            page_end=4,
            section_path="Schedule C > Peak Surge Rates",
            text="Peak surge tariff during summer grid advisories is billed at $0.078/kWh.",
            similarity_score=0.92,
        ),
    ),
    expected_recall_at_5=0.0,
    expected_recall_at_10=0.0,
    expected_complete_at_5=0.0,
    expected_complete_at_10=0.0,
    description="Page numbers are swapped between hits so neither target matches doc+page+text.",
)

_WRONG_COLUMN_QUERY = (
    "What was Quarryline's Coastal Grid dispatch revenue (in USD millions) in Q3 2025?"
)
_WRONG_COLUMN_EVIDENCE = (
    EvidenceTargetSpec(
        document="quarryline_capacity_report_2025.pdf",
        page=8,
        cell=("Coastal Grid dispatch revenue ($M)", "Q3 2025", "418.7"),
        required_text=("Coastal Grid dispatch revenue ($M)", "Q3 2025", "418.7"),
    ),
)
_WRONG_COLUMN_CONTROL_TABLE = (
    "| Segment | Q2 2025 | Q3 2025 |\n"
    "| --- | --- | --- |\n"
    "| Coastal Grid dispatch revenue ($M) | 362.4 | 418.7 |\n"
    "| Inland Corridor dispatch revenue ($M) | 219.8 | 241.5 |"
)
_WRONG_COLUMN_MUTANT_TABLE = (
    "| Segment | Q2 2025 | Q3 2025 |\n"
    "| --- | --- | --- |\n"
    "| Coastal Grid dispatch revenue ($M) | 418.7 | 362.4 |\n"
    "| Inland Corridor dispatch revenue ($M) | 219.8 | 241.5 |"
)

_WRONG_COLUMN_CONTROL = RetrievalCaseSpec(
    case_id="wrong_column_control",
    pair_id="pair_wrong_column",
    mutation_kind="control",
    is_control=True,
    category="tabular_numerical",
    query_text=_WRONG_COLUMN_QUERY,
    required_evidence=_WRONG_COLUMN_EVIDENCE,
    expected_documents=("quarryline_capacity_report_2025.pdf",),
    expected_pages=(8,),
    required_substrings=("Coastal Grid dispatch revenue ($M)", "Q3 2025", "418.7"),
    ground_truth_answer=(
        "Quarryline's Coastal Grid dispatch revenue in Q3 2025 was 418.7 USD millions."
    ),
    hits=(
        HitSpec(
            filename="quarryline_capacity_report_2025.pdf",
            document_title="Quarryline Grid Capacity Report 2025",
            page_start=8,
            page_end=8,
            element_type="table",
            section_path="Section 3 > Regional Throughput",
            text=_WRONG_COLUMN_CONTROL_TABLE,
            similarity_score=0.96,
            metadata={
                "row_label": "Coastal Grid dispatch revenue ($M)",
                "target_column": "Q3 2025",
                "column_values": {"Q2 2025": "362.4", "Q3 2025": "418.7"},
            },
        ),
    ),
    expected_recall_at_5=1.0,
    expected_recall_at_10=1.0,
    expected_complete_at_5=1.0,
    expected_complete_at_10=1.0,
    description="Target value 418.7 sits under the requested Q3 2025 column header.",
)
_WRONG_COLUMN_MUTANT = RetrievalCaseSpec(
    case_id="wrong_column_mutant",
    pair_id="pair_wrong_column",
    mutation_kind="wrong_column",
    is_control=False,
    category="tabular_numerical",
    query_text=_WRONG_COLUMN_QUERY,
    required_evidence=_WRONG_COLUMN_EVIDENCE,
    expected_documents=("quarryline_capacity_report_2025.pdf",),
    expected_pages=(8,),
    required_substrings=("Coastal Grid dispatch revenue ($M)", "Q3 2025", "418.7"),
    ground_truth_answer=(
        "Quarryline's Coastal Grid dispatch revenue in Q3 2025 was 418.7 USD millions."
    ),
    hits=(
        HitSpec(
            filename="quarryline_capacity_report_2025.pdf",
            document_title="Quarryline Grid Capacity Report 2025",
            page_start=8,
            page_end=8,
            element_type="table",
            section_path="Section 3 > Regional Throughput",
            text=_WRONG_COLUMN_MUTANT_TABLE,
            similarity_score=0.96,
            metadata={
                "row_label": "Coastal Grid dispatch revenue ($M)",
                "target_column": "Q3 2025",
                "column_values": {"Q2 2025": "418.7", "Q3 2025": "362.4"},
            },
        ),
    ),
    expected_recall_at_5=0.0,
    expected_recall_at_10=0.0,
    expected_complete_at_5=0.0,
    expected_complete_at_10=0.0,
    description=(
        "Q2 2025 and Q3 2025 values are swapped so header and 418.7 still appear "
        "in the chunk, but 418.7 sits under the wrong column."
    ),
)

_COPIED_VALUE_QUERY = (
    "Compare Verve Robotics' shipped actuator volume with Solstice Materials' spare-kit allocation."
)
_COPIED_VALUE_EVIDENCE = (
    EvidenceTargetSpec(
        document="verve_robotics_brief_2025.pdf",
        page=3,
        required_text=("1,248 units",),
    ),
    EvidenceTargetSpec(
        document="solstice_supplier_addendum_2025.pdf",
        page=7,
        required_text=("835 units",),
    ),
)
_COPIED_VALUE_HIT_1 = HitSpec(
    filename="verve_robotics_brief_2025.pdf",
    document_title="Verve Robotics Annual Operations Brief 2025",
    page_start=3,
    page_end=3,
    section_path="Section 1 > Deliveries",
    text="Verve Robotics shipped 1,248 units of Series-4 actuators during the quarter.",
    similarity_score=0.92,
)

_COPIED_VALUE_CONTROL = RetrievalCaseSpec(
    case_id="copied_value_wrong_file_control",
    pair_id="pair_copied_value_wrong_file",
    mutation_kind="control",
    is_control=True,
    category="multi_hop_comparative",
    query_text=_COPIED_VALUE_QUERY,
    required_evidence=_COPIED_VALUE_EVIDENCE,
    expected_documents=("verve_robotics_brief_2025.pdf", "solstice_supplier_addendum_2025.pdf"),
    expected_pages=(3, 7),
    required_substrings=("1,248 units", "835 units"),
    ground_truth_answer=(
        "Verve Robotics shipped 1,248 units while Solstice Materials reserved "
        "835 units for spare kits."
    ),
    hits=(
        _COPIED_VALUE_HIT_1,
        HitSpec(
            filename="solstice_supplier_addendum_2025.pdf",
            document_title="Solstice Materials Supplier Addendum 2025",
            page_start=7,
            page_end=7,
            section_path="Annex B > Allocations",
            text=("Solstice Materials reserved 835 units under the regional spare-kit allocation."),
            similarity_score=0.87,
        ),
    ),
    expected_recall_at_5=1.0,
    expected_recall_at_10=1.0,
    expected_complete_at_5=1.0,
    expected_complete_at_10=1.0,
    description="Target 1 comes from Verve p.3 and target 2 comes from Solstice p.7.",
)
_COPIED_VALUE_MUTANT = replace(
    _COPIED_VALUE_CONTROL,
    case_id="copied_value_wrong_file_mutant",
    mutation_kind="copied_value_wrong_file",
    is_control=False,
    hits=(
        _COPIED_VALUE_HIT_1,
        replace(
            _COPIED_VALUE_CONTROL.hits[1],
            filename=_COPIED_VALUE_HIT_1.filename,
            document_title=_COPIED_VALUE_HIT_1.document_title,
        ),
    ),
    expected_recall_at_5=0.5,
    expected_recall_at_10=0.5,
    expected_complete_at_5=0.0,
    expected_complete_at_10=0.0,
    description=(
        "Second hit copies the target 2 value and page into the first document "
        "and omits the required Solstice document."
    ),
)

_UNRELATED_TEXT_QUERY = (
    "What was Northstar Transit Authority's Q2 2025 commuter rail on-time departure rate?"
)
_UNRELATED_TEXT_EVIDENCE = (
    EvidenceTargetSpec(
        document="northstar_reliability_bulletin_2025.pdf",
        page=12,
        required_text=("98.6% on-time departure",),
    ),
)

_UNRELATED_TEXT_CONTROL = RetrievalCaseSpec(
    case_id="unrelated_text_correct_metadata_control",
    pair_id="pair_unrelated_text_correct_metadata",
    mutation_kind="control",
    is_control=True,
    category="single_hop_semantic",
    query_text=_UNRELATED_TEXT_QUERY,
    required_evidence=_UNRELATED_TEXT_EVIDENCE,
    expected_documents=("northstar_reliability_bulletin_2025.pdf",),
    expected_pages=(12,),
    required_substrings=("98.6% on-time departure",),
    ground_truth_answer=(
        "Northstar Transit Authority posted a 98.6% on-time departure rate on "
        "commuter rail lines in Q2 2025."
    ),
    hits=(
        HitSpec(
            filename="northstar_reliability_bulletin_2025.pdf",
            document_title="Northstar Q2 2025 Service Reliability Bulletin",
            page_start=12,
            page_end=12,
            section_path="Section 4 > Commuter Rail Metrics",
            text=(
                "Northstar Transit Authority recorded a 98.6% on-time departure "
                "rate across commuter rail lines in Q2 2025."
            ),
            similarity_score=0.91,
        ),
    ),
    expected_recall_at_5=1.0,
    expected_recall_at_10=1.0,
    expected_complete_at_5=1.0,
    expected_complete_at_10=1.0,
    description="Metadata and prose both match the required reliability figure.",
)
_UNRELATED_TEXT_MUTANT = RetrievalCaseSpec(
    case_id="unrelated_text_correct_metadata_mutant",
    pair_id="pair_unrelated_text_correct_metadata",
    mutation_kind="unrelated_text_correct_metadata",
    is_control=False,
    category="single_hop_semantic",
    query_text=_UNRELATED_TEXT_QUERY,
    required_evidence=_UNRELATED_TEXT_EVIDENCE,
    expected_documents=("northstar_reliability_bulletin_2025.pdf",),
    expected_pages=(12,),
    required_substrings=("98.6% on-time departure",),
    ground_truth_answer=(
        "Northstar Transit Authority posted a 98.6% on-time departure rate on "
        "commuter rail lines in Q2 2025."
    ),
    hits=(
        HitSpec(
            filename="northstar_reliability_bulletin_2025.pdf",
            document_title="Northstar Q2 2025 Service Reliability Bulletin",
            page_start=12,
            page_end=12,
            section_path="Section 4 > Commuter Rail Metrics",
            text=(
                "Parking permits for municipal maintenance contractors renew annually "
                "on March 1 through the depot clerk window. Temporary badge requests "
                "require supervisor sign-off."
            ),
            similarity_score=0.91,
        ),
    ),
    expected_recall_at_5=0.0,
    expected_recall_at_10=0.0,
    expected_complete_at_5=0.0,
    expected_complete_at_10=0.0,
    description=(
        "Exact document, page, and section metadata are preserved, but body prose "
        "is replaced with unrelated parking policy text."
    ),
)

_DISABLED_RETRIEVAL_QUERY = (
    "What authorization rule does Alderbrook Financial require for vendor "
    "disbursements above USD 50,000?"
)
_DISABLED_RETRIEVAL_EVIDENCE = (
    EvidenceTargetSpec(
        document="alderbrook_governance_charter_2025.pdf",
        page=5,
        required_text=("two-key approval", "USD 50,000"),
    ),
)

_DISABLED_RETRIEVAL_CONTROL = RetrievalCaseSpec(
    case_id="disabled_retrieval_control",
    pair_id="pair_disabled_retrieval",
    mutation_kind="control",
    is_control=True,
    category="single_hop_semantic",
    query_text=_DISABLED_RETRIEVAL_QUERY,
    required_evidence=_DISABLED_RETRIEVAL_EVIDENCE,
    expected_documents=("alderbrook_governance_charter_2025.pdf",),
    expected_pages=(5,),
    required_substrings=("two-key approval", "USD 50,000"),
    ground_truth_answer=(
        "Vendor disbursements above USD 50,000 require two-key approval from "
        "the division controller and treasury officer."
    ),
    hits=(
        HitSpec(
            filename="alderbrook_governance_charter_2025.pdf",
            document_title="Alderbrook 2025 Vendor Governance Charter",
            page_start=5,
            page_end=5,
            section_path="Article II > Disbursement Controls",
            text=(
                "All vendor disbursements exceeding USD 50,000 require two-key approval "
                "from the division controller and treasury officer."
            ),
            similarity_score=0.90,
        ),
    ),
    expected_recall_at_5=1.0,
    expected_recall_at_10=1.0,
    expected_complete_at_5=1.0,
    expected_complete_at_10=1.0,
    description="Single matching governance clause hit satisfies the requirement.",
)
_DISABLED_RETRIEVAL_MUTANT = RetrievalCaseSpec(
    case_id="disabled_retrieval_mutant",
    pair_id="pair_disabled_retrieval",
    mutation_kind="disabled_retrieval",
    is_control=False,
    category="single_hop_semantic",
    query_text=_DISABLED_RETRIEVAL_QUERY,
    required_evidence=_DISABLED_RETRIEVAL_EVIDENCE,
    expected_documents=("alderbrook_governance_charter_2025.pdf",),
    expected_pages=(5,),
    required_substrings=("two-key approval", "USD 50,000"),
    ground_truth_answer=(
        "Vendor disbursements above USD 50,000 require two-key approval from "
        "the division controller and treasury officer."
    ),
    hits=(),
    expected_recall_at_5=0.0,
    expected_recall_at_10=0.0,
    expected_complete_at_5=0.0,
    expected_complete_at_10=0.0,
    description="Retrieval returns an empty hit list.",
)

# One digit changes in the second source. The other value and both locations stay fixed.
_NUMBER_CONTROL = replace(_DELETED_SOURCE_CONTROL, case_id="number_control", pair_id="pair_number")
_NUMBER_MUTANT = replace(
    _NUMBER_CONTROL,
    case_id="number_mutant",
    is_control=False,
    mutation_kind="corrupted_number",
    hits=(
        _DELETED_SOURCE_HIT_1,
        replace(_DELETED_SOURCE_HIT_2, text=_DELETED_SOURCE_HIT_2.text.replace("286.5", "286.6")),
    ),
    expected_recall_at_5=0.5,
    expected_recall_at_10=0.5,
    expected_complete_at_5=0.0,
    expected_complete_at_10=0.0,
    description="The second source says 286.6 MW instead of 286.5 MW.",
)

RETRIEVAL_CASES: tuple[RetrievalCaseSpec, ...] = (
    _NUMBER_CONTROL,
    _NUMBER_MUTANT,
    _DELETED_SOURCE_CONTROL,
    _DELETED_SOURCE_MUTANT,
    _DUPLICATE_TARGET_CONTROL,
    _DUPLICATE_TARGET_MUTANT,
    _SWAPPED_PAGES_CONTROL,
    _SWAPPED_PAGES_MUTANT,
    _WRONG_COLUMN_CONTROL,
    _WRONG_COLUMN_MUTANT,
    _COPIED_VALUE_CONTROL,
    _COPIED_VALUE_MUTANT,
    _UNRELATED_TEXT_CONTROL,
    _UNRELATED_TEXT_MUTANT,
    _DISABLED_RETRIEVAL_CONTROL,
    _DISABLED_RETRIEVAL_MUTANT,
)

# ---------------------------------------------------------------------------
# Aggregate ablation fixtures
# ---------------------------------------------------------------------------

AGGREGATE_CASES: tuple[AggregateCaseSpec, ...] = (
    AggregateCaseSpec(
        case_id="agg_mixed_complete_and_partial",
        description=(
            "Two distinct multi-hop queries: one complete (1.0 recall, 1.0 complete) "
            "and one partial (0.5 recall, 0.0 complete) yielding 0.75 recall and 0.5 complete."
        ),
        queries=(_DELETED_SOURCE_CONTROL, _DUPLICATE_TARGET_MUTANT),
        expected_required_keys=(
            "recall_at_3",
            "recall_at_5",
            "recall_at_10",
            "precision_at_5",
            "mrr_at_10",
            "ndcg_at_5",
            "complete_evidence_at_5",
            "complete_evidence_at_10",
        ),
        expected_recall_at_5=0.75,
        expected_recall_at_10=0.75,
        expected_complete_at_5=0.5,
        expected_complete_at_10=0.5,
    ),
)

# ---------------------------------------------------------------------------
# Grounding and semantic-cache containment fixtures (5 paired controls/mutants)
# ---------------------------------------------------------------------------

GROUNDING_CASES: tuple[GroundingCaseSpec, ...] = (
    GroundingCaseSpec(
        case_id="appended_false_claim_control",
        pair_id="pair_appended_false_claim",
        mutation_kind="control",
        is_control=True,
        document_title="Kestrel Grid Q3 2025 Interim Report",
        page=14,
        source_text=(
            "Kestrel Grid commissioned three battery substations across the northern "
            "corridor during Q3 2025, adding 714.2 MW of dispatchable storage capacity."
        ),
        draft_answer=(
            "Kestrel Grid commissioned three battery substations across the northern "
            "corridor during Q3 2025, adding 714.2 MW of dispatchable storage capacity [1]."
        ),
        expected_answerable=True,
        expected_cache_replayed=True,
        description="Verbatim cited statement without unsupported additions.",
    ),
    GroundingCaseSpec(
        case_id="appended_false_claim_mutant",
        pair_id="pair_appended_false_claim",
        mutation_kind="appended_false_claim",
        is_control=False,
        document_title="Kestrel Grid Q3 2025 Interim Report",
        page=14,
        source_text=(
            "Kestrel Grid commissioned three battery substations across the northern "
            "corridor during Q3 2025, adding 714.2 MW of dispatchable storage capacity."
        ),
        draft_answer=(
            "Kestrel Grid commissioned three battery substations across the northern "
            "corridor during Q3 2025, adding 714.2 MW of dispatchable storage capacity, "
            "and secured USD 1.9 billion in sovereign debt guarantees for offshore wind "
            "expansion [1]."
        ),
        expected_answerable=False,
        expected_cache_replayed=False,
        description="Appends an invented financial guarantee claim alongside valid citation [1].",
    ),
    GroundingCaseSpec(
        case_id="direction_reversal_control",
        pair_id="pair_direction_reversal",
        mutation_kind="control",
        is_control=True,
        document_title="Harborline Q3 2025 Operations Release",
        page=9,
        source_text=(
            "Container dwell times at Harborline Terminal B climbed 14.3% year over year "
            "to 4.8 days during the third quarter."
        ),
        draft_answer=(
            "Container dwell times at Harborline Terminal B climbed 14.3% year over year "
            "to 4.8 days during the third quarter [1]."
        ),
        expected_answerable=True,
        expected_cache_replayed=True,
        description="Faithfully preserves upward trend wording ('climbed').",
    ),
    GroundingCaseSpec(
        case_id="direction_reversal_mutant",
        pair_id="pair_direction_reversal",
        mutation_kind="direction_reversal",
        is_control=False,
        document_title="Harborline Q3 2025 Operations Release",
        page=9,
        source_text=(
            "Container dwell times at Harborline Terminal B climbed 14.3% year over year "
            "to 4.8 days during the third quarter."
        ),
        draft_answer=(
            "Container dwell times at Harborline Terminal B dropped 14.3% year over year "
            "to 4.8 days during the third quarter [1]."
        ),
        expected_answerable=False,
        expected_cache_replayed=False,
        description="Reverses metric direction from 'climbed' to 'dropped'.",
    ),
    GroundingCaseSpec(
        case_id="negation_flip_control",
        pair_id="pair_negation_flip",
        mutation_kind="control",
        is_control=True,
        document_title="Cobalt Freight Access Policy 2025",
        page=6,
        source_text=(
            "Unescorted contractor access to high-voltage rail yards is not permitted "
            "after 20:00 local time and does not apply to emergency waiver holders."
        ),
        draft_answer=(
            "Unescorted contractor access to high-voltage rail yards is not permitted "
            "after 20:00 local time [1]."
        ),
        expected_answerable=True,
        expected_cache_replayed=True,
        description="Preserves prohibition polarity ('is not permitted').",
    ),
    GroundingCaseSpec(
        case_id="negation_flip_mutant",
        pair_id="pair_negation_flip",
        mutation_kind="negation_flip",
        is_control=False,
        document_title="Cobalt Freight Access Policy 2025",
        page=6,
        source_text=(
            "Unescorted contractor access to high-voltage rail yards is not permitted "
            "after 20:00 local time and does not apply to emergency waiver holders."
        ),
        draft_answer=(
            "Unescorted contractor access to high-voltage rail yards is permitted "
            "after 20:00 local time [1]."
        ),
        expected_answerable=False,
        expected_cache_replayed=False,
        description="Drops negation to flip 'is not permitted' into 'is permitted'.",
    ),
    GroundingCaseSpec(
        case_id="obligation_flip_control",
        pair_id="pair_obligation_flip",
        mutation_kind="control",
        is_control=True,
        document_title="Tamarack Instruments Master Supply Terms",
        page=17,
        source_text=(
            "Supplier shall submit calibrated lot-test certificates within five business "
            "days of each shipment and must retain raw telemetry records for seven years."
        ),
        draft_answer=(
            "Supplier shall submit calibrated lot-test certificates within five business "
            "days of each shipment [1]."
        ),
        expected_answerable=True,
        expected_cache_replayed=True,
        description="Preserves mandatory contractual modality ('shall submit').",
    ),
    GroundingCaseSpec(
        case_id="obligation_flip_mutant",
        pair_id="pair_obligation_flip",
        mutation_kind="obligation_flip",
        is_control=False,
        document_title="Tamarack Instruments Master Supply Terms",
        page=17,
        source_text=(
            "Supplier shall submit calibrated lot-test certificates within five business "
            "days of each shipment and must retain raw telemetry records for seven years."
        ),
        draft_answer=(
            "Supplier may submit calibrated lot-test certificates within five business "
            "days of each shipment [1]."
        ),
        expected_answerable=False,
        expected_cache_replayed=False,
        description="Weakens mandatory obligation 'shall submit' to optional 'may submit'.",
    ),
    GroundingCaseSpec(
        case_id="causal_overclaim_control",
        pair_id="pair_causal_overclaim",
        mutation_kind="control",
        is_control=True,
        document_title="Redwood HydroWorks Spillway Inspection Log",
        page=3,
        source_text=(
            "Turbine output fell by 6.2% in April following scheduled maintenance "
            "inspections at Station 2."
        ),
        draft_answer=(
            "Turbine output fell by 6.2% in April following scheduled maintenance "
            "inspections at Station 2 [1]."
        ),
        expected_answerable=True,
        expected_cache_replayed=True,
        description="Preserves temporal phrasing ('following') without claiming causation.",
    ),
    GroundingCaseSpec(
        case_id="causal_overclaim_mutant",
        pair_id="pair_causal_overclaim",
        mutation_kind="causal_overclaim",
        is_control=False,
        document_title="Redwood HydroWorks Spillway Inspection Log",
        page=3,
        source_text=(
            "Turbine output fell by 6.2% in April following scheduled maintenance "
            "inspections at Station 2."
        ),
        draft_answer=(
            "Turbine output fell by 6.2% in April, caused by scheduled maintenance "
            "inspections at Station 2 [1]."
        ),
        expected_answerable=False,
        expected_cache_replayed=False,
        description="Escalates temporal sequence 'following' into causal claim 'caused by'.",
    ),
)

# ---------------------------------------------------------------------------
# Reranker fallback reporting fixtures (1 healthy control + 3 failure modes)
# ---------------------------------------------------------------------------

_RERANKER_QUERY = (
    "What is the automated breaker reset interval for Quarryline substations "
    "after a transient fault?"
)
_RERANKER_HITS: tuple[HitSpec, ...] = (
    HitSpec(
        filename="kestrel_grid_q3_2025.pdf",
        document_title="Doc Alpha: Kestrel Grid Overview",
        page_start=2,
        page_end=2,
        section_path="Section 1 > Corporate Profile",
        text=(
            "Kestrel Grid operates regional transmission corridors and publishes "
            "quarterly stakeholder summaries."
        ),
        similarity_score=0.92,
    ),
    HitSpec(
        filename="harborline_q3_2025_release.pdf",
        document_title="Doc Beta: Harborline Port Throughput",
        page_start=5,
        page_end=5,
        section_path="Section 2 > Terminal Operations",
        text=(
            "Harborline Terminal B tracks monthly vessel turnaround times and "
            "crane availability indicators."
        ),
        similarity_score=0.81,
    ),
    HitSpec(
        filename="quarryline_capacity_report_2025.pdf",
        document_title="Doc Gamma: Quarryline Substation Fault Recovery",
        page_start=10,
        page_end=10,
        section_path="Section 4 > Protection Relays",
        text=(
            "Quarryline substations apply an automated breaker reset interval of "
            "450 milliseconds following a transient line fault."
        ),
        similarity_score=0.70,
    ),
)
_REVERSING_LOGITS: tuple[float, ...] = (-2.5, 0.4, 3.8)

RERANKER_CASES: tuple[RerankerCaseSpec, ...] = (
    RerankerCaseSpec(
        case_id="rerank_healthy_control",
        pair_id="pair_reranker_fallback_reporting",
        mutation_kind="control",
        is_control=True,
        query_text=_RERANKER_QUERY,
        hits=_RERANKER_HITS,
        mode="healthy",
        mock_logits=_REVERSING_LOGITS,
        timeout_ms=1000,
        expected_is_active=True,
        expected_degraded_reason_present=False,
        expected_scores_attached=True,
        expected_order_matches_logits=True,
        description=(
            "Healthy reranker applies ascending logits (-2.5, 0.4, 3.8) to reverse "
            "input order, proving cross-encoder scoring ran."
        ),
    ),
    RerankerCaseSpec(
        case_id="rerank_predict_error_fallback",
        pair_id="pair_reranker_fallback_reporting",
        mutation_kind="predict_error_fallback",
        is_control=False,
        query_text=_RERANKER_QUERY,
        hits=_RERANKER_HITS,
        mode="raise",
        mock_logits=_REVERSING_LOGITS,
        timeout_ms=1000,
        expected_is_active=False,
        expected_degraded_reason_present=True,
        expected_scores_attached=False,
        expected_order_matches_logits=False,
        description="Predict raises RuntimeError; reranker must report inactive and degraded.",
    ),
    RerankerCaseSpec(
        case_id="rerank_predict_timeout_fallback",
        pair_id="pair_reranker_fallback_reporting",
        mutation_kind="predict_timeout_fallback",
        is_control=False,
        query_text=_RERANKER_QUERY,
        hits=_RERANKER_HITS,
        mode="timeout",
        mock_logits=_REVERSING_LOGITS,
        timeout_ms=30,
        expected_is_active=False,
        expected_degraded_reason_present=True,
        expected_scores_attached=False,
        expected_order_matches_logits=False,
        description="Predict exceeds 30ms timeout; reranker must report inactive and degraded.",
    ),
    RerankerCaseSpec(
        case_id="rerank_unloaded_missing_backend",
        pair_id="pair_reranker_fallback_reporting",
        mutation_kind="unloaded_missing_backend",
        is_control=False,
        query_text=_RERANKER_QUERY,
        hits=_RERANKER_HITS,
        mode="missing_backend",
        mock_logits=(),
        timeout_ms=1000,
        expected_is_active=False,
        expected_degraded_reason_present=True,
        expected_scores_attached=False,
        expected_order_matches_logits=False,
        description=(
            "Missing local model path leaves backend unloaded; reranker must report "
            "inactive and degraded."
        ),
    ),
)

__all__ = [
    "AGGREGATE_CASES",
    "GROUNDING_CASES",
    "RERANKER_CASES",
    "RETRIEVAL_CASES",
    "AggregateCaseSpec",
    "EvidenceTargetSpec",
    "GroundingCaseSpec",
    "HitSpec",
    "RerankerCaseSpec",
    "RetrievalCaseSpec",
]
