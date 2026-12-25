"""Evaluation dataset schemas and data structures."""

from collections.abc import Iterator
from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, Field, field_validator, model_validator


class PageLocation(BaseModel):
    """Physical page location binding."""

    type: Literal["page"] = "page"
    page: int = Field(ge=1, description="1-based physical page number")


class LineRangeLocation(BaseModel):
    """Inclusive line-range location binding for line-oriented sources."""

    type: Literal["line_range"] = "line_range"
    start_line: int = Field(ge=1, description="1-based inclusive start line")
    end_line: int = Field(ge=1, description="1-based inclusive end line")

    @model_validator(mode="after")
    def _validate_range(self) -> Self:
        if self.end_line < self.start_line:
            raise ValueError("end_line must be >= start_line")
        return self


class TableLocation(BaseModel):
    """Structured table cell/row/column location binding."""

    type: Literal["table"] = "table"
    page: int | None = Field(
        default=None,
        ge=1,
        description="Optional 1-based physical page number",
    )
    header: str | None = Field(default=None, description="Expected column header label")
    row: str | None = Field(default=None, description="Expected row label")
    value: str | None = Field(default=None, description="Expected cell value at (row, header)")

    @model_validator(mode="after")
    def _validate_table_fields(self) -> Self:
        for field_name in ("header", "row", "value"):
            raw = getattr(self, field_name)
            if raw is not None:
                stripped = raw.strip()
                if not stripped:
                    raise ValueError(f"{field_name} must not be blank")
                setattr(self, field_name, stripped)
        if self.header is None and self.row is None and self.value is None:
            raise ValueError("At least one of header, row, or value must be provided")
        return self


EvidenceLocation = Annotated[
    PageLocation | LineRangeLocation | TableLocation,
    Field(discriminator="type"),
]


class RequiredEvidence(BaseModel):
    """Explicit source-bound evidence target binding document, location, and content."""

    document: str = Field(min_length=1, description="Canonical manifest document identity")
    location: EvidenceLocation = Field(description="Native source location binding")
    required_text: list[str] = Field(
        default_factory=list,
        description="All substrings required within the bound evidence unit",
    )

    @field_validator("document")
    @classmethod
    def _validate_document(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("document must not be blank")
        return stripped

    @field_validator("required_text")
    @classmethod
    def _validate_required_text(cls, value: list[str]) -> list[str]:
        stripped_items: list[str] = []
        for item in value:
            stripped = item.strip()
            if not stripped:
                raise ValueError("required_text entries must not be blank")
            stripped_items.append(stripped)
        return stripped_items

    @model_validator(mode="after")
    def _validate_content_binding(self) -> Self:
        has_table_value = (
            isinstance(self.location, TableLocation) and self.location.value is not None
        )
        if not self.required_text and not has_table_value:
            raise ValueError(
                "required_text must be non-empty unless location is a TableLocation with value"
            )
        return self


class GoldenQuery(BaseModel):
    """Represents a single curated ground-truth query in the golden evaluation dataset."""

    id: str = Field(description="Unique identifier for the evaluation query (e.g. q01)")
    category: Literal[
        "exact_keyword",
        "single_hop_semantic",
        "multi_hop_comparative",
        "tabular_numerical",
        "unanswerable_adversarial",
    ] = Field(description="Evaluation category archetype")
    query: str = Field(min_length=3, description="Evaluated query string")
    expected_documents: list[str] = Field(
        default_factory=list,
        description="List of expected matching document filenames or canonical titles",
    )
    expected_pages: list[int] = Field(
        default_factory=list,
        description="1-based page numbers where supporting evidence appears",
    )
    required_substrings: list[str] = Field(
        default_factory=list,
        description="Exact case-insensitive substrings present in the source pages",
    )
    required_evidence: list[RequiredEvidence] = Field(
        default_factory=list,
        description=(
            "Explicit source-bound evidence targets binding document, "
            "native location, and content"
        ),
    )
    ground_truth_answer: str = Field(
        min_length=3,
        description="Reference ground-truth answer for generation evaluation",
    )
    is_answerable: bool = Field(
        default=True,
        description="Whether the query is answerable from the corpus (False for adversarial)",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Optional metadata or tags",
    )


class GoldenDataset(BaseModel):
    """Encapsulates a versioned collection of GoldenQuery instances."""

    version: str = Field(default="v1", description="Dataset version identifier")
    description: str = Field(default="", description="Description of dataset domain and coverage")
    queries: list[GoldenQuery] = Field(
        default_factory=list,
        description="List of golden queries",
    )

    def __iter__(self) -> Iterator[GoldenQuery]:  # type: ignore[override]
        return iter(self.queries)

    def __len__(self) -> int:
        return len(self.queries)

    def __getitem__(self, index: int) -> GoldenQuery:
        return self.queries[index]

    def get_by_category(self, category: str) -> list[GoldenQuery]:
        """Filter queries by category archetype."""
        return [q for q in self.queries if q.category == category]
