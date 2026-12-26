# ⚠️ Major changes ahead

> [!WARNING]
> Much of this project is changing. We’ve withdrawn the earlier benchmarks and performance claims. Please don’t cite them.
>
> **We’ll publish new results only after we’ve verified them.**

---

## Hybrid and Agentic RAG Platform

This project explores how to answer questions about financial filings and technical documents while keeping each answer traceable to its source.

For example, when you ask how a company’s revenue changed, the goal is to show the calculation alongside the original table, with the reporting periods and units in view.

[Backend](app/) · [Dashboard](dashboard/) · [Evaluation](evals/) · [Tests](tests/)

## Target architecture

**Design goal · Implementation and verification are ongoing.** The diagrams describe the intended system. Individual capabilities may be incomplete or change during development.

[System map](#system-map) · [Ingestion](#ingestion) · [Retrieval](#retrieval) · [Answer verification](#answer-verification) · [Research](#research-and-reports) · [Evaluation](#evaluation-and-release)

### System map

The platform is a modular monolith. FastAPI handles interactive requests, Celery runs background work, and both use the same rules for document access, evidence and calculations.

```mermaid
flowchart TB
    UI["React and TypeScript · English and Persian"] <-->|JSON and server-sent events| API["FastAPI · authentication and permissions"]
    API --> Library["Document library"]
    API --> Runner["QueryRunner"]
    Library --> Queue["Redis job queue"]
    API -->|Research and reports| Queue
    Queue --> Workers["Celery workers"]
    Workers -->|Research questions| Runner
    Workers --> Files[("Versioned originals")]
    Library --> Files
    Workers --> DB[("PostgreSQL · evidence and indexes")]
    Runner --> DB
    Runner --> Cache[("Redis answer cache")]
    Workers --> Models["Model adapters"]
    Runner --> Models
    Models --> Local["Local inference"]
    Models -.->|Explicit approval| Remote["External provider"]
```

The default workflow runs locally. An external request requires a deliberate choice of destination. Provider credentials stay on the server. Each embedding index belongs to a specific model revision and preprocessing configuration. The API and workers must agree on that configuration before searching.

### Ingestion

Each file in a batch has its own status and retry path. A failed replacement leaves the previous searchable version available.

```mermaid
flowchart TD
    Upload["Authorize upload and preserve original"] --> Job["Queue a job for this file version"]
    Job --> Format{"Source type"}
    Format -->|PDF| Layout["Extract layout and tables"]
    Layout -->|Scanned regions| OCR["OCR with word coordinates"]
    Layout -->|Native text| Evidence
    OCR --> Evidence
    Format -->|Text or Markdown| Text["Preserve lines and headings"]
    Format -->|Office files| Office["Extract paragraphs, cells and slides"]
    Text --> Evidence["Record evidence and source locations"]
    Office --> Evidence
    Evidence --> Chunks["Link searchable passages to parent sections"]
    Chunks --> Dense["Multilingual embeddings"]
    Chunks --> Sparse["Lexical index and exact identifiers"]
    Dense --> Check{"Both indexes searchable?"}
    Sparse --> Check
    Check -->|Yes| Ready["Activate version and invalidate stale answers"]
    Check -->|No| Retry["Keep failure details for retry"]
```

| Evidence | What the reader can inspect |
| --- | --- |
| Passage | Original wording, section and highlighted page region or line range |
| Table cell | Row label, column headers, reporting period, scale, currency and notes |
| Spreadsheet | Sheet and cell address, with stale or missing formula results flagged |
| Figure or slide | Source region and an explicit distinction between printed labels and visual estimates |

### Retrieval

QueryRunner resolves follow-up questions using private conversation history. It checks access to the selected files and collections before looking up a cached answer. The same restrictions apply to every subquery, retry and parent passage.

```mermaid
flowchart TD
    Scope["Resolve question and permitted sources"] --> Cache{"Reusable verified answer?"}
    Cache -->|Yes| Return["Recheck source access and return"]
    Cache -->|No or unavailable| Plan["Plan direct lookup, comparison or subqueries"]
    Plan --> Dense["pgvector similarity search"]
    Plan --> Lex["English and Persian full-text search"]
    Dense --> Fusion["Reciprocal rank fusion"]
    Lex --> Fusion
    Fusion --> Rank["Rerank candidates and expand parent context"]
    Rank --> Assess{"Evidence covers the question?"}
    Assess -->|Yes| Verify["Verify claims and inputs"]
    Assess -->|Gap and retries available| Rewrite["Refine the search within scope"]
    Rewrite --> Plan
    Assess -->|Unresolved| Gap["Identify missing or conflicting evidence"]
```

Cache reuse depends on the effective question, access scope, source versions, language, model, calculation rules and evidence policy. Deleting a source invalidates dependent answers. A cache outage sends the question through fresh retrieval.

### Answer verification

A model can propose evidence and an operation. The server resolves the cited passages or cells and checks that the entity, metric, period and units agree. A unique cell lookup can bypass generation entirely.

```mermaid
flowchart TD
    Input["Scoped evidence"] --> Route{"What does the question need?"}
    Route -->|Lookup| Value["Read the exact value"]
    Route -->|Calculation| Math["Validate operands and run an approved operation"]
    Route -->|Explanation| Claims["Link each proposed claim to source IDs"]
    Value --> Gate{"Check support and coverage"}
    Math --> Gate
    Claims --> Gate
    Gate -->|Complete| Full["Answer with citations"]
    Gate -->|Partial| Partial["Show supported claims and name the gaps"]
    Gate -->|Ambiguous or conflicting| Clarify["Ask for clarification or show the conflict"]
    Gate -->|Insufficient| Stop["Abstain and explain what is missing"]
```

For a revenue comparison, the verifier checks that both values refer to the same company and comparable periods. It reconciles scales, checks currencies and uses parameterized database queries and typed arithmetic. The answer shows its inputs, calculation and source links. If a period is missing, the system can show the available value and withhold the change.

JSON responses, the final streaming event, private history and reports share the same decision. Streaming can show progress while checks run. A processing failure appears as an error so readers can distinguish it from a gap in the documents.

### Research and reports

Long-running reviews keep a record of every selected file, including skipped and failed files. A reader can resume an interrupted investigation and inspect which sources support each finding.

```mermaid
flowchart LR
    Scope["Selected files"] --> Plan["Save review plan"]
    Plan --> Review["Review sections through QueryRunner"]
    Review --> Ledger[("Coverage and findings")]
    Ledger -->|Unfinished work| Review
    Ledger --> Compare["Compare versions and flag contradictions"]
    Compare --> Report["Private report with citations and gaps"]
```

The workspace supports right-to-left Persian and left-to-right English. Readers can open the original evidence beside a translated answer, inspect differences between versions and flag errors. Proposed terminology and feedback changes go through independent review before reuse.

### Evaluation and release

| Check | Evidence required |
| --- | --- |
| Retrieval | Compare dense, lexical, hybrid and reranked search against annotated source locations |
| Grounding | Test incorrect sources, reversed claims, incompatible units, missing evidence and abstentions |
| Language | Check English and Persian questions against documents in either language |
| Execution | Compare direct, API, streaming and worker outcomes with real providers |
| Operations | Test access isolation, deletion, load, backup restoration and recovery |

```mermaid
flowchart LR
    Fixtures["Reviewed test cases"] --> CI["Automated regression checks"]
    CI --> Live["Live pipeline evaluation"]
    Live --> Review{"Independent review"}
    Review -->|Gaps| Repair["Correct and rerun"]
    Repair --> CI
    Review -->|Confirmed| Publish["Publish verified findings"]
```

Dry runs check the evaluation machinery. Performance reporting requires live runs with recorded configurations, separate cold and warm cache runs, and review of failures. Administrators can inspect aggregate stage timings, provider usage and errors without exposing private document text.

---

## Run locally

Review the [environment settings](.env.example) before starting the services.

```bash
docker compose up -d
uv sync
uv run alembic upgrade head
```

Build the dashboard and start the API from the repository root.

```bash
(cd dashboard && npm install && npm run build)
uv run uvicorn app.main:app --reload
```

Open the server address printed by Uvicorn and append `/dashboard/` for the dashboard or `/docs` for the API reference.

### Run the tests

```bash
uv run pytest tests/unit -v
(cd dashboard && npm test)
```
