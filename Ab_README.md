# AgentSemantic — Column Matcher

## Purpose

AgentSemantic automates the discovery of semantically equivalent columns across two different schemas — even when field names, units, or terminology differ (e.g. `uei` ↔ `recipient_uei`, `end_dt` ↔ `period_end`, `amount_obligated_thousands` ↔ `obligated_amount_usd`).

This is a core problem in **data integration, ETL pipelines, and schema alignment**, where source and target systems often use different naming conventions for the same real-world concept. Manual mapping is slow and error-prone at scale; AgentSemantic uses a two-stage AI pipeline to do it automatically:

1. **Retrieval stage** — TF-IDF or sentence-BERT cosine similarity shortlists the most likely candidate matches for each source column.
2. **LLM verification stage** (optional) — Claude reads the column name and definition of each candidate pair and confirms whether they represent the same real-world attribute, returning a confidence score.

The result is a one-to-one mapping table with scores, ready for review or downstream automation.

**Two matchers are provided:**

| Script | Approach | Best for |
|---|---|---|
| `column_matcher.py` | TF-IDF + fuzzy name + optional ECF numeric profiling | Exploratory matching, ranked shortlists |
| `column_matcher_llms4om.py` | LLMs4OM pipeline (arXiv 2404.10317) — retrieval + LLM verifier | High-precision one-to-one mapping |

---

## Prerequisites

```bash
pip install pandas scikit-learn openpyxl numpy
pip install anthropic          # required only for column_matcher_llms4om.py (LLM mode)
pip install sentence-transformers  # optional — improves retrieval in LLMs4OM matcher
```

Both scripts accept **Excel (`.xlsx`)** and **CSV (`.csv`)** files interchangeably. Each file must have at minimum two columns:

| Column header | Description |
|---|---|
| `column_name` | Name of the field/column |
| `column_definition` | Human-readable description of the field |

Sample files are provided in `test_data/`: `source_crm.xlsx` and `target_erp.xlsx`. You can pass `.csv` files the same way — the file type is detected automatically from the extension.

---

## 1. `column_matcher.py` — ECF-based Semantic Matcher

A three-step scoring pipeline:
1. **TF-IDF cosine similarity** on column definitions
2. **Fuzzy name similarity** (token-aware)
3. **ECF numeric profile comparison** (optional — when raw data sheets are provided)

### Quick smoke test (no files needed)

```bash
python column_matcher.py
```

Runs a built-in synthetic test and prints ranked matches to the terminal.

### Match two Excel files

```bash
python column_matcher.py source_crm.xlsx target_erp.xlsx
```

Saves results to `column_match_results.xlsx` (two sheets: `Matches` and `Best_Match_Summary`).

### Specify a custom output path

```bash
python column_matcher.py source_crm.xlsx target_erp.xlsx my_results.xlsx
```

### Use as a Python module

```python
from column_matcher import match_columns, match_and_save

# Return a DataFrame
df = match_columns("source_crm.xlsx", "target_erp.xlsx", top_n=5)
print(df)

# Match and save to Excel in one call
df = match_and_save(
    "source_crm.xlsx",
    "target_erp.xlsx",
    output_path="results.xlsx",
    name_weight=0.35,        # weight for fuzzy name similarity
    definition_weight=0.65,  # weight for TF-IDF definition score
    top_n=5,                 # top N matches per source column
)
```

### With ECF numeric profiling (optional)

Provide a second sheet in each Excel file containing actual data values:

```python
df = match_and_save(
    "source_crm.xlsx",
    "target_erp.xlsx",
    name_weight=0.30,
    definition_weight=0.55,
    # remaining 0.15 is allocated to numeric ECF similarity
    data_sheet_a="data",    # sheet name in source file
    data_sheet_b="data",    # sheet name in target file
)
```

### Output columns

| Column | Description |
|---|---|
| `source_name` | Source column name |
| `source_definition` | Source column definition |
| `match_rank` | 1 = best match |
| `matched_name` | Matched target column name |
| `matched_definition` | Matched target column definition |
| `name_score` | Fuzzy name similarity [0–1] |
| `definition_score` | TF-IDF cosine similarity [0–1] |
| `numeric_score` | ECF profile similarity [0–1] |
| `composite_score` | Weighted combined score [0–1] |

---

## 2. `column_matcher_llms4om.py` — LLMs4OM Pipeline

Implements the two-module pipeline from [arXiv 2404.10317](https://arxiv.org/abs/2404.10317):

- **Module 1 — Retriever**: TF-IDF or sentence-BERT cosine similarity → top-k candidates
- **Module 2 — LLM Verifier**: Claude classifies each candidate pair as match / no-match with a confidence score

### Quick smoke test (no API key needed)

```bash
python3 column_matcher_llms4om.py
```

Runs retrieval-only mode (Module 2 LLM calls skipped) with synthetic data.

### Match two files — retrieval only, no API key (default column headers)

```bash
python3 column_matcher_llms4om.py source_crm.xlsx target_erp.xlsx
```

Saves results to `llms4om_results.xlsx`.

### Match `fields_dcs.csv` against `fields_dha.csv` (custom column headers)

These files use `name` and `definition` headers instead of the defaults:

```bash
python3 column_matcher_llms4om.py \
    fields_dcs.csv fields_dha.csv llms4om_dcs_dha_results.xlsx \
    --name-col name \
    --def-col definition \
    --skip-llm
```

### Match with LLM verification (requires Anthropic API key)

```bash
export ANTHROPIC_API_KEY="sk-ant-..."
python3 column_matcher_llms4om.py \
    fields_dcs.csv fields_dha.csv llms4om_dcs_dha_results.xlsx \
    --name-col name \
    --def-col definition
```

### All CLI flags

| Flag | Default | Description |
|---|---|---|
| `source` | *(required)* | Source CSV or Excel file |
| `target` | *(required)* | Target CSV or Excel file |
| `output` | `llms4om_results.xlsx` | Output Excel file path |
| `--name-col` | `column_name` | Header for column names in both files |
| `--def-col` | `column_definition` | Header for column definitions in both files |
| `--embedder` | `tfidf` | `tfidf` or `sentence-bert` |
| `--top-k` | `5` | Retriever beam width (candidates per source column) |
| `--skip-llm` | off | Skip LLM verification, use retrieval scores only |

### Use as a Python module

```python
import os
from column_matcher_llms4om import match_columns_llms4om, match_and_save_llms4om

os.environ["ANTHROPIC_API_KEY"] = "sk-ant-..."   # or set in shell

# Retrieval-only (no LLM calls)
df = match_columns_llms4om(
    "source_crm.xlsx",
    "target_erp.xlsx",
    skip_llm=True,
    top_k=5,
)
print(df)

# Full pipeline with LLM verification
df = match_and_save_llms4om(
    "source_crm.xlsx",
    "target_erp.xlsx",
    output_path="llms4om_results.xlsx",
    skip_llm=False,
    llm_model="claude-opus-5-5",   # or any supported Anthropic model
    retrieval_threshold=0.90,       # auto-accept pairs above this S_ir score
    llm_threshold=0.70,             # accept LLM-verified pairs above this confidence
    one_to_one=True,                # enforce one-to-one column cardinality
)
```

### Context enrichment modes

| Mode | Context used |
|---|---|
| `"C"` | Column name + definition only (default) |
| `"CP"` | + table name |
| `"CC"` | + table name + sibling column names |

```python
df = match_columns_llms4om(
    "source_crm.xlsx", "target_erp.xlsx",
    representation="CC",
    table_col_a="table_name",   # column header in source file
    table_col_b="table_name",   # column header in target file
)
```

### Output columns

| Column | Description |
|---|---|
| `source_name` | Source column name |
| `source_definition` | Source column definition |
| `matched_name` | Matched target column name |
| `matched_definition` | Matched target column definition |
| `S_ir` | Retriever similarity score [0–1] |
| `S_llm` | LLM confidence score [0–1] or `N/A` |
| `composite_score` | Combined score [0–1] |
| `match_type` | `exact` / `verified` / `retrieval` |

---

## Choosing between the two matchers

| | `column_matcher.py` | `column_matcher_llms4om.py` |
|---|---|---|
| API key required | No | No (retrieval-only) / Yes (LLM mode) |
| Returns top-N matches per column | Yes | No (one-to-one by default) |
| LLM verification | No | Yes (optional) |
| ECF numeric profiling | Yes (optional) | No |
| Best for | Exploratory matching, ranked shortlists | High-precision one-to-one mapping |

---

## Running the test suite

```bash
python test_matchers.py
```

Generates test results in `test_results_summary.xlsx`.

## Generating test data

```bash
python test_data/generate_test_excel.py
```

Creates `test_data/source_crm.xlsx` and `test_data/target_erp.xlsx`.
