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

### Purpose

`column_matcher.py` solves the problem of **schema mapping** — automatically finding which column in one dataset corresponds to the same real-world attribute in another dataset, even when the names and terminology are completely different.

**Real-world example:**
A government grants database (DCS) and a health agency database (DHA) both track the same information but use different field names:

| DCS field | DHA field | What it means |
|---|---|---|
| `uei` | `recipient_uei` | Unique entity identifier |
| `end_dt` | `period_end` | End date of performance period |
| `amount_obligated_thousands` | `obligated_amount_usd` | Money obligated |
| `status_cd` | `award_status` | Current status |
| `project_director` | `program_officer` | Person managing the project |

Without this tool, a data engineer would map these manually — tedious and error-prone at scale. `column_matcher.py` does it automatically using a **three-step scoring pipeline**.

---

### How It Works (Three-Step Pipeline)

**Step 1 — TF-IDF Definition Similarity**
Converts each column's plain-English definition into a TF-IDF vector and computes cosine similarity between all source↔target pairs. Captures semantic meaning from the description text.

**Step 2 — Fuzzy Name Similarity**
Compares column names directly using token-aware fuzzy matching (e.g. `uei` vs `recipient_uei` scores 0.85 because one contains the other). Catches cases where names are abbreviated or prefixed versions of each other.

**Step 3 — ECF Numeric Profile Comparison** *(optional)*
If raw data sheets are provided, builds an Empirical Characteristic Function (ECF) profile for each numeric column (mean, variance, skewness, quartiles, ECF components) and compares profiles across source and target. Useful when names and definitions are vague but the data distributions match.

**Final score** = weighted combination:
```
composite = 0.35 × name_score + 0.65 × definition_score + (optional) ecf_score
```

Returns the **top-N ranked candidates** per source column, not just one — so you can review alternatives.

---

### Prerequisites

**Python version:** Python 3.10 or higher

```bash
python3 --version   # must be 3.10+
```

**Install dependencies:**

```bash
pip install pandas scikit-learn openpyxl numpy
```

| Package | Purpose |
|---|---|
| `pandas` | Read CSV/Excel files, build result DataFrames |
| `scikit-learn` | TF-IDF vectorizer and cosine similarity |
| `openpyxl` | Write output `.xlsx` files |
| `numpy` | Matrix math for scoring |

**Input file format:** Both source and target files (CSV or Excel) must have at minimum these two columns:

| Header | Description |
|---|---|
| `name` *(or custom)* | The column/field name |
| `definition` *(or custom)* | Plain-English description of what the field means |

---

### Commands

**Smoke test — no input files needed:**

```bash
python3 column_matcher.py
```

**Run against `fields_dcs.csv` and `fields_dha.csv`:**

```bash
python3 column_matcher.py \
    fields_dcs.csv fields_dha.csv column_match_dcs_dha_results.xlsx \
    --name-col name \
    --def-col definition \
    --top-n 3
```

**With default column headers (`column_name` / `column_definition`):**

```bash
python3 column_matcher.py source.csv target.csv results.xlsx
```

---

### All CLI Flags

| Flag | Default | Description |
|---|---|---|
| `source` | *(required)* | Source CSV or Excel file |
| `target` | *(required)* | Target CSV or Excel file |
| `output` | `column_match_results.xlsx` | Output Excel file path |
| `--name-col` | `column_name` | Header for column names in both files |
| `--def-col` | `column_definition` | Header for column definitions in both files |
| `--top-n` | `3` | Number of best matches to return per source column |
| `--name-weight` | `0.35` | Weight for fuzzy name similarity score |
| `--def-weight` | `0.65` | Weight for TF-IDF definition similarity score |

---

### Use as a Python Module

```python
from column_matcher import match_columns, match_and_save

# Return a DataFrame
df = match_columns("fields_dcs.csv", "fields_dha.csv",
                   name_col="name", definition_col="definition", top_n=3)
print(df)

# Match and save to Excel in one call
df = match_and_save("fields_dcs.csv", "fields_dha.csv",
                    output_path="results.xlsx",
                    name_col="name", definition_col="definition",
                    name_weight=0.35, definition_weight=0.65, top_n=5)
```

### With ECF Numeric Profiling (optional)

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

---

### Output

Saves an Excel file with **two sheets**:

**Sheet 1 — `Matches`** (all top-N candidates per source column)

| Column | Description |
|---|---|
| `source_name` | Source column name |
| `source_definition` | Source column definition |
| `match_rank` | 1 = best match, 2 = second best, etc. |
| `matched_name` | Candidate target column name |
| `matched_definition` | Candidate target column definition |
| `name_score` | Fuzzy name similarity `[0–1]` |
| `definition_score` | TF-IDF cosine similarity `[0–1]` |
| `numeric_score` | ECF profile similarity `[0–1]` (0 if no data sheets provided) |
| `composite_score` | Weighted combined score `[0–1]` |

**Sheet 2 — `Best_Match_Summary`** (only rank-1 match per source column, sorted by score)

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
