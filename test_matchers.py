"""
Test suite for column_matcher.py and column_matcher_llms4om.py
using the CRM → ERP sample Excel files.

Run:
    python3 test_matchers.py

To also run Module 2 (LLM verification):
    ANTHROPIC_API_KEY=sk-ant-... python3 test_matchers.py --with-llm
"""

import sys
import os
import textwrap
import pandas as pd

# ── ensure the project root is on the path ──────────────────────────────────
ROOT = os.path.dirname(__file__)
sys.path.insert(0, ROOT)

from test_data.generate_test_excel import generate, EXPECTED_MATCHES
from column_matcher import match_columns
from column_matcher_llms4om import match_columns_llms4om

WITH_LLM = "--with-llm" in sys.argv


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _score(result_df: pd.DataFrame, expected: dict) -> dict:
    """
    Compute precision, recall and F1 against EXPECTED_MATCHES.
    Uses only rank-1 (best) match per source column.
    """
    best = (
        result_df.sort_values("composite_score", ascending=False)
        .drop_duplicates(subset=["source_name"], keep="first")
        .set_index("source_name")["matched_name"]
        .to_dict()
    )

    tp = sum(1 for src, tgt in expected.items() if best.get(src) == tgt)
    fp = sum(1 for src in best if src in expected and best[src] != expected[src])
    fn = sum(1 for src in expected if src not in best)

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall    = tp / (tp + fn) if (tp + fn) else 0.0
    f1        = (2 * precision * recall / (precision + recall)
                 if (precision + recall) else 0.0)

    return dict(tp=tp, fp=fp, fn=fn,
                precision=round(precision, 3),
                recall=round(recall, 3),
                f1=round(f1, 3),
                best_matches=best)


def _banner(title: str):
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)


def _show_matches(result_df: pd.DataFrame, top_n: int = 5):
    cols = ["source_name", "matched_name", "composite_score"]
    if "match_type" in result_df.columns:
        cols.append("match_type")
    best = (
        result_df.sort_values("composite_score", ascending=False)
        .drop_duplicates(subset=["source_name"], keep="first")
        [cols]
        .head(top_n)
    )
    print(best.to_string(index=False))


def _print_metrics(metrics: dict, expected: dict):
    print(f"\n  TP={metrics['tp']}  FP={metrics['fp']}  FN={metrics['fn']}")
    print(f"  Precision={metrics['precision']}  "
          f"Recall={metrics['recall']}  "
          f"F1={metrics['f1']}")

    wrong = {s: (metrics['best_matches'].get(s, '—'), t)
             for s, t in expected.items()
             if metrics['best_matches'].get(s) != t}
    if wrong:
        print(f"\n  Missed / wrong matches ({len(wrong)}):")
        for src, (got, want) in wrong.items():
            print(f"    {src:30s}  got={got:30s}  want={want}")


# ---------------------------------------------------------------------------
# Generate test files once
# ---------------------------------------------------------------------------

_banner("Generating test Excel files")
PATH_A, PATH_B = generate()


# ===========================================================================
# Test 1 — Original matcher, TF-IDF, top-5
# ===========================================================================

_banner("Test 1 · column_matcher.py  (TF-IDF, top-5, name_w=0.35, def_w=0.65)")

r1 = match_columns(
    PATH_A, PATH_B,
    name_col="column_name",
    definition_col="column_definition",
    name_weight=0.35,
    definition_weight=0.65,
    top_n=5,
)
m1 = _score(r1, EXPECTED_MATCHES)
_show_matches(r1, top_n=8)
_print_metrics(m1, EXPECTED_MATCHES)


# ===========================================================================
# Test 2 — Original matcher, heavier definition weight
# ===========================================================================

_banner("Test 2 · column_matcher.py  (TF-IDF, top-5, name_w=0.15, def_w=0.85)")

r2 = match_columns(
    PATH_A, PATH_B,
    name_col="column_name",
    definition_col="column_definition",
    name_weight=0.15,
    definition_weight=0.85,
    top_n=5,
)
m2 = _score(r2, EXPECTED_MATCHES)
_show_matches(r2, top_n=8)
_print_metrics(m2, EXPECTED_MATCHES)


# ===========================================================================
# Test 3 — LLMs4OM, retrieval-only, mode C (no table context)
# ===========================================================================

_banner("Test 3 · column_matcher_llms4om.py  (TF-IDF, mode=C, skip_llm=True)")

r3 = match_columns_llms4om(
    PATH_A, PATH_B,
    name_col="column_name",
    definition_col="column_definition",
    representation="C",
    top_k=5,
    skip_llm=True,
    one_to_one=True,
)
m3 = _score(r3, EXPECTED_MATCHES)
_show_matches(r3, top_n=8)
_print_metrics(m3, EXPECTED_MATCHES)


# ===========================================================================
# Test 4 — LLMs4OM, retrieval-only, mode CP (with table context)
# ===========================================================================

_banner("Test 4 · column_matcher_llms4om.py  (TF-IDF, mode=CP, skip_llm=True)")

r4 = match_columns_llms4om(
    PATH_A, PATH_B,
    name_col="column_name",
    definition_col="column_definition",
    table_col_a="table_name",
    table_col_b="table_name",
    representation="CP",
    top_k=5,
    skip_llm=True,
    one_to_one=True,
)
m4 = _score(r4, EXPECTED_MATCHES)
_show_matches(r4, top_n=8)
_print_metrics(m4, EXPECTED_MATCHES)


# ===========================================================================
# Test 5 — LLMs4OM, retrieval-only, mode CC (table + sibling context)
# ===========================================================================

_banner("Test 5 · column_matcher_llms4om.py  (TF-IDF, mode=CC, skip_llm=True)")

r5 = match_columns_llms4om(
    PATH_A, PATH_B,
    name_col="column_name",
    definition_col="column_definition",
    table_col_a="table_name",
    table_col_b="table_name",
    representation="CC",
    top_k=5,
    skip_llm=True,
    one_to_one=True,
)
m5 = _score(r5, EXPECTED_MATCHES)
_show_matches(r5, top_n=8)
_print_metrics(m5, EXPECTED_MATCHES)


# ===========================================================================
# Test 6 — LLMs4OM, one-to-one OFF (many candidates per source)
# ===========================================================================

_banner("Test 6 · column_matcher_llms4om.py  (mode=C, one_to_one=False, top_k=3)")

r6 = match_columns_llms4om(
    PATH_A, PATH_B,
    name_col="column_name",
    definition_col="column_definition",
    representation="C",
    top_k=3,
    skip_llm=True,
    one_to_one=False,
)
print(f"  Total candidate rows returned (all top-3): {len(r6)}")
print(f"  Unique source columns covered: {r6['source_name'].nunique()}")
_print_metrics(_score(r6, EXPECTED_MATCHES), EXPECTED_MATCHES)


# ===========================================================================
# Test 7 — LLMs4OM with LLM Module 2 (runs only when --with-llm is passed)
# ===========================================================================

if WITH_LLM:
    _banner("Test 7 · column_matcher_llms4om.py  (TF-IDF, mode=C, WITH LLM)")

    r7 = match_columns_llms4om(
        PATH_A, PATH_B,
        name_col="column_name",
        definition_col="column_definition",
        representation="C",
        top_k=5,
        retrieval_threshold=0.90,
        llm_threshold=0.70,
        skip_llm=False,
        one_to_one=True,
        llm_model="claude-haiku-5-5",   # cheap for bulk verification
    )
    m7 = _score(r7, EXPECTED_MATCHES)
    _show_matches(r7, top_n=8)
    _print_metrics(m7, EXPECTED_MATCHES)
else:
    _banner("Test 7 · LLM verification  — SKIPPED (pass --with-llm to enable)")
    print("  Example command:")
    print("    ANTHROPIC_API_KEY=sk-ant-... python3 test_matchers.py --with-llm")


# ===========================================================================
# Test 8 — Edge case: mismatched column headers (should raise ValueError)
# ===========================================================================

_banner("Test 8 · Edge case — wrong column header raises ValueError")

try:
    match_columns(PATH_A, PATH_B, name_col="WRONG_HEADER", definition_col="column_definition")
    print("  FAIL — expected ValueError was not raised")
except ValueError as e:
    print(f"  PASS — ValueError raised correctly: {e}")


# ===========================================================================
# Test 9 — Sentence-BERT retriever (skipped if not installed)
# ===========================================================================

_banner("Test 9 · column_matcher_llms4om.py  (sentence-bert embedder)")

try:
    import sentence_transformers  # noqa: F401
    r9 = match_columns_llms4om(
        PATH_A, PATH_B,
        name_col="column_name",
        definition_col="column_definition",
        representation="C",
        top_k=5,
        skip_llm=True,
        embedder="sentence-bert",
        one_to_one=True,
    )
    m9 = _score(r9, EXPECTED_MATCHES)
    _show_matches(r9, top_n=8)
    _print_metrics(m9, EXPECTED_MATCHES)
except ImportError:
    print("  SKIPPED — sentence-transformers not installed.")
    print("  To enable:  pip install sentence-transformers")


# ===========================================================================
# Summary table
# ===========================================================================

_banner("Summary — F1 comparison across tests")

rows = [
    ("Test 1", "column_matcher.py",        "TF-IDF  name=0.35, def=0.65", m1),
    ("Test 2", "column_matcher.py",        "TF-IDF  name=0.15, def=0.85", m2),
    ("Test 3", "column_matcher_llms4om.py","TF-IDF  C    no-LLM",         m3),
    ("Test 4", "column_matcher_llms4om.py","TF-IDF  CP   no-LLM",         m4),
    ("Test 5", "column_matcher_llms4om.py","TF-IDF  CC   no-LLM",         m5),
]
if WITH_LLM:
    rows.append(("Test 7", "column_matcher_llms4om.py",
                 "TF-IDF  C    WITH-LLM (haiku)", m7))

summary = pd.DataFrame([
    {"Test": t, "Matcher": fn, "Config": cfg,
     "Precision": m["precision"], "Recall": m["recall"], "F1": m["f1"]}
    for t, fn, cfg, m in rows
])
print(summary.to_string(index=False))

# Save to Excel
out = os.path.join(ROOT, "test_results_summary.xlsx")
with pd.ExcelWriter(out, engine="openpyxl") as writer:
    summary.to_excel(writer, sheet_name="Summary", index=False)
    r1.to_excel(writer, sheet_name="Test1_original_tfidf",    index=False)
    r3.to_excel(writer, sheet_name="Test3_llms4om_C",         index=False)
    r4.to_excel(writer, sheet_name="Test4_llms4om_CP",        index=False)
    r5.to_excel(writer, sheet_name="Test5_llms4om_CC",        index=False)
    if WITH_LLM:
        r7.to_excel(writer, sheet_name="Test7_llms4om_LLM",   index=False)
print(f"\nFull results saved → {out}")
