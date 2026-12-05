"""
Column Matcher — scores columns from Excel A against Excel B
using column name + column definition similarity.

Each Excel file must have at minimum two columns:
  - A column for the field/column name   (default: "column_name")
  - A column for the field definition    (default: "column_definition")

Scoring approach (from skills.md):
  Step 1: Build candidate set via TF-IDF cosine similarity on definitions
  Step 2: Refine with fuzzy name similarity and ECF-based numeric profile
           comparison (when data columns are present)
  Step 3: Combine into a weighted composite score [0–1] and rank
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from difflib import SequenceMatcher
import warnings

warnings.filterwarnings("ignore")


def _read_file(path: str, sheet) -> pd.DataFrame:
    if str(path).lower().endswith(".csv"):
        return pd.read_csv(path)
    return pd.read_excel(path, sheet_name=sheet)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _fuzzy_ratio(a: str, b: str) -> float:
    """Token-aware fuzzy match in [0, 1] — name matching."""
    a, b = str(a).lower().strip(), str(b).lower().strip()
    # exact / substring bonus
    if a == b:
        return 1.0
    if a in b or b in a:
        return 0.85
    return SequenceMatcher(None, a, b).ratio()


def _tfidf_cosine_matrix(texts_a: list[str], texts_b: list[str]) -> np.ndarray:
    """
    Returns an (len_a × len_b) cosine similarity matrix.
    Fits a single TF-IDF vocabulary across both sets so IDF weights are shared.
    """
    all_texts = texts_a + texts_b
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=1,
        sublinear_tf=True,
        analyzer="word",
        stop_words="english",
    )
    tfidf_all = vectorizer.fit_transform(all_texts)
    tfidf_a = tfidf_all[: len(texts_a)]
    tfidf_b = tfidf_all[len(texts_a):]
    return cosine_similarity(tfidf_a, tfidf_b)   # shape: (|A|, |B|)


def _ecf_profile(series: pd.Series, freqs: list[float] | None = None) -> dict:
    """
    Empirical Characteristic Function profile for a numeric series (skills.md §1).
    Returns count, missingness, mean, variance, skewness, quantiles,
    and ECF real/imaginary components at a small set of frequencies.
    """
    s = pd.to_numeric(series, errors="coerce").dropna()
    n_total = len(series)
    n_valid = len(s)
    if n_valid == 0:
        return {}

    freqs = freqs or [0.1, 0.5, 1.0, 2.0]
    ecf = {}
    for t in freqs:
        ecf[f"ecf_re_{t}"] = float(np.mean(np.cos(t * s)))
        ecf[f"ecf_im_{t}"] = float(np.mean(np.sin(t * s)))

    return {
        "count": n_valid,
        "missingness": 1 - n_valid / n_total,
        "mean": float(s.mean()),
        "variance": float(s.var()),
        "skewness": float(s.skew()),
        "q25": float(s.quantile(0.25)),
        "q50": float(s.quantile(0.50)),
        "q75": float(s.quantile(0.75)),
        "iqr": float(s.quantile(0.75) - s.quantile(0.25)),
        **ecf,
    }


def _numeric_profile_similarity(profile_a: dict, profile_b: dict) -> float:
    """
    Compare two ECF profiles; returns a score in [0, 1].
    Uses normalised absolute difference on shared keys.
    """
    if not profile_a or not profile_b:
        return 0.0
    keys = [k for k in profile_a if k in profile_b and k != "missingness"]
    if not keys:
        return 0.0
    diffs = []
    for k in keys:
        va, vb = profile_a[k], profile_b[k]
        denom = max(abs(va), abs(vb), 1e-9)
        diffs.append(abs(va - vb) / denom)
    return max(0.0, 1.0 - float(np.mean(diffs)))


# ---------------------------------------------------------------------------
# Main function
# ---------------------------------------------------------------------------

def match_columns(
    excel_a_path: str,
    excel_b_path: str,
    name_col: str = "column_name",
    definition_col: str = "column_definition",
    name_weight: float = 0.35,
    definition_weight: float = 0.65,
    top_n: int = 5,
    sheet_a: str | int = 0,
    sheet_b: str | int = 0,
    data_sheet_a: str | int | None = None,
    data_sheet_b: str | int | None = None,
) -> pd.DataFrame:
    """
    Match every column in Excel A to candidates from Excel B and return a
    ranked, scored result table.

    Parameters
    ----------
    excel_a_path       : path to source Excel (columns to match FROM)
    excel_b_path       : path to target Excel (columns to match TO)
    name_col           : header for the column-name field in both files
    definition_col     : header for the column-definition field in both files
    name_weight        : weight for fuzzy name similarity   (default 0.35)
    definition_weight  : weight for TF-IDF definition score (default 0.65)
                         name_weight + definition_weight should sum to ≤ 1.0;
                         any remainder is allocated to numeric ECF similarity
                         when data sheets are provided.
    top_n              : how many best matches from B to return per row in A
    sheet_a / sheet_b  : sheet name or index holding the metadata (name, def)
    data_sheet_a/b     : optional sheet with actual data values for ECF profiling

    Returns
    -------
    pd.DataFrame with columns:
        source_name, source_definition,
        match_rank, matched_name, matched_definition,
        name_score, definition_score, numeric_score, composite_score
    """
    # -- 1. Load metadata sheets ------------------------------------------------
    df_a = _read_file(excel_a_path, sheet_a)
    df_b = _read_file(excel_b_path, sheet_b)

    for col, path in [(name_col, excel_a_path), (definition_col, excel_a_path),
                      (name_col, excel_b_path), (definition_col, excel_b_path)]:
        df = df_a if path == excel_a_path else df_b
        if col not in df.columns:
            raise ValueError(
                f"Column '{col}' not found in {path}. "
                f"Available columns: {list(df.columns)}"
            )

    names_a = df_a[name_col].fillna("").tolist()
    defs_a  = df_a[definition_col].fillna("").tolist()
    names_b = df_b[name_col].fillna("").tolist()
    defs_b  = df_b[definition_col].fillna("").tolist()

    # -- 2. Compute similarity matrices -----------------------------------------
    # 2a. TF-IDF on definitions
    def_matrix = _tfidf_cosine_matrix(defs_a, defs_b)   # (|A|, |B|)

    # 2b. Fuzzy name similarity
    name_matrix = np.array(
        [[_fuzzy_ratio(na, nb) for nb in names_b] for na in names_a]
    )   # (|A|, |B|)

    # 2c. Optional ECF numeric similarity
    ecf_weight = max(0.0, 1.0 - name_weight - definition_weight)
    ecf_matrix = np.zeros_like(def_matrix)

    if data_sheet_a is not None and data_sheet_b is not None and ecf_weight > 0:
        data_a = _read_file(excel_a_path, data_sheet_a)
        data_b = _read_file(excel_b_path, data_sheet_b)

        profiles_a = {c: _ecf_profile(data_a[c]) for c in data_a.columns}
        profiles_b = {c: _ecf_profile(data_b[c]) for c in data_b.columns}

        for i, na in enumerate(names_a):
            for j, nb in enumerate(names_b):
                pa = profiles_a.get(na, {})
                pb = profiles_b.get(nb, {})
                ecf_matrix[i, j] = _numeric_profile_similarity(pa, pb)

    # -- 3. Composite score -----------------------------------------------------
    composite = (
        name_weight       * name_matrix
        + definition_weight * def_matrix
        + ecf_weight        * ecf_matrix
    )

    # -- 4. Build result table --------------------------------------------------
    rows = []
    for i in range(len(names_a)):
        scores = composite[i]                           # length |B|
        top_indices = np.argsort(scores)[::-1][:top_n]

        for rank, j in enumerate(top_indices, start=1):
            rows.append({
                "source_name":        names_a[i],
                "source_definition":  defs_a[i],
                "match_rank":         rank,
                "matched_name":       names_b[j],
                "matched_definition": defs_b[j],
                "name_score":         round(float(name_matrix[i, j]), 4),
                "definition_score":   round(float(def_matrix[i, j]), 4),
                "numeric_score":      round(float(ecf_matrix[i, j]), 4),
                "composite_score":    round(float(composite[i, j]), 4),
            })

    result = pd.DataFrame(rows)
    return result


# ---------------------------------------------------------------------------
# Convenience: save results to Excel
# ---------------------------------------------------------------------------

def match_and_save(
    excel_a_path: str,
    excel_b_path: str,
    output_path: str = "column_match_results.xlsx",
    **kwargs,
) -> pd.DataFrame:
    """
    Run match_columns and write the result to an Excel file.
    Returns the result DataFrame as well.
    """
    result = match_columns(excel_a_path, excel_b_path, **kwargs)

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        result.to_excel(writer, index=False, sheet_name="Matches")

        # Summary sheet — best match only per source column
        summary = (
            result[result["match_rank"] == 1]
            .sort_values("composite_score", ascending=False)
            .reset_index(drop=True)
        )
        summary.to_excel(writer, index=False, sheet_name="Best_Match_Summary")

    print(f"Results saved to: {output_path}")
    return result


# ---------------------------------------------------------------------------
# Quick demo / test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys, argparse

    parser = argparse.ArgumentParser(
        description="ECF-based semantic column matcher",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("source",       nargs="?", help="Source CSV/Excel file")
    parser.add_argument("target",       nargs="?", help="Target CSV/Excel file")
    parser.add_argument("output",       nargs="?", default="column_match_results.xlsx",
                        help="Output Excel file path")
    parser.add_argument("--name-col",   default="column_name",
                        help="Header for the column-name field in both files")
    parser.add_argument("--def-col",    default="column_definition",
                        help="Header for the column-definition field in both files")
    parser.add_argument("--top-n",      type=int, default=3,
                        help="Number of best matches to return per source column")
    parser.add_argument("--name-weight",   type=float, default=0.35,
                        help="Weight for fuzzy name similarity score")
    parser.add_argument("--def-weight",    type=float, default=0.65,
                        help="Weight for TF-IDF definition similarity score")
    args = parser.parse_args()

    if args.source and args.target:
        df = match_and_save(
            args.source, args.target,
            output_path=args.output,
            name_col=args.name_col,
            definition_col=args.def_col,
            top_n=args.top_n,
            name_weight=args.name_weight,
            definition_weight=args.def_weight,
        )
        print(df.to_string(index=False))
        sys.exit(0)

    # --- synthetic smoke test ---
    import tempfile, os

    print("Running smoke test with synthetic data...\n")

    meta_a = pd.DataFrame({
        "column_name": ["customer_id", "purchase_amount", "transaction_date"],
        "column_definition": [
            "Unique identifier assigned to each customer",
            "Total monetary value of the purchase in USD",
            "Date when the transaction was completed",
        ],
    })
    meta_b = pd.DataFrame({
        "column_name": ["cust_id", "order_total", "txn_dt", "product_sku", "region"],
        "column_definition": [
            "Unique customer reference number in the system",
            "Total value of the order including tax in US dollars",
            "Timestamp of the completed transaction",
            "Stock keeping unit identifier for the purchased product",
            "Geographic sales region code",
        ],
    })

    with tempfile.TemporaryDirectory() as tmp:
        a_file = os.path.join(tmp, "source.xlsx")
        b_file = os.path.join(tmp, "target.xlsx")
        meta_a.to_excel(a_file, index=False)
        meta_b.to_excel(b_file, index=False)

        result = match_columns(a_file, b_file, top_n=3)
        print(result.to_string(index=False))
