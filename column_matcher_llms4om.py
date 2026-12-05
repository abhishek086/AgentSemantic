"""
LLMs4OM-style column matcher — arXiv 2404.10317
"LLMs4OM: Matching Ontologies with Large Language Models"
Giglou, D'Souza & Auer (2024)

Adaptation for schema / column matching:
  Concept  → Data column  (name + definition)
  Parent   → Table name   (if supplied)
  Children → Sibling column names in the same table (if supplied)

Two-module pipeline
-------------------
  Module 1  Retriever   sentence-BERT (or TF-IDF) cosine similarity
                        → top-k candidate pairs, score = S_ir
  Module 2  LLM Verifier  Claude yes/no prompt
                        → confidence score S_llm   (paper uses token
                          probabilities; we use a structured confidence
                          request since the Anthropic API does not expose
                          raw logprobs)
  Post-process
    Step 1  Drop pairs classified "no" or S_llm < llm_threshold
    Step 2  Auto-accept pairs where S_ir >= retrieval_threshold  (high-
            precision shortcut; LLM call skipped for these)
    Step 3  One-to-one cardinality: greedy assignment by composite score

Dependencies
------------
  pip install anthropic pandas scikit-learn openpyxl
  pip install sentence-transformers          # optional — improves retrieval
"""

import json
import warnings
import numpy as np
import pandas as pd
from typing import Optional
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

warnings.filterwarnings("ignore")


def _read_file(path: str, sheet) -> pd.DataFrame:
    if str(path).lower().endswith(".csv"):
        return pd.read_csv(path)
    return pd.read_excel(path, sheet_name=sheet)

try:
    import anthropic as _anthropic
    _ANTHROPIC_OK = True
except ImportError:
    _ANTHROPIC_OK = False


# ---------------------------------------------------------------------------
# §3.1  Concept / column representation (C, CP, CC)
# ---------------------------------------------------------------------------

def _column_text(
    name: str,
    definition: str,
    table: str = "",
    siblings: list[str] | None = None,
    mode: str = "C",
) -> str:
    """
    Build the text representation for one column.

    mode "C"  → name + definition                        (concept only)
    mode "CP" → + table name  (parent-concept analogue)
    mode "CC" → + table name + sibling columns  (children analogue)
    """
    text = f"{str(name).strip()}: {str(definition).strip()}"
    if mode in ("CP", "CC") and table:
        text += f" | table: {str(table).strip()}"
    if mode == "CC" and siblings:
        text += f" | siblings: {', '.join(str(s) for s in siblings[:6])}"
    return text


def _make_texts(
    names: list[str],
    defs: list[str],
    tables: list[str],
    mode: str,
) -> list[str]:
    """Build all column texts; siblings are the other column names in the list."""
    all_names = list(names)
    return [
        _column_text(
            names[i], defs[i], tables[i],
            siblings=[n for j, n in enumerate(all_names) if j != i],
            mode=mode,
        )
        for i in range(len(names))
    ]


# ---------------------------------------------------------------------------
# Module 1: Retriever  (§3.2)
# ---------------------------------------------------------------------------

def _similarity_matrix(
    texts_a: list[str],
    texts_b: list[str],
    embedder: str = "tfidf",
) -> np.ndarray:
    """
    Return an (|A| × |B|) cosine similarity matrix.
    Paper compares TF-IDF, sentence-BERT, SPECTER2, and OpenAI ada.
    """
    if embedder == "sentence-bert":
        try:
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer("all-MiniLM-L6-v2")
            ea = model.encode(texts_a, normalize_embeddings=True, show_progress_bar=False)
            eb = model.encode(texts_b, normalize_embeddings=True, show_progress_bar=False)
            return (ea @ eb.T).astype(float)
        except ImportError:
            print("[Retriever] sentence-transformers not installed — using TF-IDF.")

    vec = TfidfVectorizer(
        ngram_range=(1, 2), min_df=1, sublinear_tf=True,
        analyzer="word", stop_words="english",
    )
    tfidf = vec.fit_transform(texts_a + texts_b)
    return cosine_similarity(tfidf[: len(texts_a)], tfidf[len(texts_a) :])


def _retrieve(
    texts_a: list[str],
    texts_b: list[str],
    top_k: int,
    embedder: str,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Module 1 output: top-k target indices and S_ir scores for each source.
    Returns shapes (|A|, k) for both.
    """
    sim = _similarity_matrix(texts_a, texts_b, embedder)
    k = min(top_k, len(texts_b))
    idx = np.argsort(sim, axis=1)[:, ::-1][:, :k]
    scores = np.take_along_axis(sim, idx, axis=1)
    return idx, scores


# ---------------------------------------------------------------------------
# Module 2: LLM Verifier  (§3.3)
# ---------------------------------------------------------------------------

_PROMPT = (
    "Classify whether the two data columns below represent the same "
    "real-world attribute or concept.\n\n"
    "Column A — {src}\n"
    "Column B — {tgt}\n\n"
    'Respond with JSON only:\n{{"match": true or false, "confidence": 0.0 to 1.0}}'
)


def _verify_pair(
    src: str,
    tgt: str,
    client,
    model: str,
) -> tuple[bool, float]:
    """
    Module 2: ask the LLM to classify one (source, target) pair.
    Returns (is_match, S_llm).

    The paper derives S_llm from yes/no token probabilities.  Since the
    Anthropic API does not expose raw token logprobs, we request a structured
    confidence score [0, 1] instead — semantically equivalent.
    """
    try:
        resp = client.messages.create(
            model=model,
            max_tokens=64,
            messages=[{"role": "user", "content": _PROMPT.format(src=src, tgt=tgt)}],
        )
        raw = next((b.text for b in resp.content if b.type == "text"), "").strip()
        # strip markdown fences if present
        raw = raw.strip("`").strip()
        if raw.lower().startswith("json"):
            raw = raw[4:].strip()
        obj = json.loads(raw)
        match = bool(obj.get("match", False))
        conf  = float(obj.get("confidence", 0.0))
        return match, min(max(conf, 0.0), 1.0)
    except Exception:
        return False, 0.0


# ---------------------------------------------------------------------------
# Post-processing — cardinality (§3.4 step 3)
# ---------------------------------------------------------------------------

def _one_to_one(candidates: list[dict]) -> list[dict]:
    """
    Greedy one-to-one assignment: sort by composite score descending, then
    keep a pair only if neither side has been matched yet.
    """
    sorted_c = sorted(candidates, key=lambda x: x["composite"], reverse=True)
    used_src: set[int] = set()
    used_tgt: set[int] = set()
    result = []
    for c in sorted_c:
        if c["i"] not in used_src and c["j"] not in used_tgt:
            result.append(c)
            used_src.add(c["i"])
            used_tgt.add(c["j"])
    return result


# ---------------------------------------------------------------------------
# Main function
# ---------------------------------------------------------------------------

def match_columns_llms4om(
    excel_a_path: str,
    excel_b_path: str,
    name_col: str = "column_name",
    definition_col: str = "column_definition",
    table_col_a: Optional[str] = None,
    table_col_b: Optional[str] = None,
    representation: str = "C",
    top_k: int = 5,
    retrieval_threshold: float = 0.90,
    llm_threshold: float = 0.70,
    one_to_one: bool = True,
    embedder: str = "tfidf",
    llm_model: str = "claude-opus-5-5",
    skip_llm: bool = False,
    sheet_a: int | str = 0,
    sheet_b: int | str = 0,
) -> pd.DataFrame:
    """
    Match columns from Excel A to Excel B using the LLMs4OM pipeline
    (arXiv 2404.10317).

    Parameters
    ----------
    excel_a_path        : path to source Excel (columns to match FROM)
    excel_b_path        : path to target Excel (columns to match TO)
    name_col            : header for the column-name field in both files
    definition_col      : header for the column-definition field
    table_col_a/b       : optional header for a table-name field —
                          enables CP / CC context enrichment
    representation      : "C" (name+def only)
                          "CP" (+ table name)
                          "CC" (+ table name + sibling column names)
    top_k               : retriever beam width  (paper uses k = 5)
    retrieval_threshold : S_ir >= this → auto-accept; LLM call skipped
                          (paper §3.4 step 2 high-precision shortcut)
    llm_threshold       : S_llm >= this AND match == True → accept pair
                          (paper §3.4 step 1)
    one_to_one          : enforce 1-to-1 cardinality (paper §3.4 step 3)
    embedder            : "tfidf" or "sentence-bert"
    llm_model           : Anthropic model for Module 2 (verifier)
    skip_llm            : True → retrieval-only, no API calls
    sheet_a / sheet_b   : sheet name or 0-based index in each file

    Returns
    -------
    pd.DataFrame — one row per accepted match, columns:
        source_name, source_definition,
        matched_name, matched_definition,
        S_ir, S_llm, composite_score, match_type

    match_type is one of:
        "exact"     — S_ir >= retrieval_threshold  (auto-accepted)
        "verified"  — passed LLM Module 2 check
        "retrieval" — skip_llm=True or no API key; accepted by S_ir alone
    """
    # -- Load files (Excel or CSV) --------------------------------------------
    df_a = _read_file(excel_a_path, sheet_a)
    df_b = _read_file(excel_b_path, sheet_b)

    for col, df, path in [
        (name_col, df_a, excel_a_path),
        (definition_col, df_a, excel_a_path),
        (name_col, df_b, excel_b_path),
        (definition_col, df_b, excel_b_path),
    ]:
        if col not in df.columns:
            raise ValueError(
                f"Column '{col}' not found in {path}. "
                f"Available: {list(df.columns)}"
            )

    names_a  = df_a[name_col].fillna("").tolist()
    defs_a   = df_a[definition_col].fillna("").tolist()
    names_b  = df_b[name_col].fillna("").tolist()
    defs_b   = df_b[definition_col].fillna("").tolist()
    tables_a = df_a[table_col_a].fillna("").tolist() if table_col_a else [""] * len(names_a)
    tables_b = df_b[table_col_b].fillna("").tolist() if table_col_b else [""] * len(names_b)

    # -- Build column text representations (§3.1) -----------------------------
    texts_a = _make_texts(names_a, defs_a, tables_a, mode=representation)
    texts_b = _make_texts(names_b, defs_b, tables_b, mode=representation)

    # -- Module 1: Retriever --------------------------------------------------
    print(f"[Module 1] Retrieving top-{top_k} candidates  (embedder={embedder}) …")
    top_idx, top_scores = _retrieve(texts_a, texts_b, top_k=top_k, embedder=embedder)

    # -- Module 2: LLM Verifier -----------------------------------------------
    llm_client = None
    if not skip_llm:
        if not _ANTHROPIC_OK:
            print("[Module 2] 'anthropic' package not installed — retrieval-only mode.")
        else:
            llm_client = _anthropic.Anthropic()
            total = len(texts_a) * top_idx.shape[1]
            print(f"[Module 2] Verifying up to {total} pairs with {llm_model} …")

    # -- Build candidate list -------------------------------------------------
    candidates: list[dict] = []
    pair_no = 0

    for i in range(len(texts_a)):
        for rank in range(top_idx.shape[1]):
            j     = int(top_idx[i, rank])
            s_ir  = float(top_scores[i, rank])
            pair_no += 1

            # §3.4 step 2 — high-precision shortcut
            if s_ir >= retrieval_threshold:
                candidates.append(
                    dict(i=i, j=j, S_ir=s_ir, S_llm=1.0,
                         composite=s_ir, match_type="exact")
                )
                continue

            if llm_client is None:
                # Retrieval-only: keep all top-k sorted by S_ir
                candidates.append(
                    dict(i=i, j=j, S_ir=s_ir, S_llm=float("nan"),
                         composite=s_ir, match_type="retrieval")
                )
                continue

            # §3.4 step 1 — LLM verification
            if pair_no % 5 == 0:
                print(f"  {pair_no}/{len(texts_a) * top_idx.shape[1]} pairs …")

            is_match, s_llm = _verify_pair(
                texts_a[i], texts_b[j], llm_client, llm_model
            )

            if not is_match or s_llm < llm_threshold:
                continue  # rejected

            composite = (s_ir + s_llm) / 2.0
            candidates.append(
                dict(i=i, j=j, S_ir=s_ir, S_llm=s_llm,
                     composite=composite, match_type="verified")
            )

    # -- §3.4 step 3 — one-to-one cardinality ---------------------------------
    if one_to_one:
        candidates = _one_to_one(candidates)
    else:
        candidates = sorted(candidates, key=lambda x: x["composite"], reverse=True)

    # -- Build result DataFrame -----------------------------------------------
    rows = []
    for c in candidates:
        i, j = c["i"], c["j"]
        s_llm_val = round(c["S_llm"], 4) if not np.isnan(c["S_llm"]) else "N/A"
        rows.append({
            "source_name":        names_a[i],
            "source_definition":  defs_a[i],
            "matched_name":       names_b[j],
            "matched_definition": defs_b[j],
            "S_ir":               round(c["S_ir"], 4),
            "S_llm":              s_llm_val,
            "composite_score":    round(c["composite"], 4),
            "match_type":         c["match_type"],
        })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Convenience wrapper
# ---------------------------------------------------------------------------

def match_and_save_llms4om(
    excel_a_path: str,
    excel_b_path: str,
    output_path: str = "llms4om_match_results.xlsx",
    **kwargs,
) -> pd.DataFrame:
    """Run match_columns_llms4om and write the result to an Excel file."""
    result = match_columns_llms4om(excel_a_path, excel_b_path, **kwargs)

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        result.to_excel(writer, index=False, sheet_name="Matches")

    print(f"Saved → {output_path}  ({len(result)} matches)")
    return result


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys, os, tempfile, argparse

    parser = argparse.ArgumentParser(
        description="LLMs4OM column matcher",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("source",        nargs="?", help="Source CSV/Excel file")
    parser.add_argument("target",        nargs="?", help="Target CSV/Excel file")
    parser.add_argument("output",        nargs="?", default="llms4om_results.xlsx",
                        help="Output Excel file path")
    parser.add_argument("--name-col",    default="column_name",
                        help="Header for the column-name field in both files")
    parser.add_argument("--def-col",     default="column_definition",
                        help="Header for the column-definition field in both files")
    parser.add_argument("--embedder",    default="tfidf",
                        choices=["tfidf", "sentence-bert"],
                        help="Retriever embedder")
    parser.add_argument("--top-k",       type=int, default=5,
                        help="Retriever beam width")
    parser.add_argument("--skip-llm",    action="store_true",
                        help="Retrieval-only; skip LLM verification")
    args = parser.parse_args()

    if args.source and args.target:
        df = match_and_save_llms4om(
            args.source, args.target,
            output_path=args.output,
            name_col=args.name_col,
            definition_col=args.def_col,
            embedder=args.embedder,
            top_k=args.top_k,
            skip_llm=args.skip_llm,
        )
        print(df.to_string(index=False))
        sys.exit(0)

    print("Smoke test — retrieval-only (no API key required) …\n")

    meta_a = pd.DataFrame({
        "column_name": ["customer_id", "purchase_amount", "transaction_date"],
        "column_definition": [
            "Unique identifier assigned to each customer",
            "Total monetary value of the purchase in USD",
            "Date when the transaction was completed",
        ],
    })
    meta_b = pd.DataFrame({
        "column_name":       ["cust_id",   "order_total",                           "txn_dt",                              "product_sku",                                      "region"],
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

        result = match_columns_llms4om(
            a_file, b_file,
            top_k=3,
            skip_llm=True,         # set False and set ANTHROPIC_API_KEY to enable Module 2
            one_to_one=True,
        )

    print(result.to_string(index=False))
