import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from .ecf import ecf_matrix
from .embedders import get_embedder
from .text import field_text

ACCEPT, REVIEW = 0.75, 0.50   # placeholders; tune on labelled pairs


def load_fields(path):
    """CSV with columns: name, definition (optional), examples (optional, '|' separated)."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    return [{"name": r["name"], "definition": r.get("definition", ""),
             "examples": [e for e in r.get("examples", "").split("|") if e]} for _, r in df.iterrows()]


def match(left, right, accept=ACCEPT, review=REVIEW, backend="auto"):
    """One-to-one semantic matching. Returns (DataFrame, backend_kind, score_matrix)."""
    emb = get_embedder(backend)
    lt = [field_text(f["name"], f.get("definition", ""), f.get("examples", ())) for f in left]
    rt = [field_text(f["name"], f.get("definition", ""), f.get("examples", ())) for f in right]
    S = ecf_matrix(lt, rt, emb)
    rows, cols = linear_sum_assignment(-S)
    out = []
    for i, j in zip(rows, cols):
        s = float(S[i, j])
        order = np.argsort(-S[i])
        runner = next((right[k]["name"] for k in order if k != j), "")
        out.append({"left": left[i]["name"], "right": right[j]["name"], "score": round(s, 3),
                    "decision": "ACCEPT" if s >= accept else "REVIEW" if s >= review else "NO_MATCH",
                    "runner_up": runner})
    return pd.DataFrame(out).sort_values("score", ascending=False).reset_index(drop=True), emb.kind, S
