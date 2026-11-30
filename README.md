# ecf-matcher

Semantic field matching with an Embedding Comparison Function (ECF): cosine similarity of field-description embeddings, then one-to-one assignment and an accept / review / no-match decision.

## Install
    pip install -e .            # offline TF-IDF backend
    pip install -e ".[sbert]"   # real embeddings (sentence-transformers)
    pip install -e ".[dev]" && pytest

## Run
    ecf-match --left data/fields_dha.csv --right data/fields_dcs.csv --out matches.csv

Input CSV columns: `name`, `definition` (optional), `examples` (optional, `|` separated).

## Notes
- Thresholds (0.75 accept, 0.50 review) are placeholders; tune on labelled pairs.
- A high score proves similar meaning, not equal units, codes or denominators. Feed matches into conformance rules and keep REVIEW pairs for a steward.
