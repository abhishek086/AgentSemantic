import argparse
from .matcher import match, load_fields, ACCEPT, REVIEW


def main(argv=None):
    p = argparse.ArgumentParser(description="Semantic field matching with an ECF")
    p.add_argument("--left", required=True, help="CSV of left fields (name, definition, examples)")
    p.add_argument("--right", required=True)
    p.add_argument("--out", default="matches.csv")
    p.add_argument("--accept", type=float, default=ACCEPT)
    p.add_argument("--review", type=float, default=REVIEW)
    p.add_argument("--backend", choices=["auto", "sbert", "tfidf"], default="auto")
    a = p.parse_args(argv)
    df, kind, _ = match(load_fields(a.left), load_fields(a.right), a.accept, a.review, a.backend)
    df.to_csv(a.out, index=False)
    print(f"backend={kind}  wrote {len(df)} rows to {a.out}")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
