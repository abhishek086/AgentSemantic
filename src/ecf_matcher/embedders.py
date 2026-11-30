"""Embedding backends. 'sbert' uses sentence-transformers; 'tfidf' works offline."""


class SbertEmbedder:
    kind = "sbert"

    def __init__(self, model="all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self.m = SentenceTransformer(model)

    def encode_pair(self, left, right):
        enc = lambda t: self.m.encode(t, normalize_embeddings=True)
        return enc(left), enc(right)


class TfidfEmbedder:
    kind = "tfidf"

    def encode_pair(self, left, right):
        from sklearn.feature_extraction.text import TfidfVectorizer
        v = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True).fit(left + right)
        return v.transform(left).toarray(), v.transform(right).toarray()


def get_embedder(backend="auto", model="all-MiniLM-L6-v2"):
    if backend in ("auto", "sbert"):
        try:
            return SbertEmbedder(model)
        except Exception:
            if backend == "sbert":
                raise
    return TfidfEmbedder()
