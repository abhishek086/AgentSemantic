import numpy as np


def ecf_matrix(left_texts, right_texts, embedder):
    """ECF(a, b) = cosine similarity of the embeddings; returns an |L| x |R| matrix."""
    a, b = embedder.encode_pair(list(left_texts), list(right_texts))
    a = a / np.linalg.norm(a, axis=1, keepdims=True).clip(1e-9)
    b = b / np.linalg.norm(b, axis=1, keepdims=True).clip(1e-9)
    return a @ b.T
