import numpy as np
from ecf_matcher import match, ecf_matrix
from ecf_matcher.embedders import TfidfEmbedder
from ecf_matcher.text import field_text

L = [{"name": "recipient_uei", "definition": "unique entity id in SAM"}, {"name": "period_end", "definition": "end of performance period"}]
R = [{"name": "end_dt", "definition": "end date of the performance period"}, {"name": "uei", "definition": "unique entity identifier in SAM"}]


def test_field_text_splits_names():
    assert field_text("recipientUEI_name").startswith("recipient uei name")


def test_ecf_identity_is_one():
    t = ["grantee unique entity id"]
    assert np.isclose(ecf_matrix(t, t, TfidfEmbedder())[0, 0], 1.0)


def test_one_to_one_matching():
    df, _, _ = match(L, R, backend="tfidf")
    assert set(df.right) == {"end_dt", "uei"}
    assert dict(zip(df.left, df.right)) == {"recipient_uei": "uei", "period_end": "end_dt"}


def test_decision_bands():
    df, _, _ = match(L, R, accept=2.0, review=2.0, backend="tfidf")
    assert (df.decision == "NO_MATCH").all()
