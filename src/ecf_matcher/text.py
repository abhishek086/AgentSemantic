import re


def field_text(name, definition="", examples=()):
    """Embedding input: name split into words + definition + up to three example values."""
    name = re.sub(r"([a-z])([A-Z])", r"\1 \2", name)
    words = re.sub(r"[_\W]+", " ", name).lower().strip()
    ex = " ".join(str(e) for e in list(examples)[:3])
    return f"{words}. {definition} {ex}".strip()
