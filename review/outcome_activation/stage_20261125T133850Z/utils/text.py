"""Shared text normalization for player matching and history reconciliation.

Normalization is generic and accent-insensitive; it must not encode player-specific
or team-specific prediction behavior."""


import unicodedata


def clean_string(s: str) -> str:
    if not s:
        return ""
    s = unicodedata.normalize("NFD", str(s)).encode("ascii", "ignore").decode("utf-8")
    return s.lower().strip().replace("_", " ").replace("-", " ").replace("&", "and")

def clean_player_name(s: str) -> str:
    if not s:
        return ""
    s = clean_string(s)
    for ch in [".", "'", '"', "`", "(", ")", ","]:
        s = s.replace(ch, " ")
    return " ".join(s.split())

