from __future__ import annotations

import re
import zlib
from collections import Counter

_TOKEN = re.compile(r"[a-z0-9]+(?:[-_./][a-z0-9]+)*")
_SPLIT = re.compile(r"[-_./]")
_STOP = frozenset(
    "a an and are as at be but by for from has have if in into is it its of on or that the their then there these "
    "this to was were will with which when what how do does can should i you we our your".split()
)
K1, B, AVGDL = 1.2, 0.75, 150.0


def _stem(t: str) -> str:
    """Tiny suffix stemmer so that e.g. calibrate/calibrated/calibrating/calibrates share a token."""
    if len(t) <= 4 or not t.isalpha():
        return t
    for suf, rep in (("ies", "y"), ("ing", ""), ("ed", ""), ("es", "e"), ("s", "")):
        if t.endswith(suf) and not t.endswith("ss") and len(t) - len(suf) >= 3:
            t = t[: -len(suf)] + rep
            break
    if len(t) > 4 and t.endswith("e"):
        t = t[:-1]
    return t


def tokenize(text: str) -> list[str]:
    """Lowercase tokens; compound identifiers (E-203, VP-300, 4.2.1) are kept whole *and* split,
    which makes error codes, part numbers and model names exact-matchable."""
    out: list[str] = []
    for m in _TOKEN.finditer(text.lower()):
        tok = m.group(0)
        parts = [p for p in _SPLIT.split(tok) if p]
        if len(parts) > 1:
            out.append(tok)
            out.append("".join(parts))
        out.extend(_stem(p) for p in parts if p not in _STOP)
    return out


def _index(token: str) -> int:
    return zlib.crc32(token.encode()) & 0x7FFFFFFF


def _to_sparse(weights: dict[int, float]) -> tuple[list[int], list[float]]:
    items = sorted(weights.items())
    return [i for i, _ in items], [w for _, w in items]


def encode_document(text: str) -> tuple[list[int], list[float]]:
    """BM25 term-frequency component; IDF is applied server-side by Qdrant (Modifier.IDF)."""
    toks = tokenize(text)
    if not toks:
        return [], []
    dl = len(toks)
    weights: dict[int, float] = {}
    for tok, tf in Counter(toks).items():
        w = tf * (K1 + 1) / (tf + K1 * (1 - B + B * dl / AVGDL))
        idx = _index(tok)
        weights[idx] = weights.get(idx, 0.0) + w
    return _to_sparse(weights)


def encode_query(text: str) -> tuple[list[int], list[float]]:
    return _to_sparse({_index(t): 1.0 for t in set(tokenize(text))})
