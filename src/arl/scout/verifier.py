"""The Verifier: the only component that can grant EVIDENCE_SUFFICIENT (contract section 8).

It is deliberately small and isolated. It imports only arl.text, never a policy, the loop,
a model client or any relevance-label loader, and it never calls a model. Inside the loop
it judges evidence by lexical support alone:

    a passage supports a question if it contains at least 60% of the question's content
    tokens (arl.text.content_tokens).
"""

from __future__ import annotations

from collections.abc import Iterable

from arl.text import content_tokens

SUPPORT_THRESHOLD = 0.6
_EPS = 1e-9  # so 3/5 >= 0.6 holds whatever the float rounding


def support_fraction(question: str, passage: str) -> float:
    """Share of the question's content tokens that appear in the passage (0.0 if none)."""
    q = content_tokens(question)
    if not q:
        return 0.0
    return len(q & content_tokens(passage)) / len(q)


def lexical_support(question: str, passage: str, threshold: float = SUPPORT_THRESHOLD) -> bool:
    """True if the passage holds at least `threshold` of the question's content tokens.

    A question with no content tokens is never supported (there is nothing to check).
    """
    if not content_tokens(question):
        return False
    return support_fraction(question, passage) + _EPS >= threshold


def verify(
    question: str, ledger_passages: Iterable[str], threshold: float = SUPPORT_THRESHOLD
) -> bool:
    """True if at least one passage read so far supports the question."""
    return any(lexical_support(question, p, threshold) for p in ledger_passages)


def supported_pids(
    question: str, read: dict[str, str], threshold: float = SUPPORT_THRESHOLD, limit: int = 3
) -> list[str]:
    """Up to `limit` supporting pids, highest support first, then in reading order."""
    order = {pid: i for i, pid in enumerate(read)}
    ok = [pid for pid, text in read.items() if lexical_support(question, text, threshold)]
    ok.sort(key=lambda pid: (-support_fraction(question, read[pid]), order[pid]))
    return ok[:limit]
