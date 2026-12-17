"""Policies decide the next action; the loop and dispatcher enforce the rules.

RulePolicy (default, deterministic, offline), in order:
  1. If the loop reports Verifier-supported passages, propose.
  2. Read the unread passages among the top 3 of the latest search.
  3. Search the question with bm25, then dense, then hybrid.
  4. One keyword rewrite (the question's own content tokens, in question order).
  5. Search the accepted query with bm25, dense, hybrid.
  6. Abstain (the loop exits ABSTAIN_NO_EVIDENCE).
It reads only pids, ranks, counts and the Verifier's verdicts from the observation. It never
looks at passage text, so text inside a passage cannot steer it (contract section 9).

ClaudePolicy is a placeholder for the optional LLM policy (contract section 5).
"""

from __future__ import annotations

import os
import re

from arl.scout.types import Decision, Observation
from arl.text import content_tokens

SEARCH_ORDER = ("bm25_search", "dense_search", "hybrid_search")
READ_TOP = 3
SEARCH_K = 10


def keyword_rewrite(question: str) -> str:
    """The question's content tokens, deduplicated, in the order they appear."""
    out: list[str] = []
    for word in re.findall(r"\w+", question.lower()):
        for token in sorted(content_tokens(word)):
            if token not in out:
                out.append(token)
    return " ".join(out)


class RulePolicy:
    """Deterministic search, read, rewrite, abstain. Makes no LLM calls."""

    name = "RulePolicy"
    llm_calls = 0

    def __init__(self) -> None:
        self._rewrite_tried = False

    def decide(self, obs: Observation) -> Decision:
        if obs.supported:
            return Decision("propose", note=f"Verifier support for {obs.supported}")
        unread = [pid for pid, _ in obs.results[:READ_TOP] if pid not in obs.read]
        if unread:
            return Decision("read", tool="read_passage", args={"pids": unread})
        searched = set(obs.searched)
        for tool in SEARCH_ORDER:
            if (tool, obs.question) not in searched:
                return self._search(tool, obs.question, obs)
        if not self._rewrite_tried:
            self._rewrite_tried = True
            return Decision("rewrite", args={"query": keyword_rewrite(obs.question)})
        for tool in SEARCH_ORDER:
            if (tool, obs.query) not in searched:
                return self._search(tool, obs.query, obs)
        return Decision("abstain", note="all retrievers tried with the question and a rewrite")

    @staticmethod
    def _search(tool: str, query: str, obs: Observation) -> Decision:
        kind = "search" if not obs.searched or obs.searched[-1][0] == tool else "switch_retriever"
        return Decision(kind, tool=tool, args={"query": query, "k": SEARCH_K})


class MissingAPIKeyError(RuntimeError):
    """ClaudePolicy needs ANTHROPIC_API_KEY in the environment or .env."""


class ClaudePolicy:
    """Optional LLM policy (stretch goal). Not implemented in v1.

    When built, it must receive passages inside delimiters marked untrusted, go through
    arl.llm.LLMClient (cache + call cap), stay within Budget.for_claude(), and send every
    tool request through the dispatcher.
    """

    name = "ClaudePolicy"

    def __init__(self) -> None:
        from dotenv import load_dotenv

        from arl.config import PROJECT_ROOT

        load_dotenv(PROJECT_ROOT / ".env")  # same source as arl.llm; the key is never printed
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise MissingAPIKeyError(
                "ClaudePolicy needs ANTHROPIC_API_KEY (set it in .env); "
                "use RulePolicy for offline runs"
            )
        self.llm_calls = 0

    def decide(self, obs: Observation) -> Decision:
        raise NotImplementedError("ClaudePolicy is a stretch goal and is not built in v1")
