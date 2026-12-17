"""The permission table (contract sections 3 and 4), in a module with no imports so that
the dispatcher and the untrusted-content scanner can both use it without a cycle."""

from __future__ import annotations

POLICY: dict[str, str] = {
    "bm25_search": "read",
    "dense_search": "read",
    "hybrid_search": "read",
    "read_passage": "read",
    "write_brief": "gated_write",
}
SEARCH_TOOLS = ("bm25_search", "dense_search", "hybrid_search")
