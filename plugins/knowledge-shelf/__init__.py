"""Optional knowledge-shelf plugin for i-cag.

Provides stdlib-first modules for OKF knowledge base reading (with FTO/patent
exclusion), hybrid BM25 + embedding topic scoring with delegation gating,
budgeted subgraph excerpt selection, persona+contract+excerpt KV snapshot
baking, and shelf manifest/restore management.
"""

__all__ = [
    "adapters",
    "bake",
    "broker",
    "failures",
    "search",
    "select",
    "shelf",
    "wait_switch",
]
