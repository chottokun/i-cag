"""Hybrid BM25 + embedding topic scoring and delegation gating.

Stdlib-only core implementing:
- Mixed Japanese/English BM25 tokenization (NFKC, alnum/katakana/CJK segmentation,
  stopword & particle-boundary bigram suppression) and Robertson-Sparck-Jones BM25.
- Pluggable embedding backend interface with optional local ONNX loader
  (configured via ``SHELF_EMBED_MODEL_DIR``) and deterministic offline stub support.
- Reciprocal Rank Fusion (RRF) for anchor ranking.
- Strand-level hybrid scoring and delegation gate aligned with the Lore bot:

    hybrid_score = 0.65 * min(1.0, bm25_max / 10.0)
                 + 0.35 * clamp((emb_max - 0.70) / 0.25, 0.0, 1.0)
    delegate     = (bm25_max >= 2.0 or emb_max >= 0.90) and hybrid_score >= 0.35
"""

from __future__ import annotations

import collections
import hashlib
import importlib.util
import json
import math
import os
import re
import sys
import time
import unicodedata
from collections.abc import Mapping
from pathlib import Path
from typing import Any


def _load_wait_switch_module() -> Any:
    """Lazy-load sibling ``wait_switch.py`` without breaking standalone importlib loaders."""
    pkg_name = __package__ or "knowledge_shelf"
    mod_name = f"{pkg_name}.wait_switch"
    existing = sys.modules.get(mod_name)
    if existing is not None:
        return existing
    mod_path = Path(__file__).resolve().parent / "wait_switch.py"
    spec = importlib.util.spec_from_file_location(mod_name, str(mod_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module {mod_name} from {mod_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


DEFAULT_BM25_K1 = 1.5
DEFAULT_BM25_B = 0.75
DEFAULT_RRF_K = 60

# Routing constants matching current Lore delegation behavior.
ROUTE_SCORE_THRESHOLD = float(os.environ.get("SHELF_ROUTE_THRESHOLD", "0.35"))
BM25_MIN_FOR_GATE = float(os.environ.get("SHELF_BM25_MIN_GATE", "2.0"))
EMB_HIGH_OVERRIDE = float(os.environ.get("SHELF_EMB_OVERRIDE", "0.90"))
HYBRID_BM25_WEIGHT = 0.65
HYBRID_EMB_WEIGHT = 0.35
BM25_NORM_SCALE = 10.0
EMB_NORM_FLOOR = 0.70
EMB_NORM_RANGE = 0.25

CONCEPT_ID_RE = re.compile(r"\b[a-z0-9][a-z0-9_-]{2,}\b")

TOKEN_PATTERN = re.compile(
    r"(?P<alnum>[A-Za-z0-9]+(?:[-_/.][A-Za-z0-9]+)*)"
    r"|(?P<katakana>[\u30a1-\u30fa\u30fc]+)"
    r"|(?P<cjk>[\u4e00-\u9fff\u3400-\u4dbf\u3040-\u309f]+)"
)
JAPANESE_STOPWORDS: frozenset[str] = frozenset(
    {
        # 1-character particles
        "は",
        "が",
        "の",
        "を",
        "に",
        "で",
        "と",
        "へ",
        "も",
        "や",
        "か",
        "よ",
        "ね",
        # 2-character particles / copulas / auxiliary verbs
        "のに",
        "では",
        "から",
        "より",
        "です",
        "ます",
        "へと",
        "など",
        "また",
        "その",
        "この",
        "あの",
        "どの",
        "され",
        "する",
        "して",
        "した",
        "ある",
        "あり",
        "ない",
        "こと",
        "もの",
        "ため",
        "よう",
        "いう",
        "いる",
        "いた",
        "れば",
        "なら",
        "のか",
        "かも",
        "ので",
        "たら",
        "ても",
        "でも",
        "って",
        "には",
        "とは",
        "ばか",
        "ほど",
        "まで",
        "だけ",
        "しか",
    }
)
JP_PARTICLES: frozenset[str] = frozenset(t for t in JAPANESE_STOPWORDS if len(t) == 1)


def normalize(text: str) -> str:
    return text.casefold().strip()


def extract_concept_ids(text: str) -> list[str]:
    """Extract unique lowercase kebab/snake concept IDs cited in a reply."""
    found: list[str] = []
    seen: set[str] = set()
    for m in CONCEPT_ID_RE.finditer(text):
        cid = m.group(0)
        if ("-" in cid or "_" in cid) and cid not in seen:
            seen.add(cid)
            found.append(cid)
    return found


def tokenize_bm25(
    text: str,
    *,
    drop_particle_bigrams: bool = True,
) -> list[str]:
    """Tokenize mixed Japanese/English text for BM25 scoring (stdlib-only).

    Duplicates are preserved so BM25 can accumulate term frequencies (TF).
    """
    if not text:
        return []
    norm = unicodedata.normalize("NFKC", text)
    tokens: list[str] = []
    for match in TOKEN_PATTERN.finditer(norm):
        alnum = match.group("alnum")
        if alnum is not None:
            folded = alnum.casefold()
            tokens.append(folded)
            if "-" in folded or "_" in folded:
                for sub in re.split(r"[-_]+", folded):
                    if sub and sub not in JAPANESE_STOPWORDS:
                        tokens.append(sub)
            continue

        katakana = match.group("katakana")
        if katakana is not None:
            if katakana not in JAPANESE_STOPWORDS:
                tokens.append(katakana)
            if len(katakana) >= 2:
                for i in range(len(katakana) - 1):
                    bg = katakana[i : i + 2]
                    if bg not in JAPANESE_STOPWORDS:
                        tokens.append(bg)
            continue

        cjk = match.group("cjk")
        if cjk is not None:
            if len(cjk) == 1:
                if cjk not in JAPANESE_STOPWORDS:
                    tokens.append(cjk)
            else:
                for i in range(len(cjk) - 1):
                    bg = cjk[i : i + 2]
                    if bg in JAPANESE_STOPWORDS:
                        continue
                    if drop_particle_bigrams and (bg[0] in JP_PARTICLES or bg[1] in JP_PARTICLES):
                        continue
                    tokens.append(bg)
    return tokens


def build_bm25_index(
    concepts: dict[str, dict[str, Any]],
    k1: float = DEFAULT_BM25_K1,
    b: float = DEFAULT_BM25_B,
) -> dict[str, Any]:
    """Build an in-memory BM25 index over id, title, aliases, tags, and description."""
    doc_ids = sorted(concepts.keys())
    doc_tfs: dict[str, collections.Counter[str]] = {}
    doc_lens: dict[str, int] = {}
    df: collections.Counter[str] = collections.Counter()

    for cid in doc_ids:
        c = concepts[cid]
        id_words = cid.replace("-", " ").replace("_", " ")
        tag_words = " ".join(t.replace("/", " ").replace("-", " ") for t in c.get("tags", []))
        text = " ".join(
            [
                id_words,
                c.get("title", ""),
                " ".join(c.get("aliases", [])),
                tag_words,
                c.get("description", ""),
            ]
        )
        toks = tokenize_bm25(text)
        tf = collections.Counter(toks)
        doc_tfs[cid] = tf
        doc_lens[cid] = len(toks)
        for tok in tf:
            df[tok] += 1

    n_docs = len(doc_ids)
    avgdl = (sum(doc_lens.values()) / n_docs) if n_docs else 1.0
    idf: dict[str, float] = {tok: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5)) for tok, freq in df.items()}

    return {
        "doc_ids": doc_ids,
        "doc_tfs": doc_tfs,
        "doc_lens": doc_lens,
        "avgdl": avgdl,
        "idf": idf,
        "k1": k1,
        "b": b,
    }


def rank_bm25(
    index: dict[str, Any],
    query_text: str,
) -> tuple[list[tuple[str, float, list[str]]], list[str]]:
    """Rank all matching concepts by BM25 score (deterministic tie-break by id)."""
    q_tokens_all = tokenize_bm25(query_text)
    q_tokens = list(dict.fromkeys(q_tokens_all))
    k1 = index["k1"]
    b = index["b"]
    avgdl = index["avgdl"] or 1.0
    idf = index["idf"]

    results: list[tuple[float, str, list[str]]] = []
    for cid in index["doc_ids"]:
        tf_map = index["doc_tfs"][cid]
        dl = index["doc_lens"][cid]
        denom_norm = k1 * (1.0 - b + b * dl / avgdl)
        score = 0.0
        matched: list[str] = []
        for tok in q_tokens:
            tf = tf_map.get(tok, 0)
            if tf <= 0:
                continue
            tok_idf = idf.get(tok, 0.0)
            score += tok_idf * (tf * (k1 + 1.0)) / (tf + denom_norm)
            matched.append(tok)
        if score > 0.0:
            results.append((score, cid, matched))

    results.sort(key=lambda x: (-x[0], x[1]))
    return [(cid, round(s, 6), matched) for s, cid, matched in results], q_tokens


class EmbeddingBackend:
    """Interface for offline concept/query embedding backends."""

    name: str = "base"

    def available(self) -> tuple[bool, str]:
        raise NotImplementedError

    def encode_passages(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError

    def encode_query(self, text: str) -> list[float]:
        raise NotImplementedError


class StubEmbeddingBackend(EmbeddingBackend):
    """Fallback stub when no local embedding runtime/model is available."""

    name = "stub"

    def __init__(self, reason: str) -> None:
        self._reason = reason

    def available(self) -> tuple[bool, str]:
        return False, self._reason

    def encode_passages(self, texts: list[str]) -> list[list[float]]:
        raise RuntimeError(f"Embedding backend unavailable: {self._reason}")

    def encode_query(self, text: str) -> list[float]:
        raise RuntimeError(f"Embedding backend unavailable: {self._reason}")


class RuriV3LiteBackend(EmbeddingBackend):
    """Optional offline CPU backend for a local ruri-v3-30m-lite INT8 ONNX directory.

    Pass ``model_dir`` explicitly or set ``SHELF_EMBED_MODEL_DIR``.
    """

    name = "ruri-v3-30m-lite-int8"

    def __init__(
        self,
        model_dir: Path | str | None = None,
        precision: str = "int8_wo_fp16",
    ) -> None:
        env_dir = os.environ.get("SHELF_EMBED_MODEL_DIR", "").strip()
        raw_dir = model_dir if model_dir is not None else env_dir
        self.model_dir = Path(raw_dir).expanduser().resolve() if raw_dir else None
        self.precision = precision
        self._model: Any = None
        self._load_ms: float = 0.0
        self._ok, self._reason = self._probe()

    def _probe(self) -> tuple[bool, str]:
        if self.model_dir is None:
            return False, "SHELF_EMBED_MODEL_DIR is not set"
        if not self.model_dir.is_dir():
            return False, f"model_dir not found: {self.model_dir}"
        for req in (
            "lite_config.json",
            "model_int8_wo_fp16.onnx",
            "ruri_v3_30m.spm.fb",
            "ruri_v3_lite.py",
        ):
            if not (self.model_dir / req).is_file():
                return False, f"missing model asset: {self.model_dir / req}"
        for mod in ("numpy", "onnxruntime", "sentencepiece_lite"):
            try:
                __import__(mod)
            except ImportError as exc:
                return False, f"missing python package '{mod}' in {sys.executable} ({exc})"
        return True, "ok"

    def available(self) -> tuple[bool, str]:
        return self._ok, self._reason

    def _ensure_loaded(self) -> Any:
        if not self._ok or self.model_dir is None:
            raise RuntimeError(f"Embedding backend unavailable: {self._reason}")
        if self._model is None:
            os.environ["HF_HUB_OFFLINE"] = "1"
            loader_path = self.model_dir / "ruri_v3_lite.py"
            spec = importlib.util.spec_from_file_location("_lite_loader_mod", str(loader_path))
            if spec is None or spec.loader is None:
                raise RuntimeError(f"Failed to load module spec from {loader_path}")
            loader_mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(loader_mod)
            embedder_cls = loader_mod.RuriV3Lite

            t0 = time.perf_counter()
            self._model = embedder_cls(
                model_dir=str(self.model_dir),
                device="cpu",
                precision=self.precision,
            )
            self._load_ms = (time.perf_counter() - t0) * 1000.0
        return self._model

    @property
    def load_ms(self) -> float:
        return round(self._load_ms, 2)

    def encode_passages(self, texts: list[str]) -> list[list[float]]:
        model = self._ensure_loaded()
        vecs = model.encode_passages(texts)
        return [[float(x) for x in row] for row in vecs]

    def encode_query(self, text: str) -> list[float]:
        model = self._ensure_loaded()
        vecs = model.encode_query([text])
        return [float(x) for x in vecs[0]]


def make_embedding_backend(model_dir: Path | str | None = None) -> EmbeddingBackend:
    """Return a usable local embedding backend, or a descriptive stub."""
    backend = RuriV3LiteBackend(model_dir=model_dir)
    ok, reason = backend.available()
    if ok:
        return backend
    return StubEmbeddingBackend(reason)


def concept_passage_text(concept: dict[str, Any]) -> str:
    """Canonical passage text for embedding: ``title: description``."""
    desc = str(concept.get("description", "")).strip()
    title = str(concept.get("title", concept.get("id", "")))
    if desc:
        return f"{title}: {desc}"
    return title


def compute_corpus_fingerprint(
    concepts: dict[str, dict[str, Any]],
    model_name: str,
) -> str:
    h = hashlib.sha256()
    h.update(model_name.encode("utf-8"))
    for cid in sorted(concepts.keys()):
        h.update(b"\x00")
        h.update(cid.encode("utf-8"))
        h.update(b"\x00")
        h.update(concept_passage_text(concepts[cid]).encode("utf-8"))
    return h.hexdigest()[:16]


def load_or_build_concept_embeddings(
    concepts: dict[str, dict[str, Any]],
    backend: EmbeddingBackend,
    cache_path: Path | None = None,
) -> tuple[list[str], list[list[float]], dict[str, Any]]:
    """Return ``(sorted_ids, l2_normalized_vectors, timing_meta)``."""
    doc_ids = sorted(concepts.keys())
    fp = compute_corpus_fingerprint(concepts, backend.name)
    if cache_path is not None and cache_path.is_file():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if (
            cached.get("fingerprint") == fp
            and cached.get("doc_ids") == doc_ids
            and isinstance(cached.get("vectors"), list)
            and len(cached["vectors"]) == len(doc_ids)
        ):
            return (
                doc_ids,
                cached["vectors"],
                {
                    "cache_hit": True,
                    "cache_path": str(cache_path),
                    "fingerprint": fp,
                    "encode_passages_ms": 0.0,
                },
            )

    texts = [concept_passage_text(concepts[cid]) for cid in doc_ids]
    t0 = time.perf_counter()
    vectors = backend.encode_passages(texts)
    encode_ms = (time.perf_counter() - t0) * 1000.0

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model": backend.name,
            "fingerprint": fp,
            "dim": len(vectors[0]) if vectors else 0,
            "doc_ids": doc_ids,
            "vectors": [[round(x, 6) for x in row] for row in vectors],
        }
        cache_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    return (
        doc_ids,
        vectors,
        {
            "cache_hit": False,
            "cache_path": str(cache_path) if cache_path else None,
            "fingerprint": fp,
            "encode_passages_ms": round(encode_ms, 2),
        },
    )


def cosine_dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def rank_embeddings(
    doc_ids: list[str],
    doc_vectors: list[list[float]],
    backend: EmbeddingBackend,
    query_text: str,
) -> tuple[list[tuple[str, float]], dict[str, float]]:
    """Encode query and cosine-rank L2-normalized concept vectors."""
    t0 = time.perf_counter()
    q_vec = backend.encode_query(query_text)
    t1 = time.perf_counter()
    scored = [(cosine_dot(q_vec, dv), cid) for cid, dv in zip(doc_ids, doc_vectors, strict=True)]
    scored.sort(key=lambda x: (-x[0], x[1]))
    t2 = time.perf_counter()
    return [(cid, round(s, 6)) for s, cid in scored], {
        "encode_query_ms": round((t1 - t0) * 1000.0, 2),
        "cosine_rank_ms": round((t2 - t1) * 1000.0, 2),
    }


def reciprocal_rank_fusion(
    rankings: dict[str, list[str]],
    k: int = DEFAULT_RRF_K,
) -> list[tuple[str, float, dict[str, int]]]:
    """Fuse named ranked lists via RRF: ``sum_l 1 / (k + rank_l)``."""
    scores: dict[str, float] = collections.defaultdict(float)
    ranks_by_doc: dict[str, dict[str, int]] = collections.defaultdict(dict)
    for lane, doc_list in rankings.items():
        for rank_idx, cid in enumerate(doc_list, start=1):
            scores[cid] += 1.0 / (k + rank_idx)
            ranks_by_doc[cid][lane] = rank_idx
    fused = [(-sc, cid, ranks_by_doc[cid]) for cid, sc in scores.items()]
    fused.sort(key=lambda x: (x[0], x[1]))
    return [(cid, round(-neg_sc, 6), rmap) for neg_sc, cid, rmap in fused]


def compute_hybrid_score(bm25_max: float, emb_max: float) -> float:
    """Compute the normalized hybrid topic score matching Lore routing."""
    bm25_norm = min(1.0, max(0.0, bm25_max) / BM25_NORM_SCALE)
    emb_norm = max(0.0, min(1.0, (emb_max - EMB_NORM_FLOOR) / EMB_NORM_RANGE))
    return round(HYBRID_BM25_WEIGHT * bm25_norm + HYBRID_EMB_WEIGHT * emb_norm, 4)


def evaluate_gate(
    bm25_max: float,
    emb_max: float,
    hybrid_score: float | None = None,
    *,
    score_threshold: float = ROUTE_SCORE_THRESHOLD,
    bm25_min: float = BM25_MIN_FOR_GATE,
    emb_override: float = EMB_HIGH_OVERRIDE,
) -> dict[str, Any]:
    """Evaluate the Lore delegation gate for a topic's best scores."""
    score = compute_hybrid_score(bm25_max, emb_max) if hybrid_score is None else hybrid_score
    gate_lexical = bm25_max >= bm25_min
    gate_emb = emb_max >= emb_override
    delegate = (gate_lexical or gate_emb) and score >= score_threshold
    return {
        "route": "delegate" if delegate else "direct",
        "delegate": delegate,
        "hybrid_score": round(score, 4),
        "gate_lexical_ok": gate_lexical,
        "gate_emb_override": gate_emb,
    }


def score_strands(
    strands: list[dict[str, Any]],
    per_kb_scores: dict[str, tuple[dict[str, float], dict[str, list[str]], dict[str, float], dict[str, float]]],
    *,
    default_kb: str = "default",
    score_threshold: float = ROUTE_SCORE_THRESHOLD,
    bm25_min: float = BM25_MIN_FOR_GATE,
    emb_override: float = EMB_HIGH_OVERRIDE,
) -> dict[str, Any]:
    """Aggregate per-concept BM25, embedding, and RRF scores into strand decisions."""
    strand_scores: list[dict[str, Any]] = []
    for s in strands:
        kb_name = str(s.get("kb") or default_kb)
        if kb_name not in per_kb_scores:
            continue
        topic = str(s["topic"])
        members = set(s.get("concept_ids", []))
        if not members:
            continue
        bm25_map, bm25_matched_map, emb_map, rrf_map = per_kb_scores[kb_name]

        b_vals = sorted(((bm25_map.get(cid, 0.0), cid) for cid in members), key=lambda x: (-x[0], x[1]))
        bm25_max, bm25_top_cid = b_vals[0]

        e_vals = sorted(((emb_map.get(cid, 0.0), cid) for cid in members), key=lambda x: (-x[0], x[1]))
        emb_max, emb_top_cid = e_vals[0]

        r_vals = [rrf_map.get(cid, 0.0) for cid in members]
        rrf_max = max(r_vals) if r_vals else 0.0

        hybrid = compute_hybrid_score(bm25_max, emb_max)
        strand_scores.append(
            {
                "kb": kb_name,
                "topic": topic,
                "hybrid_score": hybrid,
                "bm25_max": round(bm25_max, 3),
                "bm25_top_cid": bm25_top_cid if bm25_max > 0 else None,
                "bm25_matched": bm25_matched_map.get(bm25_top_cid, []) if bm25_max > 0 else [],
                "emb_max": round(emb_max, 4),
                "emb_top_cid": emb_top_cid,
                "rrf_max": round(rrf_max, 5),
            }
        )

    if not strand_scores:
        return {
            "route": "direct",
            "selected_kb": None,
            "selected_topic": None,
            "best_kb": None,
            "best_candidate": None,
            "best_hybrid_score": 0.0,
            "best_bm25_max": 0.0,
            "best_emb_max": 0.0,
            "gate_lexical_ok": False,
            "gate_emb_override": False,
            "strand_scores": [],
        }

    strand_scores.sort(key=lambda x: (-x["hybrid_score"], -x["bm25_max"], -x["emb_max"], x["topic"]))
    best = strand_scores[0]
    gate = evaluate_gate(
        best["bm25_max"],
        best["emb_max"],
        best["hybrid_score"],
        score_threshold=score_threshold,
        bm25_min=bm25_min,
        emb_override=emb_override,
    )
    return {
        "route": gate["route"],
        "selected_kb": best["kb"] if gate["delegate"] else None,
        "selected_topic": best["topic"] if gate["delegate"] else None,
        "best_kb": best["kb"],
        "best_candidate": best["topic"],
        "best_hybrid_score": best["hybrid_score"],
        "best_bm25_max": best["bm25_max"],
        "best_emb_max": best["emb_max"],
        "gate_lexical_ok": gate["gate_lexical_ok"],
        "gate_emb_override": gate["gate_emb_override"],
        "strand_scores": strand_scores,
    }


def score_utterance(
    utterance: str,
    kb_indices: dict[str, dict[str, Any]],
    strands: list[dict[str, Any]],
    backend: EmbeddingBackend | None = None,
    *,
    default_kb: str = "default",
    score_threshold: float = ROUTE_SCORE_THRESHOLD,
    bm25_min: float = BM25_MIN_FOR_GATE,
    emb_override: float = EMB_HIGH_OVERRIDE,
    rrf_top_k: int = 20,
    wait_switch_enabled: bool = False,
    manifest_items_by_topic: Mapping[str, Mapping[str, Any]] | None = None,
    kb_concepts: Mapping[str, Mapping[str, Mapping[str, Any]]] | None = None,
    expected_kb_version: str | None = None,
    shelf_ttl_sec: float | None = None,
    is_irreversible_action: bool = False,
    now_epoch: float | None = None,
) -> dict[str, Any]:
    """Score a single utterance across one or more indexed KBs and return routing decision."""
    t0 = time.perf_counter()
    per_kb_scores: dict[str, tuple[dict[str, float], dict[str, list[str]], dict[str, float], dict[str, float]]] = {}
    q_tokens_all: list[str] = []

    for kb_name, idx in kb_indices.items():
        bm25_ranked, q_tokens = rank_bm25(idx["bm25_index"], utterance)
        if not q_tokens_all:
            q_tokens_all = q_tokens
        bm25_map = {cid: sc for cid, sc, _ in bm25_ranked}
        bm25_matched_map = {cid: toks for cid, _, toks in bm25_ranked}

        if backend is not None and idx.get("doc_ids") and idx.get("doc_vectors"):
            emb_ranked, _ = rank_embeddings(idx["doc_ids"], idx["doc_vectors"], backend, utterance)
            emb_map = {cid: sc for cid, sc in emb_ranked}
            emb_ids = [cid for cid, _ in emb_ranked[:rrf_top_k]]
        else:
            emb_map = {}
            emb_ids = []

        rrf = reciprocal_rank_fusion(
            {
                "bm25": [cid for cid, _, _ in bm25_ranked[:rrf_top_k]],
                "embed": emb_ids,
            }
        )
        rrf_map = {cid: sc for cid, sc, _ in rrf}
        per_kb_scores[kb_name] = (bm25_map, bm25_matched_map, emb_map, rrf_map)

    decision = score_strands(
        strands,
        per_kb_scores,
        default_kb=default_kb,
        score_threshold=score_threshold,
        bm25_min=bm25_min,
        emb_override=emb_override,
    )
    decision["utterance"] = utterance
    decision["q_tokens"] = q_tokens_all
    decision["score_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

    if wait_switch_enabled:
        ws_mod = _load_wait_switch_module()
        retrieved_items: list[Mapping[str, Any]] = []
        selected_topic = decision.get("selected_topic")
        selected_kb = decision.get("selected_kb") or default_kb
        manifest_item = manifest_items_by_topic.get(selected_topic) if (manifest_items_by_topic and selected_topic) else None
        if selected_topic:
            if manifest_item is not None:
                retrieved_items.append(manifest_item)
            if kb_concepts is not None:
                concept_map = kb_concepts.get(selected_kb, {})
                for strand in strands:
                    if str(strand.get("topic")) == selected_topic and str(strand.get("kb") or default_kb) == selected_kb:
                        for cid in strand.get("concept_ids", []):
                            cdict = concept_map.get(cid)
                            if isinstance(cdict, Mapping):
                                retrieved_items.append(cdict)
                        break

        shelf_stale = False
        if manifest_item is not None and (expected_kb_version is not None or shelf_ttl_sec is not None):
            shelf_stale = ws_mod.is_shelf_stale(
                manifest_item,
                expected_kb_version=expected_kb_version,
                ttl_sec=shelf_ttl_sec,
                now_epoch=now_epoch,
            )

        ws_res = ws_mod.evaluate_wait_switch(
            ws_mod.WaitSwitchInput(
                query=utterance,
                retrieved_items=retrieved_items,
                is_irreversible_action=is_irreversible_action,
                shelf_version_stale=shelf_stale,
            )
        )
        decision = ws_mod.apply_wait_switch_to_route(decision, ws_res)

    return decision
