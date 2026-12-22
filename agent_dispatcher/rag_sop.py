from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

_CLAUSE_RE = re.compile(r"(SOP-\d+)")
_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+|[\u4e00-\u9fff]")


@dataclass(frozen=True)
class SOPChunk:
    clause_id: str
    title: str
    body: str
    full_text: str

    def to_dict(self) -> dict:
        return {"clause_id": self.clause_id, "title": self.title, "body": self.body}


def parse_sop_markdown(sop_path: str | Path) -> List[SOPChunk]:
    """Split a Markdown SOP document by H2 (`##`) clause headers."""
    text = Path(sop_path).read_text(encoding="utf-8")
    sections = re.split(r"(?m)^##\s+", text)
    chunks: List[SOPChunk] = []

    for sec in sections[1:]:
        lines = sec.strip().splitlines()
        if not lines:
            continue
        title = lines[0].strip()
        body = "\n".join(lines[1:]).strip()
        m = _CLAUSE_RE.search(title)
        clause_id = m.group(1) if m else f"SOP-{len(chunks) + 1:02d}"
        chunks.append(SOPChunk(clause_id=clause_id, title=title, body=body, full_text=f"{title}\n{body}"))
    return chunks


def _tokenize_zh_en(text: str) -> List[str]:
    """Lightweight tokenizer: keeps English identifiers/clause IDs and adds Chinese unigrams + bigrams."""
    low = text.lower()
    raw_tokens = _TOKEN_RE.findall(low)
    tokens: List[str] = []
    zh_chars: List[str] = []

    for tok in raw_tokens:
        if "\u4e00" <= tok <= "\u9fff":
            tokens.append(tok)
            zh_chars.append(tok)
        else:
            if len(zh_chars) >= 2:
                tokens.extend(zh_chars[i] + zh_chars[i + 1] for i in range(len(zh_chars) - 1))
            zh_chars.clear()
            tokens.append(tok)

    if len(zh_chars) >= 2:
        tokens.extend(zh_chars[i] + zh_chars[i + 1] for i in range(len(zh_chars) - 1))
    return tokens


class _SimpleBM25:
    """Zero-dependency BM25 scorer (used when rank_bm25 isn't installed)."""

    def __init__(self, corpus: Sequence[List[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.corpus = corpus
        self.k1 = k1
        self.b = b
        self.n_docs = len(corpus)
        self.doc_lens = [len(d) for d in corpus]
        self.avgdl = (sum(self.doc_lens) / self.n_docs) if self.n_docs else 1.0
        self.tfs = [Counter(d) for d in corpus]
        df: Dict[str, int] = Counter()
        for tf in self.tfs:
            for term in tf:
                df[term] += 1
        self.idf = {t: math.log((self.n_docs - freq + 0.5) / (freq + 0.5) + 1.0) for t, freq in df.items()}

    def get_scores(self, query: Sequence[str]) -> np.ndarray:
        scores = np.zeros(self.n_docs, dtype=np.float32)
        for i, tf in enumerate(self.tfs):
            dl = self.doc_lens[i]
            s = 0.0
            for term in query:
                if term not in tf:
                    continue
                freq = tf[term]
                idf = self.idf.get(term, 0.0)
                denom = freq + self.k1 * (1.0 - self.b + self.b * dl / max(self.avgdl, 1e-6))
                s += idf * (freq * (self.k1 + 1.0)) / max(denom, 1e-6)
            scores[i] = s
        return scores


def rrf_fuse(rankings: Sequence[Sequence[int]], k: int = 60) -> List[Tuple[int, float]]:
    """Reciprocal Rank Fusion (RRF) across multiple ranked document-index lists."""
    fused: Dict[int, float] = {}
    for rank_list in rankings:
        for rank_idx, doc_idx in enumerate(rank_list):
            fused[doc_idx] = fused.get(doc_idx, 0.0) + 1.0 / (k + rank_idx + 1)
    return sorted(fused.items(), key=lambda kv: kv[1], reverse=True)


class HybridSOPRetriever:
    """Hybrid BM25 + dense-vector retriever fused via RRF over security SOP clauses.

    When an OpenAI-compatible embedding key is configured, dense vectors come from the
    embedding API and are indexed in FAISS IndexFlatIP (or NumPy fallback). Otherwise,
    a deterministic TF-cosine local vector retriever runs alongside BM25 so hybrid RRF
    fusion remains testable offline.
    """

    def __init__(
        self,
        sop_path: str | Path,
        api_key: str = "",
        base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1",
        embedding_model: str = "text-embedding-v3",
        use_remote_embeddings: bool = False,
    ) -> None:
        self.chunks = parse_sop_markdown(sop_path)
        self._tokenized = [_tokenize_zh_en(c.full_text) for c in self.chunks]
        self._bm25 = self._build_bm25(self._tokenized)

        self._client = None
        self.embedding_model = embedding_model
        self._use_remote = use_remote_embeddings and bool(api_key.strip())
        if self._use_remote:
            from openai import OpenAI  # type: ignore

            self._client = OpenAI(api_key=api_key, base_url=base_url, timeout=30.0)

        self._vocab: Dict[str, int] = {}
        self._matrix: Optional[np.ndarray] = None
        self._faiss_index = None
        self._build_vector_index()

    @staticmethod
    def _build_bm25(tokenized: Sequence[List[str]]):
        try:
            from rank_bm25 import BM25Okapi  # type: ignore

            return BM25Okapi(tokenized)
        except Exception:
            return _SimpleBM25(tokenized)

    def _embed_remote(self, texts: Sequence[str]) -> np.ndarray:
        assert self._client is not None
        resp = self._client.embeddings.create(model=self.embedding_model, input=list(texts))
        vecs = np.array([item.embedding for item in resp.data], dtype=np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        return vecs / np.maximum(norms, 1e-12)

    def _build_local_tfidf(self) -> np.ndarray:
        vocab: Dict[str, int] = {}
        for doc in self._tokenized:
            for tok in doc:
                if tok not in vocab:
                    vocab[tok] = len(vocab)
        self._vocab = vocab
        n_docs = len(self._tokenized)
        n_terms = max(len(vocab), 1)
        df = np.zeros(n_terms, dtype=np.float32)
        mat = np.zeros((n_docs, n_terms), dtype=np.float32)
        for i, doc in enumerate(self._tokenized):
            counts = Counter(doc)
            for tok, cnt in counts.items():
                col = vocab[tok]
                mat[i, col] = 1.0 + math.log(cnt)
                df[col] += 1.0
        idf = np.log((n_docs + 1.0) / (df + 1.0)) + 1.0
        mat *= idf
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        return mat / np.maximum(norms, 1e-12)

    def _encode_local_query(self, tokens: Sequence[str]) -> np.ndarray:
        vec = np.zeros(max(len(self._vocab), 1), dtype=np.float32)
        counts = Counter(tokens)
        for tok, cnt in counts.items():
            col = self._vocab.get(tok)
            if col is not None:
                vec[col] = 1.0 + math.log(cnt)
        norm = float(np.linalg.norm(vec))
        return vec / max(norm, 1e-12)

    def _build_vector_index(self) -> None:
        if not self.chunks:
            return
        if self._use_remote:
            try:
                self._matrix = self._embed_remote([c.full_text for c in self.chunks])
            except Exception:
                self._use_remote = False
                self._matrix = self._build_local_tfidf()
        else:
            self._matrix = self._build_local_tfidf()

        try:
            import faiss  # type: ignore

            self._faiss_index = faiss.IndexFlatIP(self._matrix.shape[1])
            self._faiss_index.add(self._matrix.astype(np.float32))
        except Exception:
            self._faiss_index = None

    def retrieve(self, query: str, top_k: int = 2) -> List[dict]:
        if not self.chunks:
            return []

        q_tokens = _tokenize_zh_en(query)
        bm25_scores = np.asarray(self._bm25.get_scores(q_tokens), dtype=np.float32)
        bm25_rank = [int(i) for i in np.argsort(-bm25_scores)]

        if self._use_remote:
            q_vec = self._embed_remote([query])[0].reshape(1, -1).astype(np.float32)
        else:
            q_vec = self._encode_local_query(q_tokens).reshape(1, -1).astype(np.float32)

        if self._faiss_index is not None:
            _, indices = self._faiss_index.search(q_vec, len(self.chunks))
            vec_rank = [int(i) for i in indices[0] if i >= 0]
        else:
            assert self._matrix is not None
            sims = self._matrix @ q_vec[0]
            vec_rank = [int(i) for i in np.argsort(-sims)]

        fused = rrf_fuse([bm25_rank, vec_rank], k=60)[:top_k]
        results: List[dict] = []
        for idx, rrf_score in fused:
            chunk = self.chunks[idx]
            results.append(
                {
                    "clause_id": chunk.clause_id,
                    "title": chunk.title,
                    "body": chunk.body,
                    "rrf_score": round(rrf_score, 5),
                    "retrieval_mode": "hybrid_bm25_remote_faiss" if self._use_remote else "hybrid_bm25_local_tfidf",
                }
            )
        return results
