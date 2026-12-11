"""Retrieval building blocks: fusion, cross-modal feedback, graph smoothing, metrics.

Everything works on score vectors over the whole library (shape: n_tracks), so
branches can be mixed freely. At a few thousand tracks, brute-force dot
products are faster than any index.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, ndcg_score


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


# --- scores -----------------------------------------------------------------
def max_sim(chunk_emb: np.ndarray, chunk_owner: np.ndarray, q: np.ndarray, n: int,
            empty: float | None = None) -> np.ndarray:
    """Track score = best-matching chunk (lyrics chunks, audio clips...)."""
    s = np.full(n, -np.inf)
    np.maximum.at(s, chunk_owner, chunk_emb @ q)
    if empty is None:
        empty = s[np.isfinite(s)].min()
    s[~np.isfinite(s)] = empty  # tracks with no chunks rank at the bottom
    return s


def ranks(scores: np.ndarray) -> np.ndarray:
    r = np.empty(len(scores), int)
    r[np.argsort(-scores, kind="stable")] = np.arange(len(scores))
    return r


def zscore(s: np.ndarray) -> np.ndarray:
    return (s - s.mean()) / (s.std() + 1e-12)


# --- fusion -----------------------------------------------------------------
def rrf(score_lists, weights=None, k: int = 60) -> np.ndarray:
    """(Weighted) Reciprocal Rank Fusion: sum_i w_i / (k + rank_i)."""
    weights = weights if weights is not None else [1.0] * len(score_lists)
    return sum(w / (k + ranks(s)) for w, s in zip(weights, score_lists))


def zfuse(score_lists, weights=None) -> np.ndarray:
    weights = weights if weights is not None else [1.0] * len(score_lists)
    return sum(w * zscore(s) for w, s in zip(weights, score_lists))


# --- cross-modal pseudo-relevance feedback ----------------------------------
def prf(first_scores: np.ndarray, target_emb: np.ndarray, top_k: int = 10,
        q_target: np.ndarray | None = None, alpha: float = 0.0) -> np.ndarray:
    """Take the top_k tracks of a first-pass ranking, average their vectors in
    `target_emb` (e.g. audio), and search that space with the centroid.
    `alpha` mixes in the original query when it lives in the same space (Rocchio)."""
    top = np.argsort(-first_scores)[:top_k]
    c = unit(target_emb[top].mean(0))
    if q_target is not None and alpha > 0:
        c = unit(alpha * q_target + (1 - alpha) * c)
    return target_emb @ c


# --- graph smoothing ----------------------------------------------------------
def knn_graph(emb: np.ndarray, k: int = 10) -> np.ndarray:
    """Row-normalised k-nearest-neighbour adjacency (dense; fine for ~10k tracks)."""
    S = emb @ emb.T
    np.fill_diagonal(S, -np.inf)
    idx = np.argsort(-S, axis=1)[:, :k]
    W = np.zeros_like(S)
    np.put_along_axis(W, idx, 1.0 / k, axis=1)
    return W


def smooth(scores: np.ndarray, W: np.ndarray, beta: float = 0.5, steps: int = 1) -> np.ndarray:
    """Score propagation: a track inherits part of its neighbours' scores."""
    s = zscore(scores)
    for _ in range(steps):
        s = (1 - beta) * zscore(scores) + beta * (W @ s)
    return s


# --- reranking ----------------------------------------------------------------
def rerank_top(scores: np.ndarray, rerank_scores: dict[int, float], top_k: int) -> np.ndarray:
    """Place the reranked top_k first (in reranker order), keep the rest in first-pass order."""
    out = scores - scores.max() - 1.0  # everything below the reranked block
    top = list(rerank_scores)
    rs = np.array([rerank_scores[i] for i in top])
    out[top] = 1.0 + (rs - rs.min()) / (np.ptp(rs) + 1e-12)
    return out


# --- metrics ------------------------------------------------------------------
def metrics(scores: np.ndarray, y: np.ndarray, k: int = 20) -> dict:
    ap = average_precision_score(y, scores)
    top = np.argsort(-scores)[:k]
    return {
        "lift": ap / y.mean(),
        "AP": ap,
        "P@20": y[top].mean(),
        "nDCG@20": ndcg_score(y[None].astype(float), scores[None], k=k),
    }


# --- cross-encoder input formats ------------------------------------------------
# Qwen3-Reranker is trained on this chat template; without it scores come out
# inverted (checked on a Vietnamese example in notebook 03's setup).
_QWEN3_PREFIX = ('<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and '
                 'the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n')
_QWEN3_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
QWEN3_INSTRUCTION = "Given a playlist theme, judge whether this song fits the theme"


def qwen3_pair(query: str, doc: str, instruction: str = QWEN3_INSTRUCTION) -> tuple[str, str]:
    return (f"{_QWEN3_PREFIX}<Instruct>: {instruction}\n<Query>: {query}\n", f"<Document>: {doc}{_QWEN3_SUFFIX}")
