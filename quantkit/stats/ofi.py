"""Order Flow Imbalance (OFI) from 10-level book snapshots, and multi-level 'integrated' OFI.

Best-level OFI follows Cont, Kukanov & Stoikov (2014, arXiv:1011.6402): between two consecutive book
observations, a bid-side flow e^b and ask-side flow e^a are accumulated from the change in best quote
price and size; OFI = e^b - e^a is the net demand pressure. Multi-level OFI applies the same rule at
each of the top L levels; the 'integrated OFI' is the first principal component across levels, which
Cucuringu & Zhang (2022, arXiv:2112.13213) show explains price impact better than best-level OFI.

Caveat for this dataset: we have ~0.25s book *snapshots*, not every book update, so OFI is computed
between snapshots (misses intra-snapshot updates). This under-counts fast flow but is unbiased in sign
and standard when only snapshots are available; stated in docs/PROPOSAL_tqqq_leadlag_exec.md round 4.
"""
from __future__ import annotations

import numpy as np


def _level_ofi(Pb, Qb, Pa, Qa):
    """Per-level OFI contribution between consecutive rows (length n-1) given one level's
    bid price/size and ask price/size arrays (length n). Cont-Kukanov-Stoikov rule."""
    eb = np.where(Pb[1:] > Pb[:-1], Qb[1:],
                  np.where(Pb[1:] < Pb[:-1], -Qb[:-1], Qb[1:] - Qb[:-1]))
    ea = np.where(Pa[1:] < Pa[:-1], Qa[1:],
                  np.where(Pa[1:] > Pa[:-1], -Qa[:-1], Qa[1:] - Qa[:-1]))
    return eb - ea


def multilevel_ofi(book_day: dict, levels: int = 10) -> np.ndarray:
    """Return per-snapshot-step multi-level OFI, shape (n-1, levels). book_day has bp,bs,ap,as_ (n x 10)."""
    bp, bs, ap, as_ = book_day["bp"], book_day["bs"], book_day["ap"], book_day["as_"]
    cols = []
    for m in range(levels):
        cols.append(_level_ofi(bp[:, m], bs[:, m], ap[:, m], as_[:, m]))
    return np.column_stack(cols)


def bucket_sum(t_steps: np.ndarray, values: np.ndarray, bucket: float, t0: float, t1: float):
    """Sum `values` (aligned to the END time of each step) into [t0,t1) buckets of width `bucket`.
    Returns (bucket_left_edges, summed) with summed shape (nbuckets, values.shape[1])."""
    edges = np.arange(t0, t1 + bucket, bucket)
    idx = np.clip(np.searchsorted(edges, t_steps, side="right") - 1, 0, len(edges) - 2)
    out = np.zeros((len(edges) - 1, values.shape[1]))
    np.add.at(out, idx, values)
    return edges[:-1], out


def integrate_pca(ml_ofi: np.ndarray):
    """First principal component of standardized multi-level OFI -> (integrated_series, loadings).
    Sign is fixed so the loadings sum positive (so +integrated = net buy pressure)."""
    mu = ml_ofi.mean(0); sd = ml_ofi.std(0) + 1e-12
    Z = (ml_ofi - mu) / sd
    C = np.cov(Z, rowvar=False)
    w, V = np.linalg.eigh(C)
    pc1 = V[:, -1]
    if pc1.sum() < 0:
        pc1 = -pc1
    return Z @ pc1, pc1
