"""Learning the binding register, with the floor as a limiting case.

Why this module exists. Two pre-registered peptide campaigns failed the floor
(campaigns/dq8-peptide-competition, campaigns/dq8-peptide-blend), and the
failure localised two assumptions rather than a shortage of data or compute:

1. The binding core's position was never learned. `peptide.fit_pssm` lets every
   9-mer window of every peptide contribute to the matrix with the peptide's
   full weight, and `peptide.score_peptide` then takes the single best window.
   Fitting on all windows and scoring on one is inconsistent.
2. One matrix can express exactly one motif. The same code reached AUC 0.785 on
   the average held-out class II allele and 0.669 on DQ8, and the DQ locus is
   reported to present peptides through more than one register.

The experiment here keeps the scoring rule fixed at the best (component,
register) score and changes only how the fitting step assigns weight across
registers. Responsibilities are a softmax of the current scores at a sharpness
s:

    s = 0        every register of a peptide shares its weight equally. This is
                 the floor's estimator, up to the floor not dividing a peptide's
                 weight among its windows. It is a fixed point: the
                 responsibilities do not depend on the matrix, so iterating
                 changes nothing.
    s -> large   each peptide commits to its single best register. Hard
                 expectation-maximisation.

So the sweep over s contains the floor at one end and alignment learning at the
other, and the question "does learning the register help at all, on this much
data?" has an answer rather than an argument. k is swept alongside it for the
multi-motif question. Both are chosen on training alleles only.

Non-zero sharpness makes the objective non-convex, so each fit runs several
seeded restarts and keeps the best training objective. Those restarts are
independent, which is the first point in this project where a distributed pool
would earn its place.

Everything here is deterministic given the seed. Nothing here runs or imitates
the NetMHCIIpan binary; see the licensing section of
campaigns/dq8-peptide-competition/SURVEY.md.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from .peptide import AA, CORE

# ASCII -> residue index. Peptides are filtered to AA before they get here.
_LUT = np.full(256, -1, dtype=np.int64)
for _i, _c in enumerate(AA):
    _LUT[ord(_c)] = _i

def prior_array(pssm: list[dict[str, float]]) -> np.ndarray:
    """A (CORE, 20) array from the dict-of-dicts matrices in `peptide`."""
    return np.array([[pssm[i][c] for c in AA] for i in range(CORE)], dtype=float)


def _codes(pep: str) -> np.ndarray:
    return _LUT[np.frombuffer(pep.encode("ascii"), dtype=np.uint8)]


def windows_by_length(peptides: list[str]) -> list[tuple[np.ndarray, np.ndarray]]:
    """Group peptides by length so every group is one rectangular array.

    Returns [(peptide_indices, windows)], windows of shape
    (n_peptides, n_windows, CORE), holding residue indices.
    """
    by_len: dict[int, list[int]] = defaultdict(list)
    for idx, pep in enumerate(peptides):
        if len(pep) >= CORE:
            by_len[len(pep)].append(idx)
    groups = []
    for length in sorted(by_len):
        idxs = np.asarray(by_len[length], dtype=np.int64)
        n_win = length - CORE + 1
        take = np.arange(n_win)[:, None] + np.arange(CORE)[None, :]
        block = np.empty((len(idxs), n_win, CORE), dtype=np.int64)
        for row, pep_idx in enumerate(idxs):
            block[row] = _codes(peptides[pep_idx])[take]
        groups.append((idxs, block))
    return groups


def _window_scores(mats: np.ndarray, block: np.ndarray) -> np.ndarray:
    """(K, n_peptides, n_windows) scores for one length group.

    mats is (K, CORE, 20); block is (n_peptides, n_windows, CORE).
    """
    out = np.zeros((mats.shape[0],) + block.shape[:2], dtype=float)
    for i in range(CORE):
        out += mats[:, i, :][:, block[:, :, i]]
    return out


def _background(groups) -> np.ndarray:
    counts = np.zeros(len(AA))
    for _idxs, block in groups:
        counts += np.bincount(block.reshape(-1), minlength=len(AA))
    return counts


def _log_odds(counts: np.ndarray, background: np.ndarray,
              smoothing: float) -> np.ndarray:
    """Log-odds against the background, shrunk toward it by `smoothing`.

    `peptide.fit_pssm` adds a flat half-count, whose strength depends on how
    much weight the position happens to carry. Here the shrinkage is a fraction
    of the observed frequency, so changing k or the sharpness does not quietly
    change how much the matrix is smoothed:

        smoothing = 0   observed frequencies, unsmoothed
        smoothing = 1   the background exactly, so every score is zero

    which makes it one declared knob, selected on training alleles like the
    others, rather than a side effect of the parameterisation.
    """
    totals = counts.sum(axis=2, keepdims=True)
    totals = np.where(totals > 0, totals, 1.0)
    bg = background / (background.sum() or 1.0)
    observed = counts / totals
    mixed = (1.0 - smoothing) * observed + smoothing * bg[None, None, :]
    return np.log(mixed / bg[None, None, :])


def _responsibilities(mats: np.ndarray, block: np.ndarray,
                      sharpness: float) -> np.ndarray:
    """(n_peptides, K, n_windows), summing to 1 per peptide."""
    k, n_pep, n_win = mats.shape[0], block.shape[0], block.shape[1]
    if sharpness <= 0.0:
        return np.full((n_pep, k, n_win), 1.0 / (k * n_win))
    flat = _window_scores(mats, block).transpose(1, 0, 2).reshape(n_pep, -1)
    z = sharpness * flat
    z -= z.max(axis=1, keepdims=True)
    np.exp(z, out=z)
    z /= z.sum(axis=1, keepdims=True)
    return z.reshape(n_pep, k, n_win)


def _m_step(resp_by_group, weights, groups, k, background,
            smoothing: float) -> np.ndarray:
    counts = np.zeros((k, CORE, len(AA)))
    for (idxs, block), resp in zip(groups, resp_by_group):
        weighted = resp * weights[idxs][:, None, None]
        for component in range(k):
            flat_w = weighted[:, component, :].reshape(-1)
            for i in range(CORE):
                counts[component, i] += np.bincount(
                    block[:, :, i].reshape(-1), weights=flat_w,
                    minlength=len(AA))
    return _log_odds(counts, background, smoothing)


def _best_scores(mats: np.ndarray, groups, n: int) -> np.ndarray:
    out = np.full(n, -np.inf)
    for idxs, block in groups:
        out[idxs] = _window_scores(mats, block).max(axis=(0, 2))
    return out


def fit(rows: list[tuple[str, float]], k: int, sharpness: float, restarts: int,
        iterations: int, seed: int, smoothing: float = 0.1,
        prior: np.ndarray | None = None,
        prior_weight: float = 1.0) -> tuple[np.ndarray, float]:
    """Learn k core matrices and how much each register is believed.

    `prior` is a (CORE, 20) pan-allele matrix; `prior_weight` is how much of the
    fitted component survives, so 1.0 ignores the prior and 0.0 is the prior
    alone. The mixing happens inside the loop, so registers are assigned under
    the model that will do the scoring.

    Returns (matrices, objective). The objective is the affinity-weighted sum of
    each peptide's best score under the final matrices — the same quantity the
    scoring rule uses — computed on the training rows only. It is what the
    restarts compete on; the test folds take no part in it.
    """
    peptides = [pep for pep, _ in rows]
    weights = np.asarray([y for _, y in rows], dtype=float)
    groups = windows_by_length(peptides)
    if not groups:
        raise ValueError("no peptides long enough to hold a core")
    background = _background(groups)

    def mix(mats):
        if prior is None:
            return mats
        return prior_weight * mats + (1.0 - prior_weight) * prior[None]

    # At sharpness 0 the responsibilities are fixed, so one M-step is the whole
    # fit and the restarts would all agree. Saying so here keeps the limiting
    # case exact rather than approximately reached.
    if sharpness <= 0.0:
        resp = [_responsibilities(np.zeros((k, CORE, len(AA))), block, 0.0)
                for _idxs, block in groups]
        mats = mix(_m_step(resp, weights, groups, k, background, smoothing))
        return mats, float(np.dot(weights, _best_scores(mats, groups, len(peptides))))

    best_mats, best_obj = None, -np.inf
    for restart in range(restarts):
        rng = np.random.default_rng(seed + restart)
        resp = []
        for _idxs, block in groups:
            n_pep, n_win = block.shape[0], block.shape[1]
            draw = np.zeros((n_pep, k, n_win))
            rows_idx = np.arange(n_pep)
            draw[rows_idx, rng.integers(0, k, n_pep),
                 rng.integers(0, n_win, n_pep)] = 1.0
            resp.append(draw)
        mats = mix(_m_step(resp, weights, groups, k, background, smoothing))
        previous = None
        for _ in range(iterations):
            resp = [_responsibilities(mats, block, sharpness)
                    for _idxs, block in groups]
            mats = mix(_m_step(resp, weights, groups, k, background, smoothing))
            if previous is not None and np.allclose(mats, previous, atol=1e-6):
                break
            previous = mats
        objective = float(np.dot(weights, _best_scores(mats, groups, len(peptides))))
        if objective > best_obj:
            best_mats, best_obj = mats, objective
    return best_mats, best_obj


def score(mats: np.ndarray, peptides: list[str]) -> list[float]:
    """Best (component, register) score per peptide, in the order given.

    The scoring rule is held fixed across the whole sweep, so only the fitting
    step changes with sharpness.
    """
    out = _best_scores(mats, windows_by_length(peptides), len(peptides))
    return [float(v) for v in out]


def score_one(mats: np.ndarray, pep: str) -> float:
    return score(mats, [pep])[0]
