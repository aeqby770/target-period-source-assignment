"""Scale-free multi-hypothesis observation operator for ReSPI-HB.

Every statistic here is measured on the supplied observation coordinates and
observation mask.  Nothing interpolates an unobserved coordinate, and no
statistic selects a model by record count, dataset name or record length.

The operator separates three physical hypotheses on a common continuous-time
noise geometry:

* ``M1(P)``      one clock in an independent record,
* ``Mcoh(P)``    one clock shared with the leave-one-out cohort peer,
* ``M2(P|Q)``    one clock P after Frisch-Waugh-Lovell removal of a cohort
                 background clock Q.

Noise.  Adjacent observed samples of a stationary Ornstein-Uhlenbeck process
with correlation time tau satisfy

    rho_k = exp(-dt_k / tau)
    (W_tau x)_1 = x_1
    (W_tau x)_k = (x_k - rho_k x_{k-1}) / sqrt(1 - rho_k^2)

with dt_k the actual gap to the previous observed sample (including gaps that
contain missing samples).  W_tau maps the process to iid unit-variance
innovations; tau = 0 is the exact independent-noise boundary.  A linear trend
is removed after whitening by the exact projection onto the orthogonal
complement of the whitened trend basis, leaving nu = n_observed - 2 residual
degrees of freedom.

Evidence.  For a signal subspace of rank r and partial coefficient of
determination R2, the unknown noise scale is integrated with the Jeffreys
prior and the coefficient scale with the regularized hyper-g/n prior of
Liang et al. (2008), parameterized by v = g / (n + g) ~ Beta(1, a/2 - 1):

    pi(g) = (a - 2) / (2 n) * (1 + g / n)^(-a/2),
    u = g / (1 + g) = n v / (1 + (n - 1) v),
    BF = E_v[ (1 - u)^(r/2) (1 - u R2)^(-nu/2) ].

Here n is the number of whitened observations entering the likelihood and nu
is the residual degrees of freedom.  a = 4 gives v ~ Uniform(0,1).  The
one-dimensional expectation is evaluated by a declared deterministic composite
Gauss-Legendre rule over log-spaced panels of t = 1 - u; it is a numerical
quadrature, not a closed-form exact integral.  Because only R2 enters, every
reported evidence is invariant to any nonzero rescaling of the record.

FWL pair evidence.  With A(Q) = H(Q)^T H(Q) and cross blocks
C(P,Q) = H(P)^T H(Q) on the whitened, trend-free geometry,

    A(P|Q) = A(P) - C(P,Q) A(Q)^+ C(P,Q)^T
    r(P|Q) = rhs(P) - C(P,Q) A(Q)^+ rhs(Q)
    R2(P|Q) = r(P|Q)^T A(P|Q)^+ r(P|Q) / (||y||^2 - rhs(Q)^T A(Q)^+ rhs(Q))

so that adding any vector in span(H(Q)) leaves R2(P|Q) unchanged.  Ranks use
relative eigenvalue truncation; a candidate that is collinear with Q receives
rank zero and exactly zero evidence.

Peer terms.  The coherent peer is the leave-one-out mean of the other cohort
members at the record's observed coordinates, using only coordinates where at
least one peer is observed.  Its weight combines the measured peer/record mean
square ratio with the coordinate coverage.  The incoherent peer spectrum is
the leave-one-out mean of the peers' independent single-clock evidence, which
retains shared frequency support even when peer phases are dispersed.

Half-split coherence.  A candidate P given Q is fitted separately on the two
time halves in the same cosine/sine basis; the reported value is the cosine of
the two coefficient vectors multiplied by a smooth amplitude balance, so it is
a bounded [0,1] consistency diagnostic for non-stationary drift and harmonics.

Alias term.  A fundamental candidate is penalized when a second harmonic at
the same period, or the fundamental at twice the period, is better supported.
The returned value is a non-positive discrepancy in log-Bayes-factor units.
"""

from __future__ import annotations

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import logsumexp
from scipy.signal import hilbert

try:  # scripts insert <root>/software on sys.path; keep package imports working too
    from source_assignment_unified import observations, ou_whiten
except ImportError:  # pragma: no cover - exercised only by package-style imports
    from .source_assignment_unified import observations, ou_whiten

DEFAULT_TAU_GRID = np.asarray([0.0, 2.0, 6.0, 12.0], dtype=np.float64)
HYPERG_A = 4.0
_QUADRATURE_REL = 1e-10
_MIN_POINTS = 8


# ---------------------------------------------------------------------------
# deterministic quadrature for the hyper-g/n Bayes factor
# ---------------------------------------------------------------------------

def _log_panel_rule(decades: float = 9.0, panels_per_decade: int = 12,
                    nodes_per_panel: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Composite Gauss-Legendre rule on t = 1 - u in (0, 1].

    Panels are log-spaced so that a Bayes factor whose prior mass concentrates
    at t ~ 1 - R2 is resolved over nine orders of magnitude.  The rule
    integrates the Lebesgue measure: sum(weights) == 1.
    """
    exponents = np.linspace(-decades, 0.0, int(decades * panels_per_decade) + 1)
    edges = 10.0 ** exponents
    x, wx = leggauss(int(nodes_per_panel))
    nodes = []
    weights = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        half = 0.5 * (hi - lo)
        nodes.append(0.5 * (hi + lo) + half * x)
        weights.append(half * wx)
    return np.concatenate(nodes), np.concatenate(weights)


_QUAD_T, _QUAD_W = _log_panel_rule()
_QUAD_LOGT = np.log(_QUAD_T)


def _hyperg_log_bf_direct(r2, rank, dof, sample_size, prior_a: float = HYPERG_A):
    """Log Bayes factor of a rank-``rank`` subspace inside a rank-0 null.

    ``r2`` is the partial coefficient of determination (array broadcastable
    with ``rank``), ``dof`` the residual degrees of freedom of the null model
    and ``sample_size`` the whitened observation count used by the hyper-g/n
    prior.  Rank zero returns exactly zero.
    """
    r2 = np.asarray(r2, dtype=np.float64)
    rank = np.asarray(rank, dtype=np.float64)
    dof = np.asarray(dof, dtype=np.float64)
    n = np.asarray(sample_size, dtype=np.float64)
    shape = np.broadcast_shapes(r2.shape, rank.shape, dof.shape, n.shape)
    r2 = np.broadcast_to(r2, shape)
    rank = np.broadcast_to(rank, shape)
    dof = np.broadcast_to(dof, shape)
    n = np.broadcast_to(n, shape)
    eps = np.clip(1.0 - np.clip(r2, 0.0, 1.0), 1e-9, 1.0)

    lin = eps[..., None] * (1.0 - _QUAD_T) + _QUAD_T
    log_kernel = (
        0.5 * rank[..., None] * _QUAD_LOGT
        - 0.5 * dof[..., None] * np.log(lin)
        - 2.0 * np.log1p(np.maximum(n[..., None] - 1.0, 1e-12) * _QUAD_T)
        + np.log(n)[..., None]
        + np.log(_QUAD_W)
    )
    value = logsumexp(log_kernel, axis=-1)
    return np.where(rank > 0.0, value, 0.0)


# ---------------------------------------------------------------------------
# cached evaluation of the same hyper-g/n quadrature
# ---------------------------------------------------------------------------

_BF_TABLE_MAX_LOG_EPS = float(np.log(1e9))
_BF_TABLE_POINTS = 8193
_BF_TABLE_GRID = np.linspace(0.0, _BF_TABLE_MAX_LOG_EPS, _BF_TABLE_POINTS)
_BF_TABLE_STEP = float(_BF_TABLE_GRID[1] - _BF_TABLE_GRID[0])
_HYPERG_TABLE_CACHE = {}


def _hyperg_table(n, rank, dof):
    """Tabulate the direct quadrature on s = -log(1 - R2) for one key."""
    key = (float(n), float(rank), float(dof))
    table = _HYPERG_TABLE_CACHE.get(key)
    if table is None:
        eps = np.exp(-_BF_TABLE_GRID)[:, None]
        lin = eps * (1.0 - _QUAD_T[None, :]) + _QUAD_T[None, :]
        log_kernel = (
            0.5 * rank * _QUAD_LOGT[None, :]
            - 0.5 * dof * np.log(lin)
            - 2.0 * np.log1p(max(n - 1.0, 1e-12) * _QUAD_T)[None, :]
            + np.log(n)
            + np.log(_QUAD_W)[None, :]
        )
        value = logsumexp(log_kernel, axis=1)
        weights = np.exp(log_kernel - value[:, None])
        derivative = 0.5 * dof * np.sum(
            weights * (1.0 - _QUAD_T[None, :] / lin), axis=1)
        table = (value, derivative)
        _HYPERG_TABLE_CACHE[key] = table
    return table


def hyperg_log_bf(r2, rank, dof, sample_size, prior_a: float = HYPERG_A):
    """Cached log Bayes factor of the direct 864-node quadrature.

    The tabulation preserves the prior, the rank truncation and the R2 clipping
    of the direct implementation.  Rank zero returns exactly zero.
    """
    r2 = np.asarray(r2, dtype=np.float64)
    rank = np.asarray(rank, dtype=np.float64)
    dof = np.asarray(dof, dtype=np.float64)
    n = np.asarray(sample_size, dtype=np.float64)
    shape = np.broadcast_shapes(r2.shape, rank.shape, dof.shape, n.shape)
    r2 = np.broadcast_to(r2, shape)
    rank = np.broadcast_to(rank, shape)
    dof = np.broadcast_to(dof, shape)
    n = np.broadcast_to(n, shape)
    eps = np.clip(1.0 - np.clip(r2, 0.0, 1.0), 1e-9, 1.0)
    log_eps = -np.log(eps).reshape(-1)
    rank_flat = rank.reshape(-1)
    dof_flat = dof.reshape(-1)
    n_flat = n.reshape(-1)
    active = rank_flat > 0.0
    result = np.zeros(log_eps.shape, dtype=np.float64)
    if np.any(active):
        keys = np.column_stack([n_flat[active], rank_flat[active], dof_flat[active]])
        unique_keys, inverse = np.unique(keys, axis=0, return_inverse=True)
        values = np.empty((len(unique_keys), _BF_TABLE_POINTS), dtype=np.float64)
        derivatives = np.empty_like(values)
        for position, key in enumerate(unique_keys):
            values[position], derivatives[position] = _hyperg_table(
                key[0], key[1], key[2])
        position = log_eps[active] / _BF_TABLE_STEP
        index = np.clip(np.floor(position).astype(np.int64), 0, _BF_TABLE_POINTS - 2)
        weight = position - index
        w2 = weight * weight
        w3 = w2 * weight
        v0 = values[inverse, index]
        v1 = values[inverse, index + 1]
        d0 = derivatives[inverse, index]
        d1 = derivatives[inverse, index + 1]
        result[active] = (
            (2.0 * w3 - 3.0 * w2 + 1.0) * v0
            + (w3 - 2.0 * w2 + weight) * _BF_TABLE_STEP * d0
            + (-2.0 * w3 + 3.0 * w2) * v1
            + (w3 - w2) * _BF_TABLE_STEP * d1
        )
    return result.reshape(shape)


# ---------------------------------------------------------------------------
# batched symmetric pseudo-inverse helpers
# ---------------------------------------------------------------------------

def _sym2_pinv(a, b, c, rel: float = _QUADRATURE_REL):
    """Stable symmetric 2x2 pseudoinverse, including exact zero cross blocks."""
    a, b, c = np.broadcast_arrays(np.asarray(a, dtype=np.float64),
        np.asarray(b, dtype=np.float64), np.asarray(c, dtype=np.float64))
    mean = 0.5 * (a + c)
    rad = np.hypot(0.5 * (a - c), b)
    first, second = mean + rad, mean - rad
    scale = np.maximum(np.maximum(np.abs(first), np.abs(second)), 1e-300)
    keep_first, keep_second = first > rel * scale, second > rel * scale
    angle = 0.5 * np.arctan2(2.0 * b, a - c)
    vx, vy = np.cos(angle), np.sin(angle)
    inv_first = np.divide(1.0, first, out=np.zeros_like(first), where=keep_first)
    inv_second = np.divide(1.0, second, out=np.zeros_like(second), where=keep_second)
    p11 = vx * vx * inv_first + vy * vy * inv_second
    p12 = vx * vy * (inv_first - inv_second)
    p22 = vy * vy * inv_first + vx * vx * inv_second
    rank = keep_first.astype(np.int64) + keep_second.astype(np.int64)
    return p11, p12, p22, rank


def _sym2_quad(p11, p12, p22, x, y):
    return np.maximum(p11 * x * x + 2.0 * p12 * x * y + p22 * y * y, 0.0)


def _dense_psd_pinv_quad(gram, rhs, rel: float = _QUADRATURE_REL):
    """Eigen-truncated PSD pseudo-inverse quadratic form for a batch of grams."""
    value, vector = np.linalg.eigh(0.5 * (gram + np.swapaxes(gram, -1, -2)))
    scale = np.maximum(value.max(axis=-1, keepdims=True), 1e-300)
    keep = value > rel * scale
    inverse = np.where(keep, 1.0 / np.where(keep, value, 1.0), 0.0)
    projected = np.einsum("...ji,...j->...i", vector, rhs)
    quad = np.maximum(np.sum(projected * projected * inverse, axis=-1), 0.0)
    return quad, keep.sum(axis=-1).astype(np.int64)


# ---------------------------------------------------------------------------
# whitened, trend-free geometry on actual observation coordinates
# ---------------------------------------------------------------------------

def _layout_geometry(time, mask_pattern, tau, harmonics):
    """Whiten and detrend one acquisition layout for every candidate period.

    Returns observed coordinates, the whitened trend basis, residualized
    harmonic designs, their Gram blocks and the stacked Gram of all designs.
    """
    observed = np.flatnonzero(mask_pattern)
    count = len(observed)
    actual = time[observed]
    center = actual - actual.mean()
    norm = float(np.linalg.norm(center))
    design_trend = np.column_stack([
        np.ones(count) / np.sqrt(count),
        center / norm if norm > 0.0 else np.zeros(count),
    ])
    full_mask = mask_pattern[None]
    full_trend = np.zeros((len(time), 2), dtype=np.float64)
    full_trend[observed] = design_trend
    whitened_trend = ou_whiten(full_trend[None], time, full_mask,
                               np.asarray([tau], dtype=np.float64))[0][observed]
    trend_gram = whitened_trend.T @ whitened_trend
    tp11, tp12, tp22, _ = _sym2_pinv(trend_gram[0, 0], trend_gram[0, 1], trend_gram[1, 1])
    trend_inverse = np.asarray([[tp11, tp12], [tp12, tp22]])

    periods = np.asarray(harmonics, dtype=np.float64)
    angle = 2.0 * np.pi * actual[:, None] / periods[None, :]
    raw = np.stack([np.cos(angle), np.sin(angle)], axis=-1).reshape(count, 2 * len(periods))
    raw_full = np.zeros((len(time), 2 * len(harmonics)))
    raw_full[observed] = raw
    whitened = ou_whiten(raw_full[None], time, full_mask,
                         np.asarray([tau], dtype=np.float64))[0][observed]
    cross = whitened_trend.T @ whitened
    residual = whitened - whitened_trend @ (trend_inverse @ cross)
    return observed, whitened_trend, trend_inverse, residual


def _design_products(residual):
    """Gram and stacked Gram of residualized harmonic columns.

    ``residual`` has shape (n_observed, 2 * harmonics); the returned Gram is
    (harmonics, 2, 2) and the stacked Gram is (2*harmonics, 2*harmonics).
    """
    n, columns = residual.shape
    harmonics = columns // 2
    # Direct 2x2 blocks of the full (2h x 2h) Gram, indexed by candidate.
    full = residual.T @ residual
    blocks = full.reshape(harmonics, 2, harmonics, 2).transpose(0, 2, 1, 3)
    same = blocks[np.arange(harmonics), np.arange(harmonics)]
    return same, blocks


# ---------------------------------------------------------------------------
# public operator
# ---------------------------------------------------------------------------

def build_hb_observation_bundle(
    frame,
    period,
    tau_grid=None,
    device: str = "cpu",
    record_chunk: int = 64,
):
    """Build the scale-free multi-hypothesis observation bundle.

    Parameters
    ----------
    frame : pandas.DataFrame
        Columns ``trace_id``, ``run``, ``condition``, ``x``, ``signal_y``.
        ``x`` holds actual observation times; missing samples are absent rows
        or NaN values and are never filled by interpolation.
    period : array_like
        Strictly increasing candidate periods in the time unit of ``x``.
    tau_grid : array_like, optional
        Nonnegative OU correlation times in the same unit.  Zero is the exact
        independent-noise boundary.  Default ``[0, 2, 6, 12]``.
    device : str
        Present for interface symmetry; this operator is NumPy-only.
    record_chunk : int
        Record block size for the pairwise evidence tensor.

    Returns
    -------
    dict of ndarray with the Contract v0.4 keys plus observation diagnostics.
    """
    if device not in {"cpu", "cuda"}:
        raise ValueError("device must be 'cpu' or 'cuda'")
    period = np.asarray(period, dtype=np.float64)
    if period.ndim != 1 or len(period) < 3 or not np.all(np.diff(period) > 0.0):
        raise ValueError("period must be a strictly increasing 1-D grid")
    if tau_grid is None:
        tau_grid = DEFAULT_TAU_GRID * np.sqrt(period[0] * period[-1]) / 24.0
    tau_grid = np.unique(np.asarray(tau_grid, dtype=np.float64))
    if np.any(tau_grid < 0.0) or not np.all(np.isfinite(tau_grid)):
        raise ValueError("tau_grid must be finite and nonnegative")

    data = observations(frame,require_peers=False)
    time = np.asarray(data["time"], dtype=np.float64)
    signal = np.asarray(data["signal"], dtype=np.float64)
    mask = np.asarray(data["mask"], dtype=bool)
    count = np.asarray(data["count"], dtype=np.int64)
    run_index = np.asarray(data["run_index"], dtype=np.int64)
    runs = np.asarray(data["runs"], dtype=str)
    membership = np.asarray(data["membership"], dtype=np.float64)
    average = np.asarray(data["average"], dtype=np.float64)
    trace_id = data["metadata"].index.to_numpy(dtype=str)
    groups = len(runs)
    records = len(trace_id)
    candidates = len(period)
    scale = float(np.sqrt(period[0] * period[-1]))
    if np.any(count < _MIN_POINTS):
        raise ValueError("every record needs at least %d observed samples" % _MIN_POINTS)

    patterns, layout = np.unique(mask, axis=0, return_inverse=True)
    layouts = len(patterns)
    dof = count.astype(np.float64) - 2.0
    group_size = membership.sum(axis=1)

    # ---- pass 1: profile tau on independent single-clock evidence ----------
    tau_values = len(tau_grid)
    tau_profile = np.empty((records, tau_values), dtype=np.float64)
    whitened_energy = np.empty((records, tau_values), dtype=np.float64)
    single_by_tau = np.empty((records, tau_values, candidates), dtype=np.float64)
    cache = {}

    def geometry_for(layout_index, tau):
        key = (int(layout_index), float(tau))
        if key not in cache:
            cache[key] = _layout_geometry(time, patterns[layout_index], tau, period)
        return cache[key]

    for tau_number, tau in enumerate(tau_grid):
        for layout_index in range(layouts):
            observed, trend, trend_inverse, residual = geometry_for(layout_index, tau)
            same, blocks = _design_products(residual)
            members = np.flatnonzero(layout == layout_index)
            for start in range(0, len(members), record_chunk):
                block = members[start:start + record_chunk]
                current = signal[block][:, observed]
                whitened = ou_whiten(signal[block], time, mask[block],
                                     np.full(len(block), tau, dtype=np.float64))[:, observed]
                coefficients = whitened - whitened @ trend @ trend_inverse @ trend.T
                energy = np.sum(coefficients * coefficients, axis=1)
                rhs = (coefficients @ residual).reshape(len(block), candidates, 2)
                p11, p12, p22, rank = _sym2_pinv(
                    same[:, 0, 0], same[:, 0, 1], same[:, 1, 1])
                quad = _sym2_quad(p11, p12, p22, rhs[:, :, 0], rhs[:, :, 1])
                r2 = np.divide(quad, np.maximum(energy[:, None], 1e-300))
                r2 = np.clip(r2, 0.0, 1.0)
                single_by_tau[block, tau_number] = hyperg_log_bf(
                    r2, rank[None, :], dof[block, None], count[block, None])
                gaps = np.diff(time[observed])
                logdet_whitening = 0.0 if tau == 0.0 else -0.5 * np.log(-np.expm1(-2.0 * gaps / tau)).sum()
                logdet_trend = np.linalg.slogdet(trend.T @ trend)[1]
                log_null = (logdet_whitening - 0.5 * logdet_trend
                            - 0.5 * dof[block] * np.log(np.maximum(energy, 1e-300)))
                tau_profile[block, tau_number] = (log_null
                    + logsumexp(single_by_tau[block, tau_number], axis=-1) - np.log(candidates))
                whitened_energy[block, tau_number] = energy

    selected_tau = np.argmax(tau_profile, axis=1)
    tau_selected = tau_grid[selected_tau]
    bf_single = single_by_tau[np.arange(records), selected_tau]

    # ---- pass 2: selected-tau geometry and hypothesis statistics -----------
    bf_coherent_peer = np.zeros((records, candidates), dtype=np.float64)
    phase_align = np.zeros((records, candidates), dtype=np.float64)
    peer_weight = np.zeros(records, dtype=np.float64)
    peer_coverage = np.zeros(records, dtype=np.float64)
    bf_fwl_pair = np.zeros((records, candidates, candidates), dtype=np.float64)
    half_split = np.zeros((records, candidates, candidates), dtype=np.float64)
    alias_h2 = np.zeros((records, candidates), dtype=np.float64)
    whitened_ss = np.zeros(records, dtype=np.float64)

    # Leave-one-out peer sums on actual coordinates; absent samples are zero.
    peer_sum = (membership @ signal)
    peer_available = membership @ mask.astype(np.float64)
    cohort_energy = membership @ (whitened_energy / count[:, None])
    peer_geometry_cache = {}

    def select_geometry(record):
        layout_index = int(layout[record])
        tau = float(tau_selected[record])
        observed, trend, trend_inverse, residual = geometry_for(layout_index, tau)
        same, blocks = _design_products(residual)
        return observed, trend, trend_inverse, residual, same, blocks

    # Half-split designs depend only on (layout, tau); cache per pass-2 group.
    half_cache = {}

    def half_products(layout_index, tau):
        key = (int(layout_index), float(tau))
        if key in half_cache:
            return half_cache[key]
        observed, trend, trend_inverse, residual = geometry_for(layout_index, tau)
        actual = time[observed]
        middle = 0.5 * (actual[0] + actual[-1])
        halves = (actual <= middle, actual > middle)
        products = []
        for half in halves:
            if half.sum() < 6:
                products.append(None)
                continue
            design = residual[half]
            design = design - design.mean(axis=0, keepdims=True)
            stacked = design.T @ design
            blocks = stacked.reshape(candidates, 2, candidates, 2).transpose(0, 2, 1, 3)
            same = blocks[np.arange(candidates), np.arange(candidates)]
            products.append((half, design, same, blocks))
        half_cache[key] = (observed, products)
        return half_cache[key]

    for record in range(records):
        layout_index = int(layout[record])
        tau = float(tau_selected[record])
        observed, trend, trend_inverse, residual, same, blocks = select_geometry(record)
        actual = time[observed]
        n = len(observed)
        current = signal[record][observed]
        whitened = ou_whiten(signal[record][None], time, mask[record][None],
                             np.asarray([tau], dtype=np.float64))[0][observed]
        coefficients = whitened - trend @ (trend_inverse @ (trend.T @ whitened))
        energy = float(coefficients @ coefficients)
        whitened_ss[record] = energy
        rhs_single = (residual.T @ coefficients).reshape(candidates, 2)
        p11, p12, p22, rank = _sym2_pinv(same[:, 0, 0], same[:, 0, 1], same[:, 1, 1])
        quad = _sym2_quad(p11, p12, p22, rhs_single[:, 0], rhs_single[:, 1])
        r2_single = np.clip(quad / max(energy, 1e-300), 0.0, 1.0)

        # ---- coherent leave-one-out peer --------------------------------
        group = int(run_index[record])
        peers = int(group_size[group]) - 1
        if peers > 0:
            available_full = peer_available[group] - mask[record].astype(np.float64)
            peer_mask = mask[record] & (available_full > 0.0)
            n_peer = int(peer_mask.sum())
            coverage = n_peer / n
            peer_coverage[record] = coverage
            if n_peer >= _MIN_POINTS:
                gathered = peer_sum[group] - signal[record]
                peer_full = np.divide(gathered, available_full, out=np.zeros(len(time)), where=available_full > 0.0)
                peer_key = (peer_mask.tobytes(), tau)
                if peer_key not in peer_geometry_cache:
                    peer_geometry_cache[peer_key] = _layout_geometry(time, peer_mask, tau, period)
                peer_observed, peer_trend, peer_trend_inverse, peer_residual = peer_geometry_cache[peer_key]
                whitened_peer = ou_whiten(peer_full[None], time, peer_mask[None],
                    np.asarray([tau], dtype=np.float64))[0][peer_observed]
                peer_coeff = whitened_peer - peer_trend @ (peer_trend_inverse @ (peer_trend.T @ whitened_peer))
                peer_ss = float(peer_coeff @ peer_coeff)
                if peer_ss > 0.0:
                    peer_same, _ = _design_products(peer_residual)
                    pp11, pp12, pp22, peer_rank = _sym2_pinv(peer_same[:, 0, 0], peer_same[:, 0, 1], peer_same[:, 1, 1])
                    rhs_peer = (peer_residual.T @ peer_coeff).reshape(candidates, 2)
                    quad_peer = _sym2_quad(pp11, pp12, pp22, rhs_peer[:, 0], rhs_peer[:, 1])
                    r2_peer = np.clip(quad_peer / peer_ss, 0.0, 1.0)
                    bf_coherent_peer[record] = hyperg_log_bf(r2_peer, peer_rank, float(n_peer - 2), float(n_peer))
                    mean_other_energy = (cohort_energy[group, selected_tau[record]]
                        - whitened_energy[record, selected_tau[record]] / count[record]) / peers
                    peer_weight[record] = np.clip((peer_ss / n_peer) / max(mean_other_energy, 1e-300), 0.0, 1.0) * coverage
                    beta_y = np.stack([p11 * rhs_single[:, 0] + p12 * rhs_single[:, 1],
                        p12 * rhs_single[:, 0] + p22 * rhs_single[:, 1]], axis=-1)
                    beta_p = np.stack([pp11 * rhs_peer[:, 0] + pp12 * rhs_peer[:, 1],
                        pp12 * rhs_peer[:, 0] + pp22 * rhs_peer[:, 1]], axis=-1)
                    denominator = np.maximum(np.linalg.norm(beta_y, axis=-1) * np.linalg.norm(beta_p, axis=-1), 1e-300)
                    phase_align[record] = np.clip(np.sum(beta_y * beta_p, axis=-1) / denominator, -1.0, 1.0)

        # ---- Frisch-Waugh-Lovell pair evidence ---------------------------
        inverse_gram = np.stack([p11, p12, p12, p22], axis=-1).reshape(candidates, 2, 2)
        rhs_candidates = rhs_single
        quadratic_single = _sym2_quad(p11, p12, p22, rhs_candidates[:, 0], rhs_candidates[:, 1])
        residual_ss = np.maximum(energy - quadratic_single, max(np.finfo(float).eps * energy, np.finfo(float).tiny))

        cross = blocks  # (P, Q, 2, 2) in the residualized basis
        left = np.einsum("pqij,qjk->pqik", cross, inverse_gram)
        conditional_gram = same[:, None] - np.einsum("pqij,pqkj->pqik", left, cross)
        conditional_rhs = rhs_candidates[:, None, :] - np.einsum("pqij,qj->pqi", left, rhs_candidates)
        a11 = conditional_gram[..., 0, 0]
        a12 = conditional_gram[..., 0, 1]
        a22 = conditional_gram[..., 1, 1]
        c11, c12, c22, conditional_rank = _sym2_pinv(a11, a12, a22)
        conditional_quad = _sym2_quad(c11, c12, c22, conditional_rhs[..., 0], conditional_rhs[..., 1])
        conditional_r2 = np.clip(
            np.divide(conditional_quad, residual_ss[None, :]), 0.0, 1.0)
        _, _, _, background_rank = _sym2_pinv(same[:, 0, 0], same[:, 0, 1], same[:, 1, 1])
        diagonal = np.arange(candidates)
        conditional_rank[diagonal, diagonal] = 0
        conditional_r2[diagonal, diagonal] = 0.0
        conditional_dof = dof[record] - background_rank
        valid = (conditional_dof > 0.0) & (conditional_rank > 0)
        evidence = hyperg_log_bf(conditional_r2, conditional_rank,
                                 np.maximum(conditional_dof, 0.0)[None, :],
                                 float(count[record]))
        bf_fwl_pair[record] = np.where(valid, evidence, 0.0)

        # ---- half-split coherence --------------------------------------
        observed_half, products = half_products(layout_index, tau)
        if all(product is not None for product in products):
            (left_mask, left_design, left_same, left_blocks), \
                (right_mask, right_design, right_same, right_blocks) = products
            beta = []
            good = True
            for half_mask, design, same_h, blocks_h in (
                    (left_mask, left_design, left_same, left_blocks),
                    (right_mask, right_design, right_same, right_blocks)):
                values = coefficients[half_mask]
                values = values - values.mean()
                rhs_h = (design.T @ values).reshape(candidates, 2)
                h11, h12, h22, _ = _sym2_pinv(same_h[:, 0, 0], same_h[:, 0, 1], same_h[:, 1, 1])
                inv_h = np.stack([h11, h12, h12, h22], axis=-1).reshape(candidates, 2, 2)
                cross_h = np.einsum("pqij,qjk->pqik", blocks_h, inv_h)
                gram_h = same_h[:, None] - np.einsum("pqij,pqkj->pqik", cross_h, blocks_h)
                rhs_cond_h = rhs_h[:, None, :] - np.einsum("pqij,qj->pqi", cross_h, rhs_h)
                g11 = gram_h[..., 0, 0]
                g12 = gram_h[..., 0, 1]
                g22 = gram_h[..., 1, 1]
                i11, i12, i22, rank_h = _sym2_pinv(g11, g12, g22)
                bx = i11 * rhs_cond_h[..., 0] + i12 * rhs_cond_h[..., 1]
                by = i12 * rhs_cond_h[..., 0] + i22 * rhs_cond_h[..., 1]
                rank_h[np.arange(candidates), np.arange(candidates)] = 0
                beta.append((bx, by, rank_h))
                if not np.all(np.isfinite(bx)) or not np.all(np.isfinite(by)):
                    good = False
            if good:
                (lx, ly, lr), (rx, ry, rr) = beta
                cross = lx * rx + ly * ry
                nl = np.hypot(lx, ly)
                nr = np.hypot(rx, ry)
                limited = np.minimum(lr, rr) > 0
                cosine = np.divide(cross, np.maximum(nl * nr, 1e-300))
                balance = np.divide(2.0 * np.minimum(nl, nr),
                                    np.maximum(nl + nr, 1e-300))
                half_split[record] = np.where(
                    limited, np.clip(cosine, -1.0, 1.0) * np.clip(balance, 0.0, 1.0), 0.0)

        # ---- harmonic / subharmonic alias discrepancy ------------------
        alias_h2[record] = _alias_discrepancy(
            time, mask[record], signal[record], period, tau,
            dof=float(dof[record]), sample_size=float(count[record]))

    # ---- leave-one-out incoherent peer spectrum ---------------------------
    incoherent = np.zeros((records, candidates), dtype=np.float64)
    if groups > 0:
        run_sum = membership @ bf_single
        with np.errstate(divide="ignore", invalid="ignore"):
            mean_peer = np.divide(
                run_sum[run_index] - bf_single,
                np.maximum(group_size[run_index] - 1.0, 1.0)[:, None],
                out=np.zeros_like(bf_single),
                where=(group_size[run_index] - 1.0)[:, None] > 0.0)
        incoherent = np.where((group_size[run_index] - 1.0)[:, None] > 0.0, mean_peer, 0.0)

    # ---- explicit validity of the coherent peer projection ----------------
    peer_valid = (peer_weight > 0.0) & (phase_align != 0.0).any(axis=1)

    bundle = {
        # Contract v0.4 required fields
        "trace_id": trace_id,
        "run_index": run_index,
        "run_names": runs,
        "membership": membership,
        "average": average,
        "period": period,
        "period_scale": np.asarray(scale),
        "effective_dof": dof,
        "tau_selected": tau_selected,
        "bf_single": bf_single,
        "bf_coherent_peer": bf_coherent_peer,
        "peer_coherence_weight": peer_weight,
        "phase_align": phase_align,
        "bf_fwl_pair": bf_fwl_pair,
        "half_split_coherence": half_split,
        "alias_h2_penalty": alias_h2,
        "incoherent_peer_mean_bf": incoherent,
        # observation diagnostics (not separate statistical claims)
        "time": time,
        "mask": mask,
        "signal": signal,
        "count": count,
        "layout": layout.astype(np.int64),
        "tau_grid": tau_grid,
        "tau_profile": tau_profile,
        "whitened_energy": whitened_energy[np.arange(records), selected_tau],
        "peer_coverage": peer_coverage,
        "peer_valid": peer_valid,
        "alias_definition": np.asarray(
            "negative_softplus_of_h2_and_twice_period_evidence_gains"),
        "evidence_definition": np.asarray(
            "hyperg_n_legendre_log_panel_quadrature_rank_truncated_fwl"),
        "noise_definition": np.asarray("stationary_ou_innovation_whitening_actual_gaps"),
    }
    return augment_harmonic_source_evidence(augment_peer_source_evidence(bundle))


def _alias_discrepancy(time, mask_row, signal_row, period, tau, dof, sample_size):
    """Per-candidate H2 and subharmonic evidence on the same OU/trend geometry."""
    observed, trend, trend_inv, _ = _layout_geometry(time, mask_row, tau, period)
    actual = time[observed]
    whitened_signal = ou_whiten(signal_row[None], time, mask_row[None], np.asarray([tau]))[0][observed]
    values = whitened_signal - trend @ (trend_inv @ (trend.T @ whitened_signal))
    energy = float(values @ values)
    if energy <= 0.0:
        return np.zeros(len(period), dtype=np.float64)

    def evidence(periods, orders):
        periods = np.asarray(periods, dtype=np.float64)
        orders = np.asarray(orders, dtype=np.float64)
        angle = 2.0 * np.pi * actual[:, None, None] * orders[None, None, :] / periods[None, :, None]
        columns = np.stack([np.cos(angle), np.sin(angle)], axis=-1).reshape(len(observed), -1)
        full = np.zeros((len(time), columns.shape[1]), dtype=np.float64)
        full[observed] = columns
        whitened = ou_whiten(full[None], time, mask_row[None], np.asarray([tau]))[0][observed]
        residual = whitened - trend @ (trend_inv @ (trend.T @ whitened))
        design = residual.reshape(len(observed), len(periods), 2 * len(orders))
        gram = np.einsum("nkd,nke->kde", design, design, optimize=True)
        rhs = np.einsum("nkd,n->kd", design, values, optimize=True)
        quad, rank = _dense_psd_pinv_quad(gram, rhs)
        r2 = np.clip(quad / energy, 0.0, 1.0)
        return hyperg_log_bf(r2, rank, dof, sample_size)

    ell_h1 = evidence(period, [1.0])
    ell_h2 = evidence(period, [1.0, 2.0])
    inside = 2.0 * period <= period[-1] * (1.0 + 1e-12)
    gain_double = np.full(len(period), -np.inf, dtype=np.float64)
    if np.any(inside):
        gain_double[inside] = evidence(2.0 * period[inside], [1.0]) - ell_h1[inside]
    return -(np.logaddexp(0.0, ell_h2 - ell_h1) + np.logaddexp(0.0, gain_double))


def augment_peer_source_evidence(bundle):
    """Add No-only measured-peer nuisance evidence without rebuilding the base.

    Peer quadrature is a fitted phase companion, not an interpolated observation.
    Conditional evidence is invariant to nuisance vectors in this fixed span;
    no claim is made that every biological background lies in that span.
    """
    result = dict(bundle)
    time = np.asarray(bundle["time"], dtype=np.float64)
    signal = np.asarray(bundle["signal"], dtype=np.float64)
    mask = np.asarray(bundle["mask"], dtype=bool)
    membership = np.asarray(bundle["membership"], dtype=np.float64)
    run_index = np.asarray(bundle["run_index"], dtype=int)
    period = np.asarray(bundle["period"], dtype=np.float64)
    records, candidates = len(signal), len(period)
    peer_sum = membership @ signal
    peer_count = membership @ mask.astype(np.float64)
    conditional_bf = np.zeros((records, candidates), dtype=np.float64)
    own_peer_ratio = np.zeros_like(conditional_bf)
    r2_own = np.zeros_like(conditional_bf)
    r2_peer = np.zeros_like(conditional_bf)
    geometry = {}
    for record in range(records):
        group = run_index[record]
        available = peer_count[group] - mask[record].astype(np.float64)
        common = mask[record] & (available > 0.0)
        observed = np.flatnonzero(common)
        count = len(observed)
        if count < _MIN_POINTS:
            continue
        tau = float(bundle["tau_selected"][record])
        key = (common.tobytes(), tau)
        if key not in geometry:
            geometry[key] = _layout_geometry(time, common, tau, period)
        _, trend, trend_inverse, harmonic = geometry[key]
        peer = np.divide(peer_sum[group] - signal[record], available,
            out=np.zeros(len(time)), where=available > 0.0)[observed]
        actual = time[observed]
        duration = actual[-1] - actual[0]
        coordinate = (actual - actual[0]) / duration
        centered = coordinate - coordinate.mean()
        raw_trend = np.column_stack([np.ones(count) / np.sqrt(count), centered / np.linalg.norm(centered)])
        peer = peer - raw_trend @ (raw_trend.T @ peer)
        spacing = np.diff(coordinate)
        if np.allclose(spacing, spacing[0], rtol=1e-10, atol=abs(spacing[0]) * 1e-12):
            quadrature = hilbert(peer).imag
        else:
            window = 1.0 + np.median(spacing[spacing > 0.0])
            modes = min(20, (count - 1) // 2, max(1, int(np.ceil(2.0 * window * duration / period.min()))))
            angle = 2.0 * np.pi * coordinate[:, None] * np.arange(1, modes + 1)[None, :] / window
            cosine, sine = np.cos(angle), np.sin(angle)
            fourier = np.column_stack([cosine, sine])
            fourier -= fourier.mean(axis=0, keepdims=True)
            coefficient = np.linalg.solve(fourier.T @ fourier + 1e-10 * count * np.eye(2 * modes), fourier.T @ peer)
            quadrature = sine @ coefficient[:modes] - cosine @ coefficient[modes:]
        raw = np.zeros((len(time), 3), dtype=np.float64)
        raw[observed, 0] = signal[record, observed]
        raw[observed, 1] = peer
        raw[observed, 2] = quadrature
        whitened = ou_whiten(raw[None], time, common[None], np.asarray([tau]))[0, observed]
        residual = whitened - trend @ (trend_inverse @ (trend.T @ whitened))
        own, nuisance = residual[:, 0], residual[:, 1:]
        own_energy = float(own @ own)
        peer_energy = float(nuisance[:, 0] @ nuisance[:, 0])
        if own_energy <= 0.0 or peer_energy <= 0.0:
            continue
        same, _ = _design_products(harmonic)
        h11, h12, h22, _ = _sym2_pinv(same[:, 0, 0], same[:, 0, 1], same[:, 1, 1])
        rhs_own = (harmonic.T @ own).reshape(candidates, 2)
        rhs_peer = (harmonic.T @ nuisance[:, 0]).reshape(candidates, 2)
        own_r2 = np.clip(_sym2_quad(h11, h12, h22, rhs_own[:, 0], rhs_own[:, 1]) / own_energy, 0.0, 1.0)
        peer_r2 = np.clip(_sym2_quad(h11, h12, h22, rhs_peer[:, 0], rhs_peer[:, 1]) / peer_energy, 0.0, 1.0)
        coverage = count / float(mask[record].sum())
        r2_own[record], r2_peer[record] = own_r2, peer_r2
        own_peer_ratio[record] = np.log((own_r2 + 1e-6) / (peer_r2 + 1e-6)) * coverage
        gram = nuisance.T @ nuisance
        n11, n12, n22, nuisance_rank = _sym2_pinv(gram[0, 0], gram[0, 1], gram[1, 1])
        inverse = np.asarray([[n11, n12], [n12, n22]])
        foreground = own - nuisance @ (inverse @ (nuisance.T @ own))
        conditional_h = harmonic - nuisance @ (inverse @ (nuisance.T @ harmonic))
        design = conditional_h.reshape(count, candidates, 2)
        conditional_gram = np.einsum("nki,nkj->kij", design, design, optimize=True)
        conditional_rhs = np.einsum("nki,n->ki", design, foreground, optimize=True)
        c11, c12, c22, rank = _sym2_pinv(conditional_gram[:, 0, 0], conditional_gram[:, 0, 1], conditional_gram[:, 1, 1])
        energy = float(foreground @ foreground)
        retained = np.trace(conditional_gram, axis1=1, axis2=2) > _QUADRATURE_REL * np.trace(same, axis1=1, axis2=2)
        rank = np.where(retained, rank, 0)
        r2 = np.clip(_sym2_quad(c11, c12, c22, conditional_rhs[:, 0], conditional_rhs[:, 1]) / max(energy, 1e-300), 0.0, 1.0)
        conditional_bf[record] = hyperg_log_bf(r2, rank, float(count - 2 - nuisance_rank), float(count)) * coverage
    result.update({"bf_own_perp_peer": conditional_bf, "own_peer_log_ratio": own_peer_ratio,
        "r2_single": r2_own, "r2_peer": r2_peer,
        "peer_evidence_definition": np.asarray("observed_LOO_peer_quadrature_FWL_shared_OU_geometry"),
        "evidence_definition": np.asarray("hyperg_n_legendre_log_panel_quadrature_rank_truncated_fwl")})
    return result


def _psd_inverse_and_rank(gram, rel=_QUADRATURE_REL):
    value, vector = np.linalg.eigh(0.5 * (gram + np.swapaxes(gram, -1, -2)))
    maximum = np.maximum(np.max(np.abs(value), axis=-1, keepdims=True), 1e-300)
    keep = value > rel * maximum
    inverse_value = np.divide(1.0, value, out=np.zeros_like(value), where=keep)
    inverse = (vector * inverse_value[..., None, :]) @ np.swapaxes(vector, -1, -2)
    return inverse, keep.sum(axis=-1).astype(np.int64)


def augment_harmonic_source_evidence(bundle):
    """Single/two-source H1+H2 g/n evidence against one shared noise null.

    The joint coefficient prior is a g-prior on the full joint design space.
    Its noise scale is integrated once.  The result is not the sum of two
    conditional Bayes factors with incompatible nuisance priors.  Source labels
    are not inferred by this symmetric evidence; reference-trained role scores
    assign the two candidate periods to foreground and background downstream.
    """
    result = dict(bundle)
    period = np.asarray(bundle["period"], dtype=np.float64)
    time = np.asarray(bundle["time"], dtype=np.float64)
    mask = np.asarray(bundle["mask"], dtype=bool)
    signal = np.asarray(bundle["signal"], dtype=np.float64)
    records, candidates = len(signal), len(period)
    single = np.zeros((records, candidates), dtype=np.float64)
    joint = np.zeros((records, candidates, candidates), dtype=np.float64)
    cache = {}
    harmonic_periods = np.column_stack([period, period / 2.0]).reshape(-1)
    for record in range(records):
        tau = float(bundle["tau_selected"][record])
        key = (mask[record].tobytes(), tau)
        if key not in cache:
            observed, trend, trend_inverse, residual = _layout_geometry(time, mask[record], tau, harmonic_periods)
            design = residual.reshape(len(observed), candidates, 4)
            gram = np.einsum("npi,npj->pij", design, design, optimize=True)
            inverse, rank = _psd_inverse_and_rank(gram)
            cross = np.einsum("npi,nqj->pqij", design, design, optimize=True)
            fg_gram = np.broadcast_to(gram[:, None], (candidates, candidates, 4, 4))
            bg_gram = np.broadcast_to(gram[None, :], (candidates, candidates, 4, 4))
            top = np.concatenate([fg_gram, cross], axis=-1)
            bottom = np.concatenate([np.swapaxes(cross, -1, -2), bg_gram], axis=-1)
            full_gram = np.concatenate([top, bottom], axis=-2)
            joint_inverse, joint_rank = _psd_inverse_and_rank(full_gram)
            assert np.array_equal(joint_rank, joint_rank.T)
            cache[key] = (observed, trend, trend_inverse, residual, inverse, rank, joint_inverse, joint_rank)
        observed, trend, trend_inverse, residual, inverse, rank, joint_inverse, joint_rank = cache[key]
        whitened = ou_whiten(signal[record][None], time, mask[record][None], np.asarray([tau]))[0, observed]
        values = whitened - trend @ (trend_inverse @ (trend.T @ whitened))
        energy = float(values @ values)
        rhs = (residual.T @ values).reshape(candidates, 4)
        explained = np.einsum("pi,pij,pj->p", rhs, inverse, rhs, optimize=True)
        r2 = np.clip(explained / max(energy, 1e-300), 0.0, 1.0)
        count = len(observed)
        single[record] = hyperg_log_bf(r2, rank, float(count - 2), float(count))
        fg_rhs = np.broadcast_to(rhs[:, None], (candidates, candidates, 4))
        bg_rhs = np.broadcast_to(rhs[None, :], (candidates, candidates, 4))
        pair_rhs = np.concatenate([fg_rhs, bg_rhs], axis=-1)
        pair_explained = np.einsum("pqi,pqij,pqj->pq", pair_rhs, joint_inverse, pair_rhs, optimize=True)
        pair_explained = 0.5 * (pair_explained + pair_explained.T)
        pair_r2 = np.clip(pair_explained / max(energy, 1e-300), 0.0, 1.0)
        diagonal = np.arange(candidates)
        pair_r2[diagonal, diagonal] = r2
        ranks = joint_rank.copy()
        ranks[diagonal, diagonal] = rank
        joint[record] = hyperg_log_bf(pair_r2, ranks, float(count - 2), float(count))
    result.update({"bf_single_h2": single, "bf_joint_h2_pair": joint,
        "harmonic_evidence_definition": np.asarray("H1_H2_single_and_joint_shared_trend_noise_null_one_g_prior")})
    return result


# ---------------------------------------------------------------------------
# deterministic property self-check (no stochastic sampling, no performance claim)
# ---------------------------------------------------------------------------

def _check_frame(frame, period, tau_grid=None):
    bundle = build_hb_observation_bundle(frame, period, tau_grid=tau_grid)
    report = {"records": int(len(bundle["trace_id"])),
              "candidates": int(len(period)),
              "runs": int(len(bundle["run_names"]))}
    report["shape_checks"] = {
        "bf_single": list(bundle["bf_single"].shape),
        "bf_fwl_pair": list(bundle["bf_fwl_pair"].shape),
        "half_split_coherence": list(bundle["half_split_coherence"].shape),
        "alias_h2_penalty": list(bundle["alias_h2_penalty"].shape),
    }
    report["finite"] = bool(all(np.isfinite(bundle[key]).all() for key in [
        "bf_single", "bf_coherent_peer", "phase_align", "bf_fwl_pair",
        "half_split_coherence", "alias_h2_penalty", "incoherent_peer_mean_bf",
        "tau_selected", "effective_dof"]))
    report["ranges"] = {
        "phase_align": [float(bundle["phase_align"].min()), float(bundle["phase_align"].max())],
        "half_split_coherence": [float(bundle["half_split_coherence"].min()),
                                 float(bundle["half_split_coherence"].max())],
        "alias_h2_penalty": [float(bundle["alias_h2_penalty"].min()),
                             float(bundle["alias_h2_penalty"].max())],
        "peer_coherence_weight": [float(bundle["peer_coherence_weight"].min()),
                                  float(bundle["peer_coherence_weight"].max())],
    }
    return bundle, report


if __name__ == "__main__":  # pragma: no cover - explicit manual entry
    import argparse
    import pandas as pd

    parser = argparse.ArgumentParser(description="Build and check the HB observation bundle")
    parser.add_argument("--input", required=True)
    parser.add_argument("--period-min", type=float, default=12.0)
    parser.add_argument("--period-max", type=float, default=48.0)
    parser.add_argument("--candidates", type=int, default=73)
    args = parser.parse_args()
    grid = np.linspace(args.period_min, args.period_max, args.candidates)
    table = pd.read_parquet(args.input)
    _, report = _check_frame(table, grid)
    import json
    print(json.dumps(report, indent=2))


# ---------------------------------------------------------------------------
# Reference-preserving source channel on the selected OU measurement geometry
# ---------------------------------------------------------------------------

def build_source_filter_ou_statistics(bundle,unpaired_own=False):
    """Collect No-only source moments without rebuilding any pair evidence."""
    time = np.asarray(bundle["time"], dtype=np.float64)
    signal = np.asarray(bundle["signal"], dtype=np.float64)
    mask = np.asarray(bundle["mask"], dtype=bool)
    period = np.asarray(bundle["period"], dtype=np.float64)
    member = np.asarray(bundle["membership"], dtype=np.float64)
    run_index = np.asarray(bundle["run_index"], dtype=int)
    tau = np.asarray(bundle["tau_selected"], dtype=np.float64)
    n_record, n_time = signal.shape
    n_period = len(period)
    peer_sum = member @ signal
    peer_count = member @ mask.astype(np.float64)
    raw_basis = np.zeros((n_record, n_time, 3), dtype=np.float64)
    residual_basis = np.zeros_like(raw_basis)
    common_mask = np.zeros_like(mask)
    covariance = np.zeros((n_record, 3, 3), dtype=np.float64)
    nuisance_coefficient = np.zeros((n_record, 2), dtype=np.float64)
    rhs_h1 = np.zeros((n_record, n_period, 2, 3), dtype=np.float64)
    rhs_h2 = np.zeros((n_record, n_period, 4, 3), dtype=np.float64)
    geometry_index = np.full(n_record, -1, dtype=np.int64)
    count = np.zeros(n_record, dtype=np.int64)
    geometry = {}
    geometry_records = []
    harmonic_period = np.column_stack([period, period / 2.0]).reshape(-1)
    for record in range(n_record):
        group = run_index[record]
        available = peer_count[group] - mask[record].astype(np.float64)
        common = mask[record] if unpaired_own else mask[record] & (available > 0.0)
        observed = np.flatnonzero(common)
        if len(observed) < _MIN_POINTS:
            continue
        key = (common.tobytes(), float(tau[record]))
        if key not in geometry:
            _, trend, trend_inverse, residual = _layout_geometry(
                time, common, float(tau[record]), harmonic_period)
            h2 = residual.reshape(len(observed), n_period, 4)
            h1 = h2[:, :, :2]
            gram_h1 = np.einsum("tpi,tpj->pij", h1, h1, optimize=True)
            gram_h2 = np.einsum("tpi,tpj->pij", h2, h2, optimize=True)
            inverse_h1, rank_h1 = _psd_inverse_and_rank(gram_h1)
            inverse_h2, rank_h2 = _psd_inverse_and_rank(gram_h2)
            code = len(geometry_records)
            geometry[key] = (code, trend, trend_inverse, h1, h2)
            geometry_records.append((common, float(tau[record]), inverse_h1,
                                     rank_h1, inverse_h2, rank_h2))
        code, trend, trend_inverse, h1, h2 = geometry[key]
        peer = np.divide(peer_sum[group] - signal[record], available,
                         out=np.zeros(n_time), where=available > 0.0)[observed]
        actual = time[observed]
        duration = actual[-1] - actual[0]
        coordinate = (actual - actual[0]) / duration
        centered = coordinate - coordinate.mean()
        raw_trend = np.column_stack([np.ones(len(observed)) / np.sqrt(len(observed)),
                                    centered / np.linalg.norm(centered)])
        peer = peer - raw_trend @ (raw_trend.T @ peer)
        spacing = np.diff(coordinate)
        if np.allclose(spacing, spacing[0], rtol=1e-10, atol=abs(spacing[0]) * 1e-12):
            quadrature = hilbert(peer).imag
        else:
            window = 1.0 + np.median(spacing[spacing > 0.0])
            modes = min(20, (len(observed) - 1) // 2,
                        max(1, int(np.ceil(2.0 * window * duration / period.min()))))
            angle = (2.0 * np.pi * coordinate[:, None]
                     * np.arange(1, modes + 1)[None] / window)
            cosine, sine = np.cos(angle), np.sin(angle)
            fourier = np.column_stack([cosine, sine])
            fourier -= fourier.mean(axis=0, keepdims=True)
            coefficient = np.linalg.solve(
                fourier.T @ fourier + 1e-10 * len(observed) * np.eye(2 * modes),
                fourier.T @ peer)
            quadrature = sine @ coefficient[:modes] - cosine @ coefficient[modes:]
        raw = np.zeros((n_time, 3), dtype=np.float64)
        raw[observed, 0] = signal[record, observed]
        raw[observed, 1] = peer
        raw[observed, 2] = quadrature
        white = ou_whiten(raw[None], time, common[None],
                          np.asarray([tau[record]]))[0, observed]
        residual = white - trend @ (trend_inverse @ (trend.T @ white))
        gram = residual.T @ residual
        p11, p12, p22, _ = _sym2_pinv(gram[1, 1], gram[1, 2], gram[2, 2])
        inverse_nuisance = np.asarray([[p11, p12], [p12, p22]])
        raw_basis[record] = raw
        residual_basis[record, observed] = residual
        common_mask[record] = common
        covariance[record] = gram
        nuisance_coefficient[record] = inverse_nuisance @ gram[1:, 0]
        rhs_h1[record] = np.einsum("tpi,ta->pia", h1, residual, optimize=True)
        rhs_h2[record] = np.einsum("tpi,ta->pia", h2, residual, optimize=True)
        geometry_index[record] = code
        count[record] = len(observed)
    if not geometry_records:
        raise ValueError("No shared observed peer coordinates support a source channel")
    return {
        "source_filter_schema": np.asarray("respi_ou_source_moments_v1"),
        "time": time, "period": period,
        "trace_id": np.asarray(bundle["trace_id"]).astype(str),
        "run_index": run_index, "run_names": np.asarray(bundle["run_names"]).astype(str),
        "source_raw_basis": raw_basis, "source_residual_basis": residual_basis,
        "source_common_mask": common_mask,
        "source_covariance": covariance,
        "source_nuisance_coefficient": nuisance_coefficient,
        "source_quality": np.asarray(bundle["peer_coherence_weight"], dtype=np.float64),
        "source_rhs_h1": rhs_h1, "source_rhs_h2": rhs_h2,
        "source_geometry_index": geometry_index,
        "source_geometry_mask": np.stack([g[0] for g in geometry_records]),
        "source_geometry_tau": np.asarray([g[1] for g in geometry_records]),
        "source_inverse_h1": np.stack([g[2] for g in geometry_records]),
        "source_rank_h1": np.stack([g[3] for g in geometry_records]),
        "source_inverse_h2": np.stack([g[4] for g in geometry_records]),
        "source_rank_h2": np.stack([g[5] for g in geometry_records]),
        "source_tau": tau, "source_count": count,
        "source_dof": np.maximum(count.astype(float) - 2.0, 0.0),
        "source_coverage": count / np.maximum(mask.sum(axis=1), 1),
        "source_available": geometry_index >= 0,
        "source_metric": np.asarray("No_selected_OU_shared_observed_peer_coordinates"),
    }


def source_filter_ou_reference_statistics(statistics, reference_signal, reference_index,
                                           reference_mask=None):
    """Measure only the supplied paired training references on the No metric.

    The caller gathers permitted source rows before this call. Waveform
    likelihoods are measurement scores, not author-supplied period labels.
    Missing reference coordinates restrict the joint metric; they are not zeros.
    """
    values = np.asarray(reference_signal, dtype=np.float64)
    index = np.asarray(reference_index, dtype=np.int64)
    time = np.asarray(statistics["time"], dtype=np.float64)
    period = np.asarray(statistics["period"], dtype=np.float64)
    if values.shape != (len(index), len(time)):
        raise ValueError("Reference rows must be aligned to the No time axis")
    finite = np.isfinite(values)
    if reference_mask is not None:
        finite = finite & np.asarray(reference_mask, dtype=bool)
    n_reference, n_period = len(index), len(period)
    covariance = np.zeros((n_reference, 3, 3), dtype=np.float64)
    cross = np.zeros((n_reference, 3), dtype=np.float64)
    energy = np.zeros(n_reference, dtype=np.float64)
    count = np.zeros(n_reference, dtype=np.int64)
    available = np.zeros(n_reference, dtype=bool)
    log_h1 = np.zeros((n_reference, n_period), dtype=np.float64)
    log_h2 = np.zeros_like(log_h1)
    geometry = {}
    harmonic_period = np.column_stack([period, period / 2.0]).reshape(-1)
    for row, record in enumerate(index):
        common = np.asarray(statistics["source_common_mask"][record]) & finite[row]
        observed = np.flatnonzero(common)
        if len(observed) < _MIN_POINTS:
            continue
        tau = float(statistics["source_tau"][record])
        key = (common.tobytes(), tau)
        if key not in geometry:
            _, trend, trend_inverse, residual = _layout_geometry(
                time, common, tau, harmonic_period)
            h2 = residual.reshape(len(observed), n_period, 4)
            h1 = h2[:, :, :2]
            inverse_h1, rank_h1 = _psd_inverse_and_rank(
                np.einsum("tpi,tpj->pij", h1, h1, optimize=True))
            inverse_h2, rank_h2 = _psd_inverse_and_rank(
                np.einsum("tpi,tpj->pij", h2, h2, optimize=True))
            geometry[key] = (trend, trend_inverse, h1, h2,
                             inverse_h1, rank_h1, inverse_h2, rank_h2)
        trend, trend_inverse, h1, h2, inv1, rank1, inv2, rank2 = geometry[key]
        raw = np.column_stack([statistics["source_raw_basis"][record],
                               np.where(finite[row], values[row], 0.0)])
        white = ou_whiten(raw[None], time, common[None], np.asarray([tau]))[0, observed]
        residual = white - trend @ (trend_inverse @ (trend.T @ white))
        basis, reference = residual[:, :3], residual[:, 3]
        covariance[row] = basis.T @ basis
        cross[row] = basis.T @ reference
        energy[row] = float(reference @ reference)
        count[row] = len(observed)
        available[row] = True
        if energy[row] > 1e-300:
            rhs1 = np.einsum("tpi,t->pi", h1, reference, optimize=True)
            rhs2 = np.einsum("tpi,t->pi", h2, reference, optimize=True)
            r2_h1 = np.einsum("pi,pij,pj->p", rhs1, inv1, rhs1, optimize=True) / energy[row]
            r2_h2 = np.einsum("pi,pij,pj->p", rhs2, inv2, rhs2, optimize=True) / energy[row]
            log_h1[row] = hyperg_log_bf(np.clip(r2_h1, 0.0, 1.0), rank1,
                                      float(count[row] - 2), float(count[row]))
            log_h2[row] = hyperg_log_bf(np.clip(r2_h2, 0.0, 1.0), rank2,
                                      float(count[row] - 2), float(count[row]))
    # Null/H1/H2 measurement-model averaging retains an uninformative waveform.
    log_likelihood = np.logaddexp(np.logaddexp(np.zeros_like(log_h1), log_h1),
                                 log_h2) - np.log(3.0)
    return {
        "reference_index": index, "reference_covariance": covariance,
        "reference_cross": cross, "reference_energy": energy,
        "reference_count": count, "reference_available": available,
        "reference_informative": available & (energy > 1e-300),
        "reference_log_likelihood": log_likelihood,
        "reference_log_likelihood_h1": log_h1,
        "reference_log_likelihood_h2": log_h2,
        "reference_metric": np.asarray("No_selected_OU_paired_observed_coordinates"),
    }


def fit_source_filter_ou(statistics, reference_statistics, reference_source_id,
                         independent_unit, maxiter=900):
    """Fit four preservation coefficients using only supplied source waveforms."""
    from scipy.optimize import minimize
    informative = np.asarray(reference_statistics["reference_informative"], dtype=bool)
    informative = informative & (np.trace(reference_statistics["reference_covariance"],
                                          axis1=1, axis2=2) > 1e-300)
    active = np.flatnonzero(informative)
    if len(active) == 0:
        raise ValueError("No informative permitted waveforms calibrate a source filter")
    index = np.asarray(reference_statistics["reference_index"], dtype=int)[active]
    source = np.asarray(reference_source_id).astype(str)[index]
    unit = np.asarray(independent_unit).astype(str)[index]
    source_keys, source_code = np.unique(np.column_stack([unit, source]), axis=0,
                                         return_inverse=True)
    _, source_unit = np.unique(source_keys[:, 0], return_inverse=True)
    per_unit = np.bincount(source_unit)
    per_source = np.bincount(source_code)
    weight = (1.0 / (len(per_unit) * per_unit[source_unit[source_code]])
              / per_source[source_code])
    n_source = len(source_keys)
    gram = np.asarray(reference_statistics["reference_covariance"], dtype=float)[active]
    cross = np.asarray(reference_statistics["reference_cross"], dtype=float)[active]
    reference_energy = np.asarray(reference_statistics["reference_energy"], dtype=float)[active]
    scale = np.maximum(np.trace(gram, axis1=1, axis2=2), 1e-300)
    gram = gram / scale[:, None, None]
    cross = cross / (np.sqrt(scale) * np.sqrt(reference_energy))[:, None]
    quality = np.column_stack([np.ones(len(index)), statistics["source_quality"][index]])
    nuisance = np.asarray(statistics["source_nuisance_coefficient"])[index]
    initial = (np.linalg.pinv(quality.T @ (weight[:, None] * quality))
               @ (quality.T @ (weight[:, None] * nuisance)))

    def objective(parameter, readout=False):
        delta = np.asarray(parameter).reshape(2, 2)
        mixing = np.column_stack([np.ones(len(index)), -nuisance + quality @ delta])
        product = np.einsum("nij,nj->ni", gram, mixing, optimize=True)
        energy = np.maximum(np.einsum("ni,ni->n", mixing, product, optimize=True), 1e-300)
        matched = np.einsum("ni,ni->n", mixing, cross, optimize=True)
        raw_r2 = matched * matched / energy
        r2 = np.clip(raw_r2, 0.0, 1.0)
        if readout:
            return r2
        derivative = (2.0 * matched[:, None] * cross / energy[:, None]
                      - 2.0 * raw_r2[:, None] * product / energy[:, None])
        derivative *= ((raw_r2 > 0.0) & (raw_r2 < 1.0))[:, None]
        gradient = -(quality.T @ (weight[:, None] * derivative[:, 1:])) + delta / n_source
        loss = float(weight @ (1.0 - r2) + 0.5 * np.sum(delta * delta) / n_source)
        return loss, gradient.reshape(-1)

    fitted = minimize(objective, initial.reshape(-1), jac=True, method="L-BFGS-B",
                      options={"maxiter": int(maxiter), "ftol": 1e-11, "gtol": 1e-7})
    return {
        "source_filter_delta": fitted.x.reshape(2, 2),
        "success": np.asarray(fitted.success),
        "optimizer_message": np.asarray(str(fitted.message)),
        "optimization_iterations": np.asarray(fitted.nit),
        "gradient_norm": np.asarray(np.linalg.norm(fitted.jac)),
        "training_source_r2": np.asarray(weight @ objective(fitted.x, True)),
        "training_projected_r2": np.asarray(weight @ objective(np.zeros(4), True)),
        "reference_row_count": np.asarray(len(index)),
        "independent_source_count": np.asarray(n_source),
        "effective_training_units": np.asarray(len(per_unit)),
        "reference_index": index, "reference_weight": weight,
    }


def apply_source_filter_ou(statistics, delta, record_chunk=512):
    """Apply a fitted source operator using No moments alone.

    The hyper-g scores describe the transformed observed record. Their role
    downstream is an empirical source channel, not an exact joint likelihood
    for the data-adaptive filtering operation.
    """
    delta = np.asarray(delta, dtype=np.float64).reshape(2, 2)
    n_record = len(statistics["trace_id"])
    period = np.asarray(statistics["period"], dtype=np.float64)
    quality = np.column_stack([np.ones(n_record), statistics["source_quality"]])
    cancel = -statistics["source_nuisance_coefficient"] + quality @ delta
    mixing = np.column_stack([np.ones(n_record), cancel])
    filtered = np.einsum("nta,na->nt", statistics["source_residual_basis"], mixing, optimize=True)
    energy = np.einsum("nt,nt->n", filtered, filtered, optimize=True)
    roundoff_energy = (64.0 * np.finfo(np.float64).eps ** 2
                       * np.einsum("na,naa->n", mixing * mixing,
                                   statistics["source_covariance"], optimize=True))
    score_available = np.asarray(statistics["source_available"]) & (energy > roundoff_energy)
    log_h1 = np.zeros((n_record, len(period)), dtype=np.float64)
    log_h2 = np.zeros_like(log_h1)
    valid = np.flatnonzero(score_available)
    for start in range(0, len(valid), int(record_chunk)):
        index = valid[start:start + int(record_chunk)]
        code = statistics["source_geometry_index"][index]
        rhs1 = np.einsum("npia,na->npi", statistics["source_rhs_h1"][index],
                         mixing[index], optimize=True)
        rhs2 = np.einsum("npia,na->npi", statistics["source_rhs_h2"][index],
                         mixing[index], optimize=True)
        explained1 = np.einsum("npi,npij,npj->np", rhs1,
                               statistics["source_inverse_h1"][code], rhs1, optimize=True)
        explained2 = np.einsum("npi,npij,npj->np", rhs2,
                               statistics["source_inverse_h2"][code], rhs2, optimize=True)
        r2_h1 = np.clip(explained1 / np.maximum(energy[index, None], 1e-300), 0.0, 1.0)
        r2_h2 = np.clip(explained2 / np.maximum(energy[index, None], 1e-300), 0.0, 1.0)
        log_h1[index] = hyperg_log_bf(r2_h1, statistics["source_rank_h1"][code],
                                     statistics["source_dof"][index, None],
                                     statistics["source_count"][index, None])
        log_h2[index] = hyperg_log_bf(r2_h2, statistics["source_rank_h2"][code],
                                     statistics["source_dof"][index, None],
                                     statistics["source_count"][index, None])
    channel = np.logaddexp(log_h1, log_h2) - np.log(2.0)
    channel[~score_available] = 0.0
    return {
        "bf_source_filter": channel, "bf_source_filter_h1": log_h1,
        "bf_source_filter_h2": log_h2, "source_filter_mixing": mixing,
        "source_filter_energy": energy,
        "source_filter_available": score_available,
        "source_filter_score_definition": np.asarray(
            "empirical_reference_preserving_H1_H2_model_average_shared_OU_coordinates"),
    }


def source_period_reference_evidence(reference_signal, reference_mask, time, period,
                                     tau_grid=None, record_chunk=128):
    """Period evidence measured on a reference source, independently of its mixes.

    OU correlation time and null/H1/H2 measurement models are marginalized on
    the source's own observed coordinates. No mixture-selected noise estimate,
    peer, scalar period label or learned model posterior enters this operator.
    """
    signal = np.asarray(reference_signal, dtype=np.float64)
    mask = np.asarray(reference_mask, dtype=bool) & np.isfinite(signal)
    time = np.asarray(time, dtype=np.float64)
    period = np.asarray(period, dtype=np.float64)
    if signal.shape != mask.shape or signal.shape[1] != len(time):
        raise ValueError("Reference signals, masks and actual coordinates disagree")
    count = mask.sum(axis=1)
    if np.any(count < _MIN_POINTS):
        raise ValueError("Every reference waveform needs at least eight observed coordinates")
    if tau_grid is None:
        tau_grid = DEFAULT_TAU_GRID * np.sqrt(period[0] * period[-1]) / 24.0
    tau_grid = np.asarray(tau_grid, dtype=np.float64)
    n_record, n_period = len(signal), len(period)
    patterns, layout = np.unique(mask, axis=0, return_inverse=True)
    log_spectrum = np.empty((n_record, len(tau_grid), n_period), dtype=np.float64)
    log_models = np.empty((n_record, len(tau_grid), 3), dtype=np.float64)
    harmonic_period = np.column_stack([period, period / 2.0]).reshape(-1)
    for tau_index, tau in enumerate(tau_grid):
        for layout_index, pattern in enumerate(patterns):
            observed, trend, trend_inverse, residual = _layout_geometry(
                time, pattern, float(tau), harmonic_period)
            h2 = residual.reshape(len(observed), n_period, 4)
            h1 = h2[:, :, :2]
            inv1, rank1 = _psd_inverse_and_rank(
                np.einsum("tpi,tpj->pij", h1, h1, optimize=True))
            inv2, rank2 = _psd_inverse_and_rank(
                np.einsum("tpi,tpj->pij", h2, h2, optimize=True))
            gaps = np.diff(time[observed])
            logdet_white = 0.0 if tau == 0.0 else -0.5 * np.log(-np.expm1(-2.0 * gaps / tau)).sum()
            logdet_trend = np.linalg.slogdet(trend.T @ trend)[1]
            rows = np.flatnonzero(layout == layout_index)
            for start in range(0, len(rows), int(record_chunk)):
                index = rows[start:start + int(record_chunk)]
                values = np.where(mask[index], signal[index], 0.0)
                white = ou_whiten(values, time, mask[index],
                                 np.full(len(index), tau))[:, observed]
                z = white - white @ trend @ trend_inverse @ trend.T
                energy = np.einsum("nt,nt->n", z, z, optimize=True)
                dof = count[index].astype(float) - 2.0
                null = logdet_white - 0.5 * logdet_trend - 0.5 * dof * np.log(np.maximum(energy, 1e-300))
                rhs1 = np.einsum("nt,tpi->npi", z, h1, optimize=True)
                rhs2 = np.einsum("nt,tpi->npi", z, h2, optimize=True)
                r21 = np.einsum("npi,pij,npj->np", rhs1, inv1, rhs1, optimize=True) / np.maximum(energy[:, None], 1e-300)
                r22 = np.einsum("npi,pij,npj->np", rhs2, inv2, rhs2, optimize=True) / np.maximum(energy[:, None], 1e-300)
                bf1 = hyperg_log_bf(np.clip(r21, 0.0, 1.0), rank1[None], dof[:, None], count[index, None])
                bf2 = hyperg_log_bf(np.clip(r22, 0.0, 1.0), rank2[None], dof[:, None], count[index, None])
                log_spectrum[index, tau_index] = null[:, None] + np.logaddexp(np.logaddexp(0.0, bf1), bf2) - np.log(3.0)
                log_models[index, tau_index, 0] = null
                log_models[index, tau_index, 1] = null + logsumexp(bf1, axis=1) - np.log(n_period)
                log_models[index, tau_index, 2] = null + logsumexp(bf2, axis=1) - np.log(n_period)
    evidence = logsumexp(log_spectrum, axis=1) - np.log(len(tau_grid))
    log_probability = evidence - logsumexp(evidence, axis=1, keepdims=True)
    model_evidence = logsumexp(log_models, axis=1) - np.log(len(tau_grid))
    model_probability = np.exp(model_evidence - logsumexp(model_evidence, axis=1, keepdims=True))
    tau_evidence = logsumexp(log_spectrum, axis=2) - np.log(n_period)
    tau_probability = np.exp(tau_evidence - logsumexp(tau_evidence, axis=1, keepdims=True))
    return {"period": period, "reference_period_log_likelihood": log_probability,
            "reference_period_log_bf":evidence-model_evidence[:,0,None],
            "reference_period_probability": np.exp(log_probability),
            "reference_model_probability": model_probability,
            "reference_tau_probability": tau_probability, "reference_tau_grid": tau_grid,
            "reference_count": count,
            "reference_period_evidence_definition": np.asarray(
                "source_only_actual_coordinates_OU_null_H1_H2_model_average_not_scalar_gold")}



def _phase_h2_geometry(time, mask_pattern, tau, period):
    """Whitened, trend-free H1+H2 design blocks on one actual acquisition layout."""
    period = np.asarray(period, dtype=np.float64)
    harmonic_period = np.column_stack([period, period / 2.0]).reshape(-1)
    observed, trend, trend_inverse, residual = _layout_geometry(
        time, mask_pattern, float(tau), harmonic_period)
    candidates = len(period)
    full = residual.T @ residual
    blocks = full.reshape(candidates, 4, candidates, 4).transpose(0, 2, 1, 3)
    diagonal = np.arange(candidates)
    same = blocks[diagonal, diagonal]
    symmetric = 0.5 * (same + np.swapaxes(same, -1, -2))
    scale = float(np.max(np.linalg.eigvalsh(symmetric)))
    return observed, trend, trend_inverse, residual, blocks, same, max(scale, 1e-300)


def _phase_psd_inverse_and_rank(gram, reference_scale, rel=_QUADRATURE_REL):
    """PSD pseudo-inverse with an absolute cut on the layout information scale."""
    value, vector = np.linalg.eigh(0.5 * (gram + np.swapaxes(gram, -1, -2)))
    keep = value > rel * reference_scale
    inverse_value = np.divide(1.0, value, out=np.zeros_like(value), where=keep)
    inverse = (vector * inverse_value[..., None, :]) @ np.swapaxes(vector, -1, -2)
    return inverse, keep.sum(axis=-1).astype(np.int64)


def _phase_terms(beta, sigma2, inverse, energy):
    """Minus-sine phase, delta-method variance and amplitude validity."""
    c1 = beta[..., 0]
    s1 = beta[..., 1]
    c2 = beta[..., 2]
    s2 = beta[..., 3]
    amplitude1 = c1 * c1 + s1 * s1
    amplitude2 = c2 * c2 + s2 * s2
    floor = np.finfo(np.float64).eps * np.maximum(
        np.asarray(energy, dtype=np.float64), 0.0)
    ok = ((amplitude1 > floor) & (amplitude2 > floor)
          & np.isfinite(sigma2) & (sigma2 >= 0.0))
    safe1 = np.where(ok, amplitude1, 1.0)
    safe2 = np.where(ok, amplitude2, 1.0)
    phase = np.arctan2(-s2, c2) - 2.0 * np.arctan2(-s1, c1)
    gradient = np.stack([
        -2.0 * s1 / safe1, 2.0 * c1 / safe1,
        s2 / safe2, -c2 / safe2,
    ], axis=-1)
    variance = sigma2 * np.einsum(
        "...i,...ij,...j->...", gradient, inverse, gradient, optimize=True)
    phase = np.where(ok, phase, 0.0)
    variance = np.where(ok, variance, np.inf)
    return (phase, variance, ok, np.sqrt(np.maximum(amplitude1, 0.0)),
            np.sqrt(np.maximum(amplitude2, 0.0)))



def _fundamental_phase_terms(beta, sigma2, inverse, energy):
    """Fundamental phase and its measurement variance from the same H1+H2 fit."""
    c1, s1 = beta[..., 0], beta[..., 1]
    amplitude1 = c1*c1+s1*s1
    amplitude2 = beta[..., 2]**2+beta[..., 3]**2
    floor = np.finfo(np.float64).eps*np.maximum(np.asarray(energy,dtype=float),0.)
    ok = (amplitude1>floor)&np.isfinite(sigma2)&(sigma2>=0.)
    safe = np.where(ok,amplitude1,1.)
    gradient = np.stack([s1/safe,-c1/safe,np.zeros_like(c1),np.zeros_like(c1)],axis=-1)
    variance = np.where(ok,sigma2,0.)*np.einsum("...i,...ij,...j->...",gradient,inverse,gradient,optimize=True)
    ok = ok&np.isfinite(variance)
    return (np.where(ok,np.arctan2(-s1,c1),0.),np.where(ok,np.maximum(variance,0.),np.inf),
            ok,np.sqrt(np.maximum(amplitude1,0.)),np.sqrt(np.maximum(amplitude2,0.)))


def _phase_single_chunk(rows, signal, time, mask, observed, trend, trend_inverse,
                        residual, inverse, rank, count, tau, phase_operator=None):
    values = np.where(mask[rows], signal[rows], 0.0)
    whitened = ou_whiten(values, time, mask[rows], np.full(len(rows), tau))[:, observed]
    z = whitened - whitened @ trend @ trend_inverse @ trend.T
    energy = np.einsum("nt,nt->n", z, z, optimize=True)
    rhs = (z @ residual).reshape(len(rows), residual.shape[1] // 4, 4)
    beta = np.einsum("pij,npj->npi", inverse, rhs, optimize=True)
    fit = np.einsum("npi,npi->np", rhs, beta, optimize=True)
    sse = energy[:, None] - fit
    tolerance = np.finfo(np.float64).eps * np.maximum(energy, 0.0)[:, None]
    nu = count[rows][:, None] - 2.0 - rank[None, :]
    usable = (nu > 0.0) & (sse >= -tolerance)
    sigma2 = np.where(usable, np.maximum(sse, 0.0) / np.where(usable, nu, 1.0), np.inf)
    phase_function = _phase_terms if phase_operator is None else phase_operator
    phase, variance, ok, _, _ = phase_function(beta, sigma2, inverse[None], energy[:, None])
    valid = ok & (rank[None, :] == 4) & usable
    phase = np.where(valid, phase, 0.0)
    variance = np.where(valid, variance, np.inf)
    return phase, variance, valid


def _phase_cond_chunk(rows, signal, time, mask, observed, trend, trend_inverse,
                      residual, left, conditional_inverse, conditional_rank,
                      inverse, rank, count, tau, phase_operator=None):
    values = np.where(mask[rows], signal[rows], 0.0)
    whitened = ou_whiten(values, time, mask[rows], np.full(len(rows), tau))[:, observed]
    z = whitened - whitened @ trend @ trend_inverse @ trend.T
    energy = np.einsum("nt,nt->n", z, z, optimize=True)
    rhs = (z @ residual).reshape(len(rows), residual.shape[1] // 4, 4)
    conditional_rhs = rhs[:, :, None, :] - np.einsum(
        "pqij,nqj->npqi", left, rhs, optimize=True)
    fit_q = np.einsum("nqi,qij,nqj->nq", rhs, inverse, rhs, optimize=True)
    beta = np.einsum("pqij,npqj->npqi", conditional_inverse,
                     conditional_rhs, optimize=True)
    fit_cond = np.einsum("npqi,npqi->npq", conditional_rhs, beta, optimize=True)
    sse = energy[:, None, None] - fit_q[:, None, :] - fit_cond
    tolerance = np.finfo(np.float64).eps * np.maximum(energy, 0.0)[:, None, None]
    nu = (count[rows][:, None, None] - 2.0 - rank[None, None, :]
          - conditional_rank[None, :, :])
    usable = (nu > 0.0) & (sse >= -tolerance)
    sigma2 = np.where(usable, np.maximum(sse, 0.0) / np.where(usable, nu, 1.0), np.inf)
    phase_function = _phase_terms if phase_operator is None else phase_operator
    phase, variance, ok, _, _ = phase_function(
        beta, sigma2, conditional_inverse[None], energy[:, None, None])
    valid = (ok & (conditional_rank[None, :, :] == 4)
             & (rank[None, None, :] == 4) & usable)
    diagonal = np.arange(len(rank))
    valid[:, diagonal, diagonal] = False
    phase = np.where(valid, phase, 0.0)
    variance = np.where(valid, variance, np.inf)
    return phase, variance, valid



def build_hb_phase_statistics(bundle, record_chunk=64, phase_kind="relative_h2"):
    """H1+H2 harmonic phase and delta-method variance on actual No geometry.

    Minus-sine convention: phi_k = atan2(-sin_k, cos_k); chi = phi2 - 2 phi1.
    The conditional background candidate uses the same four-column H1+H2 design.
    """
    if phase_kind not in {"relative_h2","fundamental"}:
        raise ValueError("unknown harmonic phase statistic: "+str(phase_kind))
    phase_operator = _fundamental_phase_terms if phase_kind=="fundamental" else None
    time = np.asarray(bundle["time"], dtype=np.float64)
    mask = np.asarray(bundle["mask"], dtype=bool)
    signal = np.asarray(bundle["signal"], dtype=np.float64)
    period = np.asarray(bundle["period"], dtype=np.float64)
    tau_selected = np.asarray(bundle["tau_selected"], dtype=np.float64)
    count = np.asarray(bundle["count"], dtype=np.int64)
    trace_id = np.asarray(bundle["trace_id"], dtype=str)
    run_index = np.asarray(bundle["run_index"], dtype=np.int64)
    run_names = np.asarray(bundle["run_names"], dtype=str)
    if signal.shape != mask.shape or signal.shape[1] != len(time):
        raise ValueError("HB phase statistics need matching actual time, mask and signal")
    if len(tau_selected) != signal.shape[0] or len(count) != signal.shape[0]:
        raise ValueError("HB phase statistics need per-record tau and observed count")
    if int(record_chunk) < 1:
        raise ValueError("record_chunk must be positive")
    period_scale = float(np.asarray(bundle.get(
        "period_scale", np.sqrt(period[0] * period[-1]))))
    records, candidates = signal.shape[0], len(period)
    patterns, layout = np.unique(mask, axis=0, return_inverse=True)
    single_chi = np.zeros((records, candidates), dtype=np.float64)
    single_var = np.full((records, candidates), np.inf, dtype=np.float64)
    single_rank = np.zeros((records, candidates), dtype=np.int8)
    single_valid = np.zeros((records, candidates), dtype=bool)
    cond_chi = np.zeros((records, candidates, candidates), dtype=np.float64)
    cond_var = np.full((records, candidates, candidates), np.inf, dtype=np.float64)
    cond_rank = np.zeros((records, candidates, candidates), dtype=np.int8)
    cond_rank_q = np.zeros((records, candidates), dtype=np.int8)
    cond_valid = np.zeros((records, candidates, candidates), dtype=bool)
    keys = np.column_stack([layout, tau_selected])
    unique_keys, owner = np.unique(keys, axis=0, return_inverse=True)
    diagonal = np.arange(candidates)
    for key_index in range(len(unique_keys)):
        layout_index = int(unique_keys[key_index, 0])
        tau = float(unique_keys[key_index, 1])
        observed, trend, trend_inverse, residual, blocks, same, scale = _phase_h2_geometry(
            time, patterns[layout_index], tau, period)
        inverse, rank = _phase_psd_inverse_and_rank(same, scale)
        left = np.einsum("pqij,qjk->pqik", blocks, inverse, optimize=True)
        conditional_gram = same[:, None, :, :] - np.einsum(
            "pqij,pqkj->pqik", left, blocks, optimize=True)
        conditional_inverse, conditional_rank = _phase_psd_inverse_and_rank(
            conditional_gram, scale)
        conditional_rank = conditional_rank.copy()
        conditional_rank[diagonal, diagonal] = 0
        rows_all = np.flatnonzero(owner == key_index)
        for start in range(0, len(rows_all), int(record_chunk)):
            rows = rows_all[start:start + int(record_chunk)]
            phase, variance, valid = _phase_single_chunk(
                rows, signal, time, mask, observed, trend, trend_inverse,
                residual, inverse, rank, count, tau,phase_operator=phase_operator)
            single_chi[rows] = phase
            single_var[rows] = variance
            single_valid[rows] = valid
            single_rank[rows] = rank[None, :].astype(np.int8)
            phase, variance, valid = _phase_cond_chunk(
                rows, signal, time, mask, observed, trend, trend_inverse,
                residual, left, conditional_inverse, conditional_rank,
                inverse, rank, count, tau,phase_operator=phase_operator)
            cond_chi[rows] = phase
            cond_var[rows] = variance
            cond_valid[rows] = valid
            cond_rank[rows] = conditional_rank[None, :, :].astype(np.int8)
            cond_rank_q[rows] = rank[None, :].astype(np.int8)
    if not np.all(np.isfinite(single_chi)) or not np.all(np.isfinite(cond_chi)):
        raise ValueError("HB phase statistics produced non-finite phase values")
    if np.any(np.isnan(single_var)) or np.any(np.isnan(cond_var)):
        raise ValueError("HB phase statistics produced NaN variances")
    result = {
        "trace_id": trace_id, "run_index": run_index, "run_names": run_names,
        "layout": layout.astype(np.int64),
        "period": period, "period_scale": np.asarray(period_scale),
        "time": time, "mask": mask, "tau_selected": tau_selected, "count": count,
        "single_h2_chi": single_chi, "single_h2_phase_var": single_var,
        "single_h2_rank": single_rank, "single_h2_valid": single_valid,
        "cond_h2_chi": cond_chi, "cond_h2_phase_var": cond_var,
        "cond_h2_rank": cond_rank, "cond_h2_rank_q": cond_rank_q,
        "cond_h2_valid": cond_valid,
        "phase_convention": np.asarray(
            "phi_k=atan2(-sin_k,cos_k); chi=phi2-2*phi1; radians"),
        "rank_rule": np.asarray(
            "absolute eigen cut rel*layout unconditioned H2 Gram scale; P=Q neutral; conditional Q uses four-column H1+H2"),
        "variance_definition": np.asarray(
            "sigma2*g^T G^+ g with sigma2=max(SSE,0)/nu; single nu=n-2-rankP; conditional nu=n-2-rankQ-rankCond; negative SSE beyond relative machine-energy roundoff is neutral"),
    }

    if phase_kind=="fundamental":
        renamed={"single_h2_chi":"single_fundamental_phase",
                 "single_h2_phase_var":"single_fundamental_phase_variance",
                 "single_h2_valid":"single_fundamental_valid",
                 "cond_h2_chi":"conditional_fundamental_phase",
                 "cond_h2_phase_var":"conditional_fundamental_phase_variance",
                 "cond_h2_valid":"conditional_fundamental_valid"}
        for old_key,new_key in renamed.items():
            result[new_key]=result.pop(old_key)
        result["phase_convention"]=np.asarray("phi1=atan2(-sin1,cos1), fitted in the H1+H2 design at the supplied actual time origin; negative gain changes phi1 by pi")
        result["phase_statistic_kind"]=np.asarray("fundamental_phase_at_input_time_origin")
    return result



def _phase_wrapped_mass(chi, variance, phase_grid, bins):
    """Positive pi-periodic measurement mass on equal-width phase bins."""
    from scipy.special import ndtr
    chi = np.asarray(chi, dtype=np.float64).reshape(-1)
    variance = np.asarray(variance, dtype=np.float64).reshape(-1)
    phase_grid = np.asarray(phase_grid, dtype=np.float64)
    if chi.shape != variance.shape or len(phase_grid) != bins:
        raise ValueError("phase mass inputs disagree")
    edges = np.linspace(0.0, np.pi, bins + 1)
    mass = np.full((len(chi), bins), 1.0 / bins, dtype=np.float64)
    valid = np.isfinite(chi) & np.isfinite(variance) & (variance >= 0.0)
    if not np.any(valid):
        return mass
    wrapped = np.mod(chi[valid], np.pi)
    values = np.maximum(variance[valid], 0.0)
    sigma = np.sqrt(np.maximum(values, np.finfo(np.float64).tiny))
    selected = np.full((len(wrapped), bins), 0.0, dtype=np.float64)
    small = values < 1.0
    large = ~small
    if np.any(small):
        images = int(np.ceil(6.0 * np.sqrt(np.max(values[small])) / np.pi)) + 1
        shifts = np.arange(-images, images + 1)[None, None, :] * np.pi
        z = ((edges[None, :, None] - wrapped[small, None, None] + shifts)
             / sigma[small, None, None])
        cdf = ndtr(z)
        selected[small] = np.sum(cdf[:, 1:, :] - cdf[:, :-1, :], axis=2)
    if np.any(large):
        terms = np.arange(1, 7)
        coefficient = np.exp(-2.0 * terms[None, :] ** 2 * values[large, None])
        theta = edges[None, :]
        sine = np.sin(2.0 * terms[None, :, None]
                      * (theta[:, None, :] - wrapped[large, None, None]))
        sine += np.sin(2.0 * terms[None, :, None] * wrapped[large, None, None])
        cdf = theta / np.pi + np.sum(
            (coefficient / terms[None, :])[:, :, None] * sine, axis=1) / np.pi
        selected[large] = np.maximum(cdf[:, 1:] - cdf[:, :-1], 0.0)
    sums = selected.sum(axis=1, keepdims=True)
    selected = np.divide(selected, sums,
                         out=np.full_like(selected, 1.0 / bins), where=sums > 0.0)
    mass[valid] = selected
    return mass



def fit_hb_phase_role_reference(chi, variance, role, source_id, independent_unit,
                                allowed_mask, bins=24, *, measurement_mass=None):
    """Fit positive FG/BG pi-periodic phase densities with source/unit budgets."""
    if measurement_mass is not None:
        shape = np.asarray(role).shape
        if chi is None:
            chi = np.zeros(shape, dtype=np.float64)
        if variance is None:
            variance = np.full(shape, np.inf, dtype=np.float64)
    chi = np.asarray(chi, dtype=np.float64)
    variance = np.asarray(variance, dtype=np.float64)
    role = np.asarray(role).astype(str)
    source_id = np.asarray(source_id).astype(str)
    independent_unit = np.asarray(independent_unit).astype(str)
    allowed = np.asarray(allowed_mask, dtype=bool)
    if not (chi.shape == variance.shape == role.shape == source_id.shape
            == independent_unit.shape == allowed.shape):
        raise ValueError("phase role reference inputs disagree")
    if int(bins) < 2:
        raise ValueError("bins must be at least two")
    phase_grid = (np.arange(int(bins), dtype=np.float64) + 0.5) * np.pi / int(bins)
    if measurement_mass is not None:
        measurement_mass = np.asarray(measurement_mass, dtype=np.float64)
        if measurement_mass.shape != role.shape + (int(bins),):
            raise ValueError("measurement_mass must have one phase-bin row per reference")
        if (not np.all(np.isfinite(measurement_mass)) or np.any(measurement_mass < 0.0)
                or not np.allclose(measurement_mass.sum(axis=-1), 1.0,
                                   rtol=0.0, atol=128.0 * np.finfo(np.float64).eps)):
            raise ValueError("measurement_mass must contain normalized finite nonnegative mass")
    masses = {}
    counts = {}
    for name in ("FG", "BG"):
        selected = allowed & (role == name)
        counts[name.lower() + "_rows"] = int(selected.sum())
        counts[name.lower() + "_sources"] = 0
        counts[name.lower() + "_units"] = 0
        counts[name.lower() + "_uniform_rows"] = 0
        if not np.any(selected):
            masses[name] = np.full(int(bins), 1.0 / int(bins), dtype=np.float64)
            continue
        current_chi = chi[selected]
        current_variance = variance[selected]
        current_source = source_id[selected]
        current_unit = independent_unit[selected]
        row_mass = _phase_wrapped_mass(current_chi, current_variance, phase_grid, int(bins))
        if measurement_mass is not None:
            row_mass = measurement_mass[selected]
        units = {}
        row_counts = {}
        for unit, source in zip(current_unit, current_source):
            key = str(unit)
            if key not in units:
                units[key] = set()
            units[key].add(str(source))
            pair_key = (key, str(source))
            row_counts[pair_key] = row_counts.get(pair_key, 0) + 1
        unit_count = len(units)
        weight = np.empty(len(current_chi), dtype=np.float64)
        for index, (unit, source) in enumerate(zip(current_unit, current_source)):
            weight[index] = ((1.0 / unit_count) / len(units[str(unit)])
                             / row_counts[(str(unit), str(source))])
        weight = weight / weight.sum()
        density = weight @ row_mass
        density = (1.0 - 1e-12) * density + (1e-12) / int(bins)
        density = density / density.sum()
        masses[name] = density
        counts[name.lower() + "_sources"] = int(len(set(current_source.tolist())))
        counts[name.lower() + "_units"] = int(unit_count)
        counts[name.lower() + "_uniform_rows"] = int(np.sum(
            ~np.isfinite(current_chi) | ~np.isfinite(current_variance)
            | (current_variance < 0.0)))
        if measurement_mass is not None:
            counts[name.lower() + "_uniform_rows"] = int(np.sum(
                np.max(np.abs(row_mass - 1.0 / int(bins)), axis=1)
                <= 128.0 * np.finfo(np.float64).eps))
    active = counts["fg_rows"] > 0 and counts["bg_rows"] > 0
    if not active:
        masses["FG"] = np.full(int(bins), 1.0 / int(bins), dtype=np.float64)
        masses["BG"] = np.full(int(bins), 1.0 / int(bins), dtype=np.float64)
    metadata = {
        "active": bool(active),
        "bins": int(bins),
        "phase_grid_definition": "[0,pi) equal-width bin centers",
        "phase_convention": "phi=atan2(-sin,cos); chi=phi2-2*phi1; pi-periodic",
        "density_representation": "positive wrapped-image CDF for variance<1; positive Fourier CDF for variance>=1; uniform for invalid rows",
        "variance_switch": 1.0,
        "fourier_terms": 6,
        "fourier_tail_bound": float(2.0 * np.exp(-2.0 * 7.0 ** 2)
                                     / 7.0 / (1.0 - np.exp(-4.0 * 7.0))),
        "positivity_floor": 1e-12,
        "budget_policy": "unit equal; source equal within unit; descendant rows split source budget; invalid allowed rows use uniform and keep budget",
        "fg_rows": counts["fg_rows"],
        "fg_sources": counts["fg_sources"],
        "fg_units": counts["fg_units"],
        "fg_uniform_rows": counts["fg_uniform_rows"],
        "bg_rows": counts["bg_rows"],
        "bg_sources": counts["bg_sources"],
        "bg_units": counts["bg_units"],
        "bg_uniform_rows": counts["bg_uniform_rows"],
    }
    if measurement_mass is not None:
        metadata["measurement_mass_supplied"] = True
        metadata["measurement_mass_policy"] = "preintegrated reference mass; unchanged unit/source/view budgets and density loss"
    return {"phase_grid": phase_grid, "fg_phase_mass": masses["FG"],
            "bg_phase_mass": masses["BG"], "metadata": metadata}



def hb_phase_role_log_ratio(chi, variance, valid, phase_grid, fg_phase_mass,
                            bg_phase_mass, record_chunk=64):
    """Log expected FG/BG phase density ratio on the same measurement law."""
    chi = np.asarray(chi, dtype=np.float64)
    variance = np.asarray(variance, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    phase_grid = np.asarray(phase_grid, dtype=np.float64)
    fg = np.asarray(fg_phase_mass, dtype=np.float64)
    bg = np.asarray(bg_phase_mass, dtype=np.float64)
    if chi.shape != variance.shape or chi.shape != valid.shape:
        raise ValueError("phase query inputs disagree")
    if len(phase_grid) < 2 or fg.shape != phase_grid.shape or bg.shape != phase_grid.shape:
        raise ValueError("phase grid and reference masses disagree")
    if (np.any(fg <= 0.0) or np.any(bg <= 0.0)
            or abs(float(fg.sum()) - 1.0) > 1e-8
            or abs(float(bg.sum()) - 1.0) > 1e-8):
        raise ValueError("phase reference masses must be positive and normalized")
    if int(record_chunk) < 1:
        raise ValueError("record_chunk must be positive")
    shape = chi.shape
    trailing = int(np.prod(shape[1:])) if len(shape) > 1 else 1
    step = int(record_chunk) * trailing
    flat_chi = chi.reshape(-1)
    flat_variance = variance.reshape(-1)
    flat_valid = valid.reshape(-1)
    output = np.zeros(flat_chi.shape, dtype=np.float64)
    tiny = np.finfo(np.float64).tiny
    for start in range(0, len(flat_chi), step):
        stop = start + step
        local_chi = flat_chi[start:stop]
        local_variance = flat_variance[start:stop]
        local_valid = flat_valid[start:stop]
        query_mass = _phase_wrapped_mass(local_chi, local_variance,
                                         phase_grid, len(phase_grid))
        fg_expectation = query_mass @ fg
        bg_expectation = query_mass @ bg
        ratio = (np.log(np.maximum(fg_expectation, tiny))
                 - np.log(np.maximum(bg_expectation, tiny)))
        usable = (local_valid & np.isfinite(local_chi)
                  & np.isfinite(local_variance))
        output[start:stop] = np.where(usable, ratio, 0.0)
    return output.reshape(shape)



_PHASE_RCOND = 1e-10


_PHASE_EPS = np.finfo(np.float64).eps


def _known_t_trend(time_rows, mask):
    """Batched two-column linear trend basis, matching source detrend()."""
    count = mask.sum(axis=1)
    safe_count = np.maximum(count, 1)
    masked_time = np.where(mask, time_rows, 0.0)
    center = (masked_time - (masked_time.sum(axis=1) / safe_count)[:, None]) * mask
    center_norm = np.sqrt((center * center).sum(axis=1))
    safe_norm = np.where(center_norm > 0.0, center_norm, 1.0)
    return np.stack([mask / np.sqrt(safe_count)[:, None],
                     center / safe_norm[:, None]], axis=-1)


def _detrend_batched(values, trend, mask):
    """Remove the trend projection from (N, T) values, then reapply the mask."""
    coefficient = np.einsum("nti,nt->ni", trend, values, optimize=True)
    residual = values - np.einsum("nti,ni->nt", trend, coefficient, optimize=True)
    return residual * mask


def _detrend_batched_design(values, trend, mask):
    """Remove the same trend from each of the four design columns, batched."""
    coefficient = np.einsum("nti,ntj->nij", trend, values, optimize=True)
    residual = values - np.einsum("nti,nij->ntj", trend, coefficient, optimize=True)
    return residual * mask[:, :, None]


def extract_known_t_reference_phase(reference_signal, observed_mask, time,
                                    reference_period, eps_rel=None,phase_kind="relative_h2",return_power=False):
    """Extract fixed-known-T H1/H2 reference phase statistics per source row.

    Parameters
    ----------
    reference_signal : (N, T) array
        Reference waveform on the source's own actual acquisition grid.  Values
        under ``observed_mask == False`` are ignored.
    observed_mask : (N, T) bool array
        Actual observed-sample mask for each source.
    time : (T,) or (N, T) array
        Actual observation times, in the same units as reference_period.  A 1-D axis is shared by all rows;
        an (N, T) axis supplies the actual per-row times.  The full array is
        processed in one batched linear-trend projection.
    reference_period : (N,) array
        Supplied reference period T, one per source row.  It is never
        estimated or optimized here.
    eps_rel : float, optional
        Relative machine-energy floor for amplitude validity.  Defaults to
        ``np.finfo(np.float64).eps``, matching ``_phase_terms``.

    Returns
    -------
    dict of arrays.  Every input row is preserved.  Invalid rows keep
    chi=0, phase_variance=inf, valid=False and NaN coefficients/covariance.
    """
    if phase_kind not in {"relative_h2","fundamental"}:
        raise ValueError("unknown reference phase statistic: "+str(phase_kind))
    signal = np.asarray(reference_signal, dtype=np.float64)
    mask = np.asarray(observed_mask, dtype=bool)
    if signal.ndim != 2 or mask.shape != signal.shape:
        raise ValueError("reference_signal and observed_mask must share shape (N, T)")
    n, t = signal.shape
    period = np.asarray(reference_period, dtype=np.float64).reshape(-1)
    if len(period) != n:
        raise ValueError("reference_period must supply one fixed T per reference row")
    time_array = np.asarray(time, dtype=np.float64)
    if time_array.ndim == 1:
        if len(time_array) != t:
            raise ValueError("shared time axis length does not match reference_signal")
        time_rows = np.broadcast_to(time_array, (n, t))
    elif time_array.ndim == 2 and time_array.shape == signal.shape:
        time_rows = time_array
    else:
        raise ValueError("time must be (T,) or the same (N, T) shape as reference_signal")
    epsilon = _PHASE_EPS if eps_rel is None else float(eps_rel)
    count = mask.sum(axis=1).astype(np.int64)
    values = np.where(mask, signal, 0.0)
    observed_signal_ok = np.all(np.isfinite(values), axis=1)
    observed_time_ok = np.all(np.isfinite(np.where(mask, time_rows, 0.0)), axis=1)
    valid_period = np.isfinite(period) & (period > 0.0)
    input_valid = valid_period & (count > 0) & observed_signal_ok & observed_time_ok
    safe_period = np.where(valid_period, period, 1.0)
    safe_time = np.where(mask, np.where(np.isfinite(time_rows), time_rows, 0.0), 0.0)
    trend = _known_t_trend(safe_time, mask)
    y = _detrend_batched(values, trend, mask)
    angle = (2.0 * np.pi * safe_time[:, :, None] / safe_period[:, None, None]
             * np.arange(1, 3)[None, None, :])
    raw = (np.stack([np.cos(angle), np.sin(angle)], axis=-1).reshape(n, t, 4)
           * mask[:, :, None])
    design = _detrend_batched_design(raw, trend, mask)
    gram = np.einsum("nti,ntj->nij", design, design, optimize=True)
    rhs = np.einsum("nti,nt->ni", design, y, optimize=True)
    inverse = np.linalg.pinv(gram, hermitian=True, rcond=_PHASE_RCOND)
    beta = np.einsum("nij,nj->ni", inverse, rhs, optimize=True)
    explained = np.einsum("ni,ni->n", beta, rhs, optimize=True)
    sst = np.einsum("nt,nt->n", y, y, optimize=True)
    eigenvalue = np.linalg.eigvalsh(gram)
    rank = np.sum(eigenvalue > _PHASE_RCOND * np.maximum(eigenvalue[:, -1:], 0.0), axis=1).astype(np.int64)
    sse_h2 = np.maximum(sst - explained, 0.0)
    dof = count - 2 - rank
    noise = np.divide(sse_h2, np.maximum(dof, 1), out=np.full(n, np.inf),
                      where=dof > 0)
    covariance = inverse * noise[:, None, None]
    amplitude = np.sqrt((beta.reshape(n, 2, 2) ** 2).sum(axis=2))
    amplitude1 = amplitude[:, 0]
    amplitude2 = amplitude[:, 1]
    phi1 = np.arctan2(-beta[:, 1], beta[:, 0])
    phi2 = np.arctan2(-beta[:, 3], beta[:, 2])
    chi = np.angle(np.exp(1j * (phi2 - 2.0 * phi1)))
    gradient = np.column_stack([
        -2.0 * beta[:, 1] / np.maximum(amplitude1 ** 2, 1e-300),
        2.0 * beta[:, 0] / np.maximum(amplitude1 ** 2, 1e-300),
        beta[:, 3] / np.maximum(amplitude2 ** 2, 1e-300),
        -beta[:, 2] / np.maximum(amplitude2 ** 2, 1e-300),
    ])
    phase_variance = np.maximum(
        np.einsum("ni,nij,nj->n", gradient, covariance, gradient, optimize=True), 0.0)
    floor = epsilon * np.maximum(sst, 0.0)
    ok = (input_valid & (rank == 4) & (dof > 0)
          & np.isfinite(noise) & (noise >= 0.0)
          & (amplitude1 ** 2 > floor) & ((amplitude2 ** 2 > floor) if phase_kind=="relative_h2" else True))
    result = {
        "h2_coefficients": np.where(ok[:, None], beta, np.nan),
        "h2_coefficient_covariance": np.where(ok[:, None, None], covariance, np.nan),
        "relative_phase_chi": np.where(ok, chi, 0.0),
        "relative_phase_variance": np.where(ok, phase_variance, np.inf),
        "valid": ok,
        "rank_h2": rank,
        "residual_dof_h2": dof,
        "n_observed": count,
        "SST_detrended": sst,
        "SSE_h2": sse_h2,
        "noise_variance_h2": np.where(ok, noise, np.nan),
        "amplitude_h1": np.where(ok, amplitude1, np.nan),
        "amplitude_h2": np.where(ok, amplitude2, np.nan),
        "phase_h1": np.where(ok, phi1, np.nan),
        "phase_h2": np.where(ok, phi2, np.nan),
        "phase_convention": np.asarray(
            "phi_k=atan2(-sin_k,cos_k); chi=angle(exp(1j*(phi2-2*phi1))); radians"),
        "variance_assumption": np.asarray(
            "fixed supplied reference T; IID-residual OLS sigma2=SSE_H2/(n_observed-2-rank_H2); "
            "covariance=sigma2*pinv(H2_residual_design.T@H2_residual_design); delta-method chi "
            "variance; no reference-period error or temporal residual correlation"),
        "generation_api": np.asarray(
            "batched linear-trend projection matching source_assignment_unified.detrend; "
            "numpy.einsum; numpy.linalg.pinv(hermitian=True,rcond=1e-10)"),
        "metric": np.asarray("known_T_reference_joint_H2_phase"),
    }

    if phase_kind=="fundamental":
        power=np.maximum(amplitude1**2,np.finfo(float).tiny)
        first_gradient=np.column_stack([beta[:,1]/power,-beta[:,0]/power,np.zeros(len(beta)),np.zeros(len(beta))])
        first_variance=np.maximum(np.einsum("ni,nij,nj->n",first_gradient,covariance,first_gradient,optimize=True),0.)
        result.pop("relative_phase_chi")
        result.pop("relative_phase_variance")
        result["fundamental_phase"]=np.where(ok,phi1,0.)
        result["fundamental_phase_variance"]=np.where(ok,first_variance,np.inf)
        result["phase_h2"]=np.where(ok&(amplitude2**2>floor),phi2,np.nan)
        result["phase_convention"]=np.asarray("fundamental phi1=atan2(-sin1,cos1); radians, input actual time origin")
        result["variance_assumption"]=np.asarray("known supplied T; IID-residual H1+H2 OLS coefficient covariance; fundamental phase delta-method variance; H2 amplitude is not required")
    if return_power:
        # Spectral power can be measured when relative phase is unidentified.
        # Retain OLS rank/dof validity but do not require both amplitudes positive.
        power_valid = (input_valid & (rank == 4) & (dof > 0)
                       & np.isfinite(noise) & (noise >= 0.0))
        raw_power = np.sum(beta.reshape(n, 2, 2) ** 2, axis=2)
        error_power = np.diagonal(covariance, axis1=-2, axis2=-1).reshape(n, 2, 2).sum(axis=2)
        result.update(harmonic_raw_power=np.where(power_valid[:, None], raw_power, 0.),
                      harmonic_OLS_error_power=np.where(power_valid[:, None], error_power, 0.),
                      harmonic_power_available=power_valid,
                      harmonic_power_semantics=np.asarray("fixed-T joint H1/H2 OLS coefficient norms and covariance traces; no relative-phase amplitude qualification; unavailable rows zero with explicit flag"))
    return result


def hb_phase_role_log_ratio_many(chi, variance, valid, phase_grid, fg_phase_mass,
                                 bg_phase_mass, record_chunk=64):
    """Log expected FG/BG phase density ratio for stacked case references.

    Same positive wrapped-image / six-term law, normalization, invalid-row and
    infinite-variance neutrality, and numeric floor as
    ``hb_phase_role_log_ratio``.  ``fg_phase_mass`` and ``bg_phase_mass`` are
    ``[C, bins]``; each record block builds the wrapped measurement mass once
    and applies it to all ``C`` references.  The result is ``[C, *chi.shape]``.
    """
    import numpy as np

    chi = np.asarray(chi, dtype=np.float64)
    variance = np.asarray(variance, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    phase_grid = np.asarray(phase_grid, dtype=np.float64)
    fg = np.atleast_2d(np.asarray(fg_phase_mass, dtype=np.float64))
    bg = np.atleast_2d(np.asarray(bg_phase_mass, dtype=np.float64))
    if chi.shape != variance.shape or chi.shape != valid.shape:
        raise ValueError("phase query inputs disagree")
    if len(phase_grid) < 2 or fg.shape[1] != len(phase_grid) or bg.shape[1] != len(phase_grid):
        raise ValueError("phase grid and reference masses disagree")
    if fg.shape[0] != bg.shape[0]:
        raise ValueError("phase reference masses disagree")
    if (np.any(fg <= 0.0) or np.any(bg <= 0.0)
            or np.any(np.abs(fg.sum(axis=1) - 1.0) > 1e-8)
            or np.any(np.abs(bg.sum(axis=1) - 1.0) > 1e-8)):
        raise ValueError("phase reference masses must be positive and normalized")
    if int(record_chunk) < 1:
        raise ValueError("record_chunk must be positive")
    shape = chi.shape
    trailing = int(np.prod(shape[1:])) if len(shape) > 1 else 1
    step = int(record_chunk) * trailing
    flat_chi = chi.reshape(-1)
    flat_variance = variance.reshape(-1)
    flat_valid = valid.reshape(-1)
    count = int(fg.shape[0])
    stacked_t = np.ascontiguousarray(np.concatenate((fg, bg), axis=0).T)
    output = np.zeros((count, flat_chi.size), dtype=np.float64)
    tiny = np.finfo(np.float64).tiny
    for start in range(0, flat_chi.size, step):
        stop = start + step
        local_chi = flat_chi[start:stop]
        local_variance = flat_variance[start:stop]
        local_valid = flat_valid[start:stop]
        query_mass = _phase_wrapped_mass(local_chi, local_variance,
                                         phase_grid, len(phase_grid))
        expectation = query_mass @ stacked_t
        fg_expectation = expectation[:, :count]
        bg_expectation = expectation[:, count:]
        ratio = (np.log(np.maximum(fg_expectation, tiny))
                 - np.log(np.maximum(bg_expectation, tiny)))
        usable = (local_valid & np.isfinite(local_chi)
                  & np.isfinite(local_variance))
        output[:, start:stop] = np.where(usable[None, :], ratio.T, 0.0)
    return output.reshape((count,) + shape)


def apply_source_filter_marginal(statistics, delta, record_chunk=128):
    """Measure the filtered No waveform with its own marginalized noise law."""
    delta=np.asarray(delta,dtype=np.float64).reshape(2,2)
    quality=np.column_stack([np.ones(len(statistics["trace_id"])),statistics["source_quality"]])
    cancel=-np.asarray(statistics["source_nuisance_coefficient"])+quality@delta
    mixing=np.column_stack([np.ones(len(cancel)),cancel])
    basis=np.asarray(statistics["source_raw_basis"],dtype=np.float64)
    signal=np.einsum("nta,na->nt",basis,mixing,optimize=True)
    mask=np.asarray(statistics["source_common_mask"],dtype=bool)
    energy=np.einsum("nt,nt->n",signal,signal,optimize=True)
    basis_energy=np.einsum("nta,nta->na",basis,basis,optimize=True)
    floor=64.*np.finfo(np.float64).eps**2*np.sum(mixing**2*basis_energy,axis=1)
    available=np.asarray(statistics["source_available"],dtype=bool)&(mask.sum(1)>=_MIN_POINTS)&(energy>floor)
    rows=np.flatnonzero(available)
    period=np.asarray(statistics["period"],dtype=np.float64)
    channel=np.zeros((len(signal),len(period)),dtype=np.float64)
    if len(rows):
        measured=source_period_reference_evidence(signal[rows],mask[rows],statistics["time"],period,
                                                  record_chunk=record_chunk)
        channel[rows]=measured["reference_period_log_bf"]
    return {"bf_source_filter":channel,"source_filter_mixing":mixing,
            "source_filter_energy":energy,"source_filter_available":available,
            "source_filter_score_definition":np.asarray("filtered_No_own_OU_null_H1_H2_marginal_evidence"),
            "source_filter_energy_metric":np.asarray("raw_observed_coordinates")}



from scipy.special import gammaln, log_ndtr, logsumexp, ndtr

_EVENT_GEOMETRIC_TAIL = 1e-14


_EVENT_LOG_2PI = np.log(2.0 * np.pi)


def _event_validate_parameters(rr_variance, timing_variance, recall, a, b):
    rr_variance = float(rr_variance)
    timing_variance = float(timing_variance)
    recall = float(recall)
    a = float(a)
    b = float(b)
    if not np.isfinite(rr_variance) or rr_variance < 0.0:
        raise ValueError("rr_variance must be finite and nonnegative")
    if not np.isfinite(timing_variance) or timing_variance < 0.0:
        raise ValueError("timing_variance must be finite and nonnegative")
    if rr_variance + 2.0 * timing_variance <= 0.0:
        raise ValueError("the renewal gap variance must be positive")
    if not np.isfinite(recall) or recall <= 0.0 or recall > 1.0:
        raise ValueError("recall must be in (0, 1]")
    if not np.isfinite(a) or a <= 0.0:
        raise ValueError("a must be finite and positive")
    if not np.isfinite(b) or b < 0.0:
        raise ValueError("b must be finite and nonnegative")
    return rr_variance, timing_variance, recall, a, b


def _event_cycle_grid(duration, period, recall):
    base = max(1, int(np.ceil(float(duration) / float(np.min(period)))))
    if recall < 1.0:
        tail = max(0, int(np.ceil(np.log(_EVENT_GEOMETRIC_TAIL) / np.log1p(-recall))))
    else:
        tail = 0
    return max(1, base + tail)


def _event_geometric_weights(recall, k_max):
    cycles = np.arange(1, k_max + 1, dtype=np.float64)
    if recall >= 1.0:
        weights = np.zeros(k_max, dtype=np.float64)
        weights[0] = 1.0
        log_weights = np.full(k_max, -np.inf, dtype=np.float64)
        log_weights[0] = 0.0
    else:
        log_weights = np.log(recall) + (cycles - 1.0) * np.log1p(-recall)
        weights = np.exp(log_weights)
    return weights, log_weights


def _event_log_normal_stop_loss(z):
    """Stable log E[(Z + z)_+] for standard normal Z.

    ``z * Phi(z) + phi(z)`` is evaluated directly for z >= -20.  For very
    negative z the direct expression underflows/cancels, so the Mills-ratio
    asymptotic series is used instead.  This keeps log P0 finite for
    recall=1 and D >> P.
    """
    z = np.asarray(z, dtype=np.float64)
    output = np.empty_like(z)
    direct = z >= -20.0
    if np.any(direct):
        zd = z[direct]
        phi = np.exp(-0.5 * zd * zd - 0.5 * _EVENT_LOG_2PI)
        output[direct] = np.log(zd * ndtr(zd) + phi)
    if np.any(~direct):
        zn = z[~direct]
        inv2 = 1.0 / (zn * zn)
        series = inv2 * (1.0 - 3.0 * inv2 + 15.0 * inv2 ** 2
                         - 105.0 * inv2 ** 3 + 945.0 * inv2 ** 4
                         - 10395.0 * inv2 ** 5)
        output[~direct] = (-0.5 * zn * zn - 0.5 * _EVENT_LOG_2PI
                           + np.log(series))
    return output


def _event_window_terms(event_times, duration, period, rr_variance, timing_variance, recall):
    """Same-law g/S/first/P0 terms for one sorted event row and all periods."""
    k_max = _event_cycle_grid(duration, period, recall)
    weights, log_weights = _event_geometric_weights(recall, k_max)
    cycles = np.arange(1, k_max + 1, dtype=np.float64)
    variance = cycles * rr_variance + 2.0 * timing_variance
    if np.any(variance <= 0.0):
        raise ValueError("renewal gap variance is not positive")
    standard_deviation = np.sqrt(variance)
    mean = cycles[:, None] * period[None, :]                 # [C, K]
    scaled = mean / standard_deviation[:, None]              # [C, K]
    normal_density = np.exp(-0.5 * scaled * scaled) / np.sqrt(2.0 * np.pi)
    log_z = logsumexp(log_weights[:, None] + log_ndtr(scaled), axis=0)
    m1_component = mean * ndtr(scaled) + standard_deviation[:, None] * normal_density
    log_m1 = logsumexp(log_weights[:, None] + np.log(m1_component), axis=0)
    if np.any(~np.isfinite(log_z)) or np.any(~np.isfinite(log_m1)):
        raise ValueError("positive-support conditioning produced a non-finite normalizer or mean")
    tail_scaled = (mean - float(duration)) / standard_deviation[:, None]
    log_m2_tail = logsumexp(
        log_weights[:, None] + np.log(standard_deviation)[:, None]
        + _event_log_normal_stop_loss(tail_scaled), axis=0)
    log_p0 = log_m2_tail - log_m1

    def log_survival(query):
        query = np.asarray(query, dtype=np.float64)
        output = np.full((len(query), len(period)), -np.inf, dtype=np.float64)
        for cycle in range(k_max):
            argument = ((mean[cycle][None, :] - query[:, None])
                        / standard_deviation[cycle])
            output = np.logaddexp(output, log_weights[cycle] + log_ndtr(argument))
        return output

    log_first = log_survival(event_times)
    log_last = log_survival(float(duration) - event_times)
    n_events = len(event_times)
    log_gap = np.full((n_events, n_events, len(period)), -np.inf, dtype=np.float64)
    if n_events > 1:
        gaps = event_times[:, None] - event_times[None, :]
        for cycle in range(k_max):
            argument = ((gaps[:, :, None] - mean[cycle][None, None, :])
                        / standard_deviation[cycle])
            log_normal = (-0.5 * argument * argument
                          - np.log(standard_deviation[cycle]) - 0.5 * _EVENT_LOG_2PI)
            log_gap = np.logaddexp(log_gap, log_weights[cycle] + log_normal)
        log_gap = np.where(gaps[:, :, None] > 0.0,
                           log_gap - log_z[None, None, :], -np.inf)
    return {
        "log_Z": log_z, "log_M1": log_m1, "log_P0": log_p0,
        "log_S_first": log_first, "log_S_last": log_last,
        "log_gap": log_gap, "k_max": k_max,
    }


def _event_dp_log_R(event_times, terms):
    """Exact finite-FG-count DP; returns log R_m for m=0..J, shape [J+1, K]."""
    n_events = len(event_times)
    n_period = len(terms["log_P0"])
    if n_events == 0:
        return terms["log_P0"][None, :]
    log_last = terms["log_S_last"] - terms["log_Z"][None, :]
    log_path = np.full((n_events, n_events, n_period), -np.inf, dtype=np.float64)
    log_path[0] = terms["log_S_first"] - terms["log_M1"][None, :]
    log_r = np.full((n_events + 1, n_period), -np.inf, dtype=np.float64)
    log_r[0] = terms["log_P0"]
    log_r[1] = logsumexp(log_path[0] + log_last, axis=0)
    for length in range(2, n_events + 1):
        previous = log_path[length - 2]
        for end in range(1, n_events):
            log_path[length - 1, end] = logsumexp(
                previous[:end] + terms["log_gap"][end, :end], axis=0)
        log_r[length] = logsumexp(log_path[length - 1] + log_last, axis=0)
    return log_r


def event_renewal_clutter_log_likelihood(event_time, event_count, period,
                                         rr_variance, timing_variance, recall,
                                         duration=10.0, a=0.5, b=0.0,
                                         return_components=False):
    """Renewal + independent Poisson-clutter event log likelihood.

    Parameters
    ----------
    event_time : array (..., Jmax)
        Event times in seconds inside [0, duration].  Padded entries beyond
        ``event_count`` may be NaN.
    event_count : int array (...)
        Number of valid observed events for each batch row.
    period : array (K,)
        Candidate mean periods in seconds.
    rr_variance, timing_variance, recall : scalar or array broadcastable to
        ``event_count.shape``.  A per-case vector usually has shape (..., 1).
    duration : float
        Observation-window length in seconds (default 10.0).
    a, b : float
        Gamma prior shape/rate on the Poisson clutter rate.  Default a=0.5,
        b=0 (improper Jeffreys; the b=0 normalizer is a period-independent
        constant and is omitted).
    return_components : bool
        If true, also return ``log_R_m`` [..., Jmax+1, K] (unweighted
        finite-FG-count terms, -inf for unavailable m), the Gamma-weighted
        terms, log P0, log Z, log M1 and k_max per row.

    Returns
    -------
    LL : array (..., K)
        Log likelihood for each batch row and each candidate period.

    The function is a pure computation.  It stores no training-batch channel
    and does not fit or filter any source.
    """
    event_time = np.asarray(event_time, dtype=np.float64)
    event_count = np.asarray(event_count)
    if event_time.ndim < 1:
        raise ValueError("event_time must have a trailing event axis")
    batch_shape = event_time.shape[:-1]
    j_max = event_time.shape[-1]
    if event_count.shape != batch_shape:
        raise ValueError("event_count shape must equal event_time.shape[:-1]")
    if np.any(~np.isfinite(event_count)) or np.any(event_count != np.floor(event_count)):
        raise ValueError("event_count must be finite integers")
    event_count = event_count.astype(np.int64)
    if np.any(event_count < 0) or np.any(event_count > j_max):
        raise ValueError("event_count outside [0, event_time.shape[-1]]")
    period = np.asarray(period, dtype=np.float64)
    if period.ndim != 1 or len(period) == 0:
        raise ValueError("period must be a nonempty 1-D grid")
    if np.any(~np.isfinite(period)) or np.any(period <= 0.0):
        raise ValueError("period must be finite and positive")
    duration = float(duration)
    if not np.isfinite(duration) or duration <= 0.0:
        raise ValueError("duration must be finite and positive")
    try:
        broadcast_shape = np.broadcast_shapes(
            batch_shape, np.shape(rr_variance), np.shape(timing_variance), np.shape(recall))
    except ValueError as error:
        raise ValueError("renewal parameters are not broadcastable to the event batch") from error
    if broadcast_shape != batch_shape:
        raise ValueError("renewal parameters must broadcast exactly to event_count.shape; "
                         "use a trailing singleton axis for per-case parameters")
    rr_broadcast = np.broadcast_to(np.asarray(rr_variance, dtype=np.float64), batch_shape)
    timing_broadcast = np.broadcast_to(np.asarray(timing_variance, dtype=np.float64), batch_shape)
    recall_broadcast = np.broadcast_to(np.asarray(recall, dtype=np.float64), batch_shape)
    n_batch = int(event_count.size)
    flat_events = event_time.reshape((n_batch, j_max))
    flat_count = event_count.reshape(-1)
    flat_rr = rr_broadcast.reshape(-1)
    flat_timing = timing_broadcast.reshape(-1)
    flat_recall = recall_broadcast.reshape(-1)
    log_likelihood = np.empty((n_batch, len(period)), dtype=np.float64)
    log_r_output = np.full((n_batch, j_max + 1, len(period)), -np.inf, dtype=np.float64)
    log_terms_output = np.full((n_batch, j_max + 1, len(period)), -np.inf, dtype=np.float64)
    gamma_weight_output = np.full((n_batch, j_max + 1), -np.inf, dtype=np.float64)
    log_p0_output = np.empty((n_batch, len(period)), dtype=np.float64)
    log_z_output = np.empty((n_batch, len(period)), dtype=np.float64)
    log_m1_output = np.empty((n_batch, len(period)), dtype=np.float64)
    k_max_output = np.empty(n_batch, dtype=np.int64)
    for row in range(n_batch):
        rr_i, timing_i, recall_i, a_i, b_i = _event_validate_parameters(
            flat_rr[row], flat_timing[row], flat_recall[row], a, b)
        count = int(flat_count[row])
        times = np.sort(flat_events[row, :count])
        if count and (not np.all(np.isfinite(times))
                      or np.any(times < 0.0) or np.any(times > duration)):
            raise ValueError("valid event times must be finite and inside [0, duration]")
        terms = _event_window_terms(times, duration, period, rr_i, timing_i, recall_i)
        log_r = _event_dp_log_R(times, terms)
        gamma_weight = _event_gamma_log_weight(len(times), a_i, b_i, duration)
        log_terms = log_r + gamma_weight[:, None]
        log_likelihood[row] = logsumexp(log_terms, axis=0)
        log_r_output[row, :log_r.shape[0]] = log_r
        log_terms_output[row, :log_terms.shape[0]] = log_terms
        gamma_weight_output[row, :gamma_weight.shape[0]] = gamma_weight
        log_p0_output[row] = terms["log_P0"]
        log_z_output[row] = terms["log_Z"]
        log_m1_output[row] = terms["log_M1"]
        k_max_output[row] = terms["k_max"]
    log_likelihood = log_likelihood.reshape(batch_shape + (len(period),))
    if not return_components:
        return log_likelihood
    log_r_output = log_r_output.reshape(batch_shape + (j_max + 1, len(period)))
    log_terms_output = log_terms_output.reshape(batch_shape + (j_max + 1, len(period)))
    gamma_weight_output = gamma_weight_output.reshape(batch_shape + (j_max + 1,))
    return {
        "log_likelihood": log_likelihood,
        "log_R_m": log_r_output,
        "log_R_terms": log_terms_output,
        "gamma_log_weight": gamma_weight_output,
        "log_P0": log_p0_output.reshape(batch_shape + (len(period),)),
        "log_Z": log_z_output.reshape(batch_shape + (len(period),)),
        "log_M1": log_m1_output.reshape(batch_shape + (len(period),)),
        "k_max": k_max_output.reshape(batch_shape),
        "period": period,
    }


def _event_gamma_log_weight(n_observed, a, b, duration):
    """log Gamma integral weights for m_fg = 0..n_observed.

    ``n_observed`` is the observed event count J, not the foreground count.
    The clutter count is J - m_fg and the Gamma shape is a + J - m_fg.
    """
    m_fg = np.arange(n_observed + 1, dtype=np.float64)
    n_clutter = n_observed - m_fg
    shape = a + n_clutter
    output = gammaln(shape) - shape * np.log(duration + b)
    if b > 0.0:
        output = output - gammaln(a) + a * np.log(b)
    return output



def build_hb_background_phase_bins(fundamental_statistics,bins=24,record_chunk=32):
    """Positive BG phase masses for BG-only and two-source observation states.

    Conditional statistics store the component P after conditioning on Q.
    The background component at (FG=P,BG=Q) therefore uses the transposed pair.
    """
    grid=(np.arange(int(bins))+.5)*np.pi/int(bins)
    single=np.asarray(fundamental_statistics["single_fundamental_phase"],dtype=float)
    single_v=np.asarray(fundamental_statistics["single_fundamental_phase_variance"],dtype=float)
    conditional=np.swapaxes(np.asarray(fundamental_statistics["conditional_fundamental_phase"],dtype=float),1,2)
    conditional_v=np.swapaxes(np.asarray(fundamental_statistics["conditional_fundamental_phase_variance"],dtype=float),1,2)
    single_mass=_phase_wrapped_mass(single,single_v,grid,int(bins)).reshape(single.shape+(int(bins),))
    conditional_mass=np.empty(conditional.shape+(int(bins),),dtype=float)
    for start in range(0,len(conditional),int(record_chunk)):
        stop=min(start+int(record_chunk),len(conditional))
        conditional_mass[start:stop]=_phase_wrapped_mass(conditional[start:stop],conditional_v[start:stop],grid,int(bins)).reshape(conditional[start:stop].shape+(int(bins),))
    result={"phase_grid":grid,"single_background_phase_bins":single_mass,
            "conditional_background_phase_bins":conditional_mass,
            "phase_origin":np.asarray("supplied actual time coordinate; experiment start retained when cropping")}
    result.update({key:fundamental_statistics[key] for key in ("trace_id","period","time","mask","tau_selected","count") if key in fundamental_statistics})
    result["schema"]=np.asarray("respi_no_background_fundamental_phase_bins_v1")
    return result


def background_phase_population_kernel(bins=24):
    """A finite circular phase/dispersion population; final dispersion is uniform."""
    bins=int(bins)
    grid=(np.arange(bins)+.5)*np.pi/bins
    dispersion=np.asarray([0.,.05,.15,.35,np.inf])*np.pi
    location=np.tile(grid,len(dispersion))
    variance=np.repeat(dispersion**2,bins)
    kernel=bins*_phase_wrapped_mass(location,variance,grid,bins)
    return {"phase_grid":grid,"phase_dispersion":dispersion,"phase_kernel":kernel,
            "phase_dispersion_index":np.repeat(np.arange(len(dispersion)),bins)}


def fit_background_phase_population_prior(reference_phase_bins,source_id,independent_unit,allowed_mask,population_kernel,cohort_id=None):
    """Unit-balanced predictive dispersion prior; duplicate source rows share one likelihood budget."""
    mass=np.asarray(reference_phase_bins,dtype=float)
    source=np.asarray(source_id).astype(str);unit=np.asarray(independent_unit).astype(str)
    allowed=np.asarray(allowed_mask,dtype=bool)
    cohort=unit if cohort_id is None else np.asarray(cohort_id).astype(str)
    kernel=np.asarray(population_kernel["phase_kernel"],dtype=float)
    dispersion_index=np.asarray(population_kernel["phase_dispersion_index"],dtype=int)
    bins=len(population_kernel["phase_grid"]);states=len(population_kernel["phase_dispersion"])
    rows=np.flatnonzero(allowed);units=np.unique(unit[rows])
    if len(rows)==0:
        prior=np.zeros(len(kernel));prior[dispersion_index==states-1]=1./bins
        return {"background_phase_log_prior":np.where(prior>0.,np.log(np.maximum(prior,np.finfo(float).tiny)),-np.inf),
                "metadata":{"reference_units":0,"reference_sources":0,"reference_rows":0,"policy":"no_BG_phase_reference_uniform_phase_only"}}
    posterior=[]
    for current in units:
        unit_rows=rows[unit[rows]==current]
        cohort_posterior=[]
        for group_id in np.unique(cohort[unit_rows]):
            rr=unit_rows[cohort[unit_rows]==group_id]
            sources,inverse,count=np.unique(source[rr],return_inverse=True,return_counts=True)
            weight=1./count[inverse]
            likelihood=mass[rr]@kernel.T
            with np.errstate(divide="ignore"):
                loggroup=np.sum(weight[:,None]*np.log(likelihood),axis=0)
            group=np.exp(loggroup-logsumexp(loggroup))
            cohort_posterior.append(np.bincount(dispersion_index,weights=group,minlength=states))
        posterior.append(np.mean(cohort_posterior,axis=0))
    posterior=np.asarray(posterior)
    predictive=(posterior.sum(0)+np.ones(states)/states)/(len(units)+1.)
    prior=predictive[dispersion_index]/bins
    return {"background_phase_log_prior":np.log(prior),
            "metadata":{"reference_units":int(len(units)),"reference_sources":int(len(np.unique(source[rows]))),
                        "reference_rows":int(len(rows)),"phase_cohort_count":int(len(np.unique(cohort[rows]))),
                        "unit_dispersion_posterior":posterior.tolist(),
                        "predictive_dispersion_probability":predictive.tolist(),
                        "policy":"equal_independent_units_plus_one_uniform_predictive_unit; weak phase rows retain their source budget"}}



def source_reference_fundamental_phase_mass(reference_signal,reference_mask,time,period,
                                            known_period=None,known_period_mask=None,
                                            period_log_likelihood=None,null_probability=None,bins=24):
    """Phase mass from already-gathered permitted source references.

    Qualified scalar references condition on their supplied period. Otherwise
    phase is integrated over the complete source-waveform period distribution;
    its posterior mean is never substituted as a known period.
    """
    signal=np.asarray(reference_signal,dtype=float)
    mask=np.asarray(reference_mask,dtype=bool)
    candidates=np.asarray(period,dtype=float)
    grid=(np.arange(int(bins))+.5)*np.pi/int(bins)
    n=len(signal)
    scalar=np.full(n,np.nan) if known_period is None else np.asarray(known_period,dtype=float)
    known=np.isfinite(scalar) if known_period_mask is None else np.asarray(known_period_mask,dtype=bool)&np.isfinite(scalar)
    mass=np.full((n,int(bins)),1./int(bins),dtype=float)
    time_array=np.asarray(time,dtype=float)
    rr=np.flatnonzero(known)
    if len(rr):
        actual_time=time_array if time_array.ndim==1 else time_array[rr]
        fitted=extract_known_t_reference_phase(signal[rr],mask[rr],actual_time,scalar[rr],phase_kind="fundamental")
        mass[rr]=_phase_wrapped_mass(fitted["fundamental_phase"],fitted["fundamental_phase_variance"],grid,int(bins))
    rr=np.flatnonzero(~known)
    if len(rr):
        actual_time=time_array if time_array.ndim==1 else time_array[rr]
        if period_log_likelihood is None:
            reference=source_period_reference_evidence(signal[rr],mask[rr],actual_time,candidates)
            logperiod=reference["reference_period_log_likelihood"]
            null=reference["reference_model_probability"][:,0]
        else:
            logperiod=np.asarray(period_log_likelihood,dtype=float)[rr]
            null=np.zeros(len(rr)) if null_probability is None else np.asarray(null_probability,dtype=float)[rr]
        probability=np.exp(logperiod-logsumexp(logperiod,axis=1,keepdims=True))
        signal_probability=np.maximum(probability-null[:,None]/len(candidates),0.)
        total_signal=signal_probability.sum(1,keepdims=True)
        probability=np.divide(signal_probability,total_signal,out=np.ones_like(signal_probability)/len(candidates),where=total_signal>0.)
        mixed=np.zeros((len(rr),int(bins)),dtype=float)
        for index,value in enumerate(candidates):
            fitted=extract_known_t_reference_phase(signal[rr],mask[rr],actual_time,np.full(len(rr),value),phase_kind="fundamental")
            current=_phase_wrapped_mass(fitted["fundamental_phase"],fitted["fundamental_phase_variance"],grid,int(bins))
            mixed+=probability[:,index,None]*current
        mixed=mixed/mixed.sum(1,keepdims=True)
        mass[rr]=null[:,None]/int(bins)+(1.-null[:,None])*mixed
    return {"reference_fundamental_phase_bins":mass,"phase_grid":grid,
            "known_period_mask":known,"known_period_rows":int(known.sum()),
            "distributional_period_rows":int((~known).sum())}



def fit_background_phase_reference_cases(reference_signal,reference_mask,time,period,
                                         known_period,known_period_mask,training_reference_mask,
                                         source_id,independent_unit,cohort_id,case_index=None,
                                         period_log_likelihood_cases=None,null_probability_cases=None,bins=24):
    """Calibrate each supplied case after gathering its permitted source waves."""
    signal=np.asarray(reference_signal,dtype=float);mask=np.asarray(reference_mask,dtype=bool)
    scalar=np.asarray(known_period,dtype=float);qualified=np.asarray(known_period_mask,dtype=bool)
    train=np.asarray(training_reference_mask,dtype=bool)
    source=np.asarray(source_id).astype(str);unit=np.asarray(independent_unit).astype(str)
    cohort=np.asarray(cohort_id).astype(str);actual_time=np.asarray(time,dtype=float)
    cases=np.arange(len(train),dtype=int) if case_index is None else np.asarray(case_index,dtype=int)
    kernel=background_phase_population_kernel(bins=int(bins));prior=[];metadata=[]
    for case in cases:
        rows=np.flatnonzero(train[int(case)])
        coordinates=actual_time if actual_time.ndim==1 else actual_time[rows]
        teacher=None if period_log_likelihood_cases is None or int(case) not in period_log_likelihood_cases else np.asarray(period_log_likelihood_cases[int(case)])[rows]
        null=None if null_probability_cases is None or int(case) not in null_probability_cases else np.asarray(null_probability_cases[int(case)])[rows]
        reference=source_reference_fundamental_phase_mass(signal[rows],mask[rows],coordinates,period,
            known_period=scalar[rows],known_period_mask=qualified[rows],period_log_likelihood=teacher,null_probability=null,bins=int(bins))
        fitted=fit_background_phase_population_prior(reference["reference_fundamental_phase_bins"],source[rows],
            unit[rows],np.ones(len(rows),dtype=bool),kernel,cohort_id=cohort[rows])
        fitted["metadata"].update({"known_period_rows":reference["known_period_rows"],
                                   "distributional_period_rows":reference["distributional_period_rows"]})
        prior.append(fitted["background_phase_log_prior"]);metadata.append(fitted["metadata"])
    return {"case_index":cases,"background_phase_log_prior":np.stack(prior),
            **kernel,"metadata":metadata}


def _hb_common_null_log_evidence(bundle,tau):
    times=bundle["time"];mask=bundle["mask"];period=bundle["period"]
    patterns,owner=np.unique(mask,axis=0,return_inverse=True)
    constants=np.zeros(len(patterns))
    for layout,pattern in enumerate(patterns):
        observed,trend,_,_=_layout_geometry(times,pattern,float(tau),period[:1])
        gaps=np.diff(times[observed])
        logdet_whitening=0. if tau==0. else -.5*np.log(-np.expm1(-2.*gaps/tau)).sum()
        constants[layout]=logdet_whitening-.5*np.linalg.slogdet(trend.T@trend)[1]
    energy=np.asarray(bundle["whitened_energy"],dtype=float)
    value=constants[owner]-.5*bundle["effective_dof"]*np.log(np.maximum(energy,np.finfo(float).tiny))
    return np.where(energy>0.,value,0.)


def build_noise_mixture_hb_observation_bundle(frame,period,tau_grid=None,record_chunk=64):
    """Retain the full discrete noise support under a common measurement null.

    Noise evidence integrates an aperiodic model, one H1+H2 clock and two H1+H2
    clocks. Each conditional source distribution is retained separately, then
    mixed before source/cohort inference. The task calibration may update the
    noise prior using permitted source references. No reference is used here.
    """
    import time as clock
    period=np.asarray(period,dtype=float)
    tau_grid=(DEFAULT_TAU_GRID*np.sqrt(period[0]*period[-1])/24.
              if tau_grid is None else np.asarray(tau_grid,dtype=float))
    components=[];null=[];measurement=[];single=[];start=clock.perf_counter();k=len(period)
    for tau in tau_grid:
        bundle=build_hb_observation_bundle(frame,period,tau_grid=np.asarray([tau]),record_chunk=record_chunk)
        ln0=_hb_common_null_log_evidence(bundle,float(tau))
        one=logsumexp(bundle["bf_single_h2"],axis=1)-np.log(k)
        two=logsumexp(bundle["bf_joint_h2_pair"].reshape(len(ln0),-1),axis=1)-2.*np.log(k)
        measurement.append(ln0+logsumexp(np.stack([np.zeros_like(one),one,two]),axis=0)-np.log(3.))
        single.append(ln0+logsumexp(bundle["bf_single"],axis=1)-np.log(k))
        components.append(bundle);null.append(ln0)
        print("NOISE_COMPONENT_COMPLETE","tau",float(tau),"records",len(ln0),"seconds",clock.perf_counter()-start,flush=True)
    weight=np.stack(measurement,axis=1);weight-=logsumexp(weight,axis=1,keepdims=True)
    no_information=np.all((~components[0]["mask"])|(components[0]["signal"]==0.),axis=1)
    weight[no_information]=-np.log(len(tau_grid))
    output=dict(components[0]);choice=np.argmax(weight,axis=1);row=np.arange(len(choice))
    row_keys=("effective_dof","bf_single","bf_coherent_peer","peer_coherence_weight","phase_align",
              "bf_fwl_pair","half_split_coherence","alias_h2_penalty","incoherent_peer_mean_bf",
              "bf_own_perp_peer","own_peer_log_ratio","bf_single_h2","bf_joint_h2_pair",
              "whitened_energy","peer_coverage","peer_valid")
    for key in row_keys:
        output[key]=np.stack([component[key] for component in components],axis=1)[row,choice]
    for index,bundle in enumerate(components):
        output.update({f"noise{index}__{key}":value for key,value in bundle.items()})
    output.update(noise_component_count=np.asarray(len(components)),noise_component_tau=tau_grid,
        noise_base_parameter_count=np.asarray(36),noise_component_log_weight=weight,
        noise_no_input_information=no_information,
        noise_component_log_null=np.stack(null,axis=1),noise_single_clock_log_evidence=np.stack(single,axis=1),
        tau_grid=tau_grid,tau_profile=np.stack(measurement,axis=1),
        noise_component_mean_tau=np.exp(weight)@tau_grid,tau_selected=tau_grid[choice],
        observation_noise_policy=np.asarray("common_null_M0_H2_H2pair_noise_posterior_mixture"),
        tau_selected_usage=np.asarray("MAP_geometry_diagnostic_only; prediction_retains_all_noise_components"),
        noise_measurement_model=np.asarray(["aperiodic","one_H1_H2_clock","two_H1_H2_clocks"]),
        noise_model_count_prior=np.full(3,1./3.),noise_tau_prior=np.full(len(tau_grid),1./len(tau_grid)))
    return output


def source_reference_relative_h2_phase_mass(
        reference_signal, reference_mask, time, period,
        period_log_likelihood=None, null_probability=None,
        known_period=None, known_period_mask=None, bins=24,
        record_chunk=64, period_logq_includes_null=True,return_moments=False):
    """Relative-H2 measurement mass for already-gathered reference rows.

    Known periods use the unchanged joint-H2 IID-OLS extractor at their actual
    supplied T. Unknown periods require a complete discrete log probability (or
    log score) on ``period`` and an explicit null probability. The default
    teacher law is q_total(P) = p0 / n_period + (1-p0) * q_signal(P), matching
    source_period_reference_evidence. Set period_logq_includes_null=False only
    for an already signal-conditional distribution. No reference period is fit.

    The phase grid, pi-polarity symmetry, variance and rank rules are those of
    extract_known_t_reference_phase and _phase_wrapped_mass. Internal support
    expansion is computational only: measurement_mass retains exactly R rows.
    Fully null or phase-unidentifiable rows stay uniform and retain their later
    source/unit budget. No SNR threshold is added.
    """
    signal = np.asarray(reference_signal, dtype=np.float64)
    mask = np.asarray(reference_mask, dtype=bool)
    if signal.ndim != 2 or mask.shape != signal.shape:
        raise ValueError("reference signal and mask must share shape (R,T)")
    n, n_time = signal.shape
    candidates = np.asarray(period, dtype=np.float64).reshape(-1)
    if (not len(candidates) or not np.all(np.isfinite(candidates))
            or np.any(candidates <= 0.0)):
        raise ValueError("period support must contain finite positive actual periods")
    if int(bins) < 2 or int(record_chunk) < 1:
        raise ValueError("bins and record_chunk must be positive (bins at least two)")
    coordinates = np.asarray(time, dtype=np.float64)
    if not ((coordinates.ndim == 1 and coordinates.shape == (n_time,))
            or coordinates.shape == signal.shape):
        raise ValueError("time must be the shared axis or one actual axis per reference")
    scalar = (np.full(n, np.nan) if known_period is None
              else np.asarray(known_period, dtype=np.float64).reshape(-1))
    if scalar.shape != (n,):
        raise ValueError("known_period must have one value per reference")
    known = (np.isfinite(scalar) & (scalar > 0.0) if known_period_mask is None
             else np.asarray(known_period_mask, dtype=bool).reshape(-1))
    if known.shape != (n,):
        raise ValueError("known_period_mask must have one entry per reference")
    phase_grid = (np.arange(int(bins), dtype=np.float64) + 0.5) * np.pi / int(bins)
    mass = np.full((n, int(bins)), 1.0 / int(bins), dtype=np.float64)
    null_used = np.zeros(n, dtype=np.float64)
    if return_moments:
        raw_power_rows = np.zeros((n, 2), dtype=np.float64)
        error_power_rows = np.zeros((n, 2), dtype=np.float64)
        even_moment_rows = np.zeros(n, dtype=np.complex128)
        power_available_mass = np.zeros(n, dtype=np.float64)
        phase_information_mass = np.zeros(n, dtype=np.float64)
    known_rows = np.flatnonzero(known)
    if len(known_rows):
        actual_time = coordinates if coordinates.ndim == 1 else coordinates[known_rows]
        fitted = extract_known_t_reference_phase(
            signal[known_rows], mask[known_rows], actual_time, scalar[known_rows],
            phase_kind="relative_h2",return_power=return_moments)
        if return_moments:
            raw_power_rows[known_rows] = fitted["harmonic_raw_power"]
            error_power_rows[known_rows] = fitted["harmonic_OLS_error_power"]
            power_available_mass[known_rows] = fitted["harmonic_power_available"].astype(float)
            identifiable = fitted["valid"]
            even_moment_rows[known_rows] = np.where(identifiable,
                np.exp(2j * fitted["relative_phase_chi"] - 2. * fitted["relative_phase_variance"]), 0.)
            phase_information_mass[known_rows] = identifiable.astype(float)
        mass[known_rows] = _phase_wrapped_mass(
            fitted["relative_phase_chi"], fitted["relative_phase_variance"], phase_grid, int(bins))
    unknown_rows = np.flatnonzero(~known)
    signal_probability = np.zeros((n, len(candidates)), dtype=np.float64)
    if len(unknown_rows):
        if null_probability is None:
            raise ValueError("unknown reference periods require explicit null_probability")
        null = np.asarray(null_probability, dtype=np.float64).reshape(-1)
        if (null.shape != (n,) or not np.all(np.isfinite(null[unknown_rows]))
                or np.any((null[unknown_rows] < 0.0) | (null[unknown_rows] > 1.0))):
            raise ValueError("null_probability must be finite in [0,1] for each unknown row")
        null_used[unknown_rows] = null[unknown_rows]
        active_rows = unknown_rows[null[unknown_rows] < 1.0]
        if len(active_rows):
            if period_log_likelihood is None:
                raise ValueError("non-null unknown periods require the complete logq_ref support")
            logq = np.asarray(period_log_likelihood, dtype=np.float64)
            if logq.shape != (n, len(candidates)):
                raise ValueError("logq_ref must have shape (R,number_of_periods)")
            normalizer = logsumexp(logq[active_rows], axis=1, keepdims=True)
            if not np.all(np.isfinite(normalizer)):
                raise ValueError("non-null reference rows need nonempty finite period support")
            probability = np.exp(logq[active_rows] - normalizer)
            if period_logq_includes_null:
                residual = probability - null[active_rows, None] / len(candidates)
                tolerance = (128.0 * np.finfo(np.float64).eps
                             * np.maximum(probability.max(axis=1), 1.0 / len(candidates)))
                if np.any(residual < -tolerance[:, None]):
                    raise ValueError("teacher logq and p0 disagree with the uniform-null mixture law")
                residual = np.maximum(residual, 0.0)
                total = residual.sum(axis=1, keepdims=True)
                if np.any((total[:, 0] == 0.0) & (1.0 - null[active_rows] > tolerance)):
                    raise ValueError("teacher has no recoverable signal-period mass")
                probability = np.divide(residual, total, out=np.zeros_like(residual), where=total > 0.0)
            signal_probability[active_rows] = probability
        work_rows = unknown_rows[(null_used[unknown_rows] < 1.0)
                                 & (signal_probability[unknown_rows].sum(axis=1) > 0.0)]
        for start in range(0, len(work_rows), int(record_chunk)):
            rows = work_rows[start:start + int(record_chunk)]
            flat_signal = np.repeat(signal[rows], len(candidates), axis=0)
            flat_mask = np.repeat(mask[rows], len(candidates), axis=0)
            actual_time = (coordinates if coordinates.ndim == 1
                           else np.repeat(coordinates[rows], len(candidates), axis=0))
            fitted = extract_known_t_reference_phase(
                flat_signal, flat_mask, actual_time, np.tile(candidates, len(rows)),
                phase_kind="relative_h2",return_power=return_moments)
            if return_moments:
                probability_weight = (1. - null_used[rows, None]) * signal_probability[rows]
                raw_power_rows[rows] = np.einsum("rp,rph->rh", probability_weight,
                    fitted["harmonic_raw_power"].reshape(len(rows), len(candidates), 2), optimize=True)
                error_power_rows[rows] = np.einsum("rp,rph->rh", probability_weight,
                    fitted["harmonic_OLS_error_power"].reshape(len(rows), len(candidates), 2), optimize=True)
                power_available_mass[rows] = np.sum(probability_weight * fitted["harmonic_power_available"].reshape(len(rows), len(candidates)), axis=1)
                identifiable = fitted["valid"].reshape(len(rows), len(candidates))
                exact_even = np.exp(2j * fitted["relative_phase_chi"] - 2. * fitted["relative_phase_variance"]).reshape(len(rows), len(candidates))
                even_moment_rows[rows] = np.sum(probability_weight * np.where(identifiable, exact_even, 0.), axis=1)
                phase_information_mass[rows] = np.sum(probability_weight * identifiable, axis=1)
            conditional_mass = _phase_wrapped_mass(
                fitted["relative_phase_chi"], fitted["relative_phase_variance"],
                phase_grid, int(bins)).reshape(len(rows), len(candidates), int(bins))
            mixed = np.einsum("rp,rpj->rj", signal_probability[rows], conditional_mass, optimize=True)
            mass[rows] = (null_used[rows, None] / int(bins)
                          + (1.0 - null_used[rows, None]) * mixed)
            informative = (fitted["valid"].reshape(len(rows), len(candidates))
                           & (signal_probability[rows] > 0.0)).any(axis=1)
            mass[rows[~informative]] = 1.0 / int(bins)
    result = {"measurement_mass": mass, "phase_grid": phase_grid,
            "known_period_mask": known, "known_period_rows": int(known.sum()),
            "distributional_period_rows": int((~known).sum()),
            "null_probability_used": null_used,
            "period_support_size": int(len(candidates)),
            "period_logq_includes_null": bool(period_logq_includes_null),
            "reference_rows": int(n),
            "phase_convention": np.asarray("phi=atan2(-sin,cos); chi=phi2-2phi1; pi-periodic"),
            "metric": np.asarray("actual-coordinate joint-H2 IID-OLS reference measurement integrated over full period/null distribution")}
    if return_moments:
        result.update(reference_raw_harmonic_power=raw_power_rows,
                      reference_OLS_error_harmonic_power=error_power_rows,
                      reference_even_c2=even_moment_rows,
                      reference_power_available_mass=power_available_mass,
                      reference_phase_information_mass=phase_information_mass,
                      reference_moment_semantics=np.asarray("one original source row; full signal-period mixture plus zero-information null; exact exp(2j*chi-2*phase_variance), not a phase-bin approximation; population powers remain raw and OLS-error separated"))
    return result


def build_temporal_source_transfer_statistics(source_statistics, period_scale, lag_fractions=None):
    """Continuous-time delay operators on own/LOO-peer/quadrature waveforms.

    This changes the source measurement space, rather than rescaling a period
    readout. The default 17 delays span one geometric-center candidate period.
    Linear interpolation only uses available bracketing No coordinates. Missing
    or out-of-window lag features are zero; original output coordinates remain.
    The central own channel is the deterministic identity initialization.
    """
    stat = source_statistics
    time = np.asarray(stat['time'], dtype=float)
    basis = np.asarray(stat['source_raw_basis'], dtype=float)
    mask = np.asarray(stat['source_common_mask'], dtype=bool)
    fractions = np.linspace(-.5, .5, 17) if lag_fractions is None else np.asarray(lag_fractions, dtype=float)
    delays = fractions * float(period_scale)
    location = time[:, None] - delays[None, :]
    right = np.searchsorted(time, location, side='right').clip(1, len(time) - 1)
    left = right - 1
    fraction = (location - time[left]) / (time[right] - time[left])
    available = (mask[:, left] & mask[:, right]
                 & (location[None] >= time[0]) & (location[None] <= time[-1]))
    features = ((1. - fraction[None, :, :, None]) * basis[:, left, :]
                + fraction[None, :, :, None] * basis[:, right, :])
    features = np.where(available[..., None], features, 0.).reshape(len(basis), len(time), -1)
    # Identity uses the actual own sample, even if its neighboring coordinate is missing.
    central = int(np.argmin(abs(fractions))) * basis.shape[-1]
    if float(fractions[np.argmin(abs(fractions))]) != 0.:
        raise ValueError('temporal source operator must include zero delay')
    features[:, :, central:central + 3] = basis
    scale = np.sqrt(np.maximum(np.asarray(stat['source_covariance'])[:, 0, 0], np.finfo(float).tiny))
    features = features / scale[:, None, None]
    return {'source_statistics': stat, 'features': features, 'lag_fractions': fractions,
            'delays': delays, 'period_scale': float(period_scale), 'identity_index': central,
            'No_energy_scale': scale, 'time': time, 'mask': mask,
            'feature_semantics': 'continuous physical delays x own/LOO-peer/Hilbert-peer; No-only zero-fill missing delay features'}


def fit_temporal_source_transfer(transfer_statistics, reference_signal, reference_index,
                                 reference_source_id, independent_unit, ridge=.1):
    """Unit-balanced paired source reconstruction in the original No OU metric.

    Gather legal reference rows before calling. Each reference is normalized by
    its own OU residual energy, so source amplitude is not a training target.
    A single convex normal equation learns the signed temporal transfer. The
    identity-centered ridge is scaled by independent units, not time points.
    """
    stats = transfer_statistics
    original = stats['source_statistics']
    index = np.asarray(reference_index, dtype=int)
    target = np.asarray(reference_signal, dtype=float)
    time = stats['time']
    dimension = stats['features'].shape[-1]
    if target.shape != (len(index), len(time)) or len(index) == 0:
        raise ValueError('paired temporal source references must cover their actual No time grid')
    source = np.asarray(reference_source_id).astype(str)[index]
    unit = np.asarray(independent_unit).astype(str)[index]
    keys, code = np.unique(np.column_stack([unit, source]), axis=0, return_inverse=True)
    unit_names, source_unit = np.unique(keys[:, 0], return_inverse=True)
    source_per_unit = np.bincount(source_unit)
    duplicates = np.bincount(code)
    weight = 1. / (len(unit_names) * source_per_unit[source_unit[code]] * duplicates[code])
    grams = np.zeros((len(index), dimension, dimension)); crosses = np.zeros((len(index), dimension))
    counts = np.zeros(len(index), dtype=int)
    for row, record in enumerate(index):
        common = stats['mask'][record] & np.isfinite(target[row])
        observed = np.flatnonzero(common)
        if len(observed) < _MIN_POINTS:
            raise ValueError('a permitted reference has insufficient common measured coordinates')
        tau = float(original['source_tau'][record])
        _, trend, inverse, _ = _layout_geometry(time, common, tau, np.asarray(original['period']))
        combined = np.column_stack([stats['features'][record], np.where(common, target[row], 0.)])
        white = ou_whiten(combined[None], time, common[None], np.asarray([tau]))[0, observed]
        residual = white - trend @ (inverse @ (trend.T @ white))
        x = residual[:, :-1]; ref = residual[:, -1]
        ref_energy = float(ref @ ref)
        if ref_energy <= np.finfo(float).tiny:
            raise ValueError('a permitted temporal source reference has zero OU residual energy')
        ref = ref / np.sqrt(ref_energy)
        grams[row] = x.T @ x; crosses[row] = x.T @ ref; counts[row] = len(observed)
    identity = np.zeros(dimension); identity[stats['identity_index']] = 1.
    penalty = float(ridge) / len(unit_names)
    precision = np.einsum('n,nab->ab', weight, grams) + penalty * np.eye(dimension)
    rhs = weight @ crosses + penalty * identity
    coefficient = np.linalg.solve(precision, rhs)
    loss_by_source = (1. - 2. * crosses @ coefficient
                      + np.einsum('a,nab,b->n', coefficient, grams, coefficient))
    loss = float(.5 * (weight @ loss_by_source) + .5 * penalty * np.sum((coefficient - identity) ** 2))
    return {'coefficient': coefficient, 'ridge': float(ridge), 'effective_ridge': penalty,
            'reference_index': index, 'reference_weight': weight, 'reference_count': counts,
            'independent_source_count': len(keys), 'effective_training_units': len(unit_names),
            'source_reconstruction_mse': float(weight @ loss_by_source), 'objective_value': loss,
            'normal_equation_residual': float(np.max(abs(precision @ coefficient - rhs))),
            'schema': 'respi_paired_temporal_source_transfer_v1'}


def apply_temporal_source_transfer(transfer_statistics, coefficient):
    """Source reconstruction and H2 recognition scores, not a new raw measurement.

    The existing harmonic-projection routine is reused on model reconstructions.
    Its output is a recognition score; the temporal filter changes noise, so no
    transformed-OU likelihood identity is asserted. Reference period calibration
    is responsible for its probabilistic readout.
    """
    signal = np.einsum('ntd,d->nt', transfer_statistics['features'], np.asarray(coefficient, dtype=float))
    stat = transfer_statistics['source_statistics']
    projection = source_filter_ou_reference_statistics(stat, signal, np.arange(len(signal)))
    return {'source_signal': signal,
            'period_log_score': projection['reference_log_likelihood_h2'],
            'source_count': projection['reference_count'], 'time': transfer_statistics['time'],
            'mask': transfer_statistics['mask'],
            'score_semantics': 'H2 recognition evidence on predicted source; same No OU projection; not a calibrated transformed-noise likelihood'}


def fit_source_transfer_period_density(log_score, period, reference, train_mask, qualified,
                                       reference_source_id, independent_unit, ridge=.1, maxiter=900):
    """Same scalar-reference budget, proper NLL+CRPS and one positive temperature."""
    import torch
    from scipy.optimize import minimize
    from respi_hb_model import (_supervision_weights, reference_source_potential,
                                target_period_mass, discrete_crps)
    info = _supervision_weights(train_mask, reference, qualified, reference_source_id, independent_unit)
    distribution = reference_source_potential(period, reference, info['train'], reference_source_id, independent_unit, row_weight=info['weight'])
    rho = distribution['log_source_reference_potential']
    p = torch.as_tensor(period, dtype=torch.float64)
    score = torch.as_tensor(log_score, dtype=torch.float64)
    logrho = torch.as_tensor(rho, dtype=torch.float64)
    target = torch.as_tensor(target_period_mass(period, reference), dtype=torch.float64)
    refs = torch.as_tensor(np.where(np.isfinite(reference), reference, period[0]), dtype=torch.float64)
    weight = torch.as_tensor(info['weight'], dtype=torch.float64)
    scale = torch.as_tensor(float(np.sqrt(period[0] * period[-1])), dtype=torch.float64)
    penalty = float(ridge) / info['effective_training_units']
    def objective(value):
        theta = torch.tensor(float(value[0]), dtype=torch.float64, requires_grad=True)
        logq = torch.log_softmax(theta.exp() * score + logrho[None], dim=1)
        q = logq.exp()
        loss = (weight * (-(target * logq).sum(1) + discrete_crps(q, p, refs, scale))).sum() + .5 * penalty * theta.square()
        gradient, = torch.autograd.grad(loss, theta)
        return float(loss.detach()), np.asarray([float(gradient)])
    fit = minimize(objective, np.zeros(1), jac=True, method='L-BFGS-B',
                   options={'maxiter': int(maxiter), 'gtol': 1e-7, 'ftol': 1e-11})
    logits = np.exp(fit.x[0]) * np.asarray(log_score) + rho[None]
    logq = logits - logsumexp(logits, axis=1, keepdims=True)
    return {'posterior': np.exp(logq), 'estimate': np.exp(logq) @ np.asarray(period),
            'log_temperature': fit.x, 'log_source_reference_potential': rho,
            'success': bool(fit.success), 'iterations': int(fit.nit), 'objective_value': float(fit.fun),
            'gradient_norm': float(np.linalg.norm(fit.jac)), 'reference_info': info}


def _conditioned_temporal_source_design(transfer_statistics):
    """Keep each own waveform; learn a context-dependent peer subtraction."""
    stats = transfer_statistics; base = stats['source_statistics']
    n, t, _ = stats['features'].shape; lags = len(stats['lag_fractions'])
    delayed = stats['features'].reshape(n, t, lags, 3)[..., 1:]
    context = np.column_stack([np.ones(n), np.asarray(base['source_quality'], dtype=float)])
    features = (context[:, None, :, None, None] * delayed[:, :, None]).reshape(n, t, -1)
    own = np.asarray(base['source_raw_basis'])[:, :, 0] / stats['No_energy_scale'][:, None]
    peer = np.asarray(base['source_raw_basis'])[:, :, 1:] / stats['No_energy_scale'][:, None, None]
    offset = own - np.einsum('ntc,nc->nt', peer, np.asarray(base['source_nuisance_coefficient']))
    return features, offset, context


def fit_conditioned_temporal_source_transfer(transfer_statistics, reference_signal, reference_index,
                                             reference_source_id, independent_unit, ridge=.1, maxiter=900):
    """Profile scale/sign per reference while learning temporal peer cancellation.

    Source = own - fitted_No_peer + contextual temporal restoration. Unlike a
    shared MSE filter, it cannot discard the private own waveform as a zero-mean
    nuisance merely because optical source amplitudes vary between records.
    Zero-delay restoration is the instantaneous source-preservation ablation.
    """
    from scipy.optimize import minimize
    stats = transfer_statistics; original = stats['source_statistics']
    features, offset, context = _conditioned_temporal_source_design(stats)
    index = np.asarray(reference_index, dtype=int); target = np.asarray(reference_signal, dtype=float)
    time = stats['time']; dimension = features.shape[-1]
    source = np.asarray(reference_source_id).astype(str)[index]
    unit = np.asarray(independent_unit).astype(str)[index]
    keys, code = np.unique(np.column_stack([unit, source]), axis=0, return_inverse=True)
    units, source_unit = np.unique(keys[:, 0], return_inverse=True)
    weight = 1. / (len(units) * np.bincount(source_unit)[source_unit[code]] * np.bincount(code)[code])
    gram = np.zeros((len(index), dimension, dimension)); cross = np.zeros((len(index), dimension))
    baseline_cross = np.zeros((len(index), dimension)); baseline_energy = np.zeros(len(index)); baseline_match = np.zeros(len(index))
    for row, record in enumerate(index):
        common = stats['mask'][record] & np.isfinite(target[row]); observed = np.flatnonzero(common)
        if len(observed) < _MIN_POINTS:
            raise ValueError('permitted source reference has insufficient common observed coordinates')
        tau = float(original['source_tau'][record])
        _, trend, inverse, _ = _layout_geometry(time, common, tau, np.asarray(original['period']))
        combined = np.column_stack([features[record], offset[record], np.where(common, target[row], 0.)])
        white = ou_whiten(combined[None], time, common[None], np.asarray([tau]))[0, observed]
        residual = white - trend @ (inverse @ (trend.T @ white))
        x = residual[:, :-2]; own = residual[:, -2]; ref = residual[:, -1]
        energy = float(ref @ ref)
        if energy <= np.finfo(float).tiny:
            raise ValueError('permitted source reference has zero residual energy')
        ref = ref / np.sqrt(energy)
        gram[row] = x.T @ x; cross[row] = x.T @ ref
        baseline_cross[row] = x.T @ own; baseline_energy[row] = own @ own; baseline_match[row] = own @ ref
    initial_delta = (np.linalg.pinv(context[index].T @ (weight[:, None] * context[index]))
                     @ (context[index].T @ (weight[:, None] * original['source_nuisance_coefficient'][index])))
    initial = np.zeros((2, len(stats['lag_fractions']), 2))
    initial[:, stats['identity_index'] // 3, :] = initial_delta
    penalty = float(ridge) / len(units)
    def objective(theta, readout=False):
        product = np.einsum('nab,b->na', gram, theta) + baseline_cross
        energy = (baseline_energy + 2. * baseline_cross @ theta
                  + np.einsum('a,nab,b->n', theta, gram, theta))
        energy = np.maximum(energy, np.finfo(float).tiny)
        matched = baseline_match + cross @ theta
        r2 = matched ** 2 / energy
        if readout:
            return np.clip(r2, 0., 1.)
        derivative = 2. * matched[:, None] * cross / energy[:, None] - 2. * r2[:, None] * product / energy[:, None]
        derivative *= ((r2 > 0.) & (r2 < 1.))[:, None]
        loss = float(weight @ (1. - np.clip(r2, 0., 1.)) + .5 * penalty * np.sum(theta ** 2))
        gradient = -(weight @ derivative) + penalty * theta
        return loss, gradient
    fit = minimize(objective, initial.ravel(), jac=True, method='L-BFGS-B',
                   options={'maxiter': int(maxiter), 'ftol': 1e-11, 'gtol': 1e-7})
    return {'coefficient': fit.x, 'source_reconstruction_mse': float(weight @ (1. - objective(fit.x, True))),
            'source_fit_metric': 'scale/sign-profiled normalized residual MSE = 1 - paired source R2',
            'gradient_norm': float(np.linalg.norm(fit.jac)), 'objective_value': float(fit.fun),
            'success': bool(fit.success), 'iterations': int(fit.nit), 'reference_index': index,
            'reference_weight': weight, 'effective_training_units': len(units), 'independent_source_count': len(keys),
            'schema': 'respi_conditioned_temporal_source_transfer_v1'}


def apply_conditioned_temporal_source_transfer(transfer_statistics, coefficient):
    features, offset, _ = _conditioned_temporal_source_design(transfer_statistics)
    signal = offset + np.einsum('ntd,d->nt', features, np.asarray(coefficient, dtype=float))
    stat = transfer_statistics['source_statistics']
    projection = source_filter_ou_reference_statistics(stat, signal, np.arange(len(signal)))
    return {'source_signal': signal, 'period_log_score': projection['reference_log_likelihood_h2'],
            'mask': transfer_statistics['mask'], 'time': transfer_statistics['time'],
            'score_semantics': 'H2 recognition on conditioned source reconstruction; proper-score temperature trained on legal references'}


def fit_reference_source_orbit(reference_signal, reference_mask, time, reference_period,
                                reference_source_id, independent_unit, harmonics=4):
    """Unit-balanced, phase-aligned source-cycle template from gathered references.

    Candidate periods never come from a query reference. Published training
    periods express each reference in cycle coordinates; its first harmonic
    fixes the arbitrary phase origin. A separate query phase is marginalized,
    so No and the optical source estimate need not have the same phase/gain.
    """
    from source_assignment_unified import detrend
    values = np.asarray(reference_signal, dtype=float); mask = np.asarray(reference_mask, dtype=bool)
    t = np.asarray(time, dtype=float); period = np.asarray(reference_period, dtype=float)
    count, length = values.shape; H = int(harmonics)
    if mask.shape != values.shape or period.shape != (count,) or not np.isfinite(period).all():
        raise ValueError('source orbit references need actual masks and permitted known periods')
    order = np.arange(1, H + 1)
    angle = 2. * np.pi * t[None, :, None] / period[:, None, None] * order[None, None]
    raw = np.stack([np.cos(angle), np.sin(angle)], axis=-1).reshape(count, length, 2 * H)
    y = detrend(values, t, mask)
    design = detrend(raw.transpose(0, 2, 1).reshape(count * 2 * H, length), t,
                     np.repeat(mask, 2 * H, axis=0)).reshape(count, 2 * H, length).transpose(0, 2, 1)
    gram = np.einsum('nti,ntj->nij', design, design, optimize=True)
    rhs = np.einsum('nti,nt->ni', design, y, optimize=True)
    inverse, rank = _psd_inverse_and_rank(gram)
    beta = np.einsum('nij,nj->ni', inverse, rhs, optimize=True).reshape(count, H, 2)
    coefficient = beta[:, :, 0] - 1j * beta[:, :, 1]
    phase = np.angle(coefficient[:, 0])
    aligned = coefficient * np.exp(-1j * phase[:, None] * order[None])
    norm = np.sqrt(np.sum(abs(aligned) ** 2, axis=1))
    normalized = np.divide(aligned, norm[:, None], out=np.zeros_like(aligned), where=norm[:, None] > 0.)
    source = np.asarray(reference_source_id).astype(str); unit = np.asarray(independent_unit).astype(str)
    keys, code = np.unique(np.column_stack([unit, source]), axis=0, return_inverse=True)
    units, source_unit = np.unique(keys[:, 0], return_inverse=True)
    weight = 1. / (len(units) * np.bincount(source_unit)[source_unit[code]] * np.bincount(code)[code])
    mean = weight @ normalized
    return {'source_cycle_coefficient': mean, 'harmonics': H, 'reference_weight': weight,
            'reference_row_count': count, 'independent_source_count': len(keys), 'effective_training_units': len(units),
            'coefficient_rank': rank, 'source_harmonic_power': abs(mean) ** 2,
            'source_template_norm': float(np.linalg.norm(mean)),
            'shape_semantics': 'phase-aligned normalized training-source cycle; no No-to-source amplitude or phase identity'}


def prepare_source_orbit_conditional_geometry(obs_bundle, harmonics=4):
    """No-only canonical geometry for rank-one FG templates against H2 BG clocks."""
    time = np.asarray(obs_bundle['time'], dtype=float); mask = np.asarray(obs_bundle['mask'], dtype=bool)
    y = np.asarray(obs_bundle['signal'], dtype=float); period = np.asarray(obs_bundle['period'], dtype=float)
    H = int(harmonics); harmonic_period = (period[:, None] / np.arange(1, H + 1)[None]).ravel()
    tau_grid = np.asarray(obs_bundle.get('noise_component_tau', [0.]), dtype=float)
    patterns, pattern_index = np.unique(mask, axis=0, return_inverse=True)
    layouts = []
    for noise, tau in enumerate(tau_grid):
        for code, pattern in enumerate(patterns):
            rows = np.flatnonzero(pattern_index == code)
            observed, trend, inverse, residual = _layout_geometry(time, pattern, float(tau), harmonic_period)
            design = residual.reshape(len(observed), len(period), 2 * H)
            background = design[:, :, :4]
            white = ou_whiten(y[rows], time, mask[rows], np.full(len(rows), tau))[:, observed]
            yr = white - (white @ trend) @ inverse @ trend.T
            ff = np.einsum('tph,tpi->phi', design, design, optimize=True)
            cross = np.einsum('tph,tqb->phqb', design, background, optimize=True)
            bg = np.einsum('tqa,tqb->qab', background, background, optimize=True)
            invbg, rankbg = _psd_inverse_and_rank(bg)
            rhs = np.einsum('nt,tph->nph', yr, design, optimize=True)
            bg_rhs = rhs[:, :, :4]
            bg_beta = np.einsum('qab,nqb->nqa', invbg, bg_rhs, optimize=True)
            bg_energy = np.sum(yr ** 2, axis=1)[:, None] - np.einsum('nqa,nqa->nq', bg_rhs, bg_beta)
            layouts.append({'noise_index': noise, 'record_index': rows, 'fg_gram': ff, 'fg_bg_gram': cross,
                'background_inverse': invbg, 'background_rank': rankbg, 'rhs': rhs,
                'background_beta': bg_beta, 'background_residual_energy': np.maximum(bg_energy, 0.),
                'own_energy': np.sum(yr ** 2, axis=1), 'count': len(observed), 'tau': float(tau)})
    return {'layouts': layouts, 'period': period, 'harmonics': H, 'noise_component_tau': tau_grid,
            'n_record': len(y), 'trace_id': np.asarray(obs_bundle['trace_id']).astype(str),
            'time': time, 'mask': mask}


def apply_reference_source_orbit_conditional(geometry, source_model, phase_count=48, record_chunk=32):
    """Marginalized rank-one source-shape evidence after each candidate BG fit.

    FG phase is separate for every original record, never a shared cohort phase.
    Scale is integrated by the existing hyper-g/n prior; exact original point
    counts/conditional residual degrees of freedom are used, not an AR N_eff.
    This output is a source-role statistic. Combining it with the original No
    measurement is trained as conditional recognition, not independent data.
    """
    from scipy.interpolate import CubicHermiteSpline
    from scipy.special import logsumexp
    H = geometry['harmonics']; period = geometry['period']; P = len(period)
    coefficient = np.asarray(source_model['source_cycle_coefficient'], dtype=complex)
    if coefficient.shape != (H,):
        raise ValueError('source template harmonic coordinates differ from No geometry')
    phase = np.arange(int(phase_count)) * (2. * np.pi / int(phase_count))
    rotated = coefficient[None] * np.exp(1j * phase[:, None] * np.arange(1, H + 1)[None])
    beta = np.stack([rotated.real, -rotated.imag], axis=-1).reshape(len(phase), 2 * H)
    output = np.zeros((len(geometry['noise_component_tau']), geometry['n_record'], P, P))
    singles = np.zeros(output.shape[:3])
    for layout in geometry['layouts']:
        cross = np.einsum('ch,phqb->pcqb', beta, layout['fg_bg_gram'], optimize=True)
        full_gram = np.einsum('ch,phi,ci->pc', beta, layout['fg_gram'], beta, optimize=True)
        correction = np.einsum('pcqa,qab,pcqb->pcq', cross, layout['background_inverse'], cross, optimize=True)
        conditional_gram = np.maximum(full_gram[:, :, None] - correction, 0.)
        # Numerical column-rank test relative to the unprojected source column.
        supported = conditional_gram > _QUADRATURE_REL * np.maximum(full_gram[:, :, None], 1e-300)
        n = int(layout['count']); rows = layout['record_index']; noise = layout['noise_index']
        table_x = np.arange(_BF_TABLE_POINTS) * _BF_TABLE_STEP
        values, derivative = _hyperg_table(float(n), 1., float(n - 2))
        single_curve = CubicHermiteSpline(table_x, values, derivative)
        conditional_curves = {}
        for rank in np.unique(layout['background_rank']):
            values, derivative = _hyperg_table(float(n), 1., float(n - 2 - rank))
            conditional_curves[int(rank)] = CubicHermiteSpline(table_x, values, derivative)
        for start in range(0, len(rows), int(record_chunk)):
            stop = min(start + int(record_chunk), len(rows)); actual_rows = rows[start:stop]
            rhs = np.einsum('nph,ch->npc', layout['rhs'][start:stop], beta, optimize=True)
            energy = layout['own_energy'][start:stop, None, None] * full_gram[None]
            r2 = np.divide(rhs ** 2, energy, out=np.zeros_like(rhs), where=energy > 0.)
            single_bf = single_curve(-np.log(np.clip(1. - np.clip(r2, 0., 1.), 1e-9, 1.)))
            singles[noise, actual_rows] = logsumexp(single_bf, axis=2) - np.log(len(phase))
            conditional_rhs = rhs[:, :, :, None] - np.einsum('pcqb,nqb->npcq', cross, layout['background_beta'][start:stop], optimize=True)
            energy = conditional_gram[None] * layout['background_residual_energy'][start:stop, None, None]
            r2 = np.divide(conditional_rhs ** 2, energy, out=np.zeros_like(conditional_rhs), where=(energy > 0.) & supported[None])
            bf = np.zeros_like(r2)
            for rank, curve in conditional_curves.items():
                columns = np.flatnonzero(layout['background_rank'] == rank)
                x = -np.log(np.clip(1. - np.clip(r2[:, :, :, columns], 0., 1.), 1e-9, 1.))
                bf[:, :, :, columns] = curve(x)
            bf = np.where(supported[None], bf, 0.)
            output[noise, actual_rows] = logsumexp(bf, axis=2) - np.log(len(phase))
    return {'source_template_fwl_pair': output, 'source_template_single': singles,
            'phase_grid': phase, 'source_cycle_coefficient': coefficient,
            'statistics_semantics': 'source-shape conditional hyper-g/n evidence; phase quadrature; flexible H2 BG nuisance'}
