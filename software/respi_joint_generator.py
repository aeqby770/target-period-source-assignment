# SPDX-License-Identifier: MIT
"""Current-input joint source generator for reference-supervised recognition.

Actual-time OU/white/proper-trend statistics, low-rank shared/private source
coefficients, phase-orbit Gaussian mixtures and exact complete-data EM steps.
The fixed-period variational constructor uses every supplied pair probability.
No dataset paths, reference curves, training messages or experimental drivers
are part of this production module.
"""
import json
import math
import time
import numpy as np
import pandas as pd
import torch
import respi_hb_model as h

def _f(x):
    return x.to(dtype=torch.float64) if torch.is_tensor(x) else torch.as_tensor(x, dtype=torch.float64)


def ou_white_harmonic_statistics(time, value, mask, period, ou_variance, tau, white_variance, measurement_variance=None, trend_variance=10000.0):
    """Batched own-only sufficient statistics under one common colored-noise null.

    OU+white innovations are exact at the supplied actual times/missing mask.
    A proper intercept/slope covariance is marginalized by a rank-two update.
    Period may be [K] or [B,K] (e.g. distinct supplied Dirac reference periods).
    No harmonic coefficient or phase estimate is used as a training label.
    """
    y = _f(value)
    if y.ndim == 1:
        y = y[None, :]
    device = y.device
    t = torch.as_tensor(time, dtype=torch.float64, device=device)
    if t.ndim != 1 or t.numel() != y.shape[1]:
        raise ValueError('time must be the actual shared observation axis')
    observed = torch.as_tensor(mask, dtype=torch.bool, device=device)
    if observed.ndim == 1:
        observed = observed[None, :]
    if observed.shape != y.shape or not bool((observed.sum(1) > 2).all()):
        raise ValueError('each trajectory needs at least three observed coordinates')
    if bool((t[1:] <= t[:-1]).any()):
        raise ValueError('actual time coordinates must be strictly increasing')
    y = torch.where(observed, y, torch.zeros_like(y))
    B, T = y.shape
    periods = torch.as_tensor(period, dtype=torch.float64, device=device)
    if periods.ndim == 1:
        periods = periods[None, :].expand(B, -1)
    if periods.ndim != 2 or periods.shape[0] != B or (not bool((periods > 0).all())):
        raise ValueError('period must be positive [K] or [B,K]')
    K = periods.shape[1]
    count = observed.sum(1).to(torch.float64)
    center = (observed * t[None, :]).sum(1) / count
    distance = t[None, :] - center[:, None]
    tscale = torch.sqrt((observed * distance.square()).sum(1) / count).clamp_min(torch.finfo(torch.float64).tiny)
    trend = torch.stack([torch.ones_like(distance), distance / tscale[:, None]], dim=-1)
    angle = 2.0 * math.pi * t[None, :, None, None] / periods[:, None, :, None] * torch.arange(1, 3, dtype=torch.float64, device=device)[None, None, None, :]
    design = torch.stack([torch.cos(angle), torch.sin(angle)], dim=-1).reshape(B, T, K * 4)
    packed = torch.cat([y[:, :, None], trend, design], dim=2)
    ou = torch.as_tensor(ou_variance, dtype=torch.float64, device=device).reshape(())
    tau_value = torch.as_tensor(tau, dtype=torch.float64, device=device).reshape(())
    white = torch.as_tensor(white_variance, dtype=torch.float64, device=device).reshape(())
    if bool(ou < 0.0) or bool(white <= 0.0) or bool(tau_value < 0.0):
        raise ValueError('OU/white noise parameters are outside their covariance domain')
    error = torch.zeros_like(y) if measurement_variance is None else torch.as_tensor(measurement_variance, dtype=torch.float64, device=device)
    if error.ndim == 0:
        error = error.expand_as(y)
    elif error.ndim == 1 and error.shape[0] == B:
        error = error[:, None].expand_as(y)
    if error.shape != y.shape or bool((error < 0.0).any()):
        raise ValueError('measurement_variance must be scalar, per-record or B x T')
    state = torch.zeros((B, packed.shape[2]), dtype=torch.float64, device=device)
    state_variance = ou.expand(B)
    whitened = []
    logdet = torch.zeros(B, dtype=torch.float64, device=device)
    for index in range(T):
        if index:
            dt = t[index] - t[index - 1]
            phi = torch.zeros_like(tau_value) if float(tau_value.detach()) == 0.0 else torch.exp(-dt / tau_value)
            state = phi * state
            state_variance = phi.square() * state_variance + ou * (1.0 - phi.square())
        innovation = packed[:, index, :] - state
        variance = state_variance + white + error[:, index]
        gain = state_variance / variance
        active = observed[:, index]
        whitened.append(torch.where(active[:, None], innovation / variance.sqrt()[:, None], torch.zeros_like(innovation)))
        logdet = logdet + torch.where(active, variance.log(), torch.zeros_like(variance))
        state = torch.where(active[:, None], state + gain[:, None] * innovation, state)
        state_variance = torch.where(active, state_variance * (1.0 - gain), state_variance)
    z = torch.stack(whitened, dim=1)
    zy = z[:, :, 0]
    zx = z[:, :, 1:3]
    zh = z[:, :, 3:]
    tv = torch.as_tensor(trend_variance, dtype=torch.float64, device=device).reshape(())
    Gxx = zx.transpose(1, 2) @ zx + torch.eye(2, dtype=torch.float64, device=device)[None] / tv
    root = torch.linalg.cholesky(Gxx)
    xy = zx.transpose(1, 2) @ zy[:, :, None]
    xh = zx.transpose(1, 2) @ zh
    solve_y = torch.cholesky_solve(xy, root)
    solve_h = torch.cholesky_solve(xh, root)
    energy = zy.square().sum(1) - (xy * solve_y).sum((1, 2))
    gram = zh.transpose(1, 2) @ zh - xh.transpose(1, 2) @ solve_h
    rhs = (zh.transpose(1, 2) @ zy[:, :, None] - xh.transpose(1, 2) @ solve_y).squeeze(-1)
    logdet = logdet + 2.0 * tv.log() + 2.0 * torch.log(torch.diagonal(root, dim1=-2, dim2=-1)).sum(1)
    null = -0.5 * (energy + logdet + count * math.log(2.0 * math.pi))
    return {'gram': gram.reshape(B, K, 4, K, 4), 'rhs': rhs.reshape(B, K, 4), 'energy': energy, 'logdet_base': logdet, 'null': null, 'n_observed': count, 'period': periods, 'metric': 'own_actual_time_OU_white_proper_trend; no peer frequency measurement'}


def _tensor(value, reference):
    return torch.as_tensor(value, dtype=torch.float64, device=reference.device)


def _block_diagonal(a, b):
    batch = a.shape[:-2]
    return torch.cat([torch.cat([a, a.new_zeros(batch + (a.shape[-2], b.shape[-1]))], -1), torch.cat([a.new_zeros(batch + (b.shape[-2], a.shape[-1])), b], -1)], -2)


def _epoch_rotation(period, epoch):
    angle = 2.0 * torch.pi * epoch[..., None, None] / period[..., :, None] * period.new_tensor([1.0, 2.0])
    c, s = (angle.cos(), angle.sin())
    r = torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2)
    return _block_diagonal(_block_diagonal(r[..., 0, 0, :, :], r[..., 0, 1, :, :]), _block_diagonal(r[..., 1, 0, :, :], r[..., 1, 1, :, :]))


def _covariance_update(gram, diagonal):
    """(I+R G)^-1 R, including R=0; no sqrt(kappa) endpoint derivative."""
    matrix = torch.eye(gram.shape[-1], dtype=gram.dtype, device=gram.device) + diagonal[..., :, None] * gram
    sign, logdet = torch.linalg.slogdet(matrix)
    if not bool((sign > 0).all()) or not bool(torch.isfinite(logdet).all()):
        raise FloatingPointError('low-rank covariance update lost positive determinant')
    covariance = torch.linalg.solve(matrix, torch.diag_embed(diagonal))
    return (0.5 * (covariance + covariance.transpose(-1, -2)), logdet)


def local_source_canonical_terms(gram, rhs, energy, logdet_base, n_observed, loadings, kappa, source_diagonal):
    """Conditional log p(y_i|b) = c_i + b^T r_i - .5 b^T A_i b.

    C_private includes both (1-kappa_s)*g_is^2 source variances. U contains
    signed g but NOT sqrt(kappa); shared b prior is separately diag(kappa*D).
    Standard broadcasting supports [...,8,8]/[...,8] statistics, e.g. N x P x Q;
    use g/kappa[N,1,1,2] to share a record's parameters over candidate axes.
    Gram/rhs must already use the chosen common source epoch (helper above).
    """
    gram = torch.as_tensor(gram, dtype=torch.float64)
    rhs = _tensor(rhs, gram)
    energy = _tensor(energy, gram)
    logdet_base = _tensor(logdet_base, gram)
    n_observed = _tensor(n_observed, gram)
    g = _tensor(loadings, gram)
    k = _tensor(kappa, gram)
    d = _tensor(source_diagonal, gram)
    private_diagonal = ((1.0 - k) * g.square())[..., :, None] * d
    covariance, update_logdet = _covariance_update(gram, private_diagonal.flatten(-2))
    private_gram = gram - gram @ covariance @ gram
    private_gram = 0.5 * (private_gram + private_gram.transpose(-1, -2))
    private_rhs = rhs - (gram @ covariance @ rhs[..., :, None]).squeeze(-1)
    private_energy = energy - torch.einsum('...i,...ij,...j->...', rhs, covariance, rhs)
    private_logdet = logdet_base + update_logdet
    gg = g.repeat_interleave(4, dim=-1)
    return {'local_logpdf': -0.5 * (n_observed * math.log(2.0 * math.pi) + private_logdet + private_energy), 'canonical_rhs': gg * private_rhs, 'canonical_precision': gg[..., :, None] * private_gram * gg[..., None, :], 'private_energy': private_energy, 'private_logdet': private_logdet, 'private_gram': private_gram, 'private_rhs': private_rhs}


def cartesian_source_phase_factors(source_orbit_factor):
    """[2,M,4,3] source factors -> [M*M,8,6], BG phase varying fastest.

    Fixed three augmented latent coordinates per source are retained even when
    a physical factor loses rank. No rank threshold or epsilon is introduced.
    """
    source = torch.as_tensor(source_orbit_factor, dtype=torch.float64)
    if source.ndim != 4 or source.shape[0] != 2 or source.shape[2:] != (4, 3):
        raise ValueError('source_orbit_factor must be [2,M,4,3]')
    M = source.shape[1]
    foreground = source[0, :, None].expand(M, M, 4, 3).reshape(M * M, 4, 3)
    background = source[1, None].expand(M, M, 4, 3).reshape(M * M, 4, 3)
    return _block_diagonal(foreground, background)


def shared_phase_orbit_posterior(canonical_precision, canonical_rhs, phase_factors, kappa, source_physical_rank=None):
    """Gaussian+categorical update from ONE aggregate canonical S8/b8 per batch.

    S:[8,8] or [G,8,8], b:[8] or [G,8]; no actual group labels are required.
    L_phi:[C,8,6] has FG columns0:3/BG columns3:6; kappa:[2] or [G,2].
    A singleton record's exact period collapse may use candidate chunks as G;
    multiple-record inference aggregates S/b once per group, never per P/Q.
    The returned KL is joint KL(q(z,phi)||N(0,I6)*Uniform(phi)), not the KL of
    a moment-matched Gaussian beta. The mean is zero only in the prior.
    """
    S = torch.as_tensor(canonical_precision, dtype=torch.float64)
    if S.ndim == 2:
        S = S[None]
    if S.ndim != 3 or S.shape[-2:] != (8, 8):
        raise ValueError('canonical S must be [8,8] or [G,8,8]')
    b = _tensor(canonical_rhs, S)
    if b.ndim == 1:
        b = b[None]
    L = _tensor(phase_factors, S)
    k = _tensor(kappa, S)
    if b.shape != (len(S), 8) or L.ndim != 3 or L.shape[1:] != (8, 6):
        raise ValueError('canonical b[G,8] and phase factors[C,8,6] required')
    if k.shape == (2,):
        k = k[None].expand(len(S), -1)
    if k.shape != (len(S), 2) or bool(((k < 0) | (k > 1)).any()):
        raise ValueError('kappa must be [2] or [G,2] in [0,1]')
    if not all((bool(torch.isfinite(v).all()) for v in [S, b, L, k])):
        raise ValueError('finite phase-orbit inputs required')
    scaled = L[None] * k.sqrt().repeat_interleave(3, dim=-1)[:, None, None, :]
    C6 = torch.eye(6, dtype=S.dtype, device=S.device) + scaled.transpose(-1, -2) @ S[:, None] @ scaled
    root = torch.linalg.cholesky(C6)
    rhs = (scaled.transpose(-1, -2) @ b[:, None, :, None]).squeeze(-1)
    covariance = torch.cholesky_inverse(root)
    mean = torch.cholesky_solve(rhs[..., None], root).squeeze(-1)
    logdet = 2.0 * torch.log(torch.diagonal(root, dim1=-2, dim2=-1)).sum(-1)
    component_logZ = -0.5 * logdet + 0.5 * torch.sum(rhs * mean, dim=-1)
    logprior = -math.log(L.shape[0])
    normalizer = torch.logsumexp(component_logZ + logprior, dim=-1)
    logweight = component_logZ + logprior - normalizer[:, None]
    weight = logweight.exp()
    beta_mean = (scaled @ mean[..., None]).squeeze(-1)
    beta_covariance = scaled @ covariance @ scaled.transpose(-1, -2)
    component_second = beta_covariance + beta_mean[..., :, None] * beta_mean[..., None, :]
    total_mean = torch.einsum('gc,gci->gi', weight, beta_mean)
    total_second = torch.einsum('gc,gcij->gij', weight, component_second)
    total_covariance = total_second - total_mean[:, :, None] * total_mean[:, None, :]
    z_second = covariance + mean[..., :, None] * mean[..., None, :]
    latent_square = torch.diagonal(z_second, dim1=-2, dim2=-1).reshape(len(S), len(L), 2, 3).sum(-1)
    A = k * torch.einsum('gc,gcs->gs', weight, latent_square)
    gaussian_kl = 0.5 * (torch.diagonal(covariance, dim1=-2, dim2=-1).sum(-1) + mean.square().sum(-1) - 6.0 + logdet)
    categorical_kl = torch.sum(weight * (logweight - logprior), dim=-1)
    joint_kl = torch.sum(weight * gaussian_kl, dim=-1) + categorical_kl
    return {'shared_mean': total_mean.reshape(len(S), 2, 4), 'shared_covariance': 0.5 * (total_covariance + total_covariance.transpose(-1, -2)), 'shared_second': total_second, 'component_latent_mean': mean, 'component_latent_covariance': covariance, 'component_latent_second': z_second, 'component_log_normalizer': component_logZ, 'component_log_weight': logweight, 'component_weight': weight, 'log_normalizer': normalizer, 'component_gaussian_kl': gaussian_kl, 'categorical_kl': categorical_kl, 'joint_latent_kl': joint_kl, 'shared_mahalanobis': A, 'shared_latent_dimension': torch.tensor([3, 3], device=S.device), 'source_physical_rank': source_physical_rank, 'dimension_semantics': 'fixed3 augmented latent coordinates/source, not inferred physical factor rank', 'scope': 'source Gaussian phase mixture; N1 evidence can depend on kappa, unlike Gaussian ablation'}


def conditional_private_source_moments(base_gram, base_rhs, loadings, kappa, source_diagonal, shared_mean, shared_covariance):
    """Exact old-parameter q(epsilon|beta,T,y), averaged over Gaussian q(beta).

    All leading axes broadcast, e.g. N x P x Q. Gram/rhs use the declared epoch.
    Caller freezes these moments and qPeriod for one simultaneous EM M-step.
    No reference labels or source-presence assumptions enter this calculation.
    """
    G = torch.as_tensor(base_gram, dtype=torch.float64)
    b = _tensor(base_rhs, G)
    g = _tensor(loadings, G)
    k = _tensor(kappa, G)
    d = _tensor(source_diagonal, G)
    mean = _tensor(shared_mean, G)
    V = _tensor(shared_covariance, G)
    if mean.shape[-2:] == (2, 4):
        mean = mean.flatten(-2)
    gg = g.repeat_interleave(4, dim=-1)
    B = gg[..., :, None] * G * gg[..., None, :]
    bp = gg * b
    private_diagonal = ((1.0 - k)[..., :, None] * d).flatten(-2)
    Ve, _ = _covariance_update(B, private_diagonal)
    VeB = Ve @ B
    H = torch.eye(8, dtype=G.dtype, device=G.device) - VeB
    coefficient_mean = (Ve @ bp[..., :, None]).squeeze(-1) + (H @ mean[..., :, None]).squeeze(-1)
    coefficient_covariance = Ve + H @ V @ H.transpose(-1, -2)
    private_mean = coefficient_mean - mean
    private_covariance = Ve + VeB @ V @ VeB.transpose(-1, -2)
    return {'coefficient_mean': coefficient_mean, 'coefficient_covariance': coefficient_covariance, 'coefficient_second': coefficient_covariance + coefficient_mean[..., :, None] * coefficient_mean[..., None, :], 'private_mean': private_mean, 'private_covariance': private_covariance, 'private_second': private_covariance + private_mean[..., :, None] * private_mean[..., None, :]}


def _candidate_expectation(value, period_weight):
    w = _tensor(period_weight, value)
    if value.shape[:w.ndim] != w.shape or bool((w < 0).any()) or (not bool(torch.isfinite(w).all())):
        raise ValueError('period weights must match the record/candidate axes')
    axes = tuple(range(1, w.ndim))
    mass = w.sum(axes) if axes else w
    if not bool(torch.allclose(mass, torch.ones_like(mass), rtol=0.0, atol=64 * torch.finfo(w.dtype).eps)):
        raise ValueError('joint period weights must sum to one per original record')
    value = value * w.reshape(w.shape + (1,) * (value.ndim - w.ndim))
    return value.sum(axes) if axes else value


def em_loading_mstep(base_gram, base_rhs, moments, period_weight, previous_loadings=None):
    """Exact signed g update for frozen old moments, with the original N(0,I2) prior."""
    G = torch.as_tensor(base_gram, dtype=torch.float64)
    b = _tensor(base_rhs, G)
    mean = moments['coefficient_mean']
    second = moments['coefficient_second']
    a_candidate = (mean.reshape(mean.shape[:-1] + (2, 4)) * b.reshape(b.shape[:-1] + (2, 4))).sum(-1)
    C_candidate = (G.reshape(G.shape[:-2] + (2, 4, 2, 4)) * second.reshape(second.shape[:-2] + (2, 4, 2, 4))).sum((-3, -1))
    a = _candidate_expectation(a_candidate, period_weight)
    C = _candidate_expectation(C_candidate, period_weight)
    C = 0.5 * (C + C.transpose(-1, -2))
    g = torch.linalg.solve(C + torch.eye(2, dtype=G.dtype, device=G.device), a[..., :, None]).squeeze(-1)
    Qnew = (g * a).sum(-1) - 0.5 * torch.einsum('ni,nij,nj->n', g, C, g) - 0.5 * g.square().sum(-1)
    result = {'loadings': g, 'a': a, 'C': C, 'complete_Q_new_per_record': Qnew}
    if previous_loadings is not None:
        old = _tensor(previous_loadings, G)
        result['complete_Q_old_per_record'] = (old * a).sum(-1) - 0.5 * torch.einsum('ni,nij,nj->n', old, C, old) - 0.5 * old.square().sum(-1)
    return result


def maximize_kappa_complete_q(A, Bsum, record_count, rank, previous_kappa=None, shared_rank=None):
    """Small NumPy cubic maximization; no kappa/source-power clipping.

    Inputs [G,2], counts[G], private ranks[2]. shared_rank defaults to private
    for the original Gaussian law; GMM passes its fixed latent dimension3.
    Both ranks0 is unidentified and stays neutral .5.
    Active r needs A>0,B>0 for a finite open-interval maximizer. If either is
    exactly zero the complete Q has a boundary supremum, explicitly reported
    as an error rather than manufacturing an epsilon interior solution.
    """
    import numpy as np
    a = np.asarray(A, dtype=float)
    b = np.asarray(Bsum, dtype=float)
    n = np.asarray(record_count, dtype=float)
    r = np.asarray(rank, dtype=int)
    rs = r if shared_rank is None else np.asarray(shared_rank, dtype=int)
    if r.shape != (2,) or rs.shape != (2,) or np.any(r < 0) or np.any(rs < 0):
        raise ValueError('two nonnegative source dimensions required')
    old = None if previous_kappa is None else np.broadcast_to(np.asarray(previous_kappa, dtype=float), a.shape)
    values = np.full(a.shape, 0.5)
    qnew = np.zeros(a.shape)
    qold = np.zeros(a.shape)
    roots_all = []
    for group in range(a.shape[0]):
        roots_group = []
        for source in range(2):
            dimension = int(r[source])
            shared = int(rs[source])
            aa = float(a[group, source])
            bb = float(b[group, source])
            N = float(n[group])
            if dimension == 0 and shared == 0:
                roots_group.append([])
                continue
            if N <= 0 or aa < 0 or bb < 0:
                raise ValueError('nonnegative moments and positive record count required')
            if dimension == 0:
                if bb != 0.0 or shared == 0 or (not 0.0 < aa / shared < 1.0):
                    raise ValueError('no finite interior kappa maximum for this zero-private-dimension case')
                interior = np.asarray([aa / shared])
            elif shared == 0:
                if aa != 0.0 or not 0.0 < 1.0 - bb / (N * dimension) < 1.0:
                    raise ValueError('no finite interior kappa maximum for this zero-shared-dimension case')
                interior = np.asarray([1.0 - bb / (N * dimension)])
            elif not (aa > 0.0 and bb > 0.0):
                raise ValueError('active-source finite interior kappa M-step requires A>0,Bsum>0,N>0; zero moment has boundary supremum')
            else:
                polynomial = [-(shared + N * dimension), 2.0 * shared + aa + N * dimension - bb, -(shared + 2.0 * aa), aa]
                roots = np.roots(polynomial)
                real = roots[np.isreal(roots)].real
                interior = real[(real > 0.0) & (real < 1.0)]
            if not len(interior):
                raise FloatingPointError('cubic lost its required real interior root')
            Q = -0.5 * (shared * np.log(interior) + aa / interior + N * dimension * np.log1p(-interior) + bb / (1.0 - interior))
            best = int(np.argmax(Q))
            values[group, source] = interior[best]
            qnew[group, source] = Q[best]
            if old is not None:
                point = old[group, source]
                if not 0.0 < point < 1.0:
                    raise ValueError('old active-source kappa must be strictly interior for this EM step')
                qold[group, source] = -0.5 * (shared * np.log(point) + aa / point + N * dimension * np.log1p(-point) + bb / (1.0 - point))
            roots_group.append(interior.tolist())
        roots_all.append(roots_group)
    return {'kappa': values, 'complete_Q_new': qnew, 'complete_Q_old': None if old is None else qold, 'real_interior_roots': roots_all, 'rank': r.tolist(), 'shared_rank': rs.tolist(), 'zero_rank_policy': 'both ranks0: neutral .5; no source qualification threshold'}


def em_kappa_mstep(shared_mean, shared_covariance, private_second, period_weight, group_index, source_diagonal, previous_kappa=None, shared_A=None, shared_rank=None):
    """Accumulate exact A/B moments on Torch, then solve only 2 cubics per group."""
    second = torch.as_tensor(private_second, dtype=torch.float64)
    d = _tensor(source_diagonal, second)
    mean = _tensor(shared_mean, second)
    V = _tensor(shared_covariance, second)
    if mean.shape[-2:] == (2, 4):
        mean = mean.flatten(-2)
    ids, inverse = torch.unique(torch.as_tensor(group_index, dtype=torch.long, device=second.device), sorted=True, return_inverse=True)
    active = d > 0.0
    invd = torch.where(active, 1.0 / torch.where(active, d, torch.ones_like(d)), torch.zeros_like(d))
    shared_second = torch.diagonal(V, dim1=-2, dim2=-1) + mean.square()
    A = (shared_second.reshape(len(ids), 2, 4) * invd).sum(-1) if shared_A is None else _tensor(shared_A, second)
    if A.shape != (len(ids), 2):
        raise ValueError('shared_A must match sorted groups x2 sources')
    epsdiag = torch.diagonal(second, dim1=-2, dim2=-1).reshape(second.shape[:-2] + (2, 4))
    per_record = _candidate_expectation((epsdiag * invd).sum(-1), period_weight)
    B = second.new_zeros(len(ids), 2).index_add(0, inverse, per_record)
    N = torch.bincount(inverse, minlength=len(ids)).to(second.dtype)
    rank = active.sum(-1)
    old = None if previous_kappa is None else _tensor(previous_kappa, second).detach().cpu().numpy()
    sr = None if shared_rank is None else torch.as_tensor(shared_rank).detach().cpu().numpy()
    maximum = maximize_kappa_complete_q(A.detach().cpu().numpy(), B.detach().cpu().numpy(), N.cpu().numpy(), rank.cpu().numpy(), old, sr)
    return dict(maximum, kappa=_tensor(maximum['kappa'], second), A=A, Bsum=B, record_count=N, group_ids=ids)


def tensor(value, device):
    if torch.is_tensor(value):
        return value.to(dtype=torch.float64, device=device)
    return torch.as_tensor(np.array(value, copy=True), dtype=torch.float64, device=device)


def gaussian_kl(mean, covariance, diagonal):
    supported = diagonal > 0.0
    v = covariance[supported][:, supported]
    m = mean[supported]
    d = diagonal[supported]
    if not len(d):
        return mean.sum() * 0.0
    sign, logdet = torch.linalg.slogdet(v)
    if not bool(sign > 0.0):
        raise FloatingPointError('shared posterior lost positive covariance on its actual support')
    return 0.5 * (torch.sum((torch.diagonal(v) + m.square()) / d) - len(d) + torch.log(d).sum() - logdet)


def _fixed_q_array(value):
    return value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)


def _fixed_q_generator_statistics(obs, noise, epoch, device, cache=None):
    """No-only geometry, centered once at the archived calibration epoch."""
    import hashlib
    from source_assignment_unified import detrend
    raw = np.asarray(_fixed_q_array(obs['signal']), dtype=np.float64)
    mask = np.asarray(_fixed_q_array(obs['mask']), dtype=bool)
    time_axis = np.asarray(_fixed_q_array(obs['time']), dtype=np.float64)
    period = np.asarray(_fixed_q_array(obs['period']), dtype=np.float64)
    if raw.ndim != 2 or mask.shape != raw.shape or time_axis.shape != (raw.shape[1],) or (period.ndim != 1):
        raise ValueError('fixed-q generator needs actual shared time, N x T signal/mask and a common period grid')
    if 'No_rms_scale' in obs:
        scale = np.asarray(_fixed_q_array(obs['No_rms_scale']), dtype=float)
    else:
        residual = detrend(raw, time_axis, mask)
        scale = np.sqrt(np.sum(residual ** 2, axis=1) / mask.sum(1))
        scale = np.where(scale > 0.0, scale, 1.0)
    if scale.shape != (len(raw),) or np.any(scale <= 0.0) or (not np.isfinite(scale).all()):
        raise ValueError('No normalization must have one finite positive actual-record scale')
    digest = lambda value: hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()
    noise_values = {k: float(np.asarray(_fixed_q_array(noise[k]))) for k in ('ou_variance', 'tau', 'white_variance', 'trend_variance')}
    identity = {'signal_sha256': digest(raw), 'time_sha256': digest(time_axis), 'mask_sha256': digest(mask), 'period_sha256': digest(period), 'scale_sha256': digest(scale), 'epoch': float(np.asarray(_fixed_q_array(epoch))), 'noise_json': json.dumps(noise_values, sort_keys=True)}
    if cache is not None:
        if cache.get('identity') != identity:
            raise ValueError('fixed-q generator cached geometry differs in actual No/time/mask/period/noise/epoch')
        return {k: v.to(device=device) if torch.is_tensor(v) else v for k, v in cache.items()}
    normalized = np.where(mask, raw / scale[:, None], 0.0)
    with torch.no_grad():
        stat = ou_white_harmonic_statistics(tensor(time_axis, device), tensor(normalized, device), torch.as_tensor(mask, dtype=torch.bool, device=device), tensor(period, device), **{k: tensor(v, device) for k, v in noise_values.items()})
        values = tensor(period, device)
        rotation = _epoch_rotation(torch.stack([values, values], dim=-1), tensor(identity['epoch'], device))[:, :4, :4]
        gram = torch.einsum('pac,npaqb,qbd->npcqd', rotation, stat['gram'], rotation)
        rhs = torch.einsum('pac,npa->npc', rotation, stat['rhs'])
        jacobian = -stat['n_observed'] * tensor(np.log(scale), device)
    return {'gram': gram, 'rhs': rhs, 'energy': stat['energy'], 'logdet_base': stat['logdet_base'], 'n_observed': stat['n_observed'], 'jacobian': jacobian, 'identity': identity, 'No_rms_scale': scale, 'period': period}


def _fixed_q_coefficient_update(gram, rhs, energy, logdet, count, jacobian, loading, kappa, diagonal, orbit):
    """Exact q(beta,epsilon,phi) under exp(E_qPeriod log pNo), not E[T]."""
    terms = local_source_canonical_terms(gram, rhs, energy, logdet, count, loading, kappa, diagonal)
    precision = terms['canonical_precision'].sum(0)
    canonical_rhs = terms['canonical_rhs'].sum(0)
    if orbit is not None:
        post = shared_phase_orbit_posterior(precision, canonical_rhs, orbit, kappa)
        mean = post['shared_mean'].reshape(-1, 8)[0]
        covariance = post['shared_covariance'][0]
        logZ_shared = post['log_normalizer'][0]
        shared_kl = post['joint_latent_kl'][0]
        shared_A = post['shared_mahalanobis'][0]
        shared_rank = post['shared_latent_dimension']
        phase_weight = post['component_weight'][0]
    else:
        prior_diagonal = (kappa[:, None] * diagonal).reshape(8)
        covariance, logdet_shared = _covariance_update(precision, prior_diagonal)
        mean = covariance @ canonical_rhs
        logZ_shared = -0.5 * logdet_shared + 0.5 * torch.dot(canonical_rhs, mean)
        shared_kl = gaussian_kl(mean, covariance, prior_diagonal)
        shared_A = None
        shared_rank = None
        phase_weight = None
    moments = conditional_private_source_moments(gram, rhs, loading, kappa, diagonal, mean, covariance)
    logZ = terms['local_logpdf'].sum() + jacobian.sum() + logZ_shared
    return {'mean': mean, 'covariance': covariance, 'moments': moments, 'logZ': logZ, 'shared_kl': shared_kl, 'shared_A': shared_A, 'shared_rank': shared_rank, 'phase_weight': phase_weight}


def _conditional_private_pair_statistics(statistics,rows):
    """Candidate-pair statistics already centered at the calibrated epoch."""
    gram=statistics['gram'][rows];rhs=statistics['rhs'][rows]
    n,k=rhs.shape[:2]
    diagonal=torch.einsum('npapb->npab',gram)
    cross=gram.permute(0,1,3,2,4)
    ff=diagonal[:,:,None].expand(n,k,k,4,4)
    bb=diagonal[:,None,:].expand(n,k,k,4,4)
    return (torch.cat([torch.cat([ff,cross],dim=-1),
                       torch.cat([cross.transpose(-1,-2),bb],dim=-1)],dim=-2),
            torch.cat([rhs[:,:,None].expand(n,k,k,4),
                       rhs[:,None,:].expand(n,k,k,4)],dim=-1))

def _fixed_q_conditional_private_update(gram,rhs,energy,logdet,count,jacobian,
                                        loading,kappa,diagonal,orbit,period_weight):
    """Rao-Blackwell q(T)q(shared,phase)q(private|T,shared,y).

    Private coefficients are integrated for each original period pair before
    the full q(T) expectation. One private inverse supplies both the collapsed
    canonical likelihood and conditional moments. Only the shared joint latent
    KL remains outside that collapsed likelihood.
    """
    import math
    gain=loading[:,None,None,:].repeat_interleave(4,dim=-1)
    B=gain[..., :,None]*gram*gain[...,None,:]
    bp=gain*rhs
    private_diagonal=((1.-kappa)[:,None]*diagonal).reshape(8)
    Ve,update_logdet=_covariance_update(B,private_diagonal)
    VeB=Ve@B
    H=torch.eye(8,dtype=gram.dtype,device=gram.device)-VeB
    precision=B-B@VeB
    precision=.5*(precision+precision.transpose(-1,-2))
    canonical_rhs=bp-(B@Ve@bp[...,None]).squeeze(-1)
    residual=energy-torch.einsum('...i,...ij,...j->...',bp,Ve,bp)
    local=-.5*(count*math.log(2.*math.pi)+logdet+update_logdet+residual)+jacobian
    aggregate_precision=torch.einsum('npq,npqab->ab',period_weight,precision)
    aggregate_rhs=torch.einsum('npq,npqa->a',period_weight,canonical_rhs)
    if orbit is not None:
        post=shared_phase_orbit_posterior(aggregate_precision,aggregate_rhs,orbit,kappa)
        mean=post['shared_mean'].reshape(-1,8)[0]
        covariance=post['shared_covariance'][0]
        logZ_shared=post['log_normalizer'][0]
        shared_kl=post['joint_latent_kl'][0]
        shared_A=post['shared_mahalanobis'][0]
        shared_rank=post['shared_latent_dimension']
        phase_weight=post['component_weight'][0]
    else:
        prior_diagonal=(kappa[:,None]*diagonal).reshape(8)
        covariance,logdet_shared=_covariance_update(aggregate_precision,prior_diagonal)
        mean=covariance@aggregate_rhs
        logZ_shared=-.5*logdet_shared+.5*torch.dot(aggregate_rhs,mean)
        shared_kl=gaussian_kl(mean,covariance,prior_diagonal)
        shared_A=None;shared_rank=None;phase_weight=None
    shared_second=covariance+mean[:,None]*mean[None,:]
    likelihood=(local+torch.einsum('npqa,a->npq',canonical_rhs,mean)
                -.5*torch.einsum('npqab,ab->npq',precision,shared_second))
    coefficient_mean=(Ve@bp[...,None]).squeeze(-1)+(H@mean[...,None]).squeeze(-1)
    coefficient_covariance=Ve+H@covariance@H.transpose(-1,-2)
    private_mean=coefficient_mean-mean
    private_covariance=Ve+VeB@covariance@VeB.transpose(-1,-2)
    moments={'coefficient_mean':coefficient_mean,
             'coefficient_second':coefficient_covariance+coefficient_mean[..., :,None]*coefficient_mean[...,None,:],
             'private_second':private_covariance+private_mean[..., :,None]*private_mean[...,None,:]}
    logZ=torch.sum(period_weight*local)+logZ_shared
    identity=torch.sum(period_weight*likelihood)-shared_kl
    if not torch.allclose(logZ,identity,atol=1e-8,rtol=1e-10):
        raise FloatingPointError('conditional-private bound/shared-only KL identity failed')
    return {'mean':mean,'covariance':covariance,'moments':moments,'logZ':logZ,
            'shared_kl':shared_kl,'shared_A':shared_A,'shared_rank':shared_rank,
            'phase_weight':phase_weight,'collapsed_expected_loglik':likelihood}

def _conditional_private_cavity_log_predictive(gram, rhs, energy, logdet, count, jacobian,
                                                loading, kappa, diagonal, orbit, period_weight):
    """Delete each record's canonical contribution before scoring its periods.

    The period proposal, loadings and kappa are fixed plug-in quantities. Private
    coefficients are integrated per pair. For an orbit prior, the other-record
    shared posterior is moment-matched once; the subsequent Gaussian predictive
    integral is exact under those moments. This is a recognition message, not
    the coefficient ELBO and not a claim of fully refitted leave-one-out data.
    All original records and all candidate pairs enter the cavity calculation.
    """
    gain = loading[:, None, None, :].repeat_interleave(4, dim=-1)
    B = gain[..., :, None] * gram * gain[..., None, :]
    bp = gain * rhs
    private_diagonal = ((1. - kappa)[:, None] * diagonal).reshape(8)
    Ve, private_logdet = _covariance_update(B, private_diagonal)
    precision = B - B @ Ve @ B
    precision = .5 * (precision + precision.transpose(-1, -2))
    canonical_rhs = bp - (B @ Ve @ bp[..., None]).squeeze(-1)
    residual = energy - torch.einsum('...i,...ij,...j->...', bp, Ve, bp)
    local = -.5 * (count * math.log(2. * math.pi) + logdet + private_logdet + residual) + jacobian
    record_precision = torch.einsum('npq,npqab->nab', period_weight, precision)
    record_rhs = torch.einsum('npq,npqa->na', period_weight, canonical_rhs)
    cavity_precision = record_precision.sum(0)[None] - record_precision
    cavity_precision = .5 * (cavity_precision + cavity_precision.transpose(-1, -2))
    cavity_rhs = record_rhs.sum(0)[None] - record_rhs
    if orbit is None:
        shared_diagonal = (kappa[:, None] * diagonal).reshape(8)
        covariance, _ = _covariance_update(cavity_precision, shared_diagonal)
        mean = (covariance @ cavity_rhs[..., None]).squeeze(-1)
    else:
        cavity = shared_phase_orbit_posterior(cavity_precision, cavity_rhs, orbit, kappa)
        mean = cavity['shared_mean'].reshape(-1, 8)
        covariance = cavity['shared_covariance']
    eigenvalue, eigenvector = torch.linalg.eigh(covariance)
    if bool((eigenvalue < -1e-8 * covariance.abs().amax().clamp_min(1.)).any()):
        raise FloatingPointError('cavity shared covariance is not positive semidefinite')
    # Preserve exact zero-rank sources; no artificial BG variance or jitter.
    root = eigenvector * eigenvalue.clamp_min(0.).sqrt()[:, None, :]
    centered_rhs = canonical_rhs - (precision @ mean[:, None, None, :, None]).squeeze(-1)
    projected_rhs = (root[:, None, None].transpose(-1, -2) @ centered_rhs[..., None]).squeeze(-1)
    update = (torch.eye(8, dtype=gram.dtype, device=gram.device)
              + root[:, None, None].transpose(-1, -2) @ precision @ root[:, None, None])
    chol = torch.linalg.cholesky(.5 * (update + update.transpose(-1, -2)))
    solution = torch.cholesky_solve(projected_rhs[..., None], chol).squeeze(-1)
    predictive_logdet = 2. * torch.log(torch.diagonal(chol, dim1=-2, dim2=-1)).sum(-1)
    centered_local = (local + torch.einsum('npqa,na->npq', canonical_rhs, mean)
                      - .5 * torch.einsum('na,npqab,nb->npq', mean, precision, mean))
    return centered_local - .5 * predictive_logdet + .5 * (projected_rhs * solution).sum(-1)


def prepare_generator_given_period(obs,q_pair,source_diagonal,orbit,noise,epoch,
                                   initial_state=None,maxiter=100,device='cuda',
                                   coefficient_factorization='independent_private'):
    """Fixed-q E-step with independent or period-conditional private factors.

    Every P x Q mass enters expected Grams, never a mean-period surrogate.
    independent_private first contracts the measurement statistics under q(T).
    conditional_private first integrates each period-specific private factor,
    keeping the supervised period distribution fixed in both cases.
    Returned state['_observation_statistics'] is an optional RAM-only geometry
    cache; do not persist it as a model or depend on it for future raw inputs.
    """
    import hashlib,math
    started=time.perf_counter();td=torch.device(device)
    if coefficient_factorization not in ('independent_private','conditional_private','conditional_private_cavity'):
        raise ValueError('unknown fixed-q coefficient factorization')
    conditional_private=coefficient_factorization in ('conditional_private','conditional_private_cavity')
    cavity_private=coefficient_factorization=='conditional_private_cavity'
    q=tensor(q_pair,td).detach();D=tensor(source_diagonal,td).detach()
    if D.shape!=(2,4) or bool((D<0.).any()):raise ValueError('source spectrum must be nonnegative [2,4]')
    factors=None if orbit is None else tensor(orbit,td).detach()
    if factors is not None and factors.ndim==4:factors=cartesian_source_phase_factors(factors)
    if factors is not None and (factors.ndim!=3 or factors.shape[1:]!=(8,6)):
        raise ValueError('shared orbit must be [2,M,4,3] or Cartesian [C,8,6]')
    cache=obs.get('generator_statistics')
    if cache is None and initial_state is not None:cache=initial_state.get('_observation_statistics')
    statistics=_fixed_q_generator_statistics(obs,noise,epoch,td,cache)
    N,K=statistics['rhs'].shape[:2]
    if q.shape!=(N,K,K) or not bool(torch.isfinite(q).all()) or bool((q<0.).any()):
        raise ValueError('fixed period q must be finite nonnegative [N,P,P]')
    if not torch.allclose(q.sum((1,2)),torch.ones(N,dtype=torch.float64,device=td),atol=1e-10,rtol=0.):
        raise ValueError('fixed period pair density must sum to one per original record')
    group=np.asarray(_fixed_q_array(obs['run_index']),dtype=np.int64)
    ids,inverse=np.unique(group,return_inverse=True);G=len(ids)
    train=np.asarray(_fixed_q_array(obs['training_source_mask']),dtype=bool)
    query=np.asarray(_fixed_q_array(obs['query_mask']),dtype=bool)
    source=np.asarray(_fixed_q_array(obs['reference_source_id'])).astype(str)
    unit=np.asarray(_fixed_q_array(obs['independent_unit'])).astype(str)
    if any(x.shape!=(N,) for x in (group,train,query,source,unit)) or np.any(train&query):
        raise ValueError('generator source/unit/training/query identities do not match No records')
    for g in range(G):
        rows=inverse==g
        if np.any(train[rows]) and np.any(query[rows]):
            raise ValueError('one joint generator cohort mixes training and held-out source units')
    info=h._supervision_weights(train,np.zeros(N),np.ones(N,dtype=bool),source,unit)
    record_weight=np.asarray(info['weight'],dtype=float)
    group_weight=np.bincount(inverse,weights=record_weight,minlength=G)
    qf=q.sum(2);qb=q.sum(1);baseG=statistics['gram'];baseb=statistics['rhs']
    with torch.no_grad():
        diagonal=torch.einsum('npapb->npab',baseG)
        ff=torch.einsum('np,npab->nab',qf,diagonal);bb=torch.einsum('np,npab->nab',qb,diagonal)
        cross=torch.einsum('npq,npaqb->nab',q,baseG)
        Gbar=torch.cat([torch.cat([ff,cross],dim=-1),torch.cat([cross.transpose(-1,-2),bb],dim=-1)],dim=-2)
        bbar=torch.cat([torch.einsum('np,npa->na',qf,baseb),torch.einsum('np,npa->na',qb,baseb)],dim=-1)
    digest=lambda a:hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
    state_identity={'case_index':int(np.asarray(obs.get('case_index',-1))),
        'geometry':statistics['identity'],'q_pair_sha256':digest(_fixed_q_array(q)),
        'source_spectral_sha256':digest(_fixed_q_array(D)),
        'orbit_sha256':'Gaussian' if factors is None else digest(_fixed_q_array(factors)),
        'group_sha256':digest(group),'training_sha256':digest(train),'query_sha256':digest(query)}
    if conditional_private:
        state_identity['coefficient_factorization']=coefficient_factorization
    if initial_state is not None and initial_state.get('identity')!=state_identity:
        raise ValueError('generator warm state is not from the same No/case/source-prior/budget')
    loadings=np.full((N,2),1./np.sqrt(2.)) if initial_state is None else np.asarray(initial_state['loadings'],dtype=float).copy()
    kappas=np.full((G,2),.5) if initial_state is None else np.asarray(initial_state['kappa'],dtype=float).copy()
    if loadings.shape!=(N,2) or kappas.shape!=(G,2) or np.any((kappas<=0.)|(kappas>=1.)):
        raise ValueError('generator initial loading/kappa axes or interior support differ')
    coefficient_mean=np.zeros((N,8));coefficient_second=np.zeros((N,8,8))
    shared_mean=np.zeros((G,8));shared_cov=np.zeros((G,8,8));coefficient_Z=np.zeros(G)
    loading_prior=np.zeros(G);shared_KL=np.zeros(G);histories=[];phase_weights=[]
    conditional_likelihood=torch.empty_like(q) if conditional_private else None
    cavity_likelihood=torch.empty_like(q) if cavity_private else None
    with torch.no_grad():
        for g,original_group in enumerate(ids):
            index=np.flatnonzero(inverse==g);rows=torch.as_tensor(index,dtype=torch.long,device=td)
            gram=Gbar[rows];rhs=bbar[rows];energy=statistics['energy'][rows]
            ld=statistics['logdet_base'][rows];count=statistics['n_observed'][rows];jac=statistics['jacobian'][rows]
            gain=tensor(loadings[index],td);kappa=tensor(kappas[g],td)
            update=_fixed_q_coefficient_update
            update_extra=()
            period_weight=torch.ones(len(index),dtype=torch.float64,device=td)
            if conditional_private:
                gram,rhs=_conditional_private_pair_statistics(statistics,rows)
                energy=energy[:,None,None];ld=ld[:,None,None]
                count=count[:,None,None];jac=jac[:,None,None]
                period_weight=q[rows]
                update=_fixed_q_conditional_private_update
                update_extra=(period_weight,)
            coeff=update(gram,rhs,energy,ld,count,jac,gain,kappa,D,factors,*update_extra)
            prior=-.5*gain.square().sum()-len(index)*math.log(2.*math.pi)
            value=float(coeff['logZ']+prior);history=[{'iteration':0,'coefficient_free_energy':value}];converged=False
            local_group=torch.zeros(len(index),dtype=torch.long,device=td)
            for iteration in range(int(maxiter)):
                step=em_loading_mstep(gram,rhs,coeff['moments'],period_weight,gain)
                coherence=em_kappa_mstep(coeff['mean'][None],coeff['covariance'][None],
                    coeff['moments']['private_second'],period_weight,local_group,D,kappa[None],
                    shared_A=None if coeff['shared_A'] is None else coeff['shared_A'][None],shared_rank=coeff['shared_rank'])
                next_gain=step['loadings'];next_kappa=coherence['kappa'][0]
                next_coeff=update(gram,rhs,energy,ld,count,jac,next_gain,next_kappa,D,factors,*update_extra)
                next_prior=-.5*next_gain.square().sum()-len(index)*math.log(2.*math.pi)
                next_value=float(next_coeff['logZ']+next_prior)
                if next_value<value-1e-8*max(1.,abs(value)):
                    raise FloatingPointError('fixed-q coefficient EM reduced its actual normalizer-plus-loading-prior')
                change=max(float(torch.max(abs(next_gain-gain))),float(torch.max(abs(next_kappa-kappa))))
                history.append({'iteration':iteration+1,'coefficient_free_energy':next_value,'parameter_max_change':change})
                improvement=next_value-value;gain=next_gain;kappa=next_kappa;coeff=next_coeff;prior=next_prior;value=next_value
                if abs(improvement)<=1e-7*len(index) and change<=1e-6:
                    converged=True;break
            loadings[index]=gain.cpu().numpy();kappas[g]=kappa.cpu().numpy()
            if conditional_private:
                coefficient_mean[index]=torch.einsum('npq,npqa->na',period_weight,coeff['moments']['coefficient_mean']).cpu().numpy()
                coefficient_second[index]=torch.einsum('npq,npqab->nab',period_weight,coeff['moments']['coefficient_second']).cpu().numpy()
                conditional_likelihood[rows]=coeff['collapsed_expected_loglik']
                if cavity_private:
                    cavity_likelihood[rows]=_conditional_private_cavity_log_predictive(
                        gram,rhs,energy,ld,count,jac,gain,kappa,D,factors,period_weight)
            else:
                coefficient_mean[index]=coeff['moments']['coefficient_mean'].cpu().numpy()
                coefficient_second[index]=coeff['moments']['coefficient_second'].cpu().numpy()
            shared_mean[g]=coeff['mean'].cpu().numpy();shared_cov[g]=coeff['covariance'].cpu().numpy()
            coefficient_Z[g]=float(coeff['logZ']);loading_prior[g]=float(prior);shared_KL[g]=float(coeff['shared_kl'])
            phase_weights.append(None if coeff['phase_weight'] is None else coeff['phase_weight'].cpu().numpy())
            histories.append({'group_index':int(original_group),'n':len(index),'iterations':len(history)-1,
                              'converged':converged,'history':history})
        mean=tensor(coefficient_mean,td);second=tensor(coefficient_second,td)
        gain=tensor(loadings,td).repeat_interleave(4,dim=1)
        weighted_mean=gain*mean;weighted_second=gain[:,:,None]*second*gain[:,None,:]
        null=-.5*(statistics['energy']+statistics['logdet_base']+statistics['n_observed']*math.log(2.*math.pi))+statistics['jacobian']
        likelihood=conditional_likelihood if conditional_private else torch.empty_like(q)
        if not conditional_private:
            for start in range(0,N,32):
                stop=min(start+32,N);block=baseG[start:stop];single=diagonal[start:stop];b=baseb[start:stop]
                f=torch.einsum('npa,na->np',b,weighted_mean[start:stop,:4])-.5*torch.einsum('npab,nab->np',single,weighted_second[start:stop,:4,:4])
                back=torch.einsum('npa,na->np',b,weighted_mean[start:stop,4:])-.5*torch.einsum('npab,nab->np',single,weighted_second[start:stop,4:,4:])
                interaction=torch.einsum('npaqb,nab->npq',block,weighted_second[start:stop,:4,4:])
                likelihood[start:stop]=null[start:stop,None,None]+f[:,:,None]+back[:,None,:]-interaction
        expected=(q*likelihood).sum((1,2)).cpu().numpy()
        coefficient_KL=(shared_KL.copy() if conditional_private
                        else np.bincount(inverse,weights=expected,minlength=G)-coefficient_Z)
        if np.any(coefficient_KL < -1e-7):raise FloatingPointError('coefficient KL is negative beyond roundoff')
        recognition=cavity_likelihood if cavity_private else likelihood
        message=(recognition-recognition.amax((1,2),keepdim=True))/statistics['n_observed'][:,None,None]
    payload={'expected_loglik':likelihood.cpu().numpy(),'encoder_message':message.cpu().numpy(),
        'coefficient_kl':coefficient_KL,'loading_log_prior':loading_prior,
        'observed_count':np.bincount(inverse,weights=statistics['n_observed'].cpu().numpy(),minlength=G),
        'record_observed_count':statistics['n_observed'].cpu().numpy(),'group_weight':group_weight,'record_weight':record_weight,
        'group_ids':ids,'group_index':inverse,'run_index':group,'period':statistics['period'],
        'coefficient_log_normalizer':coefficient_Z,'expected_loglik_by_record':expected,
        'coefficient_free_energy':coefficient_Z+loading_prior,'shared_joint_latent_kl':shared_KL,
        'group_converged':np.asarray([g['converged'] for g in histories],dtype=bool),
        'group_iterations':np.asarray([g['iterations'] for g in histories],dtype=np.int64),
        'all_groups_converged':np.asarray(all(g['converged'] for g in histories)),
        'e_step_iteration_limit':np.asarray(int(maxiter)),
        'q_pair_sha256':np.asarray(state_identity['q_pair_sha256']),
        'case_index':np.asarray(state_identity['case_index']),'time':np.asarray(_fixed_q_array(obs['time'])),
        'mask':np.asarray(_fixed_q_array(obs['mask']),dtype=bool),'signal_sha256':np.asarray(statistics['identity']['signal_sha256']),
        'No_rms_scale':statistics['No_rms_scale'],'calibration_epoch':np.asarray(float(np.asarray(_fixed_q_array(epoch)))),
        'training_source_mask':train,'query_mask':query,'reference_source_id':source,'independent_unit':unit,
        'inference_kind':np.asarray('fixed_period_qPeriod_times_qSharedPhase_times_qPrivate_given_PeriodShared; Rao-Blackwell full-support'
                                    if conditional_private else 'fixed_period_joint_meanfield_qPeriod_times_qSharedPrivatePhase; full-support expected Gram'),
        'normalization':np.asarray('current No-only detrended RMS; absolute raw-unit likelihood includes Jacobian'),
        'loading_prior_semantics':np.asarray('independent N(0,I2) per original record; includes log normalizer'),
        'No_target_labels_used_in_E_step':np.asarray(False),'q_period_updated':np.asarray(False),
        'wall_time_s':np.asarray(time.perf_counter()-started)}
    if cavity_private:
        payload['recognition_message_semantics']=np.asarray('plug-in delete-own-canonical Gaussian predictive; orbit cavity moment-matched; ELBO unchanged')
    if 'trace_id' in obs:payload['trace_id']=np.asarray(_fixed_q_array(obs['trace_id']))
    if 'run_names' in obs:payload['run_names']=np.asarray(_fixed_q_array(obs['run_names']))
    state={'identity':state_identity,'loadings':loadings,'kappa':kappas,'group_ids':ids,
        'record_group_index':group.copy(),'group_index':inverse.copy(),
        'coefficient_mean':coefficient_mean,'coefficient_second':coefficient_second,
        'shared_mean':shared_mean,'shared_covariance':shared_cov,'shared_phase_weight':phase_weights,
        'groups':histories,'_observation_statistics':statistics}
    return payload,state


GENERATOR_CALIBRATION_FIELDS = (
    "source_proposal_param_theta", "source_proposal_param_names", "source_proposal_observation_law",
    "generator_source_diagonal", "generator_source_orbit_factor",
    "generator_noise_ou_variance", "generator_noise_tau", "generator_noise_white_variance",
    "generator_noise_trend_variance", "generator_calibration_epoch", "generator_calibration_time_unit",
    "generator_decoder_maxiter",
)


def _time_unit_seconds(unit):
    scale = {"s": 1., "sec": 1., "second": 1., "seconds": 1.,
             "min": 60., "minute": 60., "minutes": 60.,
             "h": 3600., "hr": 3600., "hour": 3600., "hours": 3600.,
             "d": 86400., "day": 86400., "days": 86400.}
    name = str(unit).lower()
    if name not in scale:
        raise ValueError("unsupported explicit generator time unit: " + str(unit))
    return scale[name]


def _generator_calibration_case(model, row):
    """Read scalar/common or model-case-row calibration; never index by case ID."""
    missing = [name for name in GENERATOR_CALIBRATION_FIELDS if name not in model]
    if missing:
        raise ValueError("reference-supervised raw prediction lacks generator calibration: " + ", ".join(missing))
    total = len(np.asarray(model["case_index"]))

    def take(name, dimensions):
        value = np.asarray(model[name])
        if value.ndim == dimensions:
            return value
        if value.ndim == dimensions + 1 and value.shape[0] == total:
            return value[row]
        raise ValueError(name + " must be common or aligned to model.case_index rows")

    diagonal = np.asarray(take("generator_source_diagonal", 2), dtype=float)
    orbit = np.asarray(take("generator_source_orbit_factor", 4), dtype=float)
    if diagonal.shape != (2, 4) or not np.isfinite(diagonal).all() or np.any(diagonal < 0.):
        raise ValueError("generator_source_diagonal must be finite nonnegative two-source x four-coefficient values")
    if orbit.shape[0] != 2 or orbit.shape[2:] != (4, 3) or not orbit.shape[1] or not np.isfinite(orbit).all():
        raise ValueError("generator_source_orbit_factor must be finite [2,phase,4,3]")
    source_unit = str(take("generator_calibration_time_unit", 0).item())
    model_unit = str(np.asarray(model.get("time_unit", "h")).item())
    conversion = _time_unit_seconds(source_unit) / _time_unit_seconds(model_unit)
    noise = {name: float(take("generator_noise_" + name, 0)) for name in
             ("ou_variance", "tau", "white_variance", "trend_variance")}
    noise["tau"] *= conversion
    epoch = float(take("generator_calibration_epoch", 0)) * conversion
    maximum = float(take("generator_decoder_maxiter", 0))
    if (not np.isfinite(list(noise.values())).all() or noise["ou_variance"] < 0. or noise["tau"] < 0.
            or noise["white_variance"] <= 0. or noise["trend_variance"] <= 0. or not np.isfinite(epoch)
            or not np.isfinite(maximum) or maximum < 0. or maximum != int(maximum)):
        raise ValueError("generator noise/epoch/maxiter calibration is outside its declared domain")
    return diagonal, orbit, noise, epoch, int(maximum)


def _prediction_observation_bundle(frame_or_bundle, model, input_time_unit=None):
    """Build features from converted raw coordinates; feature bundles are not relabeled."""
    import pandas as pd
    unit = str(np.asarray(model.get("time_unit", "h")).item())
    if isinstance(frame_or_bundle, pd.DataFrame):
        frame = frame_or_bundle.copy()
        input_unit = unit if input_time_unit is None else str(input_time_unit)
        conversion = _time_unit_seconds(input_unit) / _time_unit_seconds(unit)
        frame["x"] = np.asarray(frame["x"], dtype=float) * conversion
        from respi_hb_observation import build_noise_mixture_hb_observation_bundle, build_hb_observation_bundle
        noise = np.asarray(model.get("noise_component_tau", []), dtype=float)
        if str(model.get("schema", "")) == "respi_hb_noise_mixture_source_states_0.4.0-dev":
            bundle = build_noise_mixture_hb_observation_bundle(frame, np.asarray(model["period"]), tau_grid=noise)
        else:
            bundle = build_hb_observation_bundle(frame, np.asarray(model["period"]))
        bundle["time_unit"] = np.asarray(unit)
        bundle["source_observation_grouping"] = np.asarray(str(np.asarray(model.get("source_observation_grouping","independent_records")).item()))
        return bundle
    bundle = dict(frame_or_bundle)
    supplied_unit = str(np.asarray(bundle.get("time_unit", unit if input_time_unit is None else input_time_unit)).item())
    if (input_time_unit is not None and _time_unit_seconds(str(input_time_unit)) != _time_unit_seconds(unit)) or supplied_unit != unit:
        raise ValueError("observation feature bundle must already use model.time_unit; rebuild features from raw observations for a unit conversion")
    if not np.array_equal(np.asarray(bundle["period"], dtype=float), np.asarray(model["period"], dtype=float)):
        raise ValueError("generator observation bundle period grid differs from the archived model grid")
    bundle["time_unit"] = np.asarray(unit)
    bundle["source_observation_grouping"] = np.asarray(str(np.asarray(model.get("source_observation_grouping","independent_records")).item()))
    return bundle


def predict_temporal_source_recognition(frame_or_bundle, model, cases=None, device='cpu',
                                         include_diagnostics=False, streaming=False, stream_rows_per_chunk=2048,
                                         phase_statistics=None, source_filter_statistics=None,
                                         input_time_unit=None, return_period_joint=False):
    """Portable current-No decoder for the paired temporal source encoder.

    Uses only No and embedded fold-calibrated coefficients. In particular it
    does not load the source-transfer training model, any reference waveform,
    training posterior, or cached per-input encoder message. The background
    reference likelihood has already calibrated the archived priors/parameters.
    """
    import numpy as np
    import pandas as pd
    import json
    if str(np.asarray(model.get('source_transfer_operator','')).item())=='reference_source_graph':
        from respi_source_graph import predict_source_graph
        if return_period_joint:
            raise ValueError('the graph decoder exposes its source marginals, not the legacy pair tensor')
        return predict_source_graph(frame_or_bundle,model,cases=cases,device=device,
            input_time_unit=input_time_unit,streaming=streaming,
            stream_rows_per_chunk=stream_rows_per_chunk)
    import respi_hb_model as h
    from respi_hb_observation import (build_source_filter_ou_statistics,
        build_temporal_source_transfer_statistics, apply_temporal_source_transfer)
    if str(np.asarray(model.get('source_transfer_operator','')).item()) in {'reference_qrs_renewal','reference_circular_phase','reference_spectral_density','reference_conditional_wave_density','reference_multichannel_schur_gp'}:
        return predict_reference_event_source_recognition(frame_or_bundle,model,cases=cases,device=device,
            include_diagnostics=include_diagnostics,streaming=streaming,stream_rows_per_chunk=stream_rows_per_chunk,
            phase_statistics=phase_statistics,source_filter_statistics=source_filter_statistics,
            input_time_unit=input_time_unit,return_period_joint=return_period_joint)
    if float(np.asarray(model.get('lambda_generation', 0.))) != 0.:
        raise ValueError('the temporal source recognition decoder has no coefficient-generator ELBO')
    obs = _prediction_observation_bundle(frame_or_bundle, model, input_time_unit)
    case_ids = np.asarray(model['case_index'], dtype=int)
    requested = case_ids.copy() if cases is None else np.asarray(cases, dtype=int)
    rows = pd.Index(case_ids).get_indexer(requested)
    if np.any(rows < 0) or len(np.unique(requested)) != len(requested):
        raise ValueError('temporal source cases must be unique actual archived case IDs')
    lag = np.asarray(model['source_transfer_lag_fractions'], dtype=float)
    coefficient = np.asarray(model['source_transfer_coefficient'], dtype=float)
    covariance_active=str(np.asarray(model.get('source_transfer_operator','')).item())=='conditional_source_covariance'
    adaptive=str(np.asarray(model.get('source_transfer_operator','')).item()) in {'adaptive_bilinear','conditional_source_covariance'}
    if covariance_active:
        from respi_source_covariance import apply_conditional_source_covariance
    if adaptive:
        from respi_adaptive_source import apply_adaptive_source_transfer,ADAPTIVE_SOURCE_FIELDS
    if coefficient.shape != ((len(case_ids),6,3*len(lag)) if adaptive else (len(case_ids),3*len(lag))):
        raise ValueError('temporal source coefficients must align to model cases and delay/channel coordinates')
    scale = float(np.asarray(model['source_transfer_period_scale']))
    availability = np.asarray(model.get('source_transfer_available', np.ones(len(case_ids), dtype=bool)), dtype=bool)
    statistics = None
    if bool(availability[rows].any()):
        base = build_source_filter_ou_statistics(obs)
        statistics = build_temporal_source_transfer_statistics(base, scale, lag)
    N = len(obs['trace_id']); P = len(obs['period']); G = len(obs['run_names'])
    count = np.bincount(np.asarray(obs['run_index'], dtype=int), weights=np.asarray(obs['mask']).sum(1), minlength=G)
    payloads = {}; metadata = []
    zero = np.zeros((N, P, P))
    for case, row in zip(requested, rows):
        if availability[row]:
            if covariance_active:
                prediction=apply_conditional_source_covariance(statistics,coefficient[row],*(np.asarray(model[key])[row] for key in ADAPTIVE_SOURCE_FIELDS),
                    np.asarray(model['source_covariance_loading'])[row],float(np.asarray(model['source_covariance_noise'])[row]))
            else:
                prediction=(apply_adaptive_source_transfer(statistics,coefficient[row],*(np.asarray(model[key])[row] for key in ADAPTIVE_SOURCE_FIELDS))
                            if adaptive else apply_temporal_source_transfer(statistics,coefficient[row]))
            if adaptive and str(np.asarray(model.get('source_recognition_coupling','product')).item())=='mixture_fg_marginal':
                field=prediction['source_measurement_log_score']
                field=field-field.max(1,keepdims=True)
            else:
                field = prediction['period_log_score']
                field = (field - field.max(1, keepdims=True)) / np.sqrt(np.maximum(obs['effective_dof'], 1.))[:, None]
            message = np.broadcast_to(field[:, :, None], (N, P, P)).copy()
        else:
            message = zero
        details = {'decoder_kind':'paired_temporal_source_transfer', 'actual_case_index':int(case),
                   'parameters_updated':False, 'reference_curves_read':False, 'training_predictions_read':False,
                   'current_No_records':N, 'current_time_unit':str(np.asarray(model.get('time_unit','h')).item()),
                   'source_operator':'embedded continuous physical-delay own/LOO-peer/Hilbert-peer coefficients',
                   'likelihood_semantics':'conditional foreground recognition field, not a second generative No likelihood',
                   'coefficient_inference_iterations':0}
        if adaptive:details.update(source_operator='embedded covariance-modulated physical-delay coefficients',likelihood_semantics='conditional H2 contrast to current own; leverage attenuation; not exact orthogonal evidence')
        if covariance_active:details.update(source_operator='embedded paired-wave mean plus input-dependent rank2 source covariance',likelihood_semantics='latent-source moment channel; white reference residual excluded from periodic source')
        details['source_recognition_coupling']=(str(np.asarray(model.get('source_recognition_coupling','product')).item()) if availability[row] else 'product')
        if details['source_recognition_coupling']=='mixture_fg_marginal':details.update(likelihood_semantics='normalized native/source FG observation competition; No BG|FG retained; learned logistic branch')
        payloads[int(case)] = h.prepare_generation_payload(obs, int(case), expected_loglik=zero,
            encoder_message=message, coefficient_kl=np.zeros(G), loading_log_prior=np.zeros(G),
            group_weight=np.zeros(G), observed_count=count,
            method='paired_temporal_foreground_recognition_no_generative_loss', metadata=details)
        metadata.append(json.dumps(details, sort_keys=True))
    result = h.predict_respi_hb(obs, model, cases=requested, device=device,
        include_diagnostics=include_diagnostics, phase_statistics=phase_statistics,
        source_filter_statistics=source_filter_statistics, generation_payload=payloads,
        return_period_joint=return_period_joint, streaming=streaming, stream_rows_per_chunk=stream_rows_per_chunk)
    result['source_transfer_prediction_metadata_json'] = np.asarray(metadata)
    return result


def predict_reference_supervised_generator(frame_or_bundle, model, cases=None, device="cpu",
                                           include_diagnostics=False, streaming=False, stream_rows_per_chunk=2048,
                                           phase_statistics=None, source_filter_statistics=None,
                                           input_time_unit=None, generator_statistics=None,
                                           return_period_joint=False):
    """Matched one-pass raw prediction: source proposal -> fixed-q decoder -> refinement.

    All source/noise/shape parameters come from the selected archive case. The
    only new inference is on the current No records. No source reference curve,
    fitted training message, loading, coherence, or saved prediction is read.
    """
    if str(np.asarray(model.get('source_transfer_operator','')).item()) in {'reference_qrs_renewal','reference_circular_phase','reference_spectral_density','reference_conditional_wave_density','reference_multichannel_schur_gp'}:
        return predict_reference_event_source_recognition(frame_or_bundle,model,cases=cases,device=device,
            include_diagnostics=include_diagnostics,streaming=streaming,stream_rows_per_chunk=stream_rows_per_chunk,
            phase_statistics=phase_statistics,source_filter_statistics=source_filter_statistics,
            input_time_unit=input_time_unit,return_period_joint=return_period_joint)
    if str(np.asarray(model.get('source_transfer_operator', '')).item()) == 'paired_linear_temporal':
        return predict_temporal_source_recognition(frame_or_bundle, model, cases=cases, device=device,
            include_diagnostics=include_diagnostics, streaming=streaming, stream_rows_per_chunk=stream_rows_per_chunk,
            phase_statistics=phase_statistics, source_filter_statistics=source_filter_statistics,
            input_time_unit=input_time_unit, return_period_joint=return_period_joint)
    if str(model.get("observation_law", "")) not in ("reference_supervised_generator", "state_conditioned_generator"):
        raise ValueError("raw generative refinement requires observation_law=reference_supervised_generator")
    case_ids = np.asarray(model["case_index"], dtype=int)
    requested = case_ids.copy() if cases is None else np.asarray(cases, dtype=int)
    rows = pd.Index(case_ids).get_indexer(requested)
    if np.any(rows < 0) or len(np.unique(requested)) != len(requested):
        raise ValueError("raw generator cases must be unique actual cases present in model.case_index")
    calibrations = [_generator_calibration_case(model, int(row)) for row in rows]
    proposal = np.asarray(model["source_proposal_param_theta"], dtype=float)
    names = np.asarray(model["source_proposal_param_names"]).astype(str)
    if (proposal.shape != np.asarray(model["param_theta"]).shape or names.ndim != 1
            or len(names) != proposal.shape[1] or not np.isfinite(proposal).all()
            or str(np.asarray(model["source_proposal_observation_law"]).item()) != "own_measurement_roles"):
        raise ValueError("source proposal must carry same-case own_measurement_roles parameters/names aligned to the refinement archive")
    obs = _prediction_observation_bundle(frame_or_bundle, model, input_time_unit)
    proposal_model = dict(model, param_theta=proposal, param_names=names,
                          observation_law=np.asarray("own_measurement_roles"))
    seed = h.predict_respi_hb(obs, proposal_model, cases=requested, device=device,
                            include_diagnostics=False, phase_statistics=phase_statistics,
                            source_filter_statistics=source_filter_statistics, return_period_joint=True,
                            streaming=streaming,stream_rows_per_chunk=stream_rows_per_chunk)
    n = len(obs["trace_id"]); group_count = len(obs["run_names"])
    source = np.asarray(obs.get("reference_source_id", obs["trace_id"])).astype(str)
    unit = np.asarray(obs.get("independent_unit", np.asarray(obs["run_names"])[np.asarray(obs["run_index"], dtype=int)])).astype(str)
    if source.shape != (n,) or unit.shape != (n,):
        raise ValueError("current prediction source/unit identities must have one value per No record")
    factorization = str(np.asarray(model.get("generator_coefficient_factorization", "independent_private")).item())
    if factorization not in ("independent_private", "conditional_private", "conditional_private_cavity"):
        raise ValueError("raw generator archive declares an unsupported coefficient factorization")
    payloads = {}; summary = []; converged = []; iterations = []
    for lane, (row, actual_case, calibration) in enumerate(zip(rows, requested, calibrations)):
        diagonal, orbit, noise, epoch, maximum = calibration
        current = dict(obs, case_index=np.asarray(int(actual_case)), training_source_mask=np.zeros(n, dtype=bool),
                       query_mask=np.ones(n, dtype=bool), reference_source_id=source, independent_unit=unit)
        # Normalize current observed No afresh, never use a training-scale vector
        # carried under the same trace IDs. Optional statistics have full identity checks.
        current.pop("No_rms_scale", None)
        current.pop("generator_statistics", None)
        if generator_statistics is not None:
            if int(actual_case) not in generator_statistics:
                raise ValueError("generator_statistics lacks requested actual case " + str(int(actual_case)))
            current["generator_statistics"] = generator_statistics[int(actual_case)]
        constructor = prepare_generator_given_period_streamed if streaming else prepare_generator_given_period
        decoded, state = constructor(current, seed["period_joint_marginal"][lane],
            diagonal, orbit, noise, epoch, initial_state=None, maxiter=maximum, device=device, coefficient_factorization=factorization)
        present = np.asarray(decoded["group_ids"], dtype=int)
        if np.any((present < 0) | (present >= group_count)):
            raise ValueError("decoder group identities are outside the current observation membership")
        kl = np.zeros(group_count); loading_prior = np.zeros(group_count); count = np.zeros(group_count)
        kappa = np.full((group_count, 2), .5)
        kl[present] = decoded["coefficient_kl"]; loading_prior[present] = decoded["loading_log_prior"]
        count[present] = decoded["observed_count"]; kappa[present] = state["kappa"]
        details = {"source_proposal_role": "archived_same_case_parameters_recomputed_on_current_No",
                   "source_proposal_actual_case": int(actual_case), "coefficient_inference": str(decoded["inference_kind"]),
                   "decoder_maxiter": maximum, "coefficient_factorization": factorization, "calibration_epoch_model_unit": epoch,
                   "calibration_epoch_policy": "archived_fixed_not_reestimated_from_query_mask",
                   "global_parameter_update": False, "query_only": True,
                   "all_groups_converged": bool(decoded["all_groups_converged"])}
        context = (make_source_state_context(seed["period_joint_marginal"][lane], state)
                   if str(model.get("observation_law", "")) == "state_conditioned_generator" else None)
        if context is not None:
            import hashlib
            details["source_context_sha256"] = hashlib.sha256(np.ascontiguousarray(context, dtype=np.float64).tobytes()).hexdigest()
            details["source_context_definition"] = "current_No_mixture_coherence_loading_and_proposal_entropy; not biological cell type"
        payload = h.prepare_generation_payload(obs, int(actual_case), expected_loglik=decoded["expected_loglik"],
            encoder_message=decoded["encoder_message"], coefficient_kl=kl, loading_log_prior=loading_prior,
            observed_count=count, group_weight=np.zeros(group_count), kappa=kappa,
            method="one_pass_reference_supervised_joint_phase_orbit_generator", metadata=details,**({} if context is None else {"source_context": context}))
        payloads[int(actual_case)] = payload
        cg = np.zeros(group_count, dtype=bool); it = np.zeros(group_count, dtype=int)
        cg[present] = decoded["group_converged"]; it[present] = decoded["group_iterations"]
        converged.append(cg); iterations.append(it)
        summary.append(json.dumps(dict(details, payload_hash=payload["payload_hash"], geometry=payload["geometry"],
                                       kappa=kappa.tolist()), sort_keys=True))
    result = h.predict_respi_hb(obs, model, cases=requested, device=device,
        include_diagnostics=include_diagnostics, phase_statistics=phase_statistics,
        source_filter_statistics=source_filter_statistics, generation_payload=payloads,
        return_period_joint=return_period_joint,streaming=streaming,stream_rows_per_chunk=stream_rows_per_chunk)
    result.update(generation_prediction_metadata_json=np.asarray(summary),
                  generation_decoder_group_converged=np.stack(converged),
                  generation_decoder_group_iterations=np.stack(iterations))
    return result


def source_phase_orbit_factor(source_diagonal, even_c2, phase_count=48):
    """Phase-orbit factors with the actual harmonic PSD boundary, no epsilon.

    The three latent coordinates are retained at physical rank one/two. This
    permits the same augmented shared-coefficient EM interface at all ranks.
    """
    diagonal = np.asarray(source_diagonal, dtype=float)
    c2 = np.asarray(even_c2, dtype=np.complex128)
    if (diagonal.ndim != 2 or diagonal.shape[1] != 4 or c2.shape != (len(diagonal),)
            or not np.isfinite(diagonal).all() or not np.isfinite(c2).all() or np.any(diagonal < 0.)
            or not np.array_equal(diagonal[:, 0], diagonal[:, 1])
            or not np.array_equal(diagonal[:, 2], diagonal[:, 3])):
        raise ValueError("source spectrum must be nonnegative harmonic-isotropic [role,4], with one finite even moment per role")
    count = int(phase_count)
    if count != phase_count or count < 5:
        raise ValueError("phase_count must be an integer at least five for the H1/H2 orbit")
    q = np.abs(c2)
    tolerance = 128. * np.finfo(float).eps
    if np.any(q > 1. + tolerance):
        raise ValueError("reference even moment lies outside the unit disk")
    rounded = q > 1.
    c2 = np.divide(c2, np.where(rounded, q, 1.))
    q = np.minimum(q, 1.)
    d1 = diagonal[:, 0]; d2 = diagonal[:, 2]
    if np.any(((d1 == 0.) | (d2 == 0.)) & (q > 0.)):
        raise ValueError("a missing harmonic cannot carry an identified cross-harmonic even phase")
    theta = .5 * np.angle(c2)
    amplitude_variance = 2. * d1
    scatter = d2 * (1. - q) ** 2 / (1. + q * q)
    magnitude = np.divide(np.sqrt(d2) * np.sqrt(2. * q / (1. + q * q)),
                          np.sqrt(d1), out=np.zeros_like(d1), where=d1 > 0.)
    ratio = magnitude[:, None] * np.stack([np.cos(theta), -np.sin(theta)], axis=1)
    phase = np.arange(count, dtype=float) * (2. * np.pi / count)
    co = np.cos(phase); si = np.sin(phase); co2 = np.cos(2. * phase); si2 = np.sin(2. * phase)
    factor = np.zeros((len(diagonal), count, 4, 3))
    factor[:, :, 0, 0] = np.sqrt(amplitude_variance)[:, None] * co[None]
    factor[:, :, 1, 0] = np.sqrt(amplitude_variance)[:, None] * si[None]
    factor[:, :, 2, 0] = np.sqrt(amplitude_variance)[:, None] * (ratio[:, 0, None] * co2[None] - ratio[:, 1, None] * si2[None])
    factor[:, :, 3, 0] = np.sqrt(amplitude_variance)[:, None] * (ratio[:, 0, None] * si2[None] + ratio[:, 1, None] * co2[None])
    factor[:, :, 2, 1] = np.sqrt(scatter)[:, None]; factor[:, :, 3, 2] = np.sqrt(scatter)[:, None]
    rank = (amplitude_variance > 0.).astype(int) + 2 * (scatter > 0.).astype(int)
    return {"source_orbit_factor": factor, "source_orbit_phase_grid": phase,
            "source_orbit_phase_weight": np.full(count, 1. / count),
            "source_orbit_phase_log_weight": np.full(count, -np.log(count)),
            "source_orbit_even_c2": c2, "source_orbit_even_moment": np.stack([c2.real, c2.imag], axis=1),
            "source_orbit_even_concentration": q, "source_orbit_even_phase_axis": theta,
            "source_orbit_amplitude_variance": amplitude_variance, "source_orbit_H2_ratio": ratio,
            "source_orbit_H2_scatter": scatter, "source_orbit_rank": rank,
            "source_orbit_augmented_latent_dimension": np.full(len(diagonal), 3, dtype=int),
            "source_orbit_phase_convention": np.asarray("phi=atan2(-sin,cos); chi=phi2-2phi1; r=(|r|cos(theta),-|r|sin(theta))"),
            "source_orbit_boundary_semantics": np.asarray("q1 has rank1 and zero scatter; q0 retains a non-Gaussian H1 radial orbit; D1=0/q0 has an exact rank2 H2-only factor; augmented latent dimension is not physical rank")}


def calibrate_generator_reference_moments(role, source_id, independent_unit, raw_harmonic_power,
                                        error_harmonic_power, even_c2, *, row_weight=None,
                                        power_available=None, power_available_mass=None,
                                        phase_information_mass=None, phase_count=48, time_unit="h"):
    """Reduce already-gathered row measurements under original source/unit budgets.

    A period-support expansion is never an independent row. Unavailable/weak
    measurements retain their supplied weight and contribute no identified
    phase information. PSD projection follows population error subtraction.
    """
    role = np.asarray(role).astype(str); source = np.asarray(source_id).astype(str)
    unit = np.asarray(independent_unit).astype(str); n = len(role)
    raw = np.asarray(raw_harmonic_power, dtype=float); error = np.asarray(error_harmonic_power, dtype=float)
    contribution = np.asarray(even_c2, dtype=np.complex128)
    if (role.shape != (n,) or source.shape != (n,) or unit.shape != (n,) or raw.shape != (n, 2)
            or error.shape != (n, 2) or contribution.shape != (n,) or np.any(~np.isin(role, ["FG", "BG"]))):
        raise ValueError("reference measurements must have original row role/source/unit axes, powers[R,2], even_c2[R]")
    available = (np.isfinite(raw).all(1) & np.isfinite(error).all(1) if power_available is None
                 else np.asarray(power_available, dtype=bool))
    if available.shape != (n,) or np.any(~np.isfinite(raw[available])) or np.any(~np.isfinite(error[available])):
        raise ValueError("available harmonic power measurements must be finite")
    if np.any(raw[available] < 0.) or np.any(error[available] < 0.) or not np.isfinite(contribution).all():
        raise ValueError("raw/error power must be nonnegative and even moments finite")
    if np.any(np.abs(contribution) > 1. + 128. * np.finfo(float).eps):
        raise ValueError("each reference even moment must lie within the unit disk")
    # A composite identity avoids counting the same source name in two units
    # as one source; source/state descendants within one unit still share it.
    budget_id = (pd.factorize(pd.MultiIndex.from_arrays([unit, source]), sort=True)[0].astype(str)
                 if n else np.asarray([], dtype=str))
    weight = np.zeros(n, dtype=float)
    if row_weight is None:
        for label in ("FG", "BG"):
            weight += h._supervision_weights(role == label, np.zeros(n), np.ones(n, dtype=bool), budget_id, unit)["weight"]
    else:
        weight = np.asarray(row_weight, dtype=float).copy()
        if weight.shape != (n,) or not np.isfinite(weight).all() or np.any(weight < 0.):
            raise ValueError("row_weight must be original finite nonnegative source/unit budget weights")
    power_mass = available.astype(float) if power_available_mass is None else np.asarray(power_available_mass, dtype=float)
    phase_mass = (np.abs(contribution) > 0.).astype(float) if phase_information_mass is None else np.asarray(phase_information_mass, dtype=float)
    tolerance = 128. * np.finfo(float).eps
    if (power_mass.shape != (n,) or phase_mass.shape != (n,) or not np.isfinite(power_mass).all()
            or not np.isfinite(phase_mass).all() or np.any((power_mass < -tolerance) | (power_mass > 1. + tolerance))
            or np.any((phase_mass < -tolerance) | (phase_mass > 1. + tolerance))):
        raise ValueError("measurement availability masses must lie in [0,1] on the original row axis")
    power_mass = np.clip(power_mass, 0., 1.); phase_mass = np.clip(phase_mass, 0., 1.)
    raw_used = np.where(available[:, None], raw, 0.); error_used = np.where(available[:, None], error, 0.)
    labels = np.asarray(["FG", "BG"])
    raw_population = np.zeros((2, 2)); error_population = np.zeros((2, 2))
    corrected = np.zeros((2, 2)); positive = np.zeros((2, 2))
    diagonal = np.full((2, 4), .5); measured = np.zeros(2, dtype=bool)
    spectral = np.zeros(2, dtype=bool); phase_available = np.zeros(2, dtype=bool)
    estimated = np.zeros(2, dtype=np.complex128); used = estimated.copy(); budgets = []
    for index, label in enumerate(labels):
        rows = role == label; w = weight * rows; total = w.sum()
        observed_rows = rows & (weight > 0.)
        measured[index] = bool(observed_rows.any())
        raw_population[index] = np.sum(w[:, None] * raw_used, axis=0)
        error_population[index] = np.sum(w[:, None] * error_used, axis=0)
        corrected[index] = raw_population[index] - error_population[index]
        positive[index] = np.maximum(corrected[index], 0.)
        if total > 0.:
            estimated[index] = np.sum(w * contribution) / total
        if positive[index].sum() > 0.:
            spectral[index] = True
            diagonal[index] = np.repeat(positive[index] / positive[index].sum(), 2)
        phase_available[index] = (spectral[index] and diagonal[index, 0] > 0. and diagonal[index, 2] > 0.
                                  and bool(np.any(observed_rows & (phase_mass > 0.))))
        if phase_available[index]:
            used[index] = estimated[index]
        present_units = np.unique(unit[observed_rows])
        source_totals = np.bincount(pd.factorize(budget_id[observed_rows], sort=True)[0], weights=weight[observed_rows]) if observed_rows.any() else np.asarray([])
        effective_sources = (float(source_totals.sum() ** 2 / np.sum(source_totals ** 2)) if len(source_totals) else 0.)
        budgets.append({"role": str(label), "input_rows": int(rows.sum()), "positive_weight_rows": int(observed_rows.sum()),
                        "independent_units": int(len(present_units)), "independent_sources": int(len(source_totals)),
                        "effective_sources": effective_sources, "total_row_budget": float(total),
                        "power_available_budget": float(np.sum(w * power_mass)),
                        "phase_information_budget": float(np.sum(w * phase_mass)),
                        "unit_ids": present_units.tolist(),
                        "unit_budget": [float(weight[rows & (unit == item)].sum()) for item in present_units]})
    out = source_phase_orbit_factor(diagonal, used, phase_count)
    out.update(schema=np.asarray("respi_reference_only_generator_prior_v1"), roles=labels,
               source_spectral_diagonal=diagonal, source_reference_measured=measured,
               source_spectral_active=spectral, source_shape_available=spectral,
               source_even_phase_available=phase_available,
               spectral_raw_harmonic_power=raw_population,
               spectral_conditional_OLS_error_power=error_population,
               spectral_corrected_harmonic_power=corrected,
               spectral_PSD_harmonic_power=positive,
               source_estimated_even_c2=estimated,
               reference_role=role, reference_source_id=source, reference_unit=unit, reference_weight=weight,
               reference_raw_harmonic_power=raw, reference_error_harmonic_power=error,
               reference_even_c2=contribution, reference_power_available=available,
               reference_power_available_mass=power_mass, reference_phase_information_mass=phase_mass,
               budget_metadata_json=np.asarray(json.dumps(budgets, sort_keys=True)), time_unit=np.asarray(str(time_unit)),
               missing_source_policy=np.asarray("unmeasured isotropic unit-spectrum prior D=(.5,.5,.5,.5), c2=0; absence of a reference is not source absence"),
               spectral_measurement_semantics=np.asarray("row-weighted H1/H2 coefficient squared norms minus conditional OLS covariance traces; population PSD projection then d1+d2=1; approximate measurement moments, not biological ground truth"),
               reference_budget_semantics=np.asarray("original role/unit/source row weights retained before PSD; period support and repeated source views never expand independent sample count"),
               even_moment_semantics=np.asarray("one error-aware E_ref exp(2j*chi), including full period/null uncertainty; no second attenuation; incompatible zero-harmonic phase cue stored as estimated but neutral in factor"))
    return out


def calibrate_generator_reference_prior(reference_signal, reference_mask, time, period, role,
                                        source_id, independent_unit, *, known_period=None,
                                        known_period_mask=None, period_log_likelihood=None,
                                        null_probability=None, period_logq_includes_null=True,
                                        row_weight=None, reference_scale=None, phase_count=48,
                                        record_chunk=64, time_unit="h"):
    """Calibrate source shape from already fold-gathered reference waveforms.

    ``time`` may be shared [T] or independent actual coordinates [R,T]. Units
    must match known periods/support. Optional reference_scale is an explicit
    per-row measurement gauge, not a gain inferred from mixed/source additivity.
    Unknown periods use all supplied period mass plus null, never E[T].
    """
    from respi_hb_observation import source_reference_relative_h2_phase_mass
    values = np.asarray(reference_signal, dtype=float); mask = np.asarray(reference_mask, dtype=bool)
    if values.ndim != 2 or mask.shape != values.shape:
        raise ValueError("reference waveform/mask must share the original [row,time] axes")
    scale = np.ones(len(values)) if reference_scale is None else np.asarray(reference_scale, dtype=float)
    if scale.shape != (len(values),) or not np.isfinite(scale).all() or np.any(scale <= 0.):
        raise ValueError("reference_scale must have one explicit finite positive gauge per original reference row")
    measurement = source_reference_relative_h2_phase_mass(values / scale[:, None], mask, time, period,
        period_log_likelihood=period_log_likelihood, null_probability=null_probability,
        known_period=known_period, known_period_mask=known_period_mask,
        record_chunk=record_chunk, period_logq_includes_null=period_logq_includes_null,
        return_moments=True)
    out = calibrate_generator_reference_moments(role, source_id, independent_unit,
        measurement["reference_raw_harmonic_power"], measurement["reference_OLS_error_harmonic_power"],
        measurement["reference_even_c2"], row_weight=row_weight,
        power_available=measurement["reference_power_available_mass"] > 0.,
        power_available_mass=measurement["reference_power_available_mass"],
        phase_information_mass=measurement["reference_phase_information_mass"],
        phase_count=phase_count, time_unit=time_unit)
    out.update(reference_scale=scale.copy(), reference_known_period_mask=measurement["known_period_mask"],
               reference_null_probability=measurement["null_probability_used"],
               reference_period_support=np.asarray(period, dtype=float),
               period_logq_includes_null=np.asarray(bool(period_logq_includes_null)),
               reference_period_policy=np.asarray("known supplied T or full signal/null measurement density; no period-support pseudo-replication"),
               reference_gauge_policy=np.asarray("explicit reference_scale" if reference_scale is not None else "supplied waveform units; no inferred No/reference gain"))
    return out


def make_source_state_context(q_seed, state):
    """Dimensionless current-No coherence/loading/entropy contrasts, one row each.

    q_seed is the current proposal's exact [N,P,P] pair mass. State uses
    record_group_index (original labels) or group_index (positions in group_ids).
    No reference labels, source curves, or archived training-row states enter.
    """
    q = np.asarray(_fixed_q_array(q_seed), dtype=float)
    if (q.ndim != 3 or q.shape[1] != q.shape[2] or q.shape[1] < 2
            or not np.isfinite(q).all() or np.any(q < 0.)
            or not np.allclose(q.sum((1, 2)), 1., rtol=0., atol=1e-10)):
        raise ValueError("source-state context requires normalized finite current q_seed[N,P,P]")
    loading = np.asarray(_fixed_q_array(state["loadings"]), dtype=float)
    kappa = np.asarray(_fixed_q_array(state["kappa"]), dtype=float)
    groups = np.asarray(_fixed_q_array(state["group_ids"]), dtype=int)
    if (loading.shape != (len(q), 2) or kappa.shape != (len(groups), 2)
            or not pd.Index(groups).is_unique or not np.isfinite(loading).all()
            or not np.isfinite(kappa).all() or np.any((kappa < 0.) | (kappa > 1.))):
        raise ValueError("current decoder loadings/kappa/group axes do not match q_seed")
    if "record_group_index" in state:
        original = np.asarray(_fixed_q_array(state["record_group_index"]), dtype=int)
        position = pd.Index(groups).get_indexer(original)
    elif "group_index" in state:
        position = np.asarray(_fixed_q_array(state["group_index"]), dtype=int)
    else:
        raise ValueError("source-state context needs current record_group_index or group_index; it cannot infer record groups from training IDs")
    if position.shape != (len(q),) or np.any((position < 0) | (position >= len(groups))):
        raise ValueError("decoder group mapping does not cover the current No rows")
    magnitude = np.max(np.abs(loading), axis=1)
    normalized = np.divide(loading, magnitude[:, None], out=np.zeros_like(loading), where=magnitude[:, None] > 0.)
    power = normalized ** 2
    loading_contrast = np.divide(power[:, 0] - power[:, 1], power.sum(1),
                                 out=np.zeros(len(q)), where=power.sum(1) > 0.)
    fg = q.sum(2); bg = q.sum(1)
    log_fg = np.log(fg, out=np.zeros_like(fg), where=fg > 0.)
    log_bg = np.log(bg, out=np.zeros_like(bg), where=bg > 0.)
    entropy_contrast = (-np.sum(fg * log_fg, axis=1) + np.sum(bg * log_bg, axis=1)) / np.log(q.shape[1])
    return np.column_stack([kappa[position, 0] - kappa[position, 1], loading_contrast, entropy_contrast])


def prepare_generator_given_period_streamed(obs, q_pair, source_diagonal, orbit, noise, epoch, initial_state=None, maxiter=100, device='cuda', coefficient_factorization='independent_private'):
    """Same fixed-q coefficient E-step, one complete source cohort at a time.

    All records and all P x Q mass are retained. Source/unit weights and input
    identity are computed once on the full input, not renormalized per cohort.
    No GPU sufficient-statistic cache is retained in the returned small state.
    Expected-likelihood/message output arrays are CPU arrays in original order.
    """
    import hashlib
    from source_assignment_unified import detrend
    started = time.perf_counter()
    raw = np.asarray(_fixed_q_array(obs['signal']), dtype=np.float64)
    mask = np.asarray(_fixed_q_array(obs['mask']), dtype=bool)
    time_axis = np.asarray(_fixed_q_array(obs['time']), dtype=np.float64)
    period = np.asarray(_fixed_q_array(obs['period']), dtype=np.float64)
    if raw.ndim != 2 or mask.shape != raw.shape or time_axis.shape != (raw.shape[1],) or (period.ndim != 1):
        raise ValueError('streamed fixed-q generator needs actual shared time, N x T signal/mask and one period grid')
    N = len(raw)
    K = len(period)
    if tuple(q_pair.shape) != (N, K, K):
        raise ValueError('streamed fixed period q axes differ from complete No')
    if 'No_rms_scale' in obs:
        scale = np.asarray(_fixed_q_array(obs['No_rms_scale']), dtype=float)
    else:
        residual = detrend(raw, time_axis, mask)
        scale = np.sqrt(np.sum(residual ** 2, axis=1) / mask.sum(1))
        scale = np.where(scale > 0.0, scale, 1.0)
    if scale.shape != (N,) or np.any(scale <= 0.0) or (not np.isfinite(scale).all()):
        raise ValueError('streamed No normalization must have one finite positive record scale')
    digest = lambda value: hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()

    def qrows(index):
        if torch.is_tensor(q_pair):
            ix = torch.as_tensor(index, dtype=torch.long, device=q_pair.device)
            return q_pair.detach().index_select(0, ix).to(device='cpu', dtype=torch.float64).numpy()
        return np.asarray(q_pair[index], dtype=np.float64)
    hasher = hashlib.sha256()
    for start in range(0, N, 64):
        block = qrows(np.arange(start, min(start + 64, N)))
        hasher.update(np.ascontiguousarray(block).tobytes())
    q_hash = hasher.hexdigest()
    group = np.asarray(_fixed_q_array(obs['run_index']), dtype=np.int64)
    train = np.asarray(_fixed_q_array(obs['training_source_mask']), dtype=bool)
    query = np.asarray(_fixed_q_array(obs['query_mask']), dtype=bool)
    source = np.asarray(_fixed_q_array(obs['reference_source_id'])).astype(str)
    unit = np.asarray(_fixed_q_array(obs['independent_unit'])).astype(str)
    if any((value.shape != (N,) for value in (group, train, query, source, unit))) or np.any(train & query):
        raise ValueError('streamed generator source/unit/training/query identities differ from No')
    ids, inverse = np.unique(group, return_inverse=True)
    G = len(ids)
    for g in range(G):
        rows = inverse == g
        if np.any(train[rows]) and np.any(query[rows]):
            raise ValueError('one streamed generator cohort mixes training and held-out units')
    info = h._supervision_weights(train, np.zeros(N), np.ones(N, dtype=bool), source, unit)
    record_weight = np.asarray(info['weight'], dtype=float)
    group_weight = np.bincount(inverse, weights=record_weight, minlength=G)
    noise_values = {k: float(np.asarray(_fixed_q_array(noise[k]))) for k in ('ou_variance', 'tau', 'white_variance', 'trend_variance')}
    geometry = {'signal_sha256': digest(raw), 'time_sha256': digest(time_axis), 'mask_sha256': digest(mask), 'period_sha256': digest(period), 'scale_sha256': digest(scale), 'epoch': float(np.asarray(_fixed_q_array(epoch))), 'noise_json': json.dumps(noise_values, sort_keys=True)}
    cache = obs.get('generator_statistics')
    if cache is not None and cache.get('identity') != geometry:
        raise ValueError('streamed generator cached geometry differs in current No/time/mask/period/noise/epoch')
    diagonal = np.asarray(_fixed_q_array(source_diagonal), dtype=float)
    if orbit is None:
        factor_array = None
    else:
        factor = tensor(orbit, 'cpu').detach()
        if factor.ndim == 4:
            factor = cartesian_source_phase_factors(factor)
        factor_array = factor.numpy()
    identity = {'case_index': int(np.asarray(_fixed_q_array(obs.get('case_index', -1)))), 'geometry': geometry, 'q_pair_sha256': q_hash, 'source_spectral_sha256': digest(diagonal), 'orbit_sha256': 'Gaussian' if factor_array is None else digest(factor_array), 'group_sha256': digest(group), 'training_sha256': digest(train), 'query_sha256': digest(query)}
    if coefficient_factorization in ('conditional_private', 'conditional_private_cavity'):
        identity['coefficient_factorization'] = coefficient_factorization
    elif coefficient_factorization != 'independent_private':
        raise ValueError('unknown streamed fixed-q coefficient factorization')
    if initial_state is not None and initial_state.get('identity') != identity:
        raise ValueError('streamed generator warm state differs in No/case/q/source-prior/budget')
    initial_gain = None if initial_state is None else np.asarray(initial_state['loadings'], dtype=float)
    initial_kappa = None if initial_state is None else np.asarray(initial_state['kappa'], dtype=float)
    if initial_state is not None and (initial_gain.shape != (N, 2) or initial_kappa.shape != (G, 2)):
        raise ValueError('streamed generator warm loading/coherence axes differ')
    likelihood = np.empty((N, K, K))
    message = np.empty_like(likelihood)
    coefficient_mean = np.empty((N, 8))
    coefficient_second = np.empty((N, 8, 8))
    loadings = np.empty((N, 2))
    kappas = np.empty((G, 2))
    shared_mean = np.empty((G, 8))
    shared_covariance = np.empty((G, 8, 8))
    group_keys = ('coefficient_kl', 'loading_log_prior', 'observed_count', 'coefficient_log_normalizer', 'coefficient_free_energy', 'shared_joint_latent_kl', 'group_converged', 'group_iterations')
    grouped = {k: np.empty(G, dtype=bool if k == 'group_converged' else np.int64 if k == 'group_iterations' else float) for k in group_keys}
    observed_count = np.empty(N)
    expected_record = np.empty(N)
    histories = []
    phase_weights = []
    for g, original_group in enumerate(ids):
        index = np.flatnonzero(inverse == g)
        local_q = qrows(index)
        local_obs = {'signal': raw[index], 'mask': mask[index], 'time': time_axis, 'period': period, 'run_index': group[index], 'training_source_mask': train[index], 'query_mask': query[index], 'reference_source_id': source[index], 'independent_unit': unit[index], 'No_rms_scale': scale[index], 'case_index': identity['case_index']}
        if 'trace_id' in obs:
            local_obs['trace_id'] = np.asarray(_fixed_q_array(obs['trace_id']))[index]
        if 'run_names' in obs:
            local_obs['run_names'] = np.asarray(_fixed_q_array(obs['run_names']))
        local_initial = None
        if initial_state is not None:
            local_geometry = dict(geometry, signal_sha256=digest(raw[index]), mask_sha256=digest(mask[index]), scale_sha256=digest(scale[index]))
            local_identity = dict(identity, geometry=local_geometry, q_pair_sha256=digest(local_q), group_sha256=digest(group[index]), training_sha256=digest(train[index]), query_sha256=digest(query[index]))
            local_initial = {'identity': local_identity, 'loadings': initial_gain[index], 'kappa': initial_kappa[g:g + 1]}
        local_payload, local_state = prepare_generator_given_period(local_obs, local_q, diagonal, factor_array, noise_values, epoch, initial_state=local_initial, maxiter=maxiter, device=device, coefficient_factorization=coefficient_factorization)
        if local_payload['group_ids'].shape != (1,) or int(local_payload['group_ids'][0]) != int(original_group):
            raise ValueError('local generator changed the complete original cohort mapping')
        likelihood[index] = local_payload['expected_loglik']
        message[index] = local_payload['encoder_message']
        observed_count[index] = local_payload['record_observed_count']
        expected_record[index] = local_payload['expected_loglik_by_record']
        for key in group_keys:
            grouped[key][g] = local_payload[key][0]
        loadings[index] = local_state['loadings']
        kappas[g] = local_state['kappa'][0]
        coefficient_mean[index] = local_state['coefficient_mean']
        coefficient_second[index] = local_state['coefficient_second']
        shared_mean[g] = local_state['shared_mean'][0]
        shared_covariance[g] = local_state['shared_covariance'][0]
        phase_weights.append(local_state['shared_phase_weight'][0])
        histories.append(local_state['groups'][0])
        del local_payload, local_state, local_q, local_initial, local_obs
    payload = dict(grouped, expected_loglik=likelihood, encoder_message=message, record_observed_count=observed_count, expected_loglik_by_record=expected_record, group_weight=group_weight, record_weight=record_weight, group_ids=ids, group_index=inverse, run_index=group, period=period, all_groups_converged=np.asarray(bool(np.all(grouped['group_converged']))), e_step_iteration_limit=np.asarray(int(maxiter)), q_pair_sha256=np.asarray(q_hash), case_index=np.asarray(identity['case_index']), time=time_axis, mask=mask, signal_sha256=np.asarray(geometry['signal_sha256']), No_rms_scale=scale, calibration_epoch=np.asarray(geometry['epoch']), training_source_mask=train, query_mask=query, reference_source_id=source, independent_unit=unit, inference_kind=np.asarray('fixed_period_qPeriod_times_qSharedPhase_times_qPrivate_given_PeriodShared; Rao-Blackwell full-support' if coefficient_factorization in ('conditional_private', 'conditional_private_cavity') else 'fixed_period_joint_meanfield_qPeriod_times_qSharedPrivatePhase; full-support expected Gram'), normalization=np.asarray('current No-only detrended RMS; absolute raw-unit likelihood includes Jacobian'), loading_prior_semantics=np.asarray('independent N(0,I2) per original record; includes log normalizer'), No_target_labels_used_in_E_step=np.asarray(False), q_period_updated=np.asarray(False), execution_kind=np.asarray('complete-cohort streamed fixed-q constructor; original global source/unit budgets'), geometry_cache_policy=np.asarray('one complete cohort at a time; GPU statistics released; no cumulative global geometry cache'), wall_time_s=np.asarray(time.perf_counter() - started))
    if 'trace_id' in obs:
        payload['trace_id'] = np.asarray(_fixed_q_array(obs['trace_id']))
    if 'run_names' in obs:
        payload['run_names'] = np.asarray(_fixed_q_array(obs['run_names']))
    state = {'identity': identity, 'loadings': loadings, 'kappa': kappas, 'group_ids': ids, 'record_group_index': group.copy(), 'group_index': inverse.copy(), 'coefficient_mean': coefficient_mean, 'coefficient_second': coefficient_second, 'shared_mean': shared_mean, 'shared_covariance': shared_covariance, 'shared_phase_weight': phase_weights, 'groups': histories, 'execution_kind': 'complete_cohort_streamed_no_retained_geometry'}
    return (payload, state)


def temporal_source_parameter_model(model, cases=None):
    """Export learned prediction parameters, excluding labels and input-batch arrays."""
    import numpy as np
    import pandas as pd
    operator_kind=str(np.asarray(model.get('source_transfer_operator','')).item())
    if operator_kind=='reference_source_graph':
        from respi_source_graph import source_graph_parameter_model
        return source_graph_parameter_model(model,cases=cases)
    if operator_kind not in {'paired_linear_temporal','adaptive_bilinear','conditional_source_covariance','reference_qrs_renewal','reference_circular_phase','reference_spectral_density','reference_conditional_wave_density','reference_multichannel_schur_gp'}:
        raise ValueError('parameter export expects a fitted current-No source recognition model')
    case_ids = np.asarray(model['case_index'], dtype=int)
    selected = case_ids.copy() if cases is None else np.asarray(cases, dtype=int)
    rows = pd.Index(case_ids).get_indexer(selected)
    if np.any(rows < 0) or len(np.unique(selected)) != len(selected):
        raise ValueError('export cases must be unique archived actual case IDs')
    common = ['schema','readout_kind','period','period_scale','param_names','time_unit',
        'source_filter_policy','joint_source_cohort','posterior_source_training','source_conditional_law',
        'cohort_inference','ablation_mode','sigma_dispersion_fraction','transport_bandwidth_fraction','observation_law','candidate_only',
        'observation_noise_policy','observation_cache_noise_policy','noise_component_tau',
        'noise_base_parameter_count','noise_weight_policy','measurement_temperature_scope',
        'source_state_policy','lambda_generation','source_transfer_lag_fractions',
        'source_transfer_period_scale','source_transfer_operator','background_reference_kind',
        'source_observation_grouping','source_encoder_training','source_recognition_coupling','reference_wave_population','source_observation_noise_policy','source_role_policy']
    aligned = ['param_theta','reference_log_dof','log_prior_mu_base','log_prior_sigma_base',
        'log_source_reference_potential','background_log_prior_mu_base','background_log_prior_sigma_base',
        'background_log_source_reference_potential','phase_grid','fg_phase_mass','bg_phase_mass',
        'source_transfer_coefficient','source_transfer_available',
        'source_adaptive_state_center','source_adaptive_state_precision','source_adaptive_training_leverage',
        'source_covariance_loading','source_covariance_noise']
    compact = {key:np.array(model[key],copy=True) for key in common if key in model}
    compact.update({key:np.asarray(model[key])[rows].copy() for key in aligned if key in model})
    if 'source_filter_delta' in model:
        delta_ids = np.asarray(model.get('source_filter_delta_case_index', case_ids), dtype=int)
        delta_rows = pd.Index(delta_ids).get_indexer(selected)
        if np.any(delta_rows < 0):
            raise ValueError('source-filter numeric calibration does not cover the exported cases')
        compact.update(source_filter_delta=np.asarray(model['source_filter_delta'])[delta_rows].copy(),
            source_filter_delta_case_index=selected.copy(), source_filter_delta_indexing=np.asarray('actual_case_index'))
    elif np.asarray(model.get('bf_source_filter',0.)).ndim>=3:
        raise ValueError('source-filter data matrices alone are not a portable numeric source model')
    if operator_kind in {'reference_qrs_renewal','reference_circular_phase','reference_spectral_density','reference_conditional_wave_density','reference_multichannel_schur_gp'}:
        compact.update({key:np.array(value,copy=True) for key,value in model.items() if key.startswith('source_event__')})
        if operator_kind=='reference_multichannel_schur_gp':
            from respi_source_schur_sensor import SCHUR_SENSOR_PARAMETER_NAMES
            sensor_ids=np.asarray(model['source_event__case_index'],int)
            sensor_rows=pd.Index(sensor_ids).get_indexer(selected)
            if (sensor_rows<0).any():raise ValueError('source sensor misses an exported actual case')
            for key in SCHUR_SENSOR_PARAMETER_NAMES+('train_reference_source_count',):
                compact['source_event__'+key]=np.asarray(model['source_event__'+key])[sensor_rows].copy()
            compact['source_event__case_index']=selected.copy()
    compact.update(case_index=selected.copy(), generation_raw_decoder_active=np.asarray(True),
        source_transfer_decoder=np.asarray('embedded_current_No_reference_observation' if operator_kind in {'reference_qrs_renewal','reference_circular_phase','reference_spectral_density','reference_conditional_wave_density','reference_multichannel_schur_gp'} else 'embedded_current_No_temporal_source_recognition'),
        model_artifact_role=np.asarray('prediction_parameters_only; no reference labels, No batch matrices or saved predictions'))
    return compact



def predict_temporal_source_file(model_path, output_path, input_path=None,
        observation_cache=None, cases=(0,), input_time_unit=None, device='cpu',
        streaming=False, stream_rows_per_chunk=1024):
    """Write current-No predictions through the shared public file entry.

    Raw times are converted from input_time_unit to the archived model unit.
    The output period and all reported means remain in that archived unit.
    """
    from pathlib import Path
    import numpy as np
    import pandas as pd
    model_path=Path(model_path);output_path=Path(output_path)
    input_path=None if input_path is None else Path(input_path)
    observation_cache=None if observation_cache is None else Path(observation_cache)
    if (input_path is None)==(observation_cache is None):
        raise ValueError('supply exactly one raw input or complete No observation cache')
    if output_path.suffix.lower()!='.csv':
        raise ValueError('output must name a CSV; its same-stem NPZ contains period masses')
    protected=[p.resolve() for p in [input_path,observation_cache,model_path] if p is not None]
    if output_path.resolve() in protected or output_path.with_suffix('.npz').resolve() in protected:
        raise ValueError('prediction outputs must not overwrite input, observation cache or model')
    with np.load(model_path,allow_pickle=False) as archive:
        model=temporal_source_parameter_model(dict(archive),cases=cases)
    if str(model.get("source_transfer_operator",""))=="reference_source_graph":
        model["model_directory"]=np.asarray(str(model_path.parent.resolve()))
    if input_path is not None:
        frame=(pd.read_parquet(input_path) if input_path.suffix.lower() in {'.parquet','.pq'}
               else pd.read_csv(input_path,encoding='utf-8-sig'))
        source=frame
        metadata=frame[['trace_id','run','condition']].drop_duplicates().set_index('trace_id')
    else:
        with np.load(observation_cache,allow_pickle=False) as archive:
            source=dict(archive)
        metadata=pd.DataFrame({'trace_id':source['trace_id'],
            'run':source['run_names'][source['run_index']]}).set_index('trace_id')
    result=predict_temporal_source_recognition(source,model,cases=cases,device=device,
        input_time_unit=input_time_unit,streaming=streaming,
        stream_rows_per_chunk=stream_rows_per_chunk)
    ids=result['trace_id'].astype(str);metadata=metadata.reindex(ids)
    run=pd.Index(result['run_names'].astype(str)).get_indexer(metadata.run.astype(str))
    assert metadata.index.is_unique and (run>=0).all()
    posterior=np.asarray(result['posterior'],dtype=float)
    estimate=np.asarray(result['estimate'],dtype=float);period=np.asarray(model['period'],dtype=float)
    assert np.isfinite(posterior).all() and np.allclose(posterior.sum(-1),1.,rtol=1e-10,atol=1e-12)
    current_cdf=str(model.get("source_encoder_training",""))=="unified_source_graph_reference_trajectory"
    if current_cdf:
        from respi_joint_trajectory import joint_period_quantiles
        expected=joint_period_quantiles(period,posterior.reshape(-1,len(period)),[.5])[:,0].reshape(estimate.shape)
    else:expected=posterior@period
    assert np.allclose(expected,estimate,rtol=1e-10,atol=1e-12)
    case_ids=np.asarray(result['case_index'],dtype=int)
    mean=np.asarray(result['group_mean'],dtype=float)[:,run];count=len(ids)
    table=pd.DataFrame({'case_index':np.repeat(case_ids,count),
        'trace_id':np.tile(ids,len(case_ids)),'run':np.tile(metadata.run.to_numpy(dtype=str),len(case_ids)),
        'estimate_period':estimate.reshape(-1),'experiment_mean':mean.reshape(-1),
        'individual_deviation':np.asarray(result['deviation']).reshape(-1),
        'time_unit':str(model['time_unit'])})
    if 'condition' in metadata:
        table['condition']=np.tile(metadata.condition.to_numpy(dtype=str),len(case_ids))
    for key in ['informative_probability','posterior_standard_deviation','event_peak_count','background_null_probability']:
        if key in result:table[key]=np.asarray(result[key]).reshape(-1)
    if 'event_peak_count' in table:table['low_information_peak_count']=table.event_peak_count.le(1)
    if 'background_period_posterior' in result:
        table['background_estimate_period']=(np.asarray(result["background_period_point_estimate"]).reshape(-1)
            if current_cdf else (np.asarray(result['background_period_posterior'])@period).reshape(-1))
    for source_name in ("foreground","background"):
        key=source_name+"_period_interval_95"
        if key in result:
            intervals=np.asarray(result[key]).reshape(-1,2)
            table[source_name+"_period_low95"]=intervals[:,0];table[source_name+"_period_high95"]=intervals[:,1]

    output_path.parent.mkdir(parents=True,exist_ok=True)
    table.to_csv(output_path,index=False,encoding='utf-8',lineterminator='\n')
    posterior_path=output_path.with_suffix('.npz')
    archive=dict(result)
    archive.update(period=period,time_unit=model['time_unit'],
        model_path=np.asarray(str(model_path.resolve())),
        input_path=np.asarray(str((input_path or observation_cache).resolve())),
        prediction_contract=np.asarray('current_No_only; embedded_parameters; no_reference_curves_or_training_predictions'))
    np.savez_compressed(posterior_path,**archive)
    print('PREDICTED',count,'records',len(case_ids),'cases',str(output_path),str(posterior_path),flush=True)
    return table,result

def fit_temporal_source_recognition(obs_bundle, reference, qualified, training_run, independent_unit,
                                     reference_source_id=None, case_indices=None,
                                     source_reference_allowed=None, source_reference_reader=None,
                                     source_transfer_model=None, query_mask=None, training_source_mask=None,
                                     initial_parameters=None, maxiter=900, device='cpu',
                                     source_encoder_training='paired_reconstruction',
                                     source_observation_grouping='independent_records',source_transfer_statistics=None,return_source_operator=False,source_event_observation=None,source_event_parameters=None,source_recognition_coupling='product',joint_wave_density=False,latent_source_reference_prior=None, **fit_options):
    """Common fitting API: paired source encoder plus source-clock posterior.

    The caller supplies the original source/unit exclusion protocol. A reference
    reader is called only on this case's permitted FG rows, or an already fitted
    same-protocol source-operator artifact can be reused. With no waveform
    references the optional encoder is the zero-information field, not invented
    waveform data. Scalar/waveform source observations are passed to fit_respi_hb
    through its existing typed reference arguments.
    """
    import numpy as np
    import pandas as pd
    import json
    import respi_hb_model as h
    from respi_hb_observation import (build_source_filter_ou_statistics,
        build_temporal_source_transfer_statistics, fit_temporal_source_transfer,
        apply_temporal_source_transfer)
    if source_recognition_coupling not in {'product','replace_fg_marginal','hierarchical_transport','mixture_fg_marginal','conditional_wave_density','joint_sensor','joint_sensor_roles'}:
        raise ValueError('unknown source recognition coupling')
    event_active=source_event_observation is not None
    circular_event=event_active and source_event_parameters is not None and str(np.asarray(source_event_parameters.get('source_event_operator','')).item())=='conditional_circular_mean_v1'
    spectral_event=event_active and source_event_parameters is not None and str(np.asarray(source_event_parameters.get('source_event_operator','')).item())=='reference_spectral_density'
    wave_density_event=event_active and source_event_parameters is not None and str(np.asarray(source_event_parameters.get('source_event_operator','')).item())=='conditional_source_wave_density'
    schur_event=event_active and source_event_parameters is not None and str(np.asarray(source_event_parameters.get('source_event_operator','')).item())=='conditional_multichannel_schur_gp'
    if schur_event and source_recognition_coupling not in {'joint_sensor','joint_sensor_roles'}:raise ValueError('the direct Schur sensor replaces the raw joint observation once')
    if joint_wave_density and (not wave_density_event or str(source_event_parameters.get('source_density_feature_law',''))!='period_local_harmonic_covariance_marked_v1'):
        raise ValueError('joint wave-clock training needs the marked period-local density family')
    if wave_density_event and source_recognition_coupling!='conditional_wave_density':
        raise ValueError('normalized source density uses its unit-weight correction outside measurement temperature')
    if event_active and (source_event_parameters is None or source_transfer_model is not None or return_source_operator):
        raise ValueError('QRS recognition uses its reference-calibrated event parameters, not a temporal/source-only operator')
    if event_active and not circular_event and not spectral_event and not wave_density_event and not schur_event and source_observation_grouping!='shared_within_run':
        raise ValueError('simultaneous QRS sensors must share their physical source period')
    if source_encoder_training not in {'paired_reconstruction','paired_reconstruction_period','joint_source_clock','adaptive_bilinear','conditional_source_covariance','latent_clock_adaptive','latent_instantaneous'}:
        raise ValueError('unknown temporal source-encoder training objective')
    if source_observation_grouping not in {'independent_records','shared_within_run'}:
        raise ValueError('unknown physical source/observation mapping')
    parent_kind='' if source_transfer_model is None else str(source_transfer_model.get('source_transfer_operator',''))
    covariance_active=source_encoder_training=='conditional_source_covariance' or parent_kind=='conditional_source_covariance'
    covariance_training=(source_encoder_training=='conditional_source_covariance' and return_source_operator and parent_kind=='adaptive_bilinear')
    if covariance_active and not covariance_training and parent_kind!='conditional_source_covariance':
        raise ValueError('fit the covariance source stage from its same-case adaptive mean, then supply that covariance operator to the clock')
    if covariance_active:
        from respi_source_covariance import fit_source_covariance,apply_conditional_source_covariance
    adaptive=(source_encoder_training in {'adaptive_bilinear','conditional_source_covariance','latent_clock_adaptive','latent_instantaneous'} or parent_kind in {'adaptive_bilinear','conditional_source_covariance'})
    if adaptive:
        from respi_adaptive_source import fit_adaptive_source_transfer,apply_adaptive_source_transfer,ADAPTIVE_SOURCE_FIELDS
    joint_mode=source_encoder_training=='joint_source_clock'
    if joint_mode and (event_active or return_source_operator or source_transfer_model is not None):
        raise ValueError('joint source-clock training starts from legal paired waves in fit mode, not a fixed operator or QRS branch')
    obs_bundle=dict(obs_bundle,source_observation_grouping=np.asarray(source_observation_grouping))
    N = len(obs_bundle['trace_id']); P = len(obs_bundle['period']); G = len(obs_bundle['run_names'])
    training_run = np.asarray(training_run, dtype=bool)
    run = np.asarray(obs_bundle['run_index'], dtype=int)
    allowed = training_run[:, run].copy()
    if training_source_mask is not None:
        allowed &= np.asarray(training_source_mask, dtype=bool)
    query = None if query_mask is None else np.asarray(query_mask, dtype=bool)
    if query is not None and (query.shape != allowed.shape or np.any(query & allowed)):
        raise ValueError('source fitting query and permitted training coordinates overlap or differ')
    selected = np.arange(len(training_run)) if case_indices is None else np.asarray(case_indices, dtype=int)
    source_id = np.asarray(obs_bundle['trace_id'] if reference_source_id is None else reference_source_id).astype(str)
    unit = np.asarray(independent_unit).astype(str)
    if source_transfer_model is not None and source_reference_allowed is None:
        raise ValueError('reusing a source operator requires its original permitted waveform-reference mask')
    wave_allowed = np.zeros_like(allowed) if source_reference_allowed is None else np.asarray(source_reference_allowed, dtype=bool)
    if wave_allowed.shape != allowed.shape or np.any(wave_allowed & ~allowed):
        raise ValueError('source-waveform references exceed the original training/source budget')
    # A memoryless optical source law must not learn a preferred training
    # period via a temporal frequency response. Existing delayed operators
    # retain their actual archived lag coordinates, not a renamed new model.
    lag = (np.asarray(source_transfer_model['lag_fractions'],float) if source_transfer_model is not None else
           np.asarray([0.]) if source_encoder_training=='latent_instantaneous' else np.linspace(-.5,.5,17))
    scale = float(np.asarray(obs_bundle.get('period_scale', np.sqrt(obs_bundle['period'][0] * obs_bundle['period'][-1]))))
    coefficient = np.zeros((len(selected),6,3*len(lag)) if adaptive else (len(selected),3*len(lag)))
    adaptive_values=({key:np.zeros((len(selected),)+shape) for key,shape in zip(ADAPTIVE_SOURCE_FIELDS,[(5,),(6,6),()])} if adaptive else {})
    covariance_values=({'source_covariance_loading':np.zeros((len(selected),3*len(lag),2)),
        'source_covariance_noise':np.zeros(len(selected))} if covariance_active else {})
    available = np.zeros(len(selected), bool)
    source_counts = wave_allowed[selected].sum(1)
    if event_active:
        event_rows=pd.Index(np.asarray(source_event_parameters['case_index'],int)).get_indexer(selected)
        if (event_rows<0).any():raise ValueError('QRS parameters miss an actual calibration case ID')
        source_counts=np.asarray(source_event_parameters['train_reference_source_count'])[event_rows]
        available[:]=True
        if wave_density_event:available[:]=source_counts>0
    if source_transfer_model is not None:
        operator = source_transfer_model
        op_rows = pd.Index(np.asarray(operator['case_index'], dtype=int)).get_indexer(selected)
        if np.any(op_rows < 0):
            raise ValueError('source operator lacks a requested actual exclusion case')
        for key in ['trace_id', 'run_names', 'period']:
            if not np.array_equal(np.asarray(operator[key]), np.asarray(obs_bundle[key])):
                raise ValueError('source operator differs from current input: ' + key)
        if not np.array_equal(np.asarray(operator['training_run'])[op_rows], training_run[selected]):
            raise ValueError('source operator uses different training experiment units')
        op_query_key = 'query_mask' if 'query_mask' in operator else 'source_refs_query_mask'
        if query is not None and not np.array_equal(np.asarray(operator[op_query_key])[op_rows], query[selected]):
            raise ValueError('source operator uses different held-out source units')
        if 'training_source_mask' in operator and not np.array_equal(np.asarray(operator['training_source_mask'])[op_rows], allowed[selected]):
            raise ValueError('source operator uses a different permitted source mask')
        lag = np.asarray(operator['lag_fractions'], dtype=float)
        scale = float(np.asarray(operator['period_scale']))
        coefficient = np.asarray(operator['coefficient'], dtype=float)[op_rows].copy()
        available = np.asarray(operator.get('source_transfer_available', np.ones(len(operator['case_index']), bool)))[op_rows].astype(bool)
        if adaptive:
            adaptive_values={key:np.asarray(operator[key])[op_rows].copy() for key in ADAPTIVE_SOURCE_FIELDS}
        if parent_kind=='conditional_source_covariance':
            covariance_values={key:np.asarray(operator[key])[op_rows].copy() for key in covariance_values}
        if coefficient.shape != ((len(selected),6,3*len(lag)) if adaptive else (len(selected),3*len(lag))):
            raise ValueError('source operator coefficient layout differs from the temporal source model')
        if np.any(available & (source_counts == 0)):
            raise ValueError('a learned waveform operator has no permitted calibration references in this case')
        if 'canonical_fg_reference_mask' in operator and not np.array_equal(np.asarray(operator['canonical_fg_reference_mask'])[op_rows], wave_allowed[selected]):
            raise ValueError('source operator waveform budget differs from the original permitted source rows')
    statistics = source_transfer_statistics
    if not event_active and (bool(available.any()) or bool(wave_allowed[selected].any())):
        if statistics is None:
            base = build_source_filter_ou_statistics(obs_bundle)
            statistics = build_temporal_source_transfer_statistics(base, scale, lag)
        else:
            if not np.array_equal(statistics['lag_fractions'],lag) or float(statistics['period_scale'])!=scale:
                raise ValueError('reused current-No source statistics have different physical delay coordinates')
            for key in ('trace_id','run_names','period','time'):
                if not np.array_equal(statistics['source_statistics'][key],obs_bundle[key]):
                    raise ValueError('reused source statistics differ from current No: '+key)
    source_training_summaries=[];joint_source_cases={}
    latent_training=source_encoder_training in {'latent_clock_adaptive','latent_instantaneous'}
    latent_reference_values=({'source_reference_GP_noise_fraction':np.zeros(len(selected)),
        'source_reference_GP_model_log_prior':np.zeros((len(selected),3))} if latent_training else {})
    if joint_mode and bool(wave_allowed[selected].any()):
        if 'joint_current_No_geometry' not in statistics:
            statistics['joint_current_No_geometry']=prepare_current_source_score_geometry(statistics,obs_bundle['effective_dof'])
        joint_no_geometry=statistics['joint_current_No_geometry']
    if not event_active and source_transfer_model is None and bool(wave_allowed[selected].any()):
        if source_reference_reader is None:
            raise ValueError('paired FG waveform reference rows need their actual row reader')
        for lane, case in enumerate(selected):
            rows = np.flatnonzero(wave_allowed[case])
            if len(rows):
                values = source_reference_reader(rows, np.asarray(obs_bundle['time']))
                if adaptive:
                    if latent_training:
                        from respi_conditional_source_density import reference_latent_clock_targets
                        safe_reference=np.where(allowed[case]&np.asarray(qualified,bool),reference,np.nan)
                        latent=reference_latent_clock_targets(statistics["source_statistics"],values,rows,source_id,unit,
                            safe_reference,allowed[case]&np.asarray(qualified,bool),
                            reference_prior=None if latent_source_reference_prior is None else latent_source_reference_prior.get(int(case)),maxiter=maxiter)
                        fitted=fit_adaptive_source_transfer(statistics,latent["mean"],rows,source_id,unit,maxiter=maxiter,reference_expected_energy=latent["expected_energy"])
                        fitted["latent_reference_summary"]={key:value for key,value in latent.items() if key not in {"mean","expected_energy","reference_model_log_prior"}}
                        latent_reference_values["source_reference_GP_noise_fraction"][lane]=latent["reference_noise_fraction"]
                        latent_reference_values["source_reference_GP_model_log_prior"][lane]=latent["reference_model_log_prior"]
                    else:
                        fitted=fit_adaptive_source_transfer(statistics,values,rows,source_id,unit,maxiter=maxiter)
                    for key in ADAPTIVE_SOURCE_FIELDS:adaptive_values[key][lane]=fitted[key]
                elif source_encoder_training in {'paired_reconstruction','joint_source_clock'}:
                    fitted = fit_temporal_source_transfer(statistics, values, rows, source_id, unit)
                elif np.any(np.asarray(qualified,bool)[rows]&np.isfinite(np.asarray(reference)[rows])):
                    fitted = fit_task_temporal_source_transfer(statistics,values,rows,source_id,unit,
                        np.asarray(obs_bundle['effective_dof']),reference=reference,qualified=qualified,
                        maxiter=maxiter,device=device,profile_scale=True)
                else:
                    teacher=fit_options.get('waveform_supervision_case',{}).get(int(case),{}).get('fg')
                    if teacher is None:
                        raise ValueError('unknown-period FG source training requires its legal own-wave measurement likelihood')
                    teacher_rows=pd.Index(np.asarray(teacher['row_index'],int)).get_indexer(rows)
                    if (teacher_rows<0).any():
                        raise ValueError('FG measurement reference rows do not cover the permitted waveform-source budget')
                    if str(teacher.get('reference_kind',''))!='measurement_likelihood':
                        raise ValueError('task-aware unknown-period FG encoder needs a measurement likelihood, not a pseudo point label')
                    fitted = fit_task_temporal_source_transfer(statistics,values,rows,source_id,unit,
                        np.asarray(obs_bundle['effective_dof']),reference_log_likelihood=np.asarray(teacher['loglik'])[teacher_rows],
                        maxiter=maxiter,device=device,profile_scale=True)
                coefficient[lane] = fitted['coefficient']; available[lane] = True
                if joint_mode:
                    prior=prepare_task_source_geometry(statistics,values,rows,source_id,unit,obs_bundle['effective_dof'])
                    joint_source_cases[int(case)]={'score_geometry':joint_no_geometry,'precision':prior['precision'],
                        'rhs':prior['reconstruction_rhs'],'constant':1.+prior['penalty'],
                        'initial_coefficient':fitted['coefficient'].copy(),
                        'training_wave_reference_rows':int(len(rows)),'query_reference_rows':0}
                source_training_summaries.append({'case_index':int(case),'training_objective':source_encoder_training,
                    'reference_rows':len(rows),'source_reconstruction_mse':float(fitted['source_reconstruction_mse']),
                    'iterations':int(fitted.get('iterations',0)),'success':bool(fitted.get('success',True)),
                    'objective_value':float(fitted['objective_value']),
                    **({'latent_reference':fitted['latent_reference_summary'],'reference_target_kind':fitted['reference_target_kind'],'expected_target_energy':fitted['expected_target_energy']} if 'latent_reference_summary' in fitted else {}),
                    'task_reference_kind':fitted.get('task_reference_kind','wave_reconstruction_only'),
                    'optimizer_parameterization':fitted.get('optimizer_parameterization','convex_normal_equation'),
                    **{key:float(fitted[key]) for key in ['static_precision','modulation_precision','wave_noise_precision','weighted_measurement_dof','effective_parameter_count','gradient_norm','normal_equation_residual'] if key in fitted}})
    if covariance_training:
        if source_reference_reader is None:
            raise ValueError('conditional source covariance needs its permitted paired-wave reader')
        for lane,case in enumerate(selected):
            rows=np.flatnonzero(wave_allowed[case])
            if len(rows):
                values=source_reference_reader(rows,np.asarray(obs_bundle['time']))
                fitted=fit_source_covariance(statistics,values,rows,source_id,unit,coefficient[lane],
                    adaptive_values['source_adaptive_state_center'][lane],maxiter=maxiter,device=device)
                covariance_values['source_covariance_loading'][lane]=fitted['loading']
                covariance_values['source_covariance_noise'][lane]=fitted['noise_variance']
                detail={key:value for key,value in fitted.items() if key not in {'loading','initial_signal_eigenvalues'}}
                detail.update(case_index=int(case),initial_signal_eigenvalues=fitted['initial_signal_eigenvalues'].tolist(),query_reference_rows_used=0)
                source_training_summaries.append(detail)
    if return_source_operator:
        status={item['case_index']:item.get('success',True) for item in source_training_summaries}
        exported={'schema':np.asarray('respi_paired_temporal_source_operator_v1'),
            'model_artifact_role':np.asarray('source_operator_only; no clock posterior fit'),
            'case_index':selected.copy(),'trace_id':np.asarray(obs_bundle['trace_id']).copy(),
            'run_names':np.asarray(obs_bundle['run_names']).copy(),'run_index':run.copy(),
            'period':np.asarray(obs_bundle['period']).copy(),'period_scale':np.asarray(scale),
            'lag_fractions':lag.copy(),'coefficient':coefficient.copy(),
            'source_transfer_operator':np.asarray('conditional_source_covariance' if covariance_active else 'adaptive_bilinear' if adaptive else 'paired_linear_temporal'),
            'source_transfer_available':available.copy(),'canonical_fg_reference_mask':wave_allowed[selected].copy(),
            'training_run':training_run[selected].copy(),'training_source_mask':allowed[selected].copy(),
            'source_encoder_training':np.asarray(source_encoder_training),
            'source_observation_grouping':np.asarray(source_observation_grouping),
            'time_unit':np.asarray(str(np.asarray(obs_bundle.get('time_unit','h')).item())),
            'summary_json':np.asarray(json.dumps(source_training_summaries,sort_keys=True)),
            'success':np.asarray([status.get(int(case),True) for case in selected],bool)}
        exported.update(adaptive_values)
        exported.update(latent_reference_values)
        exported.update(covariance_values)
        if source_encoder_training=="latent_instantaneous":
            exported["source_operator_response_law"]=np.asarray("covariance_conditioned_instantaneous_own_peer_quadrature; no_learned_temporal_delays")
        if query is not None:exported['query_mask']=query[selected].copy()
        return exported
    density_cases={}
    if joint_wave_density:
        from respi_conditional_source_density import prepare_joint_wave_density_spec
        density_source_statistics=build_source_filter_ou_statistics(obs_bundle)
        if source_reference_reader is None:raise ValueError("joint wave calibration needs the original permitted wave reader")
        for lane,case in enumerate(selected):
            rows=np.flatnonzero(wave_allowed[case]);event_row=event_rows[lane]
            if len(rows):
                initial_source={key:np.asarray(source_event_parameters[key])[event_row] for key in ("natural_mean_coefficient","natural_precision_loading","reference_noise_fraction","reference_model_log_prior")}
                safe_ref=np.where(allowed[case]&np.asarray(qualified,bool),reference,np.nan)
                density_cases[int(case)]=prepare_joint_wave_density_spec(density_source_statistics,
                    source_reference_reader(rows,np.asarray(obs_bundle["time"])),rows,source_id,unit,
                    safe_ref,allowed[case]&np.asarray(qualified,bool),initial_source)
    count = np.bincount(run, weights=np.asarray(obs_bundle['mask']).sum(1), minlength=G)
    zero = np.zeros((N, P, P)); payloads = {}; summaries = []
    for lane, case in enumerate(selected):
        if event_active:
            from respi_event_observation import qrs_source_recognition_field,circular_source_recognition_field
            if wave_density_event:
                from respi_conditional_source_density import conditional_wave_source_field
            if schur_event:
                sensor_row=pd.Index(source_event_observation['case_index']).get_loc(int(case))
                message=source_event_observation['source_joint_loglik'][sensor_row]
            else:
                profile=(conditional_wave_source_field(obs_bundle,source_event_observation,int(case)) if wave_density_event else
                         spectral_source_recognition_field(obs_bundle,source_event_observation,int(case)) if spectral_event else
                         circular_source_recognition_field(obs_bundle,source_event_observation,int(case)) if circular_event else
                         qrs_source_recognition_field(obs_bundle,source_event_observation,int(case)))
                message=np.broadcast_to(profile[:,:,None],(N,P,P)).copy()
        elif available[lane]:
            if covariance_active:
                measured=apply_conditional_source_covariance(statistics,coefficient[lane],*(adaptive_values[key][lane] for key in ADAPTIVE_SOURCE_FIELDS),
                    covariance_values['source_covariance_loading'][lane],float(covariance_values['source_covariance_noise'][lane]))
            else:
                measured=(apply_adaptive_source_transfer(statistics,coefficient[lane],*(adaptive_values[key][lane] for key in ADAPTIVE_SOURCE_FIELDS))
                          if adaptive else apply_temporal_source_transfer(statistics,coefficient[lane]))
            if adaptive and source_recognition_coupling=='mixture_fg_marginal':
                profile=measured['source_measurement_log_score']
                profile=profile-profile.max(1,keepdims=True)
            else:
                profile = measured['period_log_score']
                profile = (profile - profile.max(1, keepdims=True)) / np.sqrt(np.maximum(obs_bundle['effective_dof'], 1.))[:, None]
            message = np.broadcast_to(profile[:, :, None], (N, P, P)).copy()
        else:
            message = zero
        details = {'decoder_kind':'paired_temporal_source_transfer', 'actual_case_index':int(case),
            'source_waveform_available':bool(available[lane]), 'source_reference_rows':int(source_counts[lane]),
            'reference_query_rows_used':0, 'lambda_generation':0.,
            'recognition_field':'current No source-H2 profile per sqrt No effective dof; BG axis broadcast'}
        if adaptive:
            details.update(decoder_kind='covariance_modulated_source_transfer',recognition_field='No-only adaptive H2 contrast to own; leverage attenuation; not exact orthogonal evidence')
        if covariance_active:
            details.update(decoder_kind='conditional_source_mean_and_covariance',recognition_field='latent-source moment H2 contrast to own; paired-wave trained; not exact Gaussian-integrated BF')
        if event_active:
            details.update(decoder_kind='reference_circular_phase_recognition' if circular_event else 'reference_QRS_renewal_recognition',
                source_operator='No-only learned conditional circular phase' if circular_event else 'No-only trained QRS detection; no legacy period head',
                recognition_field='per-record source phase-origin marginal score' if circular_event else 'one source renewal message divided across its synchronous sensors')
        if wave_density_event:
            details.update(decoder_kind='conditional_source_wave_density',source_operator='No-only embedded spatial natural mean/PSD metric; no old period posterior',recognition_field='log integral source density correction once; fixed unit weight; outside raw measurement temperature')
        if schur_event:
            details.update(decoder_kind='direct_multichannel_conditional_Schur_sensor',source_operator='reference-calibrated source spatial covariances and harmonic shape; current raw own/peer No',recognition_field='new conditional raw-No joint observation replaces old likelihood; one measurement beta; no extra source power')
        if spectral_event:
            details.update(decoder_kind='reference_spectral_density_ratio',source_operator='No candidate evidence -> conditional source spectral measure',
                source_waveform_available=bool(wave_allowed[case].any()),source_measurement_available=True,
                recognition_field='log q_source minus its legal source-reference population prior; no count rescaling')
        details['source_recognition_coupling']=source_recognition_coupling if bool(available[lane]) else 'product'
        if details['source_recognition_coupling']=='mixture_fg_marginal':details.update(recognition_field='M0/H1/H2 source measurement marginal; normalized native/source observation competition; scalar29 is branch logit')
        if event_active and not circular_event and not spectral_event and not wave_density_event and not schur_event and source_recognition_coupling=='hierarchical_transport':
            details['source_recognition_coupling']='product'
        payloads[int(case)] = h.prepare_generation_payload(obs_bundle, int(case), expected_loglik=zero,
            encoder_message=message, coefficient_kl=np.zeros(G), loading_log_prior=np.zeros(G),
            group_weight=np.zeros(G), observed_count=count,
            method='direct_multichannel_source_sensor' if schur_event else 'paired_temporal_foreground_recognition_no_generative_loss', metadata=details,
            source_count_probability=source_event_observation['source_state_probability'][sensor_row] if schur_event else None)
        summaries.append(details)
    waves = fit_options.get('waveform_supervision_case')
    if waves is not None:
        for case in selected:
            for side in ('fg', 'bg'):
                item = waves.get(int(case), {}).get(side)
                if item is not None:
                    rows = np.asarray(item['row_index'], dtype=int)
                    if np.any(~allowed[case, rows]):
                        raise ValueError('source measurement reference contains a held-out row')
    options = dict(fit_options)
    options.update(source_conditional_law='reference_transport', posterior_source_training=True,
        joint_source_cohort=True, observation_law='reference_supervised_generator',
        cohort_inference='exact_local_scale', generation_case=payloads, lambda_generation=0.,
        joint_source_encoder_case=joint_source_cases if joint_source_cases else None,
        joint_wave_density_case=density_cases if density_cases else None)
    model = h.fit_respi_hb(obs_bundle, reference, qualified, training_run, independent_unit,
        reference_source_id=source_id, case_indices=selected, training_source_mask=training_source_mask,
        initial_parameters=initial_parameters, maxiter=maxiter, device=device, **options)
    if joint_mode and 'joint_source_encoder_coefficient' in model:
        coefficient=np.asarray(model['joint_source_encoder_coefficient']).copy()
    model.update(source_transfer_coefficient=coefficient, source_transfer_lag_fractions=lag,
        source_transfer_period_scale=np.asarray(scale), source_transfer_operator=np.asarray('conditional_source_covariance' if covariance_active else 'adaptive_bilinear' if adaptive else 'paired_linear_temporal'),
        source_transfer_available=available, source_transfer_reference_counts=source_counts,
        source_transfer_case_metadata_json=np.asarray([json.dumps(item, sort_keys=True) for item in summaries]),
        generation_raw_decoder_active=np.asarray(True), candidate_input_replay_only=np.asarray(False),
        source_transfer_decoder=np.asarray('embedded_current_No_temporal_source_recognition'),
        source_encoder_training=np.asarray(source_encoder_training if source_transfer_model is None else
            str(np.asarray(source_transfer_model.get('source_encoder_training','precalibrated_source_operator')).item())),
        source_encoder_training_summaries_json=np.asarray(json.dumps(source_training_summaries,sort_keys=True)),
        source_observation_grouping=np.asarray(source_observation_grouping),
        source_recognition_coupling=np.asarray(source_recognition_coupling),
        time_unit=np.asarray(str(np.asarray(obs_bundle.get('time_unit','h')).item())))
    model.update(adaptive_values)
    model.update(covariance_values)
    if source_recognition_coupling in {'joint_sensor','joint_sensor_roles'}:
        names=np.asarray(model['param_names']).astype('U80').tolist();names[29]='evidence_preserving_source_role_logit_weight' if source_recognition_coupling=='joint_sensor_roles' else 'unused_extra_power_for_joint_sensor';model['param_names']=np.asarray(names)
        sensor_mode=str(np.asarray(source_event_parameters.get('sensor_measurement_mode','conditional_own_given_peer')).item())
        model['source_observation_noise_policy']=np.asarray('current_own_No_selected_tau_plus_reference_calibrated_source_noise; peer_only_label_context; no_duplicate_likelihood' if sensor_mode=='own_marginal' else 'current_No_selected_tau_plus_reference_calibrated_spatial_R; direct conditional GP; no duplicate raw likelihood')
        model['source_role_policy']=np.asarray('normalized_existing_source_label_features; unordered_GP_evidence_and_cofrequency_diagonal_conserved' if source_recognition_coupling=='joint_sensor_roles' else 'GP_source_covariances_only')
    if source_recognition_coupling=='conditional_wave_density':
        names=np.asarray(model['param_names']).astype(str).tolist();names[29]='unused_extra_power_for_conditional_density';model['param_names']=np.asarray(names)
    if source_recognition_coupling=='mixture_fg_marginal':
        names=np.asarray(model['param_names']).astype(str).tolist();names[29]='source_observation_mixture_logit';model['param_names']=np.asarray(names)
    if event_active:
        for key in ('source_transfer_coefficient','source_transfer_lag_fractions','source_transfer_period_scale'):
            model.pop(key,None)
        model.update(source_transfer_operator=np.asarray('reference_multichannel_schur_gp' if schur_event else 'reference_conditional_wave_density' if wave_density_event else 'reference_spectral_density' if spectral_event else 'reference_circular_phase' if circular_event else 'reference_qrs_renewal'),
            source_transfer_decoder=np.asarray('current_No_reference_observation; embedded learned parameters'),
            source_encoder_training=np.asarray('reference_paired_source_covariance_conditional_Schur_sensor' if schur_event else 'normalized_paired_source_wave_density_tilt' if wave_density_event else 'reference_measurement_source_spectral_density_ratio' if spectral_event else 'training_source_waveform_conditional_circular_mean' if circular_event else 'training_subject_QRS_event_detection_and_reference_renewal'),
            source_event_reference_counts=source_counts.copy())
        model.update({'source_event__'+key:np.array(value,copy=True) for key,value in source_event_parameters.items()})
        if 'joint_wave_density_parameter' in model:
            learned=np.asarray(model['joint_wave_density_parameter']);assert learned.shape==(len(selected),63)
            model['source_event__natural_mean_coefficient']=learned[:,:21].reshape(len(selected),7,3)
            model['source_event__natural_precision_loading']=learned[:,21:].reshape(len(selected),7,3,2)
            model['source_encoder_training']=np.asarray('joint_normalized_source_wave_and_clock')
        model['joint_wave_density_training_requested']=np.asarray(bool(joint_wave_density))
    if query is not None:
        model['source_refs_query_mask'] = query[selected].copy()
    return model


# Shared task-aware temporal source training; pure current-No prediction remains unchanged.
import numpy as np
import torch

def prepare_task_source_geometry(statistics, reference_signal, reference_index,
                                 reference_source_id, independent_unit, observation_dof, ridge=.1):
    """Training-only sufficient statistics for a task-aware temporal source map.

    Source reconstruction is measured on paired actual coordinates. The H2
    recognition is measured on the full available No geometry, exactly as at
    prediction. These are distinct masks when a reference ends before No.
    """
    from respi_hb_observation import (_layout_geometry, ou_whiten, _psd_inverse_and_rank,
                                      _hyperg_table, _BF_TABLE_STEP)
    st=statistics; original=st['source_statistics']; index=np.asarray(reference_index,int)
    time=st['time']; period=np.asarray(original['period'],float); values=np.asarray(reference_signal,float)
    source=np.asarray(reference_source_id).astype(str)[index];unit=np.asarray(independent_unit).astype(str)[index]
    keys,code=np.unique(np.column_stack([unit,source]),axis=0,return_inverse=True)
    unit_names,source_unit=np.unique(keys[:,0],return_inverse=True)
    weight=1./(len(unit_names)*np.bincount(source_unit)[source_unit[code]]*np.bincount(code)[code])
    R=len(index);P=len(period);D=st['features'].shape[-1]
    assert values.shape==(R,len(time)) and R>0
    gram=np.zeros((R,D,D));paired_gram=np.zeros_like(gram);cross=np.zeros((R,D))
    harmonic_rhs=np.zeros((R,P,4,D));inverse=np.zeros((R,P,4,4));rank=np.zeros((R,P),int)
    count=np.zeros(R,int);cache={}
    harmonic_period=np.column_stack([period,period/2.]).reshape(-1)
    for row,record in enumerate(index):
        mask=st['mask'][record];tau=float(original['source_tau'][record]);observed=np.flatnonzero(mask)
        key=(mask.tobytes(),tau)
        if key not in cache:
            _,trend,ti,h=_layout_geometry(time,mask,tau,harmonic_period)
            h=h.reshape(len(observed),P,4)
            inv,rnk=_psd_inverse_and_rank(np.einsum('tpi,tpj->pij',h,h,optimize=True))
            cache[key]=(trend,ti,h,inv,rnk)
        trend,ti,h,inv,rnk=cache[key]
        xraw=st['features'][record]
        white=ou_whiten(xraw[None],time,mask[None],np.asarray([tau]))[0,observed]
        x=white-trend@(ti@(trend.T@white))
        gram[row]=x.T@x;harmonic_rhs[row]=np.einsum('tpi,td->pid',h,x,optimize=True)
        inverse[row]=inv;rank[row]=rnk;count[row]=len(observed)
        paired=mask&np.isfinite(values[row]);obs=np.flatnonzero(paired)
        assert len(obs)>=8
        _,tr,tri,_=_layout_geometry(time,paired,tau,period)
        raw=np.column_stack([xraw,np.where(paired,values[row],0.)])
        w=ou_whiten(raw[None],time,paired[None],np.asarray([tau]))[0,obs]
        residual=w-tr@(tri@(tr.T@w));xf=residual[:,:-1];target=residual[:,-1]
        energy=float(target@target);assert energy>np.finfo(float).tiny
        target=target/np.sqrt(energy);paired_gram[row]=xf.T@xf;cross[row]=xf.T@target
    table_keys,table_code=np.unique(np.column_stack([np.broadcast_to(count[:,None],rank.shape).reshape(-1),
        rank.reshape(-1)]),axis=0,return_inverse=True)
    tables=[_hyperg_table(float(n),float(r),float(n-2)) for n,r in table_keys]
    identity=np.zeros(D);identity[st['identity_index']]=1.
    penalty=float(ridge)/len(unit_names)
    precision=np.einsum('n,nab->ab',weight,paired_gram)+penalty*np.eye(D)
    rhs=weight@cross+penalty*identity
    return dict(gram=gram,harmonic_rhs=harmonic_rhs,inverse=inverse,rank=rank,count=count,
        table_value=np.stack([v[0] for v in tables]),table_derivative=np.stack([v[1] for v in tables]),
        table_code=table_code.reshape(rank.shape),table_step=float(_BF_TABLE_STEP),
        paired_gram=paired_gram,cross=cross,weight=weight,penalty=penalty,identity=identity,
        precision=precision,reconstruction_rhs=rhs,initial=np.linalg.solve(precision,rhs),
        index=index,period=period,observation_dof=np.asarray(observation_dof,float)[index],
        effective_training_units=len(unit_names),independent_source_count=len(keys))


def task_source_torch_geometry(geometry,device='cpu'):
    return {k:torch.as_tensor(geometry[k],dtype=torch.long if k=='table_code' else torch.float64,device=device)
        for k in ['gram','harmonic_rhs','inverse','rank','table_value','table_derivative','table_code',
                  'paired_gram','cross','weight','identity','observation_dof']}


def task_source_torch_score(coefficient,geometry,table_step):
    """Differentiable form of the unchanged cached hyper-g/n H2 recognition."""
    g=geometry
    energy=(torch.einsum('d,npdk,k->np',coefficient,g['gram'],coefficient) if g['gram'].ndim==4
            else torch.einsum('d,ndk,k->n',coefficient,g['gram'],coefficient)[:,None]).clamp_min(1e-300)
    rhs=torch.einsum('npid,d->npi',g['harmonic_rhs'],coefficient)
    r2=(torch.einsum('npi,npij,npj->np',rhs,g['inverse'],rhs)/energy).clamp(0.,1.-1e-9)
    location=-torch.log1p(-r2)/float(table_step)
    left=location.floor().long().clamp(0,g['table_value'].shape[1]-2)
    u=(location-left).clamp(0.,1.);code=g['table_code']
    y0=g['table_value'][code,left];y1=g['table_value'][code,left+1]
    d0=g['table_derivative'][code,left];d1=g['table_derivative'][code,left+1]
    value=(2*u**3-3*u**2+1)*y0+(u**3-2*u**2+u)*float(table_step)*d0
    value=value+(-2*u**3+3*u**2)*y1+(u**3-u**2)*float(table_step)*d1
    return torch.where(g['rank']>0,value,torch.zeros_like(value))


def fit_task_temporal_source_transfer(statistics, reference_signal, reference_index,
        reference_source_id, independent_unit, observation_dof, reference=None, qualified=None,
        reference_log_likelihood=None, ridge=.1, maxiter=900, device='cpu', profile_scale=False,reconstruction_kind='global_scale',relative_period=False):
    """Couple paired-wave reconstruction to period recognition, not readout spread.

    The auxiliary recognition uses a uniform candidate base. Scalar references
    use NLL+CRPS; an uncertain source-wave measurement instead contributes its
    marginal likelihood (a flat reference has exactly zero task gradient).
    The downstream source-clock inference and its learned message weight remain
    unchanged. The auxiliary temperature is training-only, not a second prior.
    """
    from scipy.optimize import minimize
    from respi_hb_model import _supervision_weights,target_period_mass,discrete_crps
    geo=(prepare_relative_period_source_geometry(statistics,reference_signal,reference_index,
            reference_source_id,independent_unit,observation_dof,reference=reference,
            reference_log_likelihood=reference_log_likelihood,ridge=ridge) if relative_period else
         prepare_task_source_geometry(statistics,reference_signal,reference_index,
            reference_source_id,independent_unit,observation_dof,ridge))
    g=task_source_torch_geometry(geo,device);idx=geo['index'];N=len(reference_source_id)
    p=torch.as_tensor(geo['period'],dtype=torch.float64,device=device)
    scale=float(np.sqrt(geo['period'][0]*geo['period'][-1]))
    if reference_log_likelihood is None:
        permitted=np.zeros(N,bool);permitted[idx]=True
        info=_supervision_weights(permitted,np.asarray(reference),np.asarray(qualified,bool),
                                   reference_source_id,independent_unit)
        weight=torch.as_tensor(info['weight'][idx],dtype=torch.float64,device=device)
        target=torch.as_tensor(target_period_mass(geo['period'],np.asarray(reference)[idx]),dtype=torch.float64,device=device)
        refs=torch.as_tensor(np.nan_to_num(np.asarray(reference)[idx],nan=geo['period'][0]),dtype=torch.float64,device=device)
        kind='author_period_NLL_CRPS'
    else:
        from scipy.special import logsumexp
        teacher=np.asarray(reference_log_likelihood,float)
        assert teacher.shape==(len(idx),len(p)) and not np.isnan(teacher).any() and np.isfinite(teacher).any(1).all()
        teacher=teacher-logsumexp(teacher,axis=1,keepdims=True)
        teacher=torch.as_tensor(teacher,dtype=torch.float64,device=device)
        weight=g['weight'];kind='source_wave_measurement_marginal_likelihood'
    if reconstruction_kind not in {'global_scale','record_scale_polarity'}:
        raise ValueError('unknown paired source loading model')
    if reconstruction_kind=='record_scale_polarity' and not profile_scale:
        raise ValueError('record-wise loading profiling uses the identified precision-direction coordinates')
    penalty=geo['penalty'];D=len(geo['initial'])
    # H2 recognition is invariant to global scale and polarity. Profile that
    # same reconstruction objective's scale analytically, in its precision
    # metric, instead of letting optimization approach a near-zero filter.
    transform=np.linalg.solve(np.linalg.cholesky(geo['precision']).T,np.eye(D))
    metric=torch.as_tensor(geo['precision'],dtype=torch.float64,device=device)
    reconstruction_rhs=torch.as_tensor(geo['reconstruction_rhs'],dtype=torch.float64,device=device)
    transform_t=torch.as_tensor(transform,dtype=torch.float64,device=device)
    def decode(theta):
        if not profile_scale:return theta[:D]
        v=transform_t@(theta[:D]/torch.linalg.vector_norm(theta[:D]).clamp_min(1e-300))
        if reconstruction_kind=='record_scale_polarity':return v
        amplitude=(reconstruction_rhs@v)/(v@metric@v).clamp_min(1e-300)
        return amplitude*v
    identity_direction=geo['identity']/np.sqrt(geo['identity']@geo['precision']@geo['identity'])
    identity_direction=torch.as_tensor(identity_direction,dtype=torch.float64,device=device)
    def objective(value):
        theta=torch.tensor(value,dtype=torch.float64,device=device,requires_grad=True);c=decode(theta)
        score=task_source_torch_score(c,g,geo['table_step'])/g['observation_dof'].clamp_min(1.).sqrt()[:,None]
        logq=torch.log_softmax(theta[D].exp()*score,dim=1)
        if reference_log_likelihood is None:
            task=-(target*logq).sum(1)+discrete_crps(logq.exp(),p,refs,torch.as_tensor(scale,dtype=torch.float64,device=device))
        else:
            task=-torch.logsumexp(logq+teacher,dim=1)
        if reconstruction_kind=='record_scale_polarity':
            # Profile the signed source loading separately for each permitted
            # reference. Reconstruction compares source direction/shape rather
            # than assuming identical sensor gain or polarity across records.
            energy=torch.einsum('d,ndk,k->n',c,g['paired_gram'],c).clamp_min(1e-300)
            mse=1.-(g['cross']@c).square()/energy
            delta=c-identity_direction
            reconstruction=.5*(g['weight']*mse).sum()+.5*penalty*(delta@metric@delta)
        else:
            mse=1.-2.*(g['cross']@c)+torch.einsum('d,ndk,k->n',c,g['paired_gram'],c)
            reconstruction=.5*(g['weight']*mse).sum()+.5*penalty*(c-g['identity']).square().sum()
        loss=reconstruction+(weight*task).sum()+.5*penalty*theta[D].square()
        grad,=torch.autograd.grad(loss,theta)
        return float(loss.detach().cpu()),grad.detach().cpu().numpy()
    initial_direction=np.linalg.cholesky(geo['precision']).T@geo['initial']
    initial_direction=initial_direction/np.linalg.norm(initial_direction)
    initial=np.r_[initial_direction if profile_scale else geo['initial'],0.]
    start_value=objective(initial)[0]
    fit=minimize(objective,initial,jac=True,method='L-BFGS-B',options={'maxiter':int(maxiter),'gtol':1e-7,'ftol':1e-11})
    c=decode(torch.as_tensor(fit.x,dtype=torch.float64,device=device)).detach().cpu().numpy()
    energy=np.einsum('d,ndk,k->n',c,geo['paired_gram'],c)
    mse=(1.-(geo['cross']@c)**2/np.maximum(energy,1e-300) if reconstruction_kind=='record_scale_polarity'
         else 1.-2.*geo['cross']@c+energy)
    return dict(coefficient=c,auxiliary_log_temperature=float(fit.x[D]),success=bool(fit.success),
        iterations=int(fit.nit),objective_value=float(fit.fun),initial_objective_value=start_value,
        gradient_norm=float(np.linalg.norm(fit.jac)),optimizer_message=str(fit.message),
        source_reconstruction_mse=float(geo['weight']@mse),reference_count=len(idx),
        effective_training_units=geo['effective_training_units'],independent_source_count=geo['independent_source_count'],
        task_reference_kind=kind,reconstruction_kind=reconstruction_kind,relative_period=bool(relative_period),profiled_scale=bool(profile_scale),optimizer_parameterization='profiled_scale_precision_direction' if profile_scale else 'direct_coefficients',
        schema='respi_paired_reconstruction_and_period_source_encoder_v1')



def prepare_relative_period_source_geometry(statistics,reference_signal,reference_index,
        reference_source_id,independent_unit,observation_dof,reference=None,reference_log_likelihood=None,ridge=.1):
    """One source map in dimensionless time: delays are lag_fraction * candidate T.

    A foreground filter cannot obtain a preferred absolute passband by fixing
    delays at the global24h center. Known reference periods enter the same
    finite-grid mass as the clock loss; unknown ones use the legal source-wave
    measurement law. Period-expanded views share one original source/unit budget.
    """
    from respi_hb_observation import (_layout_geometry,ou_whiten,_hyperg_table,_BF_TABLE_STEP,
                                      build_temporal_source_transfer_statistics)
    from respi_hb_model import target_period_mass
    st=statistics;base=st['source_statistics'];index=np.asarray(reference_index,int)
    time=np.asarray(st['time'],float);period=np.asarray(base['period'],float);lag=np.asarray(st['lag_fractions'],float)
    target=np.asarray(reference_signal,float);R=len(index);P=len(period);D=3*len(lag)
    assert target.shape==(R,len(time)) and R>0
    source=np.asarray(reference_source_id).astype(str)[index];unit=np.asarray(independent_unit).astype(str)[index]
    keys,code=np.unique(np.column_stack([unit,source]),axis=0,return_inverse=True)
    unit_names,source_unit=np.unique(keys[:,0],return_inverse=True)
    weight=1./(len(unit_names)*np.bincount(source_unit)[source_unit[code]]*np.bincount(code)[code])
    qref=(target_period_mass(period,np.asarray(reference)[index]) if reference_log_likelihood is None
          else np.exp(np.asarray(reference_log_likelihood)-__import__('scipy').special.logsumexp(reference_log_likelihood,axis=1,keepdims=True)))
    assert np.isfinite(qref).all() and np.allclose(qref.sum(1),1.)
    mask=np.asarray(base['source_common_mask'])[index];tau=np.asarray(base['source_tau'])[index]
    no_code=np.asarray(base['source_geometry_index'])[index];assert (no_code>=0).all()
    pair_mask=mask&np.isfinite(target)
    patterns,pair_code=np.unique(np.column_stack([pair_mask.astype(float),tau]),axis=0,return_inverse=True)
    pair_geometry=[];reference_unit=np.zeros_like(target)
    ref_white=ou_whiten(np.where(pair_mask,target,0.),time,pair_mask,tau)
    for g,pattern in enumerate(patterns):
        members=np.flatnonzero(pair_code==g);current=pattern[:-1].astype(bool);observed=np.flatnonzero(current)
        assert len(observed)>=8
        _,trend,ti,_=_layout_geometry(time,current,float(pattern[-1]),period)
        f=ref_white[members][:,observed];f=f-(f@trend)@ti@trend.T
        energy=np.sum(f*f,axis=1);assert (energy>np.finfo(float).tiny).all()
        reference_unit[np.ix_(members,observed)]=f/np.sqrt(energy)[:,None]
        pair_geometry.append((members,current,observed,trend,ti,float(pattern[-1])))
    no_geometry={}
    harmonics=np.column_stack([period,period/2.]).reshape(-1)
    for g in np.unique(no_code):
        current=np.asarray(base['source_geometry_mask'])[g];current_tau=float(base['source_geometry_tau'][g])
        observed,trend,ti,h=_layout_geometry(time,current,current_tau,harmonics)
        no_geometry[int(g)]=(np.flatnonzero(no_code==g),current,observed,trend,ti,h.reshape(len(observed),P,4),current_tau)
    gram=np.zeros((R,P,D,D));rhs=np.zeros((R,P,4,D))
    paired=np.zeros((R,D,D));cross=np.zeros((R,D))
    local=dict(time=time,period=period,source_raw_basis=np.asarray(base['source_raw_basis'])[index],
        source_common_mask=mask,source_covariance=np.asarray(base['source_covariance'])[index])
    for column,T in enumerate(period):
        features=build_temporal_source_transfer_statistics(local,float(T),lag)['features']
        white=ou_whiten(features,time,mask,tau)
        for g,(members,current,observed,trend,ti,h,current_tau) in no_geometry.items():
            x=white[members][:,observed];projection=np.einsum('ti,ntd->nid',trend,x,optimize=True)
            x=x-np.einsum('ti,ij,njd->ntd',trend,ti,projection,optimize=True)
            gram[members,column]=np.einsum('ntd,nte->nde',x,x,optimize=True)
            rhs[members,column]=np.einsum('ti,ntd->nid',h[:,column],x,optimize=True)
        if np.any(qref[:,column]>0.):
            paired_white=ou_whiten(features,time,pair_mask,tau)
            for members,current,observed,trend,ti,current_tau in pair_geometry:
                x=paired_white[members][:,observed];projection=np.einsum('ti,ntd->nid',trend,x,optimize=True)
                x=x-np.einsum('ti,ij,njd->ntd',trend,ti,projection,optimize=True)
                probability=qref[members,column]
                paired[members]+=probability[:,None,None]*np.einsum('ntd,nte->nde',x,x,optimize=True)
                cross[members]+=probability[:,None]*np.einsum('ntd,nt->nd',x,reference_unit[members][:,observed],optimize=True)
    inverse=np.asarray(base['source_inverse_h2'])[no_code];rank=np.asarray(base['source_rank_h2'])[no_code]
    count=np.asarray(base['source_count'])[index]
    table_keys,table_code=np.unique(np.column_stack([np.broadcast_to(count[:,None],rank.shape).reshape(-1),rank.reshape(-1)]),axis=0,return_inverse=True)
    tables=[_hyperg_table(float(n),float(r),float(n-2)) for n,r in table_keys]
    identity=np.zeros(D);identity[int(np.argmin(abs(lag)))*3]=1.
    penalty=float(ridge)/len(unit_names);precision=np.einsum('n,nab->ab',weight,paired)+penalty*np.eye(D)
    reconstruction_rhs=weight@cross+penalty*identity
    return dict(gram=gram,harmonic_rhs=rhs,inverse=inverse,rank=rank,count=count,
        table_value=np.stack([v[0] for v in tables]),table_derivative=np.stack([v[1] for v in tables]),
        table_code=table_code.reshape(rank.shape),table_step=float(_BF_TABLE_STEP),paired_gram=paired,cross=cross,
        weight=weight,penalty=penalty,identity=identity,precision=precision,reconstruction_rhs=reconstruction_rhs,
        initial=np.linalg.solve(precision,reconstruction_rhs),index=index,period=period,
        observation_dof=np.asarray(observation_dof,float)[index],effective_training_units=len(unit_names),
        independent_source_count=len(keys),source_geometry_kind='candidate_period_relative')


def apply_relative_period_source_transfer(statistics,coefficient):
    """Current-No diagonal scores, without any query period or source reference."""
    from respi_hb_observation import (_layout_geometry,ou_whiten,hyperg_log_bf,
                                      build_temporal_source_transfer_statistics)
    st=statistics;base=st['source_statistics'];time=np.asarray(st['time'],float);period=np.asarray(base['period'],float)
    lag=np.asarray(st['lag_fractions'],float);N=len(base['source_raw_basis']);score=np.zeros((N,len(period)))
    mask=np.asarray(base['source_common_mask']);tau=np.asarray(base['source_tau']);code=np.asarray(base['source_geometry_index'])
    geometry={};harmonics=np.column_stack([period,period/2.]).reshape(-1)
    for g in np.unique(code[code>=0]):
        current=np.asarray(base['source_geometry_mask'])[g];actual=np.flatnonzero(current)
        _,trend,ti,h=_layout_geometry(time,current,float(base['source_geometry_tau'][g]),harmonics)
        geometry[int(g)]=(np.flatnonzero(code==g),actual,trend,ti,h.reshape(len(actual),len(period),4))
    for column,T in enumerate(period):
        x=build_temporal_source_transfer_statistics(base,float(T),lag)['features']
        signal=np.einsum('ntd,d->nt',x,np.asarray(coefficient),optimize=True)
        white=ou_whiten(signal,time,mask,tau)
        for g,(members,observed,trend,ti,h) in geometry.items():
            y=white[members][:,observed];y=y-(y@trend)@ti@trend.T;energy=np.sum(y*y,axis=1)
            rhs=y@h[:,column];inverse=base['source_inverse_h2'][g,column]
            r2=np.einsum('ni,ij,nj->n',rhs,inverse,rhs,optimize=True)/np.maximum(energy,1e-300)
            score[members,column]=hyperg_log_bf(np.clip(r2,0.,1.),float(base['source_rank_h2'][g,column]),float(len(observed)-2),float(len(observed)))
    return dict(period_log_score=score,score_semantics='candidate-period equivariant source-H2 recognition; not a transformed-noise likelihood')



def predict_reference_event_source_recognition(frame_or_bundle,model,cases=None,device='cpu',include_diagnostics=False,
        streaming=False,stream_rows_per_chunk=1024,phase_statistics=None,source_filter_statistics=None,
        input_time_unit=None,return_period_joint=False):
    """New clock inference with a typed current-No source observation."""
    import pandas as pd
    import respi_hb_model as h
    from respi_event_observation import (qrs_source_observations,qrs_source_recognition_field,
        circular_source_observations,circular_source_recognition_field)
    obs=_prediction_observation_bundle(frame_or_bundle,model,input_time_unit)
    selected=np.asarray(model['case_index'],int) if cases is None else np.asarray(cases,int)
    params={key[len('source_event__'):]:value for key,value in model.items() if key.startswith('source_event__')}
    kind=str(np.asarray(model['source_transfer_operator']).item())
    circular=kind=='reference_circular_phase';spectral=kind=='reference_spectral_density';wave_density=kind=='reference_conditional_wave_density';schur=kind=='reference_multichannel_schur_gp'
    if wave_density:
        from respi_conditional_source_density import conditional_wave_source_observations,conditional_wave_source_field
    if schur:
        from respi_source_schur_sensor import schur_source_event_observations
    measured=(schur_source_event_observations(obs,params,cases=selected,device=device) if schur else
              conditional_wave_source_observations(obs,params,cases=selected) if wave_density else
              spectral_source_observations(obs,params,cases=selected) if spectral else
              circular_source_observations(obs,params,cases=selected) if circular else
              qrs_source_observations(obs,params,cases=selected))
    N=len(obs['trace_id']);P=len(obs['period']);G=len(obs['run_names']);zero=np.zeros((N,P,P))
    count=np.bincount(obs['run_index'],weights=np.asarray(obs['mask']).sum(1),minlength=G);payloads={}
    for case in selected:
        sensor_row=pd.Index(measured['case_index']).get_loc(int(case)) if schur else None
        field=(measured['source_joint_loglik'][sensor_row] if schur else
               conditional_wave_source_field(obs,measured,int(case)) if wave_density else
               spectral_source_recognition_field(obs,measured,int(case)) if spectral else
               circular_source_recognition_field(obs,measured,int(case)) if circular else
               qrs_source_recognition_field(obs,measured,int(case)))
        details={'source_operator':kind,'actual_case_index':int(case),'current_No_records':N,'reference_files_read':False,
            'legacy_period_priors_or_predictions_used':False,'physical_source_message_count':N if circular or spectral or wave_density or schur else G,
            'source_recognition_coupling':str(np.asarray(model.get('source_recognition_coupling','product')).item())}
        if not circular and not spectral and not wave_density and not schur and details['source_recognition_coupling']=='hierarchical_transport':
            details['source_recognition_coupling']='product'
        payloads[int(case)]=h.prepare_generation_payload(obs,int(case),expected_loglik=zero,
            encoder_message=field if schur else np.broadcast_to(field[:,:,None],(N,P,P)).copy(),coefficient_kl=np.zeros(G),
            loading_log_prior=np.zeros(G),group_weight=np.zeros(G),observed_count=count,
            method='direct_multichannel_source_sensor' if schur else 'reference_source_recognition_no_generative_loss',metadata=details,
            source_count_probability=measured['source_state_probability'][sensor_row] if schur else None)
    result=h.predict_respi_hb(obs,model,cases=selected,device=device,include_diagnostics=include_diagnostics,
        streaming=streaming,stream_rows_per_chunk=stream_rows_per_chunk,phase_statistics=phase_statistics,
        source_filter_statistics=source_filter_statistics,generation_payload=payloads,return_period_joint=return_period_joint)
    if not circular and not spectral and not wave_density and not schur:
        result.update(source_event_time=measured['source_event_time'],source_event_count=measured['source_event_count'],
            event_source_id=measured['source_id'],event_source_index=measured['source_index'])
    else:
        result['source_observation_kind']=measured['observation_kind']
        result['source_schur_sensor_observation_kind' if schur else 'source_wave_density_observation_kind' if wave_density else 'source_phase_observation_kind' if circular else 'source_spectral_observation_kind']=measured['observation_kind']
    return result



def prepare_current_source_score_geometry(statistics,observation_dof):
    """No-only differentiable source moments for the full current input cohort.

    No foreground waveform, period or source-reference view is read here. Legal
    paired-wave reconstruction precision is provided separately to joint fitting.
    """
    from respi_hb_observation import _layout_geometry,ou_whiten,_hyperg_table,_BF_TABLE_STEP
    st=statistics;base=st['source_statistics'];time=np.asarray(st['time'],float);period=np.asarray(base['period'],float)
    feature=np.asarray(st['features'],float);N,T,D=feature.shape;P=len(period)
    mask=np.asarray(base['source_common_mask'],bool);tau=np.asarray(base['source_tau'],float)
    code=np.asarray(base['source_geometry_index'],int);gram=np.zeros((N,D,D));rhs=np.zeros((N,P,4,D))
    inverse=np.zeros((N,P,4,4));rank=np.zeros((N,P),int);count=np.maximum(np.asarray(base['source_count'],int),2)
    harmonic=np.column_stack([period,period/2.]).reshape(-1)
    for g in np.unique(code[code>=0]):
        rows=np.flatnonzero(code==g);current=np.asarray(base['source_geometry_mask'])[g];observed=np.flatnonzero(current)
        _,trend,ti,h=_layout_geometry(time,current,float(base['source_geometry_tau'][g]),harmonic)
        white=ou_whiten(feature[rows],time,mask[rows],tau[rows])[:,observed]
        projection=np.einsum('ti,ntd->nid',trend,white,optimize=True)
        x=white-np.einsum('ti,ij,njd->ntd',trend,ti,projection,optimize=True)
        gram[rows]=np.einsum('ntd,nte->nde',x,x,optimize=True)
        rhs[rows]=np.einsum('tpi,ntd->npid',h.reshape(len(observed),P,4),x,optimize=True)
        inverse[rows]=np.asarray(base['source_inverse_h2'])[g];rank[rows]=np.asarray(base['source_rank_h2'])[g]
    keys,codes=np.unique(np.column_stack([np.broadcast_to(count[:,None],rank.shape).reshape(-1),rank.reshape(-1)]),axis=0,return_inverse=True)
    tables=[_hyperg_table(float(n),float(r),float(n-2)) for n,r in keys]
    return dict(gram=gram,harmonic_rhs=rhs,inverse=inverse,rank=rank,
        table_value=np.stack([x[0] for x in tables]),table_derivative=np.stack([x[1] for x in tables]),
        table_code=codes.reshape(rank.shape),table_step=float(_BF_TABLE_STEP),
        observation_dof=np.asarray(observation_dof,float))
SPECTRAL_SOURCE_FEATURE_NAMES=np.asarray(['own_H1','own_H2_increment','private_perp_peer',
    'coherent_peer','incoherent_peer','own_peer_power_ratio','phase_alignment','H2_alias_penalty'])


def prepare_spectral_source_features(obs):
    """Period-candidate-local No evidence, with no absolute candidate coordinate.

    One shared function is applied to every candidate. Flat candidate evidence
    therefore cannot generate a frequency preference beyond the legal source
    reference population used at training. No source waveform or label is read.
    """
    root=np.sqrt(np.maximum(np.asarray(obs['effective_dof'],float),1.))[:,None]
    own=np.asarray(obs['bf_single'],float)
    features=np.stack([np.arcsinh(own/root),
        np.arcsinh((np.asarray(obs['bf_single_h2'],float)-own)/root),
        np.arcsinh(np.asarray(obs['bf_own_perp_peer'],float)/root),
        np.arcsinh(np.asarray(obs['bf_coherent_peer'],float)/root),
        np.arcsinh(np.asarray(obs['incoherent_peer_mean_bf'],float)/root),
        np.arcsinh(np.asarray(obs['own_peer_log_ratio'],float)),
        np.arcsinh(np.asarray(obs['phase_align'],float)),
        np.arcsinh(np.asarray(obs['alias_h2_penalty'],float))],axis=2)
    features-=features.mean(1,keepdims=True)
    assert features.shape[:2]==own.shape and np.isfinite(features).all()
    return features


def spectral_source_network(features,theta):
    """Numpy inference for one shared nonlinear candidate evidence function."""
    x=np.asarray(features,float);theta=np.asarray(theta,float);D=x.shape[-1];H=2*D
    assert theta.shape==(H*D+2*H+D,)
    i=H*D;matrix=theta[:i].reshape(H,D);bias=theta[i:i+H];linear=theta[i+H:i+H+D];out=theta[i+H+D:]
    return np.tanh(x@matrix.T+bias)@out+x@linear


def _spectral_source_network_torch(features,theta):
    D=features.shape[-1];H=2*D;i=H*D
    matrix=theta[:i].reshape(H,D);bias=theta[i:i+H];linear=theta[i+H:i+H+D];out=theta[i+H+D:]
    return torch.tanh(features@matrix.T+bias)@out+features@linear


def fit_reference_spectral_density(features,period,reference,qualified,reference_index,
        reference_source_id,independent_unit,reference_log_likelihood=None,maxiter=900,device='cpu',ridge=.1):
    """Learn a source spectral measure, not a mean waveform/phase/period.

    q(T|No)=r_source(T) exp f_theta(No,T)/Z. Known source periods use NLL+CRPS;
    an uncertain source wave contributes its marginal measurement likelihood.
    f_theta, not log q, is the source field exported to a cohort graph so the
    training population prior is not multiplied a second time. The deterministic
    +/-identity hidden initialization introduces no RNG or seed experiment.
    """
    import time
    from scipy.optimize import minimize
    from scipy.special import logsumexp
    from respi_hb_model import reference_source_potential,target_period_mass,discrete_crps
    started=time.perf_counter();idx=np.asarray(reference_index,int);p=np.asarray(period,float)
    ref=np.asarray(reference,float);qual=np.asarray(qualified,bool);N=len(ref)
    assert len(idx)>0 and len(np.unique(idx))==len(idx)
    source=np.asarray(reference_source_id).astype(str)[idx];unit=np.asarray(independent_unit).astype(str)[idx]
    keys,code=np.unique(np.column_stack([unit,source]),axis=0,return_inverse=True)
    units,source_unit=np.unique(keys[:,0],return_inverse=True)
    weight=1./(len(units)*np.bincount(source_unit)[source_unit[code]]*np.bincount(code)[code])
    known=qual[idx]&np.isfinite(ref[idx]);unknown=~known
    teacher=np.zeros((len(idx),len(p)))
    if unknown.any():
        if reference_log_likelihood is None:raise ValueError('unknown source periods need their permitted source-wave measurement likelihood')
        ll=np.asarray(reference_log_likelihood,float)
        assert ll.shape==teacher.shape and not np.isnan(ll[unknown]).any() and not np.isposinf(ll[unknown]).any() and np.isfinite(ll[unknown]).any(1).all()
        teacher[unknown]=ll[unknown]-logsumexp(ll[unknown],axis=1,keepdims=True)
    base=np.sum(weight[unknown,None]*np.exp(teacher[unknown]),axis=0) if unknown.any() else np.zeros(len(p))
    if known.any():
        mask=np.zeros(N,bool);mask[idx[known]]=True;full_weight=np.zeros(N);full_weight[idx]=weight
        prior=reference_source_potential(p,ref,mask,reference_source_id,independent_unit,row_weight=full_weight)
        base+=weight[known].sum()*np.exp(prior['log_source_reference_potential'])
    base=np.maximum(base,np.finfo(float).tiny);base/=base.sum();logbase=np.log(base)
    D=np.asarray(features).shape[-1];H=2*D
    initial=np.concatenate([np.concatenate([np.eye(D),-np.eye(D)],axis=0).ravel(),np.zeros(2*H+D)])
    x=torch.as_tensor(np.asarray(features,float)[idx],dtype=torch.float64,device=device)
    prior_t=torch.as_tensor(logbase,dtype=torch.float64,device=device)
    weight_t=torch.as_tensor(weight,dtype=torch.float64,device=device)
    known_t=torch.as_tensor(known,dtype=torch.bool,device=device)
    safe_ref=np.where(known,ref[idx],p[0])
    target=torch.as_tensor(target_period_mass(p,safe_ref),dtype=torch.float64,device=device)
    refs=torch.as_tensor(safe_ref,dtype=torch.float64,device=device);period_t=torch.as_tensor(p,dtype=torch.float64,device=device)
    teacher_t=torch.as_tensor(teacher,dtype=torch.float64,device=device);initial_t=torch.as_tensor(initial,dtype=torch.float64,device=device)
    scale=torch.as_tensor(float(np.sqrt(p[0]*p[-1])),dtype=torch.float64,device=device);penalty=float(ridge)/len(units)
    def objective(value):
        theta=torch.tensor(value,dtype=torch.float64,device=device,requires_grad=True)
        score=_spectral_source_network_torch(x,theta);logq=torch.log_softmax(prior_t[None]+score,dim=1)
        point=-(target*logq).sum(1)+discrete_crps(logq.exp(),period_t,refs,scale)
        wave=-torch.logsumexp(logq+teacher_t,dim=1)
        task=torch.where(known_t,point,wave)
        loss=(weight_t*task).sum()+.5*penalty*(theta-initial_t).square().sum()
        gradient,=torch.autograd.grad(loss,theta)
        return float(loss.detach().cpu()),gradient.detach().cpu().numpy()
    initial_value=objective(initial)[0]
    fit=minimize(objective,initial,jac=True,method='L-BFGS-B',options={'maxiter':int(maxiter),'gtol':1e-7,'ftol':1e-11})
    summary=dict(reference_rows=len(idx),known_period_reference_rows=int(known.sum()),wave_measurement_reference_rows=int(unknown.sum()),
        independent_source_count=len(keys),effective_training_units=len(units),source_parameter_count=len(initial),
        source_feature_count=D,source_hidden_width=H,success=bool(fit.success),iterations=int(fit.nit),nfev=int(fit.nfev),
        initial_objective=float(initial_value),objective_value=float(fit.fun),gradient_norm=float(np.linalg.norm(fit.jac)),
        wall_time_s=time.perf_counter()-started,reference_query_rows_used=0,random_initialization=False,
        reference_loss='known_source_period_NLL_CRPS_or_source_wave_marginal_likelihood',
        source_field='conditional_source_log_density_ratio_relative_to_legal_reference_population')
    return dict(network_theta=fit.x,reference_log_prior=logbase,feature_names=SPECTRAL_SOURCE_FEATURE_NAMES.copy(),summary=summary)


def spectral_source_observations(obs,parameters,cases=None):
    """Current-No spectral source ratios and diagnostic conditional densities."""
    from scipy.special import logsumexp
    params=parameters;ids=np.asarray(params['case_index'],int)
    selected=ids.copy() if cases is None else np.asarray(cases,int)
    import pandas as pd
    rows=pd.Index(ids).get_indexer(selected)
    assert (rows>=0).all() and np.array_equal(params['period'],obs['period'])
    features=prepare_spectral_source_features(obs);fields=[];probability=[]
    for row in rows:
        score=spectral_source_network(features,np.asarray(params['network_theta'])[row])
        score-=score.max(1,keepdims=True);fields.append(score)
        logq=score+np.asarray(params['reference_log_prior'])[row][None]
        probability.append(np.exp(logq-logsumexp(logq,axis=1,keepdims=True)))
    return dict(case_index=selected.copy(),trace_id=np.asarray(obs['trace_id']).astype(str),period=np.asarray(obs['period']).copy(),
        source_log_ratio=np.asarray(fields),source_posterior=np.asarray(probability),
        observation_kind=np.asarray('No_only_reference_measurement_supervised_source_spectral_density_ratio'))


def spectral_source_recognition_field(obs,measured,case):
    """A learned log density ratio is already a calibrated source potential."""
    assert np.array_equal(measured['trace_id'],np.asarray(obs['trace_id']).astype(str))
    row=np.flatnonzero(np.asarray(measured['case_index'],int)==int(case)).item()
    return np.asarray(measured['source_log_ratio'][row],float)
