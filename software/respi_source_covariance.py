"""Paired-wave conditional source covariance, without period targets or draws.

The frozen paired-wave mean is augmented by X V a, a~N(0,I_2), and an OU-
residual white-noise term. V is trained by a unit/source-balanced conditional
Gaussian composite likelihood. The two latent directions permit local source
orientation/shape variability; this does not assert that phase is the unique
failure mechanism. Covariance regression: Hoff & Niu (2012),
doi:10.5705/SS.2010.051. Gaussian variables are integrated, never sampled.

Period readout below is explicitly a moment channel: ratio of expected
harmonic projection energy to expected total energy, then the existing
M0/H1/H2 score. It is not an exact expectation of a Bayes factor.
"""
import numpy as np
from scipy.optimize import minimize
from respi_adaptive_source import source_covariance_state
from respi_hb_observation import (_layout_geometry, ou_whiten,
    _psd_inverse_and_rank, hyperg_log_bf, _MIN_POINTS)


def _mean_coefficients(statistics, coefficient, state_center):
    state = source_covariance_state(statistics)
    gate = np.column_stack([np.ones(len(state)), state - np.asarray(state_center)])
    return gate @ np.asarray(coefficient)


def source_covariance_loss(parameters, gram, cross, energy, dof, weight,
                           penalty_metric, penalty):
    import torch
    dimension = gram.shape[-1]
    loading = parameters[:-1].reshape(dimension, 2)
    variance = torch.exp(parameters[-1])
    small = (torch.eye(2, dtype=gram.dtype, device=gram.device)[None]
             + torch.einsum('dr,nde,es->nrs', loading, gram, loading) / variance)
    rhs = torch.einsum('dr,nd->nr', loading, cross)
    factor = torch.linalg.cholesky(small)
    solved = torch.cholesky_solve(rhs[:, :, None], factor)[:, :, 0]
    gain = torch.sum(rhs * solved, dim=1)
    logdet = 2. * torch.log(torch.diagonal(factor, dim1=1, dim2=2)).sum(1)
    nll = .5 * (dof * parameters[-1] + logdet + energy / variance
                - gain / variance.square())
    prior = .5 * penalty * torch.einsum('dr,de,er->', loading, penalty_metric, loading)
    return weight @ nll + prior


def fit_source_covariance(statistics, reference_signal, reference_index,
                          reference_source_id, independent_unit, mean_coefficient,
                          state_center, maxiter=900, device='cpu'):
    import torch
    index = np.asarray(reference_index, int)
    target = np.asarray(reference_signal, float)
    features = np.asarray(statistics['features'], float)
    time = np.asarray(statistics['time']); raw = statistics['source_statistics']
    if target.shape != (len(index), len(time)) or not len(index):
        raise ValueError('conditional covariance needs the actual permitted paired waveform rows')
    coefficient = _mean_coefficients(statistics, mean_coefficient, state_center)
    source = np.asarray(reference_source_id).astype(str)[index]
    unit = np.asarray(independent_unit).astype(str)[index]
    keys, code = np.unique(np.column_stack([unit, source]), axis=0, return_inverse=True)
    units, source_unit = np.unique(keys[:, 0], return_inverse=True)
    weight = 1. / (len(units) * np.bincount(source_unit)[source_unit[code]] * np.bincount(code)[code])
    dimension = features.shape[-1]
    grams = np.zeros((len(index), dimension, dimension))
    crosses = np.zeros((len(index), dimension)); residual_energy = np.zeros(len(index))
    dof = np.zeros(len(index))
    for row, record in enumerate(index):
        common = statistics['mask'][record] & np.isfinite(target[row])
        observed = np.flatnonzero(common)
        if len(observed) < _MIN_POINTS:
            raise ValueError('a permitted covariance reference has insufficient measured coordinates')
        tau = float(raw['source_tau'][record])
        _, trend, inverse, _ = _layout_geometry(time, common, tau, raw['period'])
        combined = np.column_stack([features[record], np.where(common, target[row], 0.)])
        white = ou_whiten(combined[None], time, common[None], np.asarray([tau]))[0, observed]
        residual = white - trend @ (inverse @ (trend.T @ white))
        x = residual[:, :-1]; ref = residual[:, -1]
        energy = float(ref @ ref)
        if energy <= np.finfo(float).tiny:
            raise ValueError('a permitted covariance reference has zero OU residual energy')
        ref = ref / np.sqrt(energy)
        error = ref - x @ coefficient[record]
        grams[row] = x.T @ x; crosses[row] = x.T @ error
        residual_energy[row] = error @ error; dof[row] = len(observed) - 2
    penalty = .1 / len(units)
    average = np.einsum('n,nab->ab', weight, grams)
    eigenvalue, eigenvector = np.linalg.eigh(average + penalty * np.eye(dimension))
    whitener = (eigenvector / np.sqrt(eigenvalue)[None]) @ eigenvector.T
    initial_variance = float(weight @ residual_energy / (weight @ dof))
    signal_moment = np.einsum('n,na,nb->ab', weight, crosses, crosses) - initial_variance * average
    signal_eigenvalue, signal_eigenvector = np.linalg.eigh(whitener.T @ signal_moment @ whitener)
    initial_loading = signal_eigenvector[:, -2:] * np.sqrt(np.maximum(signal_eigenvalue[-2:], 0.))[None]
    transformed_gram = np.einsum('ad,nde,eb->nab', whitener.T, grams, whitener, optimize=True)
    transformed_cross = crosses @ whitener
    tensor = lambda x: torch.as_tensor(x, dtype=torch.float64, device=device)
    G = tensor(transformed_gram); b = tensor(transformed_cross); e = tensor(residual_energy)
    nu = tensor(dof); w = tensor(weight); metric = tensor(whitener.T @ whitener)
    initial = np.r_[initial_loading.reshape(-1), np.log(max(initial_variance, np.finfo(float).eps))]
    def objective(values):
        parameters = tensor(values).detach().clone().requires_grad_(True)
        loss = source_covariance_loss(parameters, G, b, e, nu, w, metric, penalty)
        gradient = torch.autograd.grad(loss, parameters)[0]
        return float(loss.detach().cpu()), gradient.detach().cpu().numpy()
    start_value = objective(initial)[0]
    limit = -np.log(np.finfo(float).eps)
    result = minimize(objective, initial, method='L-BFGS-B', jac=True,
        bounds=[(None, None)] * (len(initial) - 1) + [(-limit, limit)],
        options={'maxiter': int(maxiter), 'ftol':1e-11, 'gtol':1e-7})
    loading = whitener @ result.x[:-1].reshape(dimension, 2)
    variance = float(np.exp(result.x[-1]))
    final_value, final_gradient = objective(result.x)
    structured = np.einsum('dr,nde,er->n', loading, grams, loading)
    return {'loading':loading, 'noise_variance':variance, 'rank':2,
        'success':bool(result.success), 'iterations':int(result.nit),
        'initial_objective':float(start_value), 'objective_value':float(final_value),
        'gradient_norm':float(np.max(abs(final_gradient))),
        'mean_frozen_reconstruction_mse':float(weight @ residual_energy),
        'predicted_structured_variance_energy':float(weight @ structured),
        'predicted_residual_noise_energy':float(variance * (weight @ dof)),
        'training_reference_rows':int(len(index)), 'independent_source_count':len(keys),
        'effective_training_units':len(units),
        'initial_signal_eigenvalues':signal_eigenvalue[-2:].copy(),
        'mean_policy':'frozen same-case paired-wave covariance-modulated mean',
        'period_targets_used':False, 'random_draws_used':False}


def predict_source_covariance_moments(statistics, mean_coefficient, state_center,
                                      loading, noise_variance):
    features = np.asarray(statistics['features'], float)
    coefficient = _mean_coefficients(statistics, mean_coefficient, state_center)
    mean = np.einsum('ntd,nd->nt', features, coefficient)
    latent = np.einsum('ntd,dr->ntr', features, np.asarray(loading))
    signals = np.concatenate([mean[:, :, None], latent], axis=2)
    raw = statistics['source_statistics']; period = np.asarray(raw['period'])
    time = np.asarray(statistics['time']); mask = np.asarray(statistics['mask'])
    n = len(signals); p = len(period); log_h1 = np.zeros((n, p)); log_h2 = np.zeros((n, p))
    expected_energy = np.zeros(n); structured_energy = np.zeros(n)
    latent_h1=np.zeros((n,p));latent_h2=np.zeros((n,p));latent_energy=np.zeros(n)
    geometry = {}; harmonic_period = np.column_stack([period, period / 2.]).reshape(-1)
    for record in range(n):
        common = mask[record]; observed = np.flatnonzero(common)
        if len(observed) < _MIN_POINTS:
            continue
        tau = float(raw['source_tau'][record]); key = (common.tobytes(), tau)
        if key not in geometry:
            _, trend, inverse, harmonic = _layout_geometry(time, common, tau, harmonic_period)
            h2 = harmonic.reshape(len(observed), p, 4); h1 = h2[:, :, :2]
            inv1, rank1 = _psd_inverse_and_rank(np.einsum('tpi,tpj->pij', h1, h1))
            inv2, rank2 = _psd_inverse_and_rank(np.einsum('tpi,tpj->pij', h2, h2))
            geometry[key] = trend, inverse, h1, h2, inv1, rank1, inv2, rank2
        trend, inverse, h1, h2, inv1, rank1, inv2, rank2 = geometry[key]
        white = ou_whiten(signals[record:record+1], time, common[None], np.asarray([tau]))[0, observed]
        residual = white - trend @ (inverse @ (trend.T @ white))
        nu = len(observed) - 2
        latent_energy[record] = np.square(residual).sum()
        expected_energy[record] = latent_energy[record] + noise_variance * nu
        structured_energy[record] = np.square(residual[:, 1:]).sum()
        rhs1 = np.einsum('tpi,tr->pir', h1, residual)
        rhs2 = np.einsum('tpi,tr->pir', h2, residual)
        signal1=np.einsum('pir,pij,pjr->p',rhs1,inv1,rhs1)
        signal2=np.einsum('pir,pij,pjr->p',rhs2,inv2,rhs2)
        energy1=signal1+noise_variance*rank1
        energy2=signal2+noise_variance*rank2
        signal_total=max(latent_energy[record],np.finfo(float).tiny)
        latent_h1[record]=hyperg_log_bf(np.clip(signal1/signal_total,0.,1.),rank1,float(nu),float(len(observed)))
        latent_h2[record]=hyperg_log_bf(np.clip(signal2/signal_total,0.,1.),rank2,float(nu),float(len(observed)))
        denominator = max(expected_energy[record], np.finfo(float).tiny)
        log_h1[record] = hyperg_log_bf(np.clip(energy1 / denominator, 0., 1.), rank1, float(nu), float(len(observed)))
        log_h2[record] = hyperg_log_bf(np.clip(energy2 / denominator, 0., 1.), rank2, float(nu), float(len(observed)))
    score = np.logaddexp(np.logaddexp(np.zeros_like(log_h1), log_h1), log_h2) - np.log(3.)
    latent_score=np.logaddexp(np.logaddexp(np.zeros_like(latent_h1),latent_h1),latent_h2)-np.log(3.)
    return {'source_measurement_log_score':score, 'source_h2_log_score':log_h2,
        'latent_source_log_score':latent_score,'latent_source_energy':latent_energy,
        'latent_source_h2_log_score':latent_h2,
        'mean_source_signal':mean, 'expected_source_energy':expected_energy,
        'structured_uncertainty_energy':structured_energy,
        'score_semantics':'moment source channel; ratio of expected energies; not exact Gaussian-integrated BF'}


def apply_conditional_source_covariance(statistics, mean_coefficient, state_center,
                                        state_precision, training_leverage,
                                        loading, noise_variance):
    from respi_hb_observation import source_filter_ou_reference_statistics
    moment = predict_source_covariance_moments(statistics, mean_coefficient,
        state_center, loading, noise_variance)
    features = np.asarray(statistics['features'])
    own = source_filter_ou_reference_statistics(statistics['source_statistics'],
        features[:, :, statistics['identity_index']], np.arange(len(features)))
    state = source_covariance_state(statistics)
    gate = np.column_stack([np.ones(len(state)), state - np.asarray(state_center)])
    leverage = np.einsum('na,ab,nb->n', gate, np.asarray(state_precision), gate)
    ratio = leverage / max(float(training_leverage), np.finfo(float).tiny)
    attenuation = 1. / np.maximum(1., ratio)
    return {'period_log_score':attenuation[:,None] * (moment['latent_source_h2_log_score']
                - own['reference_log_likelihood_h2']),
        'source_measurement_log_score':moment['latent_source_log_score'],
        'source_attenuation':attenuation, 'state_leverage_ratio':ratio,
        'score_semantics':'conditional latent-source moment channel; excludes white reference residual; not exact Gaussian-integrated BF'}
