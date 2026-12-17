"""No-only covariance-modulated source reconstruction and incremental H2 scores.

The paired-wave objective uses source/unit-balanced reconstruction only, never
period labels. Evidence regularization is a composite Gaussian criterion on
normalized source residuals, not an exact raw-data or transformed-noise law.
MacKay (1992), Bayesian interpolation, doi:10.1162/neco.1992.4.3.415.
"""
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from respi_hb_observation import (_layout_geometry, ou_whiten,
                                 source_filter_ou_reference_statistics, _MIN_POINTS)

ADAPTIVE_SOURCE_FIELDS = ('source_adaptive_state_center',
                          'source_adaptive_state_precision',
                          'source_adaptive_training_leverage')


def source_covariance_state(transfer_statistics):
    covariance = np.asarray(transfer_statistics['source_statistics']['source_covariance'], float)
    c = covariance / np.maximum(np.trace(covariance, axis1=1, axis2=2),
                                np.finfo(float).tiny)[:, None, None]
    return np.column_stack([(c[:, 0, 0] - c[:, 1, 1]) / np.sqrt(2.),
        (c[:, 0, 0] + c[:, 1, 1] - 2. * c[:, 2, 2]) / np.sqrt(6.),
        np.sqrt(2.) * c[:, 0, 1], np.sqrt(2.) * c[:, 0, 2], np.sqrt(2.) * c[:, 1, 2]])


def _bilinear_evidence(log_precision, gram, rhs, constant, group, observation_dof):
    precision = np.exp(log_precision[:2])[group]
    beta = float(np.exp(log_precision[2]))
    factor = cho_factor(beta * gram + np.diag(precision), lower=True, check_finite=False)
    mean = cho_solve(factor, beta * rhs, check_finite=False)
    inverse = cho_solve(factor, np.eye(len(rhs)), check_finite=False)
    value = .5 * (2. * np.log(np.diag(factor[0])).sum() - np.log(precision).sum()
                  - observation_dof * log_precision[2] + beta * (constant - rhs @ mean))
    alpha_gradient = .5 * np.bincount(group,
        weights=precision * (np.diag(inverse) + mean * mean) - 1., minlength=2)
    residual = constant - 2. * rhs @ mean + mean @ gram @ mean
    beta_gradient = .5 * (beta * (residual + np.sum(inverse * gram.T)) - observation_dof)
    return float(value), np.r_[alpha_gradient, beta_gradient], mean, inverse


def fit_adaptive_source_transfer(statistics, reference_signal, reference_index,
                                 reference_source_id, independent_unit, maxiter=900,reference_expected_energy=None):
    index = np.asarray(reference_index, int)
    target = np.asarray(reference_signal, float)
    raw = statistics['source_statistics']
    features = np.asarray(statistics['features'], float)
    time = statistics['time']; dimension = features.shape[-1]
    if target.shape != (len(index), len(time)) or not len(index):
        raise ValueError('adaptive paired references must use their actual permitted No time grid')
    source = np.asarray(reference_source_id).astype(str)[index]
    unit = np.asarray(independent_unit).astype(str)[index]
    keys, code = np.unique(np.column_stack([unit, source]), axis=0, return_inverse=True)
    unit_names, source_unit = np.unique(keys[:, 0], return_inverse=True)
    source_per_unit = np.bincount(source_unit); duplicates = np.bincount(code)
    weight = 1. / (len(unit_names) * source_per_unit[source_unit[code]] * duplicates[code])
    state = source_covariance_state(statistics)
    center = weight @ state[index]
    gate = np.column_stack([np.ones(len(index)), state[index] - center])
    n_parameter = gate.shape[1] * dimension
    prior_mean = np.zeros(n_parameter); prior_mean[statistics['identity_index']] = 1.
    gram = np.zeros((n_parameter, n_parameter)); rhs = np.zeros(n_parameter)
    residual_coordinates = 0.
    expected_target_energy=(1. if reference_expected_energy is None else float(weight@np.asarray(reference_expected_energy,float)))
    for row, record in enumerate(index):
        common = statistics['mask'][record] & np.isfinite(target[row])
        observed = np.flatnonzero(common)
        if len(observed) < _MIN_POINTS:
            raise ValueError('permitted source has insufficient common measured coordinates')
        tau = float(raw['source_tau'][record])
        _, trend, inverse, _ = _layout_geometry(time, common, tau, np.asarray(raw['period']))
        combined = np.column_stack([features[record], np.where(common, target[row], 0.)])
        white = ou_whiten(combined[None], time, common[None], np.asarray([tau]))[0, observed]
        residual = white - trend @ (inverse @ (trend.T @ white))
        x = residual[:, :-1]; ref = residual[:, -1]
        energy = float(ref @ ref)
        if reference_expected_energy is None:
            if energy <= np.finfo(float).tiny:
                raise ValueError('permitted adaptive source has zero OU residual energy')
            ref = ref / np.sqrt(energy)
        residual_coordinates += weight[row] * (len(observed) - trend.shape[1])
        gram += weight[row] * np.kron(np.outer(gate[row], gate[row]), x.T @ x)
        rhs += weight[row] * np.kron(gate[row], x.T @ ref)
    # A physical source, not every time point or repeated mixture view, sets
    # the composite evidence scale. Unit balance remains in the row weights.
    n_source = len(keys)
    gram *= n_source; rhs *= n_source
    centered_rhs = rhs - gram @ prior_mean
    centered_constant = n_source*expected_target_energy - 2. * prior_mean @ rhs + prior_mean @ gram @ prior_mean
    group = np.r_[np.zeros(dimension, int), np.ones(n_parameter - dimension, int)]
    # The reference has unit TOTAL energy, not unit noise per coordinate.
    # Estimate its OU residual noise scale rather than pinning beta=1. The
    # coordinate count is a measurement dof, never the independent-unit count.
    observation_dof = n_source * residual_coordinates
    initial_beta = residual_coordinates / max(centered_constant / n_source, np.finfo(float).eps)
    initial = np.log([.1 * n_source * initial_beta / len(unit_names)] * 2 + [initial_beta])
    limit = -np.log(np.finfo(float).eps)
    result = minimize(lambda x: _bilinear_evidence(x, gram, centered_rhs, centered_constant, group, observation_dof)[:2],
        initial, method='L-BFGS-B', jac=True, bounds=[(-limit, limit)] * 3,
        options={'maxiter': int(maxiter), 'ftol': 1e-11, 'gtol': 1e-7})
    value, gradient, delta, posterior_covariance = _bilinear_evidence(
        result.x, gram, centered_rhs, centered_constant, group, observation_dof)
    coefficient = (prior_mean + delta).reshape(gate.shape[1], dimension)
    alpha = np.exp(result.x[:2]); beta = float(np.exp(result.x[2]))
    state_gram = np.einsum('n,na,nb->ab', weight, gate, gate)
    state_penalty = np.r_[alpha[0], np.repeat(alpha[1], gate.shape[1] - 1)] / (beta * n_source)
    state_precision = np.linalg.inv(state_gram + np.diag(state_penalty))
    training_leverage = float(np.einsum('n,na,ab,nb->', weight, gate, state_precision, gate))
    flat = coefficient.reshape(-1)
    reconstruction = float((n_source*expected_target_energy - 2. * flat @ rhs + flat @ gram @ flat) / n_source)
    normal_residual = (beta * gram + np.diag(alpha[group])) @ delta - beta * centered_rhs
    return {'coefficient': coefficient, 'source_reconstruction_mse': reconstruction,
        'expected_target_energy':expected_target_energy,
        'reference_target_kind':'observed_unit_energy_wave' if reference_expected_energy is None else 'latent_clock_posterior_first_and_second_moments',
        'objective_value': value, 'iterations': int(result.nit), 'success': bool(result.success),
        'gradient_norm': float(np.max(np.abs(gradient))),
        'normal_equation_residual': float(np.max(np.abs(normal_residual))),
        'independent_source_count': n_source, 'effective_training_units': len(unit_names),
        'static_precision': float(alpha[0]), 'modulation_precision': float(alpha[1]),
        'wave_noise_precision': beta, 'weighted_measurement_dof': float(observation_dof),
        'effective_parameter_count': float(n_parameter - np.sum(alpha[group] * np.diag(posterior_covariance))),
        'source_adaptive_state_center': center,
        'source_adaptive_state_precision': state_precision,
        'source_adaptive_training_leverage': np.asarray(training_leverage),
        'optimizer_parameterization': 'two_group_composite_evidence; training_wave_OU_residual_noise_profiled',
        'task_reference_kind': ('paired_wave_only; no_period_targets; no_inner_masks' if reference_expected_energy is None else 'paired_reference_latent_clock_moments; existing_training_period_marks_or_wave_marginal; no_inner_masks')}


def apply_adaptive_source_transfer(statistics, coefficient, state_center,
                                   state_precision, training_leverage):
    features = np.asarray(statistics['features'], float)
    state = source_covariance_state(statistics)
    gate = np.column_stack([np.ones(len(features)), state - np.asarray(state_center)])
    coefficient = np.asarray(coefficient, float)
    if coefficient.shape != (gate.shape[1], features.shape[-1]):
        raise ValueError('adaptive coefficients must cover six covariance gates and the actual delay channels')
    per_record = gate @ coefficient
    signal = np.einsum('ntd,nd->nt', features, per_record)
    raw = statistics['source_statistics']; index = np.arange(len(features))
    projected = source_filter_ou_reference_statistics(raw, signal, index)
    own = source_filter_ou_reference_statistics(raw, features[:, :, statistics['identity_index']], index)
    leverage = np.einsum('na,ab,nb->n', gate, np.asarray(state_precision), gate)
    ratio = leverage / max(float(training_leverage), np.finfo(float).tiny)
    attenuation = 1. / np.maximum(1., ratio)
    increment = projected['reference_log_likelihood_h2'] - own['reference_log_likelihood_h2']
    return {'source_signal': signal, 'period_log_score': attenuation[:, None] * increment,
        'source_period_log_score': projected['reference_log_likelihood_h2'],
        'source_measurement_log_score': projected['reference_log_likelihood'],
        'own_period_log_score': own['reference_log_likelihood_h2'],
        'state_leverage_ratio': ratio, 'source_attenuation': attenuation,
        'time': statistics['time'], 'mask': statistics['mask'],
        'score_semantics': 'conditional H2 score contrast to current own; leverage attenuation; not an orthogonality or likelihood-ratio identity'}
