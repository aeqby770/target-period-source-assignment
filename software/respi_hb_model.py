"""Hierarchical empirical-Bayes source assignment for continuous oscillatory records.

The module consumes precomputed scale-free observation sufficient statistics and
combines three differentiable layers: background-period assignment, latent
single/two-clock regime marginalization, and cohort-level empirical-Bayes
calibration.  The quadrature-based observation statistics are finite-mixture
approximations supplied by the observation layer; this module does not treat
them as exact Hyper-g/n integrals.  NLL and CRPS are used as probability
scoring terms, while the complete training objective is an explicitly weighted
composite rather than a claimed new proper-scoring theorem.
"""
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.interpolate import BSpline
from scipy.optimize import minimize
from scipy.stats import norm as scipy_norm, t as scipy_t


HB_SCHEMA = "respi_hb_source_states_0.4.0-dev"
HB_READOUT_KIND = "hierarchical_bayesian_source_states_source_assignment"
HB_PARAM_NAMES = np.asarray([
    "theta_bg_coherent", "theta_bg_incoherent",
    "regime_intercept", "regime_delta_slope", "regime_cohort_coherence", "cell_delta_slope",
    "theta_fwl", "theta_half_split", "theta_role_asymmetry", "alpha_resonance_lock",
    "theta_single", "theta_peer_coherent", "theta_phase_align", "theta_alias_h2",
    "gamma0", "gamma1",
    "sigma_logit_0", "sigma_logit_1", "sigma_logit_2", "sigma_logit_3", "sigma_logit_4",
    "spline_weight_0", "spline_weight_1", "spline_weight_2", "spline_weight_3", "spline_weight_4",
    "theta_own_perp_peer",
    "state0_intercept", "state0_target_evidence", "state0_cohort_target_evidence",
    "theta_single_h2_increment", "theta_joint_h2_pair", "theta_state2_h2_contrast",
    "state0_own_perp_evidence", "state0_own_peer_ratio", "state0_peer_evidence",
])
HB_SOURCE_FILTER_SCHEMA = "respi_hb_typed_wave_source_states_0.4.0-dev"
HB_SOURCE_FILTER_PARAM_NAMES = np.concatenate([HB_PARAM_NAMES, np.asarray(["theta_source_filter"])])
HB_PHASE_SCHEMA = "respi_hb_harmonic_phase_source_states_0.4.0-dev"
HB_PHASE_PARAM_NAMES = np.concatenate([HB_SOURCE_FILTER_PARAM_NAMES, np.asarray(["theta_harmonic_phase_single", "theta_harmonic_phase_pair"])])
HB_OWN_MEASUREMENT_PARAM_NAMES = np.asarray([
    "unused_bg_coherent", "unused_bg_incoherent", "count_dual_logit",
    "unused_regime_delta", "unused_regime_coherence", "unused_cell_delta",
    "role_pair_fwl_asymmetry", "role_pair_half_asymmetry", "role_own_peer_ratio",
    "unused_resonance_exclusion", "unused_single_weight", "role_own_h2_minus_incoherent",
    "role_phase_alignment", "role_alias_h2", "measurement_gamma0", "measurement_gamma1",
    "sigma_logit_0", "sigma_logit_1", "sigma_logit_2", "sigma_logit_3", "sigma_logit_4",
    "spline_weight_0", "spline_weight_1", "spline_weight_2", "spline_weight_3", "spline_weight_4",
    "role_own_perp_peer", "count_null_logit", "role_single_intercept",
    "unused_cohort_target_evidence", "unused_single_h2_weight", "unused_joint_h2_weight",
    "unused_state2_h2_contrast", "unused_state0_perp", "unused_state0_ratio", "unused_state0_peer",
    "role_source_filter_softplus", "role_relative_h2_single", "role_relative_h2_pair",
])
HB_OWN_MEASUREMENT_UNUSED = np.asarray([0, 1, 3, 4, 5, 9, 10, 29, 30, 31, 32, 33, 34, 35],dtype=int)
HB_RELATIONAL_FEATURE_NAMES = np.asarray(['private_perp', 'coherent_peer', 'incoherent_peer', 'reference_source_filter', 'own_peer_ratio'])
HB_RELATIONAL_ROLE_INDEX = HB_OWN_MEASUREMENT_UNUSED[:10].copy()
HB_RELATIONAL_PAIR_INDEX = np.asarray(np.triu_indices(5, 1)).T
HB_RELATIONAL_ROLE_BASIS = np.zeros((10, 5, 5))
HB_RELATIONAL_ROLE_BASIS[np.arange(10), HB_RELATIONAL_PAIR_INDEX[:, 0], HB_RELATIONAL_PAIR_INDEX[:, 1]] = 1.
HB_RELATIONAL_ROLE_BASIS[np.arange(10), HB_RELATIONAL_PAIR_INDEX[:, 1], HB_RELATIONAL_PAIR_INDEX[:, 0]] = -1.
HB_RELATIONAL_PARAM_NAMES = HB_OWN_MEASUREMENT_PARAM_NAMES.astype('U100')
HB_RELATIONAL_PARAM_NAMES[HB_RELATIONAL_ROLE_INDEX] = np.asarray([
    'role_relation_' + str(HB_RELATIONAL_FEATURE_NAMES[a]) + '_x_' + str(HB_RELATIONAL_FEATURE_NAMES[b])
    for a, b in HB_RELATIONAL_PAIR_INDEX])
HB_RELATIONAL_UNUSED = np.setdiff1d(HB_OWN_MEASUREMENT_UNUSED, HB_RELATIONAL_ROLE_INDEX)
HB_GENERATOR_PARAM_NAMES = HB_OWN_MEASUREMENT_PARAM_NAMES.astype("U64")
HB_GENERATOR_PARAM_NAMES[29] = "trajectory_encoder_potential_weight"
HB_GENERATOR_UNUSED = HB_OWN_MEASUREMENT_UNUSED[HB_OWN_MEASUREMENT_UNUSED != 29]
HB_STATE_GENERATOR_PARAM_NAMES = HB_GENERATOR_PARAM_NAMES.copy()
HB_STATE_GENERATOR_A_INDEX = np.asarray([0, 1, 3], dtype=int)
HB_STATE_GENERATOR_B_INDEX = np.asarray([4, 5, 9, 10, 30, 31, 32, 33], dtype=int)
HB_STATE_GENERATOR_PARAM_NAMES[HB_STATE_GENERATOR_A_INDEX] = np.asarray([
    "context_gate_kappa_contrast", "context_gate_loading_contrast", "context_gate_entropy_contrast"])
HB_STATE_GENERATOR_PARAM_NAMES[HB_STATE_GENERATOR_B_INDEX] = np.asarray([
    "state_role_intercept", "state_role_own_perp_peer", "state_role_own_peer_ratio", "state_role_phase_alignment",
    "state_role_alias_h2", "state_role_own_h2_minus_incoherent", "state_role_source_filter", "state_role_relative_h2_single"])
HB_STATE_GENERATOR_PARAM_NAMES[34] = "trajectory_encoder_state_gate_weight"
HB_STATE_GENERATOR_PARAM_NAMES[35] = "state_measurement_temperature"
HB_STATE_GENERATOR_UNUSED = np.asarray([], dtype=int)
HB_GENERATOR_LAWS = ("reference_supervised_generator", "state_conditioned_generator")
HB_OWN_MEASUREMENT_LAWS = ("own_measurement_roles", "relational_source_roles") + HB_GENERATOR_LAWS
HB_OBSERVATION_LAWS = ("legacy",) + HB_OWN_MEASUREMENT_LAWS
HB_COHORT_INFERENCES = ("loopy", "exact_local_scale")
HB_CELL_SCALE_DIAGNOSTICS = ("cell_scale_responsibility", "background_cell_scale_responsibility",
    "cohort_cell_scale_responsibility_mean", "background_cell_scale_responsibility_mean",
    "cohort_mu_posterior", "background_mu_posterior", "cohort_sigma_posterior", "background_sigma_posterior")
HB_SIGMA_FRACTIONS = np.asarray([0.01, 0.03, 0.0625, 0.125, 0.25], dtype=float)
HB_POSITIVE_SLICE = {
    "theta_bg_coherent": 0, "theta_bg_incoherent": 1,
    "theta_fwl": 6, "theta_half_split": 7, "alpha_resonance_lock": 9,
    "theta_single": 10, "theta_peer_coherent": 11, "theta_phase_align": 12,
}
_SPLINE_CACHE = {}


def _as_float_tensor(value, device=None):
    if torch.is_tensor(value):
        return value.to(device=device if device is not None else value.device, dtype=torch.float64)
    return torch.as_tensor(np.asarray(value), dtype=torch.float64, device=device)


def _as_index_tensor(value, device=None):
    if torch.is_tensor(value):
        return value.to(device=device if device is not None else value.device, dtype=torch.long)
    return torch.as_tensor(np.asarray(value), dtype=torch.long, device=device)


def _to_numpy(value):
    return value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)


def initial_hb_theta():
    """Deterministic cold initialization shared by every exclusion case.

    Zero raw coefficients are not label-derived.  Positive evidence weights are
    softplus-transformed, so zero initializes each enabled evidence channel at
    softplus(0); gating, temperature, dispersion and population-prior
    coefficients start at their neutral values.
    """
    theta = np.zeros(len(HB_PARAM_NAMES), dtype=float)
    theta[27] = -4.
    theta[30] = -8.
    theta[31] = -8.
    return theta


def reference_population_base(period, reference, train_mask, source_id, independent_unit, membership, row_weight=None):
    """Reference-calibrated cohort base using only permitted scalar references."""
    period=np.asarray(period,dtype=float); reference=np.asarray(reference,dtype=float)
    train=np.asarray(train_mask,dtype=bool)&np.isfinite(reference)
    if row_weight is not None:
        row_weight=np.asarray(row_weight,dtype=float)
        train=train&(row_weight>0.)
    else:
        row_weight=np.ones(len(reference),dtype=float)
    source=np.asarray(source_id).astype(str); unit=np.asarray(independent_unit).astype(str)
    membership=np.asarray(membership,dtype=float)
    K=len(period); S=len(HB_SIGMA_FRACTIONS)
    zero={"log_prior_mu_base":np.zeros(K),"log_prior_sigma_base":np.zeros(S),
          "base_stats":{"active":False}}
    if not np.any(train): return zero
    edge=np.empty(K+1); edge[1:-1]=.5*(period[1:]+period[:-1]); edge[0]=period[0]-.5*(period[1]-period[0]); edge[-1]=period[-1]+.5*(period[-1]-period[-2])
    width=np.diff(edge)
    resolution=float(np.mean(width**2/12.))
    rows=np.flatnonzero(train)
    units=np.unique(unit[rows]); U=len(units)
    cohorts=[]
    for g in range(membership.shape[0]):
        rr=rows[membership[g,rows]>0]
        if len(rr)==0: continue
        # one unique source contributes once inside a cohort; repeated rows/views do not expand it
        vals=[]; aw=[]; cunits=[]
        for src in np.unique(source[rr]):
            ii=rr[source[rr]==src]
            ww=row_weight[ii].astype(float); ww=ww/max(ww.sum(),np.finfo(float).tiny)
            vals.append(float(np.sum(ww*reference[ii]))); aw.append(float(np.sum(row_weight[ii]))); cunits.append(str(unit[ii[0]]))
        vals=np.asarray(vals); aw=np.asarray(aw,dtype=float); aw=aw/max(aw.sum(),np.finfo(float).tiny)
        n=float(1./max(np.sum(aw*aw),np.finfo(float).tiny)); m=float(np.sum(aw*vals)); v=float(np.sum(aw*(vals-m)**2))
        cu=cunits[0]
        cohorts.append({"g":g,"m":m,"v":v,"n":n,"unit":cu})
    if not cohorts: return zero
    unit_counts=np.asarray([sum(c["unit"]==u for c in cohorts) for u in units],float)
    cw=np.asarray([1./(U*unit_counts[list(units).index(c["unit"])]) for c in cohorts]); cw/=cw.sum()
    mvals=np.asarray([c["m"] for c in cohorts]); vvals=np.asarray([c["v"] for c in cohorts]); nvals=np.asarray([c["n"] for c in cohorts])
    mbar=float(cw@mvals); varm=float(cw@(mvals-mbar)**2); vbar=max(float(cw@vvals),resolution)
    nmean=float(cw@nvals)
    vt=(nvals*vvals+2.*vbar)/(nvals+2.)
    tau2=vt/nvals+max((U**(-2/5))*varm,vbar/max(nmean,1.),resolution)
    spop2=max(varm,vbar,resolution); student_scale=float(np.sqrt((1.+1./U)*spop2)); df=max(U-1.,2.)
    mass=np.zeros(K)
    compw=cw*U/(U+1.)
    for c,wt,tv in zip(cohorts,compw,tau2):
        sc=np.sqrt(max(tv,np.finfo(float).tiny)); cd=scipy_norm.cdf(edge,c["m"],sc); mass += wt*np.diff(cd)
    td=scipy_t.cdf(edge,df,loc=mbar,scale=student_scale); mass += (1./(U+1.))*np.diff(td)
    mass=np.maximum(mass,np.finfo(float).tiny); mass/=mass.sum(); log_mu=np.log(mass)
    sigmahat2=vbar/(float(np.sqrt(period[0]*period[-1]))**2)
    nu=min(2.*U,max(float(np.sum(np.maximum(nvals-1.,0.))),2.))
    sf=HB_SIGMA_FRACTIONS
    logits=-(nu/2.)*(sigmahat2/(sf**2)+2.*np.log(sf))
    log_sigma_base=logits-np.logaddexp.reduce(logits)
    stats={"active":True,"U_independent":float(U),"cohort_count":float(len(cohorts)),"kish_n_eff":nvals.tolist(),"cohort_mean":mvals.tolist(),"cohort_variance":vvals.tolist(),"mbar":mbar,"vbar":vbar,"resolution_variance":resolution,"student_scale":student_scale,"student_df":df,"sigma_hat2":sigmahat2,"nu_sigma":nu}
    return {"log_prior_mu_base":log_mu,"log_prior_sigma_base":log_sigma_base,"base_stats":stats}


def reference_source_potential(period, reference, train_mask, source_id, independent_unit, row_weight=None):
    """Fold-legal scalar-reference source-period support potential."""
    period=np.asarray(period,dtype=float); reference=np.asarray(reference,dtype=float)
    train=np.asarray(train_mask,dtype=bool)&np.isfinite(reference)
    if row_weight is None:
        row_weight=np.ones(len(reference),dtype=float)
    else:
        row_weight=np.asarray(row_weight,dtype=float)
        train=train&(row_weight>0.)
    K=len(period)
    zero={"log_source_reference_potential":np.zeros(K),
          "source_reference_potential_stats":{"active":False}}
    if not np.any(train): return zero
    rows=np.flatnonzero(train)
    w=row_weight[rows].astype(float); w=w/max(w.sum(),np.finfo(float).tiny)
    y=reference[rows]
    mean=float(np.sum(w*y)); variance=float(np.sum(w*(y-mean)**2))
    edge=np.empty(K+1); edge[1:-1]=.5*(period[1:]+period[:-1]); edge[0]=period[0]-.5*(period[1]-period[0]); edge[-1]=period[-1]+.5*(period[-1]-period[-2])
    width=np.diff(edge)
    resolution=float(np.mean(width**2/12.))
    variance=max(variance,resolution)
    mass=np.diff(scipy_norm.cdf(edge,mean,np.sqrt(variance)))
    mass=np.maximum(mass,np.finfo(float).tiny); mass/=mass.sum()
    stats={"active":True,"mean":mean,"variance":variance,"resolution_variance":resolution,
           "reference_row_count":int(len(rows)),"independent_source_count":int(len(np.unique(np.asarray(source_id).astype(str)[rows]))),
           "effective_training_units":int(len(np.unique(np.asarray(independent_unit).astype(str)[rows])))}
    return {"log_source_reference_potential":np.log(mass),"source_reference_potential_stats":stats}


def spline_design_matrix(period, n_basis=5, degree=3):
    """Open uniform cubic B-spline basis on the normalized period coordinate."""
    period = np.asarray(period, dtype=float)
    key = (len(period), float(period[0]), float(period[-1]), int(n_basis), int(degree))
    if key not in _SPLINE_CACHE:
        x = (period - period[0]) / (period[-1] - period[0])
        interior_count = n_basis - degree + 1
        interior = np.linspace(0., 1., interior_count)[1:-1]
        knots = np.concatenate([np.zeros(degree + 1), interior, np.ones(degree + 1)])
        basis = BSpline.design_matrix(x, knots, degree, extrapolate=False).toarray()
        basis /= np.maximum(basis.sum(axis=1, keepdims=True), np.finfo(float).tiny)
        _SPLINE_CACHE[key] = basis
    return _SPLINE_CACHE[key]


def _positive(raw):
    return F.softplus(raw)


def compute_hb_observation_loglik(obs_bundle, theta, ablation_mode="full", observation_law=None,
                                  reference_log_dof=None):
    """Fuse observation statistics into a three-state source-period log score.

    State 0 is a measurement-boundary state with a constant ``-log(K)`` factor
    on the foreground-period axis.  State 1 is the target-supported single-source
    branch and state 2 is the target-plus-structured-background branch.  The two
    informative branches are individually normalized on the period grid before
    the categorical state mixture.  The H2 joint statistic is a common-null
    measurement-model evidence channel; scalar two-versus-one contrasts built
    from marginalized statistics are empirical composite contrasts, not exact
    joint Bayes factors.  State-0 gating uses raw observation-layer evidence
    marginalised over the candidate grid and scaled by root effective degrees of
    freedom, so attenuating a learned source-branch weight cannot itself increase
    the null-state probability.
    """
    observation_law=str(obs_bundle.get("observation_law","legacy") if observation_law is None else observation_law)
    if observation_law not in HB_OBSERVATION_LAWS:
        raise ValueError("unknown observation law: "+observation_law)
    if "_noise_components" in obs_bundle:
        return _compute_noise_mixture_observation(obs_bundle,theta,ablation_mode,observation_law,reference_log_dof)
    if observation_law in HB_OWN_MEASUREMENT_LAWS:
        result = _compute_own_measurement_roles(obs_bundle,theta,reference_log_dof,observation_law=observation_law)
        if observation_law in HB_GENERATOR_LAWS or observation_law == "relational_source_roles":
            result["observation_law"] = observation_law
        return result
    example = obs_bundle["bf_single"]
    device = example.device if torch.is_tensor(example) else (theta.device if torch.is_tensor(theta) else None)
    theta = _as_float_tensor(theta, device=device)
    bf_single = _as_float_tensor(obs_bundle["bf_single"], device=device)
    bf_peer = _as_float_tensor(obs_bundle["bf_coherent_peer"], device=device)
    kappa = _as_float_tensor(obs_bundle["peer_coherence_weight"], device=device)
    phase = _as_float_tensor(obs_bundle["phase_align"], device=device)
    fwl = _as_float_tensor(obs_bundle["bf_fwl_pair"], device=device)
    half = _as_float_tensor(obs_bundle["half_split_coherence"], device=device)
    incoh = _as_float_tensor(obs_bundle["incoherent_peer_mean_bf"], device=device)
    alias = _as_float_tensor(obs_bundle["alias_h2_penalty"], device=device)
    own_perp = _as_float_tensor(obs_bundle["bf_own_perp_peer"], device=device)
    own_ratio = _as_float_tensor(obs_bundle["own_peer_log_ratio"], device=device)
    bf_single_h2 = _as_float_tensor(obs_bundle["bf_single_h2"], device=device)
    joint_h2 = _as_float_tensor(obs_bundle["bf_joint_h2_pair"], device=device)
    if "bf_source_filter" in obs_bundle:
        bf_source_filter = _as_float_tensor(obs_bundle["bf_source_filter"], device=device)
    else:
        bf_source_filter = torch.zeros_like(bf_single)
    average = _as_float_tensor(obs_bundle["average"], device=device)
    effective_dof = _as_float_tensor(obs_bundle["effective_dof"], device=device)
    run_index = _as_index_tensor(obs_bundle["run_index"], device=device)
    period = _as_float_tensor(obs_bundle["period"], device=device)

    w_bg_c = _positive(theta[0])
    w_bg_nc = _positive(theta[1])
    w_fwl = _positive(theta[6])
    w_half = _positive(theta[7])
    w_role = theta[8]
    w_lock = _positive(theta[9])
    w_single = _positive(theta[10])
    w_peer = _positive(theta[11])
    w_phase = _positive(theta[12])
    w_own_perp = theta[26]
    w_single_h2 = _positive(theta[30])
    w_joint_h2 = _positive(theta[31])
    w_source_filter = _positive(theta[36]) if len(theta) > 36 else torch.zeros((), dtype=torch.float64, device=device)

    use_incoh = 0. if ablation_mode == "no_incoh_bg" else 1.
    use_half = 0. if ablation_mode == "no_half_split" else 1.
    use_mcoh = 0. if ablation_mode == "no_mcoh" else 1.

    bg_logits = w_bg_c * bf_peer + use_incoh * w_bg_nc * incoh
    log_q_bg = F.log_softmax(bg_logits, dim=1)
    q_bg = torch.exp(log_q_bg)
    q_peak = torch.max(q_bg, dim=1, keepdim=True).values.clamp_min(torch.finfo(torch.float64).tiny)
    bg_confidence = q_bg / q_peak

    log_period = torch.log(period)
    grid_step = torch.median(torch.diff(log_period)).clamp_min(torch.finfo(torch.float64).tiny)
    log_ratio = (log_period[:, None] - log_period[None, :]) / grid_step
    resonance_kernel = torch.exp(-0.5 * log_ratio.square())

    resonance_lock = resonance_kernel[None, :, :] * bg_confidence[:, None, :]
    cross_view_role = w_role * (own_ratio[:, :, None] - own_ratio[:, None, :])
    own_anchored_evidence = w_own_perp * own_perp[:, :, None]
    role_asymmetry = cross_view_role - w_lock * resonance_lock
    pair_score = (log_q_bg[:, None, :] + w_fwl * fwl + use_half * w_half * half
                  + role_asymmetry + own_anchored_evidence + w_joint_h2 * joint_h2)
    source_filter_policy=str(obs_bundle.get("source_filter_policy","legacy_single"))
    if source_filter_policy not in {"legacy_single","source_marginal_all"}:
        raise ValueError("unknown source-filter policy: "+source_filter_policy)
    if source_filter_policy=="source_marginal_all":
        pair_score=pair_score+w_source_filter*bf_source_filter[:,:,None]
    joint_two_base_score = pair_score + theta[13] * alias[:, :, None]
    phi_two_base = torch.logsumexp(joint_two_base_score, dim=2)
    joint_two_score = joint_two_base_score
    if len(theta) >= len(HB_PHASE_PARAM_NAMES) and "harmonic_phase_pair" in obs_bundle:
        joint_two_score = joint_two_base_score + theta[38] * _as_float_tensor(obs_bundle["harmonic_phase_pair"], device=device)
    phi_two = torch.logsumexp(joint_two_score, dim=2)

    single_h2_increment = bf_single_h2 - bf_single
    phi_single = (w_single * bf_single + w_source_filter * bf_source_filter
                  + w_single_h2 * single_h2_increment
                  + use_mcoh * w_peer * kappa[:, None] * bf_peer
                  + use_mcoh * w_phase * phase)
    phi_single_base = phi_single + theta[13] * alias
    phi_single = phi_single_base
    if len(theta) >= len(HB_PHASE_PARAM_NAMES) and "harmonic_phase_single" in obs_bundle:
        phi_single = phi_single_base + theta[37] * _as_float_tensor(obs_bundle["harmonic_phase_single"], device=device)

    single_evidence = torch.logsumexp(phi_single_base, dim=1)
    two_evidence = torch.logsumexp(phi_two_base, dim=1)
    delta_two_vs_one = two_evidence - single_evidence
    coherence_stat = kappa * torch.max(phase, dim=1).values
    cohort_delta = average @ delta_two_vs_one
    cohort_coherence = average @ coherence_stat

    log_grid_count = torch.log(torch.as_tensor(float(len(period)), dtype=torch.float64, device=device))
    joint_h2_marginal = torch.logsumexp(joint_h2.reshape(joint_h2.shape[0], -1), dim=1) - 2. * log_grid_count
    single_h2_marginal = torch.logsumexp(bf_single_h2, dim=1) - log_grid_count
    h2_dual_contrast = joint_h2_marginal - single_h2_marginal

    z_group = theta[2] + theta[3] * cohort_delta + theta[4] * cohort_coherence
    z_cell = z_group[run_index] + theta[5] * delta_two_vs_one + theta[32] * h2_dual_contrast
    if ablation_mode == "no_mcoh":
        z_cell = torch.full_like(z_cell, 12.)

    evidence_scale = torch.sqrt(effective_dof.clamp_min(1.))
    source_filter_marginal = torch.logsumexp(bf_source_filter, dim=1) - log_grid_count
    target_evidence = (torch.logaddexp(single_h2_marginal, joint_h2_marginal)
                       + w_source_filter * source_filter_marginal) / evidence_scale
    own_perp_evidence = (torch.logsumexp(own_perp, dim=1) - log_grid_count) / evidence_scale
    own_peer_ratio = torch.mean(own_ratio, dim=1)
    peer_evidence = ((torch.logsumexp(bf_peer, dim=1) - log_grid_count) / evidence_scale) * kappa
    cohort_target_evidence = average @ target_evidence
    cohort_own_perp_evidence = average @ own_perp_evidence
    cohort_own_peer_ratio = average @ own_peer_ratio
    cohort_peer_evidence = average @ peer_evidence
    z0_cell = (theta[27] + theta[28] * target_evidence
               + theta[29] * cohort_target_evidence[run_index]
               + theta[33] * own_perp_evidence + theta[34] * own_peer_ratio
               + theta[35] * peer_evidence)
    z0_group = (theta[27] + theta[29] * cohort_target_evidence
                + theta[33] * cohort_own_perp_evidence + theta[34] * cohort_own_peer_ratio
                + theta[35] * cohort_peer_evidence)
    zeros = torch.zeros_like(z_cell)
    log_state = F.log_softmax(torch.stack([z0_cell, zeros, z_cell], dim=1), dim=1)
    log_state_group = F.log_softmax(torch.stack([z0_group, torch.zeros_like(z_group), z_group], dim=1), dim=1)
    state_probs = torch.exp(log_state)

    phi_single_norm = F.log_softmax(phi_single, dim=1)
    phi_two_norm = F.log_softmax(phi_two, dim=1)
    joint_two_norm = joint_two_score - torch.logsumexp(
        joint_two_score.reshape(joint_two_score.shape[0], -1), dim=1)[:, None, None]
    k_period = torch.as_tensor(float(len(period)), dtype=torch.float64, device=device)
    log_uniform = -torch.log(k_period)
    uniform_loglik = torch.zeros_like(phi_single_norm) + log_uniform
    branch_loglik = torch.stack([uniform_loglik, phi_single_norm, phi_two_norm], dim=1)
    fused = torch.logsumexp(log_state[:, :, None] + branch_loglik, dim=1)

    return {
        "loglik": fused,
        "single_loglik": phi_single_norm,
        "two_clock_loglik": phi_two_norm,
        "two_clock_joint_loglik": joint_two_norm,
        "delta_two_vs_one": delta_two_vs_one,
        "h2_dual_contrast": h2_dual_contrast,
        "cohort_regime_prob": torch.exp(log_state_group[:, 2]),
        "cell_m0_prob": state_probs[:, 0],
        "cell_m1_prob": state_probs[:, 1],
        "cell_m2_prob": state_probs[:, 2],
        "cell_state_logprob": log_state,
        "cohort_state_logprob": log_state_group,
        "background_posterior": q_bg,
        "background_log_posterior":log_q_bg,
        "background_confidence": bg_confidence,
    }


def _first_tensor_device(values):
    tensors = [value for value in values if torch.is_tensor(value)]
    return tensors[0].device if tensors else None


def reference_transport_period_kernel(period,log_reference,bandwidth_fractions=None,maxiter=200,tolerance=1e-12):
    """Symmetric entropy-balanced couplings with both marginals equal to rho.

    A latent population index has prior rho. Every conditional kernel therefore
    preserves the calibrated individual-period marginal, irrespective of its
    bandwidth or a mixture over bandwidths. The final kernel is independent.
    """
    from scipy.special import logsumexp
    period=np.asarray(period,dtype=float)
    rho=np.asarray(log_reference,dtype=float)
    rho=rho-logsumexp(rho)
    fraction=np.asarray([.01,.03,.0625,.125,np.inf] if bandwidth_fractions is None else bandwidth_fractions,dtype=float)
    scale=np.sqrt(period[0]*period[-1])
    bank=[];iterations=[];residual=[]
    for width in fraction:
        if np.isinf(width):
            logk=np.broadcast_to(rho[None,:],(len(period),len(period))).copy()
            used=0;error=0.
        else:
            affinity=-.5*((period[:,None]-period[None,:])/(scale*width))**2
            u=.5*rho
            for step in range(int(maxiter)):
                u=.5*(u+rho-logsumexp(affinity+u[None,:],axis=1))
                logrow=u+logsumexp(affinity+u[None,:],axis=1)
                error=float(np.max(abs(logrow-rho)))
                if error<float(tolerance):
                    break
            used=step+1
            if error>float(tolerance)*10.:
                raise RuntimeError('reference coupling has not balanced its period marginals')
            logk=affinity+u[:,None]+u[None,:]-rho[:,None]
            logk=logk-logsumexp(logk,axis=1,keepdims=True)
        bank.append(logk);iterations.append(used);residual.append(error)
    return {'log_reference_transport_kernel':np.stack(bank,axis=1),
            'log_reference_transport_prior':rho,'transport_bandwidth_fraction':fraction,
            'balance_iterations':np.asarray(iterations),'balance_log_residual':np.asarray(residual)}


def _period_logpi_within(period, sigma_fractions):
    """Normalized discrete within-cohort period prior on the candidate grid."""
    scale = torch.sqrt(period[0] * period[-1])
    sigma = _as_float_tensor(sigma_fractions, device=period.device) * scale
    z = (period[None, None, :] - period[:, None, None]) / sigma[None, :, None]
    log_weight = -0.5 * z.square()
    return log_weight - torch.logsumexp(log_weight, dim=2, keepdim=True)


def _calibrate_single_hierarchy(cell_obs_loglik, effective_dof, average, run_index, period,
                                gamma0, gamma1, reference_log_dof, spline_weights, sigma_logits,
                                sigma_fractions=HB_SIGMA_FRACTIONS, record_chunk=128,
                                log_prior_mu_base_override=None, log_prior_sigma_base_override=None,
                                log_source_reference_potential_override=None, normalize_source_prior=False,
                                log_within_kernel_override=None):
    dtype = torch.float64
    device = cell_obs_loglik.device
    n_cell, n_period = cell_obs_loglik.shape
    n_group = average.shape[0]
    n_sigma = len(sigma_fractions)
    logpi = (_period_logpi_within(period, sigma_fractions) if log_within_kernel_override is None
             else _as_float_tensor(log_within_kernel_override,device=device))
    basis = _as_float_tensor(spline_design_matrix(_to_numpy(period), n_basis=len(spline_weights)), device=device)
    log_prior_mu_base = _as_float_tensor(np.zeros(len(period)), device=device)
    log_prior_sigma_base = _as_float_tensor(np.zeros(len(sigma_fractions)), device=device)
    if log_prior_mu_base_override is not None:
        log_prior_mu_base = _as_float_tensor(log_prior_mu_base_override, device=device)
    if log_prior_sigma_base_override is not None:
        log_prior_sigma_base = _as_float_tensor(log_prior_sigma_base_override, device=device)
    source_potential = torch.zeros((n_cell, n_period), dtype=dtype, device=device)
    source_prior_is_shared=True
    if log_source_reference_potential_override is not None:
        source_potential = _as_float_tensor(log_source_reference_potential_override, device=device)
        source_prior_is_shared=source_potential.ndim==1
        if source_potential.ndim == 1:
            source_potential = source_potential[None, :].expand(n_cell, n_period)
    log_prior_mu = log_prior_mu_base + basis @ spline_weights
    log_prior_mu = log_prior_mu - torch.logsumexp(log_prior_mu, dim=0)
    log_prior_sigma = F.log_softmax(log_prior_sigma_base + sigma_logits, dim=0)

    dof = effective_dof.clamp_min(1.)
    log_dof = torch.log(dof)
    reference_log_dof = _as_float_tensor(reference_log_dof, device=device).reshape(())
    beta = torch.exp(gamma0 + gamma1 * (log_dof - reference_log_dof))

    membership = (torch.arange(n_group, device=device)[:, None] == run_index[None, :]).to(dtype)
    log_marginal = torch.empty((n_cell, n_period, n_sigma), dtype=dtype, device=device)
    for start in range(0, n_cell, record_chunk):
        stop = min(start + record_chunk, n_cell)
        score = (beta[start:stop, None, None, None] * cell_obs_loglik[start:stop, None, None, :]
                 + source_potential[start:stop, None, None, :] + logpi[None, :, :, :])
        log_marginal[start:stop] = torch.logsumexp(score, dim=3)

    cohort_evidence = torch.einsum("gn,nks->gks", membership, log_marginal)
    if normalize_source_prior:
        # Normalizing rho(T)*pi(T|mu,sigma) removes its partition from
        # the cohort evidence.  The conditional T posterior is unchanged.
        if source_prior_is_shared:
            log_partition=torch.logsumexp(logpi+source_potential[0,None,None,:],dim=2)
            cohort_evidence=cohort_evidence-membership.sum(1)[:,None,None]*log_partition[None,:,:]
        else:
            for start in range(0,n_cell,record_chunk):
                stop=min(start+record_chunk,n_cell)
                log_partition=torch.logsumexp(logpi[None,:,:,:]+source_potential[start:stop,None,None,:],dim=3)
                cohort_evidence=cohort_evidence-torch.einsum("gn,nks->gks",membership[:,start:stop],log_partition)
    joint_log_posterior = (cohort_evidence + log_prior_mu[None, :, None]
                           + log_prior_sigma[None, None, :])
    flat = joint_log_posterior.reshape(n_group, n_period * n_sigma)
    log_q_group = joint_log_posterior - torch.logsumexp(flat, dim=1)[:, None, None]
    q_group = torch.exp(log_q_group)

    posterior = torch.empty((n_cell, n_period), dtype=dtype, device=device)
    log_posterior = torch.empty_like(posterior)
    for start in range(0, n_cell, record_chunk):
        stop = min(start + record_chunk, n_cell)
        score = (beta[start:stop, None, None, None] * cell_obs_loglik[start:stop, None, None, :]
                 + source_potential[start:stop, None, None, :] + logpi[None, :, :, :])
        log_conditional = score - log_marginal[start:stop, :, :, None]
        log_cell_group = log_q_group[run_index[start:stop]]
        log_predictive = log_conditional + log_cell_group[:, :, :, None]
        log_block = torch.logsumexp(log_predictive.reshape(stop - start, n_period * n_sigma, n_period), dim=1)
        block = torch.exp(log_block)
        posterior[start:stop] = block / block.sum(dim=1, keepdim=True).clamp_min(torch.finfo(torch.float64).tiny)
        log_posterior[start:stop] = F.log_softmax(log_block,dim=1)

    estimate = posterior @ period
    group_mean = average @ estimate
    deviation = estimate - group_mean[run_index]
    return {
        "posterior": posterior,
        "log_posterior":log_posterior,
        "estimate": estimate,
        "source_period": estimate,
        "group_mean": group_mean,
        "calibrated_mean_target": group_mean,
        "deviation": deviation,
        "cohort_mu_posterior": q_group.sum(dim=2),
        "cohort_sigma_posterior": q_group.sum(dim=1),
        "cohort_log_posterior": log_q_group,
        "likelihood_temperature": beta,
    }


def apply_hierarchical_cohort_calibrator(cell_obs_loglik, effective_dof, average, run_index,
                                         period, calibrator_params):
    """Apply the domain-agnostic two-dimensional cohort posterior calibrator.

    The latent cohort location mu uses a smooth low-dimensional B-spline
    population prior; the within-cohort period law is a normalized discrete
    Gaussian-shaped kernel on the candidate grid.  Dispersion grid values are
    fractions of the geometric period scale, so the same parameters are not tied
    to one physical time unit.  Leading batch dimensions share the same
    calibrator parameters and are evaluated independently.
    """
    values = [cell_obs_loglik, effective_dof, average, run_index]
    values.extend(list(calibrator_params.values()))
    device = _first_tensor_device(values)
    torch_input = any(torch.is_tensor(value) for value in values)

    ll = _as_float_tensor(cell_obs_loglik, device=device)
    dof = _as_float_tensor(effective_dof, device=device)
    avg = _as_float_tensor(average, device=device)
    run = _as_index_tensor(run_index, device=device)
    per = _as_float_tensor(period, device=device)
    gamma0 = _as_float_tensor(calibrator_params["gamma0"], device=device).reshape(())
    gamma1 = _as_float_tensor(calibrator_params["gamma1"], device=device).reshape(())
    spline_weights = _as_float_tensor(calibrator_params["spline_weights"], device=device)
    sigma_logits = _as_float_tensor(calibrator_params["sigma_disp_logits"], device=device)
    sigma_fractions = calibrator_params.get("sigma_dispersion_fraction", HB_SIGMA_FRACTIONS)
    reference_log_dof = calibrator_params.get("reference_log_dof", np.log(100.))
    mu_base = calibrator_params.get("log_prior_mu_base")
    sigma_base = calibrator_params.get("log_prior_sigma_base")
    source_potential = calibrator_params.get("log_source_reference_potential")
    source_conditional_law=str(calibrator_params.get("source_conditional_law","gibbs"))
    if source_conditional_law not in {"gibbs","normalized","reference_transport"}:
        raise ValueError("unknown source conditional prior law: "+source_conditional_law)

    within_override=None
    if source_conditional_law=="reference_transport":
        transport=calibrator_params if "log_reference_transport_kernel" in calibrator_params else reference_transport_period_kernel(_to_numpy(per),_to_numpy(source_potential) if source_potential is not None else np.zeros(len(per)))
        within_override=transport["log_reference_transport_kernel"]
        mu_base=transport["log_reference_transport_prior"]
        sigma_base=np.zeros(len(sigma_fractions))
        spline_weights=torch.zeros_like(spline_weights)
        source_potential=None
    lead_shape = ll.shape[:-2]
    n_cell, n_period = ll.shape[-2:]
    if len(lead_shape) == 0:
        result = _calibrate_single_hierarchy(ll, dof, avg, run, per, gamma0, gamma1,
                                             reference_log_dof, spline_weights, sigma_logits, sigma_fractions,
                                             log_prior_mu_base_override=mu_base, log_prior_sigma_base_override=sigma_base,
                                             log_source_reference_potential_override=source_potential,
                                             normalize_source_prior=source_conditional_law=="normalized",log_within_kernel_override=within_override)
    else:
        flat = ll.reshape(-1, n_cell, n_period)
        blocks = [
            _calibrate_single_hierarchy(item, dof, avg, run, per, gamma0, gamma1,
                                        reference_log_dof, spline_weights, sigma_logits, sigma_fractions,
                                        log_prior_mu_base_override=mu_base, log_prior_sigma_base_override=sigma_base,
                                        log_source_reference_potential_override=source_potential,
                                             normalize_source_prior=source_conditional_law=="normalized",log_within_kernel_override=within_override)
            for item in flat
        ]
        result = {}
        for key in blocks[0]:
            if blocks[0][key].ndim == 0:
                result[key] = torch.stack([block[key] for block in blocks]).reshape(lead_shape)
            else:
                result[key] = torch.stack([block[key] for block in blocks]).reshape(
                    tuple(lead_shape) + tuple(blocks[0][key].shape))
    if torch_input:
        return result
    return {key: _to_numpy(value) for key, value in result.items()}


def _apply_independent_period_posterior(cell_obs_loglik, effective_dof, average, run_index, period,
                                        gamma0, gamma1, reference_log_dof, log_source_reference_potential=None):
    """Independent readout with optional identical scalar-reference support."""
    dof = effective_dof.clamp_min(1.)
    reference_log_dof = _as_float_tensor(reference_log_dof, device=period.device).reshape(())
    beta = torch.exp(gamma0 + gamma1 * (torch.log(dof) - reference_log_dof))
    score = beta[:, None] * cell_obs_loglik
    if log_source_reference_potential is not None:
        score = score + _as_float_tensor(log_source_reference_potential, device=period.device)
    log_posterior=F.log_softmax(score,dim=1)
    posterior = torch.softmax(score, dim=1)
    estimate = posterior @ period
    group_mean = average @ estimate
    deviation = estimate - group_mean[run_index]
    n_group = average.shape[0]
    n_period = len(period)
    uniform_mu = torch.full((n_group, n_period), 1. / n_period, dtype=torch.float64, device=period.device)
    uniform_sigma = torch.full((n_group, len(HB_SIGMA_FRACTIONS)), 1. / len(HB_SIGMA_FRACTIONS),
                               dtype=torch.float64, device=period.device)
    return {"posterior": posterior, "log_posterior":log_posterior, "estimate": estimate, "source_period": estimate,
            "group_mean": group_mean, "calibrated_mean_target": group_mean,
            "deviation": deviation, "cohort_mu_posterior": uniform_mu,
            "cohort_sigma_posterior": uniform_sigma, "likelihood_temperature": beta}


def target_period_mass(period, reference):
    """Linearly distribute each continuous reference period onto adjacent grid points."""
    period = np.asarray(period, dtype=float)
    reference = np.asarray(reference, dtype=float)
    clipped = np.clip(reference, period[0], period[-1])
    right = np.clip(np.searchsorted(period, clipped, side="left"), 1, len(period) - 1)
    left = right - 1
    fraction = (clipped - period[left]) / np.maximum(period[right] - period[left], np.finfo(float).tiny)
    mass = np.zeros((len(reference), len(period)), dtype=float)
    rows = np.arange(len(reference))
    np.add.at(mass, (rows, left), 1. - fraction)
    np.add.at(mass, (rows, right), fraction)
    mass[~np.isfinite(reference)] = 0.
    return mass


def discrete_crps(posterior, period, target, period_scale):
    """Grid CRPS normalized by the geometric period scale."""
    width = torch.empty_like(period)
    width[0] = 0.5 * (period[1] - period[0])
    width[-1] = 0.5 * (period[-1] - period[-2])
    if len(period) > 2:
        width[1:-1] = 0.5 * (period[2:] - period[:-2])
    cdf = torch.cumsum(posterior, dim=1)
    step = (period[None, :] >= target[:, None]).to(torch.float64)
    return torch.sum(width[None, :] * (cdf - step).square(), dim=1) / period_scale


def _supervision_weights(train_mask, reference, qualified, reference_source_id, independent_unit):
    reference = np.asarray(reference, dtype=float)
    qualified = np.asarray(qualified, dtype=bool)
    train = np.asarray(train_mask, dtype=bool) & qualified & np.isfinite(reference)
    source_id = np.asarray(reference_source_id).astype(str)
    unit_id = np.asarray(independent_unit).astype(str)
    if not np.any(train):
        return {
            "weight": np.zeros(len(reference), dtype=float),
            "train": train,
            "reference_row_count": 0,
            "independent_source_count": 0,
            "effective_training_units": 0,
        }
    source_code, source_names = pd.factorize(source_id, sort=True)
    unit_code, unit_names = pd.factorize(unit_id, sort=True)
    rows_per_source = np.bincount(source_code[train], minlength=len(source_names)).astype(float)
    source_present = rows_per_source > 0.
    source_unit = np.zeros(len(source_names), dtype=int)
    source_unit[source_code] = unit_code
    sources_per_unit = np.bincount(source_unit[source_present], minlength=len(unit_names)).astype(float)
    unit_present = sources_per_unit > 0.
    unit_weight = unit_present / max(int(unit_present.sum()), 1)
    source_weight = (unit_weight[source_unit] / np.maximum(sources_per_unit[source_unit], 1.))
    weight = source_weight[source_code] / np.maximum(rows_per_source[source_code], 1.)
    weight = np.where(train, weight, 0.)
    weight /= weight.sum()
    return {
        "weight": weight,
        "train": train,
        "reference_row_count": int(train.sum()),
        "independent_source_count": int(source_present.sum()),
        "effective_training_units": int(unit_present.sum()),
    }


def _case_constants(case, training_run, run_index, membership, reference, qualified,
                    reference_source_id, independent_unit, effective_dof, period, device,
                    training_source_cells=None):
    train_groups = np.asarray(training_run[case], dtype=bool)
    train_cells = train_groups[run_index] if training_source_cells is None else np.asarray(training_source_cells, dtype=bool)
    info = _supervision_weights(train_cells, reference, qualified, reference_source_id, independent_unit)
    weight = info["weight"]
    train = info["train"]
    weighted = weight * train
    group_weight_sum = membership @ weighted
    group_ref_sum = membership @ (weighted * np.where(np.isfinite(reference), reference, 0.))
    valid_group = group_weight_sum > 0.
    group_reference = np.zeros(membership.shape[0], dtype=float)
    group_reference[valid_group] = group_ref_sum[valid_group] / group_weight_sum[valid_group]
    reference_group_average = np.divide(membership * weighted[None, :], group_weight_sum[:, None],
                                        out=np.zeros_like(membership), where=group_weight_sum[:, None] > 0.)
    info["training_group_count"] = int(valid_group.sum())
    info["group_supervision_policy"] = "same_qualified_source_weighted_rows_for_prediction_and_reference"
    geometry_rows = train_cells & np.isfinite(effective_dof) & (effective_dof > 0.)
    reference_log_dof = float(np.mean(np.log(effective_dof[geometry_rows])))
    info["reference_log_dof"] = reference_log_dof
    valid_values = group_reference[valid_group]
    grid_step = float(np.median(np.diff(np.asarray(period, dtype=float))))
    group_variance = float(np.var(valid_values)) if len(valid_values) else 0.
    group_scale = float(np.sqrt(max(group_variance, grid_step**2)))
    info["group_mean_scale"] = group_scale
    return {
        "reference_log_dof": reference_log_dof,
        "group_scale": group_scale,
        "weight": _as_float_tensor(weight, device=device),
        "train": torch.as_tensor(train, dtype=torch.bool, device=device),
        "group_reference": _as_float_tensor(group_reference, device=device),
        "reference_group_average": _as_float_tensor(reference_group_average, device=device),
        "valid_group": torch.as_tensor(valid_group, dtype=torch.bool, device=device),
        "metadata": info,
    }


def _split_calibrator_parameters(theta, observation_law="legacy"):
    return {
        "gamma0": theta[14] if observation_law=="legacy" else torch.zeros_like(theta[14]),
        "gamma1": theta[15] if observation_law=="legacy" else torch.zeros_like(theta[15]),
        "sigma_disp_logits": theta[16:21],
        "spline_weights": theta[21:26],
        "sigma_dispersion_fraction": HB_SIGMA_FRACTIONS,
    }



def _distributional_reference_distance(q, ref_loglik, period, period_scale, log_q=None, reference_kind="posterior_distribution"):
    """Posterior-reference distance or source-measurement marginal NLL.

    r is the softmax-normalized source-only measurement reference over the
    existing period grid (not a point gold).  The CDF term sums the squared
    cumulative difference over the interior grid points weighted by grid
    spacing in units of the period scale.
    """
    tiny = torch.finfo(torch.float64).tiny
    log_r = ref_loglik - torch.logsumexp(ref_loglik, dim=1, keepdim=True)
    r = torch.exp(log_r)
    log_q = torch.log(q.clamp_min(tiny)) if log_q is None else log_q
    if reference_kind == 'measurement_likelihood':
        # Ref is an observed source-only likelihood, not a target posterior law.
        # A flat source measurement is uninformative: it must not force q flat.
        return -torch.logsumexp(log_q + log_r, dim=1)
    if reference_kind != 'posterior_distribution':
        raise ValueError('unknown source waveform reference kind: ' + str(reference_kind))
    ce = -torch.sum(r * log_q, dim=1)
    cdf_d = torch.cumsum(q, dim=1) - torch.cumsum(r, dim=1)
    grid_weight = (period[1:] - period[:-1]) / period_scale
    cdf_term = torch.sum(cdf_d[:, :-1].square() * grid_weight, dim=1)
    return ce + cdf_term


def _evaluate_hb_case(theta, torch_bundle, case_constants, period, period_scale,
                      ablation_mode, lambda_crps, lambda_mean, prior_scale, spline_prior_scale, lambda_bg, lambda_state_native,
                      group_valid_count_override=None, include_prior=True, lambda_source_equivalence=1.,lambda_generation=1.,recover_cell_scales=True):
    if torch_bundle.get("observation_law", "legacy") == "state_conditioned_generator":
        payload = case_constants.get("generation_payload", {})
        if "source_context" not in payload:
            raise ValueError("state_conditioned_generator requires current source_context[N,3] in generation_payload")
        torch_bundle = dict(torch_bundle, source_context=payload["source_context"])
    observed = compute_hb_observation_loglik(torch_bundle, theta, ablation_mode=ablation_mode,
                                           reference_log_dof=case_constants["reference_log_dof"])
    calibrator_params = dict(_split_calibrator_parameters(theta,torch_bundle.get("observation_law","legacy")),
                             reference_log_dof=case_constants["reference_log_dof"],
                             source_conditional_law=case_constants.get("source_conditional_law","gibbs"),
                             cohort_inference=case_constants.get("cohort_inference","loopy"))
    if "reference_base" in case_constants:
        calibrator_params.update(case_constants["reference_base"])
    if "reference_source_potential" in case_constants:
        calibrator_params.update(case_constants["reference_source_potential"])
    calibrated=_calibrate_source_observation(observed,torch_bundle,period,calibrator_params,ablation_mode,
                                             case_constants.get("joint_source_cohort",False),case_constants.get("background_params",{}),
                                             generation_payload=case_constants.get("generation_payload"),
                                             trajectory_encoder_weight=theta[29] if "generation_payload" in case_constants else None,
                                             require_generation_joint=float(lambda_generation)>0.,recover_cell_scales=recover_cell_scales)
    bg_posterior=calibrated.get("background_posterior",observed["background_posterior"])
    if "background_log_posterior" in calibrated:
        background_log=calibrated["background_log_posterior"]
    elif "background_posterior" in calibrated:
        background_log=torch.log(bg_posterior.clamp_min(torch.finfo(torch.float64).tiny))
    else:
        background_log=observed["background_log_posterior"]

    posterior = calibrated["posterior"]
    log_posterior = calibrated["log_posterior"] if "log_posterior" in calibrated else torch.log(posterior.clamp_min(torch.finfo(torch.float64).tiny))
    nll = -torch.sum(case_constants["target_mass"] * log_posterior, dim=1)
    crps = discrete_crps(posterior, period, case_constants["reference"], period_scale)
    posterior_score_loss = torch.sum(case_constants["weight"] * (nll + lambda_crps * crps))
    prepool_readout = _apply_independent_period_posterior(
        observed["loglik"], torch_bundle["effective_dof"], torch_bundle["average"],
        torch_bundle["run_index"], period, calibrator_params["gamma0"], calibrator_params["gamma1"],
        calibrator_params["reference_log_dof"])
    prepool_posterior = prepool_readout["posterior"]
    prepool_log = prepool_readout["log_posterior"]
    pre_nll = -torch.sum(case_constants["target_mass"] * prepool_log, dim=1)
    pre_crps = discrete_crps(prepool_posterior, period, case_constants["reference"], period_scale)
    prepool_score_loss = torch.sum(case_constants["weight"] * (pre_nll + lambda_crps * pre_crps))
    bg_loss = torch.zeros((), dtype=torch.float64, device=period.device)
    bg_nll_sum = torch.zeros((), dtype=torch.float64, device=period.device)
    if "bg_weight" in case_constants:
        log_bg = background_log
        bg_nll = -torch.sum(case_constants["bg_target_mass"] * log_bg, dim=1)
        bg_crps = discrete_crps(bg_posterior, period, case_constants["bg_reference"], period_scale)
        bg_nll_sum = torch.sum(case_constants["bg_weight"] * bg_nll)
        bg_loss = bg_nll_sum + lambda_crps * torch.sum(case_constants["bg_weight"] * bg_crps)
    anchor_weight=0. if case_constants.get("posterior_source_training",False) else 1.
    score_loss = posterior_score_loss + anchor_weight*prepool_score_loss + lambda_bg * bg_loss
    fg_waveform_loss = torch.zeros((), dtype=torch.float64, device=period.device)
    bg_waveform_loss = torch.zeros((), dtype=torch.float64, device=period.device)
    if "joint_density_wave" in case_constants:
        from respi_conditional_source_density import joint_wave_density_conditional_loss
        fg_waveform_loss=joint_wave_density_conditional_loss(log_posterior,case_constants["joint_density_wave"])
    if "joint_density_wave" not in case_constants and "fg_wave_row_index" in case_constants and case_constants["fg_wave_row_index"].numel() > 0:
        rows = case_constants["fg_wave_row_index"]
        dist_post = _distributional_reference_distance(
            posterior[rows], case_constants["fg_wave_loglik"], period, period_scale,log_q=log_posterior[rows],reference_kind=case_constants.get("fg_wave_reference_kind","posterior_distribution"))
        dist_pre = _distributional_reference_distance(
            prepool_posterior[rows], case_constants["fg_wave_loglik"], period, period_scale,log_q=log_posterior[rows],reference_kind=case_constants.get("fg_wave_reference_kind","posterior_distribution"))
        fg_waveform_loss = (torch.sum(case_constants["fg_wave_weight"] * dist_post)
                            + anchor_weight*torch.sum(case_constants["fg_wave_weight"] * dist_pre))
    if "bg_wave_row_index" in case_constants and case_constants["bg_wave_row_index"].numel() > 0:
        rows = case_constants["bg_wave_row_index"]
        dist_bg = _distributional_reference_distance(
            bg_posterior[rows], case_constants["bg_wave_loglik"], period, period_scale,log_q=background_log[rows],reference_kind=case_constants.get("bg_wave_reference_kind","posterior_distribution"))
        bg_waveform_loss = torch.sum(case_constants["bg_wave_weight"] * dist_bg)
    waveform_reference_loss = fg_waveform_loss + lambda_bg * bg_waveform_loss
    native_state_loss = torch.zeros((), dtype=torch.float64, device=period.device)
    if "state_weight" in case_constants:
        nonnull_prob = (1. - observed["cell_m0_prob"]).clamp_min(torch.finfo(torch.float64).tiny)
        native_state_nll = -torch.log(nonnull_prob)
        native_state_loss = torch.sum(case_constants["state_weight"] * native_state_nll)

    valid = case_constants["valid_group"]
    supervised_group_mean = case_constants["reference_group_average"] @ calibrated["estimate"]
    group_z = (supervised_group_mean - case_constants["group_reference"]) / case_constants["group_scale"]
    valid_count = valid.to(torch.float64).sum() if group_valid_count_override is None else torch.as_tensor(float(group_valid_count_override), dtype=torch.float64, device=period.device)
    group_loss = torch.sum(valid.to(torch.float64) * group_z.square()) / valid_count.clamp_min(1.)
    group_loss = torch.where(valid_count > 0., group_loss, torch.zeros_like(group_loss))

    reference_prior_loss = torch.zeros((), dtype=torch.float64, device=period.device)

    units = float(case_constants["metadata"]["effective_training_units"])
    ridge = prior_scale / max(units, 1.)
    spline_ridge = spline_prior_scale / max(units, 1.)
    spline = theta[21:26]
    second_difference = spline[:-2] - 2. * spline[1:-1] + spline[2:]
    prior_loss = 0.5 * ridge * torch.sum(theta.square()) + 0.5 * spline_ridge * torch.sum(second_difference.square())
    if "joint_density_prior" in case_constants:
        prior_loss=prior_loss+case_constants["joint_density_prior"]
    source_equivalence_loss=torch.zeros((),dtype=torch.float64,device=period.device)
    if "equivalence_pair_index" in case_constants and case_constants["equivalence_pair_index"].numel():
        pair=case_constants["equivalence_pair_index"]
        if case_constants.get("source_equivalence_kind","js")=="reference_mean":
            mean=posterior@period
            discrepancy=(mean[pair[:,0]]-mean[pair[:,1]]).square()/case_constants["equivalence_pair_reference_variance"]
            source_equivalence_loss=torch.sum(case_constants["equivalence_pair_weight"]*discrepancy)
        else:
            js_post=_same_source_js_divergence(posterior[pair[:,0]],posterior[pair[:,1]])
            js_pre=_same_source_js_divergence(prepool_posterior[pair[:,0]],prepool_posterior[pair[:,1]])
            source_equivalence_loss=torch.sum(case_constants["equivalence_pair_weight"]*(js_post+anchor_weight*js_pre))
    generation_loss = torch.zeros((), dtype=torch.float64, device=period.device)
    generation_elbo = None
    if "generation_payload" in case_constants:
        if float(lambda_generation)>0.:
            generation_loss, generation_elbo = _reference_generation_loss(
                calibrated, case_constants["generation_payload"], torch_bundle["run_index"])
        else:
            # Recognition-only source encoders have no coefficient ELBO. Do not
            # recover an unused P x Q posterior, especially on narrow kernels.
            generation_elbo = torch.zeros_like(case_constants["generation_payload"]["group_weight"])
    total = (score_loss + waveform_reference_loss + lambda_state_native * native_state_loss + lambda_mean * group_loss
             + lambda_source_equivalence * source_equivalence_loss + float(lambda_generation) * generation_loss)
    if include_prior:
        total = total + prior_loss
    parts = {
        "score_loss": score_loss.detach(),
        "nll_sum": torch.sum(case_constants["weight"] * nll).detach(),
        "crps_sum": torch.sum(case_constants["weight"] * crps).detach(),
        "posterior_score_loss": posterior_score_loss.detach(), "prepool_score_loss": prepool_score_loss.detach(),
        "bg_loss": bg_loss.detach(), "bg_nll_sum": bg_nll_sum.detach(),
        "native_state_loss": native_state_loss.detach(),
        "prepool_row_sum_error": torch.max(torch.abs(prepool_posterior.sum(dim=1)-1.)).detach(),
        "prepool_temperature_error": torch.max(torch.abs(prepool_readout["likelihood_temperature"]-calibrated["likelihood_temperature"])).detach(),
        "group_loss": group_loss.detach(),
        "reference_prior_loss": reference_prior_loss.detach(),
        "fg_waveform_loss": fg_waveform_loss.detach(),
        "bg_waveform_loss": bg_waveform_loss.detach(),
        "waveform_reference_loss": waveform_reference_loss.detach(),
        "source_equivalence_loss":source_equivalence_loss.detach(),
        "prior_loss": prior_loss.detach(),
    }
    if generation_elbo is not None:
        parts["generation_loss"] = generation_loss.detach()
        calibrated["generation_elbo_group"] = generation_elbo
    return total, parts, observed, calibrated


def _evaluate_boundary_training_view(theta, torch_bundle, view_constants, period, period_scale,
                                     ablation_mode, lambda_crps, lambda_state, lambda_uniform):
    """Evaluate one algebraically constructed measurement-boundary training view."""
    observed = compute_hb_observation_loglik(torch_bundle, theta, ablation_mode=ablation_mode,
                                           reference_log_dof=view_constants["reference_log_dof"])
    calibrator_params=_split_calibrator_parameters(theta,torch_bundle.get("observation_law","legacy"))
    prepool = _apply_independent_period_posterior(
        observed["loglik"], torch_bundle["effective_dof"], torch_bundle["average"],
        torch_bundle["run_index"], period, calibrator_params["gamma0"], calibrator_params["gamma1"], view_constants["reference_log_dof"])
    total = torch.zeros((), dtype=torch.float64, device=period.device)
    zero = torch.zeros((), dtype=torch.float64, device=period.device)
    parts = {}

    if torch.any(view_constants["fg_weight"] > 0.):
        calibrated = apply_hierarchical_cohort_calibrator(
            observed["loglik"], torch_bundle["effective_dof"], torch_bundle["average"],
            torch_bundle["run_index"], period,
            dict(calibrator_params, reference_log_dof=view_constants["reference_log_dof"]))
        posterior = calibrated["posterior"]
        log_posterior = torch.log(posterior.clamp_min(torch.finfo(torch.float64).tiny))
        post_nll = -torch.sum(view_constants["target_mass"] * log_posterior, dim=1)
        post_crps = discrete_crps(posterior, period, view_constants["reference"], period_scale)
        pre_log = torch.log(prepool["posterior"].clamp_min(torch.finfo(torch.float64).tiny))
        pre_nll = -torch.sum(view_constants["target_mass"] * pre_log, dim=1)
        pre_crps = discrete_crps(prepool["posterior"], period, view_constants["reference"], period_scale)
        fg_loss = torch.sum(view_constants["fg_weight"] * (post_nll + pre_nll + lambda_crps * (post_crps + pre_crps)))
        total = total + fg_loss
        parts["fg_loss"] = fg_loss.detach()
    else:
        parts["fg_loss"] = zero.detach()

    if torch.any(view_constants["bg_weight"] > 0.):
        log_bg = torch.log(observed["background_posterior"].clamp_min(torch.finfo(torch.float64).tiny))
        bg_nll = -torch.sum(view_constants["bg_target_mass"] * log_bg, dim=1)
        bg_crps = discrete_crps(observed["background_posterior"], period, view_constants["bg_reference"], period_scale)
        bg_loss = torch.sum(view_constants["bg_weight"] * (bg_nll + lambda_crps * bg_crps))
        total = total + bg_loss
        parts["bg_loss"] = bg_loss.detach()
    else:
        parts["bg_loss"] = zero.detach()

    if torch.any(view_constants["state_weight"] > 0.):
        log_state = observed["cell_state_logprob"]
        target = view_constants["state_target"]
        state_nll = -log_state.gather(1, target[:, None]).squeeze(1)
        state_loss = torch.sum(view_constants["state_weight"] * state_nll)
        total = total + lambda_state * state_loss
        parts["state_loss"] = state_loss.detach()
    else:
        parts["state_loss"] = zero.detach()

    if torch.any(view_constants["uniform_weight"] > 0.):
        log_p = torch.log(prepool["posterior"].clamp_min(torch.finfo(torch.float64).tiny))
        log_k = torch.log(torch.as_tensor(float(prepool["posterior"].shape[1]), dtype=torch.float64, device=period.device))
        kl_uniform = torch.sum(prepool["posterior"] * (log_p + log_k), dim=1)
        uniform_loss = torch.sum(view_constants["uniform_weight"] * kl_uniform)
        total = total + lambda_uniform * uniform_loss
        parts["uniform_loss"] = uniform_loss.detach()
    else:
        parts["uniform_loss"] = zero.detach()

    return total, parts, observed


HB_OBSERVATION_TENSOR_KEYS = [
    "bf_single", "bf_coherent_peer", "peer_coherence_weight", "phase_align",
    "bf_fwl_pair", "half_split_coherence", "alias_h2_penalty", "bf_own_perp_peer", "own_peer_log_ratio",
    "bf_single_h2", "bf_joint_h2_pair", "incoherent_peer_mean_bf", "average", "effective_dof",
]


def _background_phase_augmented_bundle(obs_bundle):
    if (("single_background_phase_bins" in obs_bundle and "conditional_background_phase_bins" in obs_bundle)
            or ("single_background_phase_log_bins" in obs_bundle and "conditional_background_phase_log_bins" in obs_bundle)):
        return obs_bundle
    from respi_hb_observation import build_hb_phase_statistics,build_hb_background_phase_bins
    statistics=build_hb_phase_statistics(obs_bundle,phase_kind="fundamental")
    geometry=build_hb_background_phase_bins(statistics)
    augmented=dict(obs_bundle)
    augmented.update({key:geometry[key] for key in ("single_background_phase_bins","conditional_background_phase_bins")})
    return augmented


def _torch_observation_bundle(obs_bundle, device):
    torch_bundle = {}
    for key in HB_OBSERVATION_TENSOR_KEYS:
        torch_bundle[key] = torch.as_tensor(np.asarray(obs_bundle[key]), dtype=torch.float64, device=device)
    for key in ("bf_source_filter", "harmonic_phase_single", "harmonic_phase_pair"):
        if key in obs_bundle:
            torch_bundle[key] = torch.as_tensor(np.asarray(obs_bundle[key]), dtype=torch.float64, device=device)
    for stem in ("single_background_phase","conditional_background_phase"):
        logkey=stem+"_log_bins"
        if logkey in obs_bundle:
            values=np.asarray(obs_bundle[logkey])
        elif stem+"_bins" in obs_bundle:
            with np.errstate(divide="ignore"):
                values=np.log(np.asarray(obs_bundle[stem+"_bins"]))
        else:
            continue
        torch_bundle[logkey]=torch.as_tensor(values,dtype=torch.float64,device=device)
    torch_bundle["run_index"] = torch.as_tensor(np.asarray(obs_bundle["run_index"]), dtype=torch.long, device=device)
    torch_bundle["period"] = torch.as_tensor(np.asarray(obs_bundle["period"]), dtype=torch.float64, device=device)
    torch_bundle["source_observation_grouping"] = str(np.asarray(obs_bundle.get("source_observation_grouping","independent_records")).item())
    if "noise_component_count" in obs_bundle:
        components=[]
        for component in range(int(obs_bundle["noise_component_count"])):
            prefix=f"noise{component}__"
            current={key:obs_bundle[key] for key in HB_OBSERVATION_TENSOR_KEYS}
            current.update(run_index=obs_bundle["run_index"],period=obs_bundle["period"])
            current.update({key[len(prefix):]:value for key,value in obs_bundle.items() if key.startswith(prefix)})
            components.append(_torch_observation_bundle(current,device))
        torch_bundle["_noise_components"]=components
        torch_bundle["_noise_base_parameter_count"]=int(obs_bundle.get("noise_base_parameter_count",len(HB_PARAM_NAMES)))
        torch_bundle["noise_component_log_weight"]=torch.as_tensor(
            np.asarray(obs_bundle["noise_component_log_weight"]),dtype=torch.float64,device=device)
        if "noise_component_log_null" in obs_bundle:
            torch_bundle["noise_component_log_null"]=torch.as_tensor(
                np.asarray(obs_bundle["noise_component_log_null"]),dtype=torch.float64,device=device)
        if "noise_no_input_information" in obs_bundle:
            torch_bundle["noise_no_input_information"]=torch.as_tensor(
                np.asarray(obs_bundle["noise_no_input_information"]),dtype=torch.bool,device=device)
    return torch_bundle


def _slice_torch_bundle_rows(torch_bundle, cols):
    """Column/row-restrict one observation bundle to whole-run trace positions.

    ``average`` keeps the global group axis and is restricted only along its
    trace columns, so group indices in ``run_index`` keep their global meaning.
    """
    n_row = torch_bundle["bf_single"].shape[0]
    colt = torch.as_tensor(np.asarray(cols), dtype=torch.long, device=torch_bundle["bf_single"].device)
    out = {}
    for key, value in torch_bundle.items():
        if key == "_noise_components":
            out[key]=[_slice_torch_bundle_rows(component,cols) for component in value]
        elif key == "average":
            out[key] = value.index_select(1, colt)
        elif key == "period":
            out[key] = value
        elif torch.is_tensor(value) and value.ndim >= 1 and value.shape[0] == n_row:
            out[key] = value.index_select(0, colt)
        else:
            out[key] = value
    return out


def _slice_streaming_case_constants(constants, cols, groups, wave_maps, pair_map=None):
    """Row-restrict per-trace supervision constants for one whole-run chunk.

    Global weights are not renormalized: chunk partial sums add to the same
    total as the unchunked objective.  ``valid_group`` is masked to the groups
    present in the chunk, while the group-loss denominator is supplied by the
    caller as a global override, so the chunked decomposition is exact.
    """
    out = dict(constants)
    base = constants["weight"]
    colt = torch.as_tensor(np.asarray(cols), dtype=torch.long, device=base.device)
    n_row = constants["weight"].shape[0]
    for key in ("target_mass", "reference", "weight", "state_weight", "native_train_mask",
                "bg_weight", "bg_target_mass", "bg_reference"):
        if key in out and torch.is_tensor(out[key]) and out[key].ndim >= 1 and out[key].shape[0] == n_row:
            out[key] = out[key].index_select(0, colt)
    if "generation_payload" in constants:
        out["generation_payload"] = _slice_generation_payload(constants["generation_payload"], cols, groups)
    if "reference_group_average" in out:
        out["reference_group_average"] = out["reference_group_average"].index_select(1, colt)
    if "valid_group" in out:
        group_mask = torch.zeros_like(out["valid_group"])
        if len(groups):
            group_mask[torch.as_tensor(np.asarray(groups), dtype=torch.long, device=base.device)] = True
        out["valid_group"] = out["valid_group"] & group_mask
    if "equivalence_pair_index" in constants:
        if pair_map is None:
            pair_map=_slice_equivalence_pair_map(_to_numpy(constants["equivalence_pair_index"]),cols)
        sel,local=pair_map
        selt=torch.as_tensor(sel,dtype=torch.long,device=base.device)
        out["equivalence_pair_index"]=torch.as_tensor(local,dtype=torch.long,device=base.device)
        out["equivalence_pair_weight"]=constants["equivalence_pair_weight"].index_select(0,selt)
        if "equivalence_pair_reference_variance" in constants:
            out["equivalence_pair_reference_variance"]=constants["equivalence_pair_reference_variance"].index_select(0,selt)
    for side in ("fg", "bg"):
        key = side + "_wave_row_index"
        if key in constants:
            sel, local = wave_maps[side]
            selt = torch.as_tensor(np.asarray(sel), dtype=torch.long, device=base.device)
            out[key] = torch.as_tensor(np.asarray(local), dtype=torch.long, device=base.device)
            out[side + "_wave_loglik"] = constants[side + "_wave_loglik"].index_select(0, selt)
            out[side + "_wave_weight"] = constants[side + "_wave_weight"].index_select(0, selt)
    return out


def _slice_streaming_view_constants(view_constants, cols):
    out = dict(view_constants)
    base = view_constants["fg_weight"]
    colt = torch.as_tensor(np.asarray(cols), dtype=torch.long, device=base.device)
    for key in ("fg_weight", "target_mass", "reference", "bg_weight", "bg_target_mass",
                "bg_reference", "state_weight", "state_target", "uniform_weight"):
        if key in out and torch.is_tensor(out[key]) and out[key].ndim >= 1 and out[key].shape[0] == base.shape[0]:
            out[key] = out[key].index_select(0, colt)
    return out


def _move_torch_tree(obj, device):
    if torch.is_tensor(obj):
        return obj.to(device)
    if isinstance(obj, dict):
        return {key: _move_torch_tree(value, device) for key, value in obj.items()}
    if isinstance(obj, list):
        return [_move_torch_tree(value, device) for value in obj]
    if isinstance(obj, tuple):
        return tuple(_move_torch_tree(value, device) for value in obj)
    return obj


def _same_source_js_divergence(q_a, q_b):
    """Row-wise symmetric Jensen-Shannon divergence with full gradients.

    ``q_a`` and ``q_b`` are probability rows over the shared period grid.
    ``m = (q_a + q_b) / 2`` is formed differentiably; both endpoints and the
    mixture participate in the autograd graph.
    """
    tiny = torch.finfo(q_a.dtype).tiny
    log_a = torch.log(q_a.clamp_min(tiny))
    log_b = torch.log(q_b.clamp_min(tiny))
    log_m = torch.log((0.5 * (q_a + q_b)).clamp_min(tiny))
    return 0.5 * torch.sum(q_a * (log_a - log_m), dim=-1) + \
        0.5 * torch.sum(q_b * (log_b - log_m), dim=-1)


def _build_component_chunks(run_index, groups_avail, pair_index, rows_per_chunk, n_group_total):
    """Pack whole pair-connected run components into chunks, never splitting one."""
    run_index = np.asarray(run_index, dtype=np.int64)
    groups_avail = np.asarray(groups_avail, dtype=np.int64)
    pair_index = np.asarray(pair_index, dtype=np.int64)
    if pair_index.shape[0] == 0:
        return _build_stream_run_chunks(run_index, groups_avail, rows_per_chunk, n_group_total)
    n_group_total = int(n_group_total)
    parent = np.arange(n_group_total, dtype=np.int64)

    def find(node):
        node = int(node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = int(parent[node])
        return node

    available = np.zeros(n_group_total, dtype=bool)
    available[groups_avail] = True
    for left, right in pair_index:
        group_left = int(run_index[int(left)])
        group_right = int(run_index[int(right)])
        if group_left == group_right or not available[group_left] or not available[group_right]:
            continue
        root_left = find(group_left)
        root_right = find(group_right)
        if root_left != root_right:
            parent[max(root_left, root_right)] = min(root_left, root_right)

    members = {}
    for group in groups_avail:
        members.setdefault(find(group), []).append(int(group))
    components = [
        np.asarray(members[root], dtype=np.int64)
        for root in sorted(members, key=lambda root: min(members[root]))
    ]
    run_sizes = np.bincount(run_index, minlength=n_group_total)
    rows_per_chunk = max(int(rows_per_chunk), 1)
    chunks = []
    current = []
    current_rows = 0
    for component in components:
        size = int(run_sizes[component].sum())
        if current and current_rows + size > rows_per_chunk:
            chunks.append(current)
            current = []
            current_rows = 0
        current.append(component)
        current_rows += size
        if size >= rows_per_chunk:
            chunks.append(current)
            current = []
            current_rows = 0
    if current:
        chunks.append(current)
    built = []
    for chunk_components in chunks:
        groups = np.concatenate(chunk_components).astype(np.int64)
        cols = np.flatnonzero(np.isin(run_index, groups))
        built.append({
            "groups": groups,
            "cols": cols,
            "component_count": int(len(chunk_components)),
            "component_run_counts": [int(len(component)) for component in chunk_components],
        })
    return built


def _slice_equivalence_pair_map(pair_index, cols):
    pair_index=np.asarray(pair_index,dtype=int)
    cols=np.asarray(cols,dtype=int)
    if len(pair_index)==0 or len(cols)==0:
        return np.empty(0,dtype=int),np.empty((0,2),dtype=int)
    local=np.searchsorted(cols,pair_index)
    safe=np.minimum(local,len(cols)-1)
    keep=np.all((local<len(cols))&(cols[safe]==pair_index),axis=1)
    selected=np.flatnonzero(keep)
    return selected,local[selected]


def _source_equivalence_case(asset,case,row_is_train,device):
    if asset is None:
        return {"index":np.empty((0,2),dtype=int),"weight":np.empty(0),"metadata":{}}
    pair_index=np.asarray(asset["pair_index"],dtype=int)
    case_row=pd.Index(np.asarray(asset["case_index"],dtype=int)).get_loc(int(case))
    train=np.asarray(asset["training_pair_mask"][case_row],dtype=bool)
    query=np.asarray(asset["query_pair_mask"][case_row],dtype=bool)
    both=np.all(np.asarray(row_is_train,dtype=bool)[pair_index],axis=1)
    if np.any(train&query) or np.any(train&(~both)):
        raise ValueError("source-equivalence training pairs include query or nontraining records")
    source=np.asarray(asset["reference_source_id"]).astype(str)
    unit=np.asarray(asset["independent_unit"]).astype(str)
    source_code=pd.factorize(pd.MultiIndex.from_arrays([unit,source]),sort=True)[0]
    info=_supervision_weights(train,np.zeros(len(train)),np.ones(len(train),dtype=bool),source_code,unit)
    selected=np.flatnonzero(train)
    metadata={"pair_count":int(len(selected)),"source_count":int(info["independent_source_count"]),
              "unit_count":int(info["effective_training_units"]),"weight_sum":float(info["weight"].sum())}
    return {"index":pair_index[selected],"weight":np.asarray(info["weight"])[selected],"metadata":metadata}


def _build_stream_run_chunks(run_index, groups_avail, rows_per_chunk, n_group_total, pair_index=None):
    """Pack whole inference runs, keeping optional nuisance-pair components intact."""
    if pair_index is not None and len(pair_index):
        return _build_component_chunks(run_index,groups_avail,pair_index,rows_per_chunk,n_group_total)
    run_sizes = np.bincount(np.asarray(run_index, dtype=int), minlength=int(n_group_total))
    rows_per_chunk = max(int(rows_per_chunk), 1)
    chunks = []
    current = []
    current_rows = 0
    for grp in groups_avail:
        size = int(run_sizes[int(grp)])
        if size == 0:
            continue
        if current and current_rows + size > rows_per_chunk:
            chunks.append(current)
            current = []
            current_rows = 0
        current.append(int(grp))
        current_rows += size
        if size >= rows_per_chunk:
            chunks.append(current)
            current = []
            current_rows = 0
    if current:
        chunks.append(current)
    built = []
    for groups in chunks:
        cols = np.flatnonzero(np.isin(np.asarray(run_index, dtype=int), groups))
        built.append({"groups": np.asarray(groups, dtype=int), "cols": cols})
    return built


def _split_concatenated(values, lengths):
    output = []
    start = 0
    for length in lengths:
        output.append(values[start:start + length])
        start += length
    return output


def _multiview_supervision_weights(view_entries, case, reference_key, mask_key):
    references = []
    masks = []
    sources = []
    units = []
    lengths = []
    for view in view_entries:
        references.append(np.asarray(view[reference_key], dtype=float))
        masks.append(np.asarray(view[mask_key][case], dtype=bool))
        sources.append(np.asarray(view["source_id"]).astype(str))
        units.append(np.asarray(view["independent_unit"]).astype(str))
        lengths.append(len(view["source_id"]))
    reference = np.concatenate(references)
    mask = np.concatenate(masks)
    source_id = np.concatenate(sources)
    unit_id = np.concatenate(units)
    info = _supervision_weights(np.ones(len(reference), dtype=bool), reference, mask, source_id, unit_id)
    weights = _split_concatenated(info["weight"], lengths)
    masks_split = _split_concatenated(info["train"], lengths)
    return weights, masks_split, info


def fit_respi_hb(obs_bundle, reference, qualified, training_run, independent_unit,
                 reference_source_id=None, case_indices=None, maxiter=900, device="cpu",
                 ablation_mode="full", background_reference=None, background_allowed=None, training_views=None,
                 training_source_mask=None,
                 initial_parameters=None, lambda_crps=1., lambda_mean=1., lambda_bg=1., lambda_state=1.,
                 lambda_state_native=0.2, lambda_uniform=1., prior_scale=0.1, spline_prior_scale=0.1, record_chunk=128,
                 source_filter_case_loglik=None, waveform_supervision_case=None,
                 streaming=False, stream_rows_per_chunk=1024, streaming_validation_probes=False,
                 phase_reference_case=None, phase_statistics=None,
                 source_equivalence_pairs=None, lambda_source_equivalence=1., source_conditional_law="gibbs", source_filter_policy="legacy_single", posterior_source_training=False,joint_source_cohort=False,background_reference_source_id=None,source_equivalence_kind="reference_mean",
                 background_phase_reference_case=None,background_phase_bins=None,source_filter_case_delta=None,
                 observation_law="legacy",cohort_inference="loopy",generation_case=None,lambda_generation=1.,joint_source_encoder_case=None,reference_wave_population="likelihood_average",joint_wave_density_case=None):
    """Fit fold-legal source posteriors on the supplied exclusion cases."""
    if reference_wave_population not in {"likelihood_average","gaussian_marginal_mle"}:
        raise ValueError("unknown source-wave population reference model")
    start_clock = time.perf_counter()
    observation_law=str(observation_law)
    cohort_inference=str(cohort_inference)
    if cohort_inference not in HB_COHORT_INFERENCES:
        raise ValueError("unknown cohort inference: "+cohort_inference)
    if cohort_inference=="exact_local_scale":
        if background_phase_reference_case is not None:
            raise ValueError("exact_local_scale does not contain the separate shared-BG-phase model")
        joint_source_cohort=True
    if observation_law not in HB_OBSERVATION_LAWS:
        raise ValueError("unknown observation law: "+observation_law)
    generation_active = observation_law in HB_GENERATOR_LAWS
    state_conditioned = observation_law == "state_conditioned_generator"
    joint_source_training=joint_source_encoder_case is not None
    joint_wave_density_training=joint_wave_density_case is not None
    joint_parameter_training=joint_source_training or joint_wave_density_training
    if joint_wave_density_training and (joint_source_training or not generation_active or float(lambda_generation)!=0.):
        raise ValueError("joint wave density requires its normalized recognition-only source graph")
    if joint_source_training and (not generation_active or float(lambda_generation)!=0. or streaming):
        raise ValueError("joint source-clock prototype uses recognition-only whole-cohort fitting; no subset or streaming fallback")
    if generation_active:
        if cohort_inference != "exact_local_scale" or source_conditional_law != "reference_transport" or ablation_mode != "full":
            raise ValueError("reference_supervised_generator requires full/exact_local_scale/reference_transport")
        if not isinstance(generation_case, dict):
            raise ValueError("reference_supervised_generator requires generation_case keyed by actual case_index")
        if not np.isfinite(lambda_generation) or lambda_generation < 0.:
            raise ValueError("lambda_generation must be finite and nonnegative")
    elif generation_case is not None:
        raise ValueError("generation_case is only valid for reference_supervised_generator")
    if observation_law in HB_OWN_MEASUREMENT_LAWS:
        posterior_source_training=True
    if background_phase_reference_case is not None:
        joint_source_cohort=True
        if background_phase_bins is not None:
            for key in ("trace_id","period","time","mask","tau_selected","count"):
                if key in background_phase_bins and not np.array_equal(np.asarray(background_phase_bins[key]),np.asarray(obs_bundle[key])):
                    raise ValueError("background phase geometry does not match current No input: "+key)
            obs_bundle=dict(obs_bundle)
            obs_bundle.update({key:background_phase_bins[key] for key in ("single_background_phase_bins","conditional_background_phase_bins")})
        else:
            obs_bundle=_background_phase_augmented_bundle(obs_bundle)
    if joint_source_cohort:
        posterior_source_training=True
        if source_conditional_law=="gibbs":
            source_conditional_law="normalized"
    device = torch.device(device if device == "cpu" or torch.cuda.is_available() else "cpu")
    period = np.asarray(obs_bundle["period"], dtype=float)
    period_scale = float(np.asarray(obs_bundle.get("period_scale", np.sqrt(period[0] * period[-1]))))
    trace_id = np.asarray(obs_bundle["trace_id"]).astype(str)
    run_names = np.asarray(obs_bundle["run_names"]).astype(str)
    run_index = np.asarray(obs_bundle["run_index"], dtype=int)
    membership = np.asarray(obs_bundle["membership"], dtype=float)
    reference = np.asarray(reference, dtype=float)
    qualified = np.asarray(qualified, dtype=bool)
    training_run = np.asarray(training_run, dtype=bool)
    independent_unit = np.asarray(independent_unit).astype(str)
    reference_source_id = trace_id.copy() if reference_source_id is None else np.asarray(reference_source_id).astype(str)
    background_source_id=(reference_source_id if background_reference_source_id is None else np.asarray(background_reference_source_id).astype(str))
    background_priors_saved=[]
    selected = np.arange(len(training_run)) if case_indices is None else np.asarray(case_indices, dtype=int)

    torch_device = torch.device("cpu") if streaming else device
    torch_bundle = _torch_observation_bundle(obs_bundle, torch_device)
    torch_bundle["observation_law"]=observation_law
    training_views = [] if training_views is None or posterior_source_training else list(training_views)
    if posterior_source_training:
        lambda_state_native=0.
        lambda_state=0.
        lambda_uniform=0.
    auxiliary_torch_bundles = [_torch_observation_bundle(view["obs_bundle"], torch_device) for view in training_views]
    for auxiliary in auxiliary_torch_bundles:
        auxiliary["observation_law"]=observation_law

    base_source_allowed = training_run[:, run_index]
    if training_source_mask is not None:
        training_source_mask = np.asarray(training_source_mask, dtype=bool)
        if training_source_mask.shape != base_source_allowed.shape:
            raise ValueError("training_source_mask shape does not match training_run mapped to traces")
        base_source_allowed = base_source_allowed & training_source_mask
    native_fg_allowed = base_source_allowed & qualified[None]
    if background_allowed is None:
        native_bg_allowed = np.zeros_like(native_fg_allowed, dtype=bool)
        native_bg_reference = np.full_like(reference, np.nan, dtype=float)
    else:
        native_bg_allowed = np.asarray(background_allowed, dtype=bool)
        native_bg_reference = np.asarray(background_reference, dtype=float)
    native_view = {
        "name": "native",
        "source_id": reference_source_id,
        "independent_unit": independent_unit,
        "reference": reference,
        "state_reference": np.zeros_like(reference, dtype=float),
        "fg_allowed": native_fg_allowed,
        "background_reference": native_bg_reference,
        "background_allowed": native_bg_allowed,
        "state_allowed": native_fg_allowed,
        "uniform_allowed": np.zeros_like(native_fg_allowed, dtype=bool),
    }
    view_entries = [native_view] + training_views

    period_t = torch_bundle["period"]
    scale_t = torch.as_tensor(period_scale, dtype=torch.float64, device=torch_device)
    noise_active="noise_component_count" in obs_bundle
    source_filter_active = source_filter_case_loglik is not None
    phase_active = phase_reference_case is not None
    source_filter_values = np.asarray(source_filter_case_loglik) if source_filter_active else None
    source_filter_delta_values = None
    if source_filter_active:
        ndim = 4 if noise_active else 3
        if (source_filter_values.ndim != ndim
                or source_filter_values.shape[-2:] != (len(trace_id), len(period))
                or source_filter_values.shape[0] <= int(np.max(selected))):
            raise ValueError("source-filter fields must cover actual cases and current records/periods")
        if noise_active and source_filter_values.shape[1] != int(obs_bundle["noise_component_count"]):
            raise ValueError("source-filter fields must have one channel for every noise tau")
    if source_filter_case_delta is not None:
        source_filter_delta_values = np.asarray(source_filter_case_delta, dtype=float)
        tail = (int(obs_bundle["noise_component_count"]), 2, 2) if noise_active else (2, 2)
        if (not source_filter_active or source_filter_delta_values.shape[1:] != tail
                or source_filter_delta_values.shape[0] <= int(np.max(selected))):
            raise ValueError("source-filter deltas must cover actual cases with a 2x2 operator per noise tau")
    if phase_active:
        phase_statistics = _prepare_phase_statistics(obs_bundle, phase_statistics)
    theta0 = initial_hb_theta()
    if source_filter_active:
        theta0 = np.zeros(len(HB_SOURCE_FILTER_PARAM_NAMES), dtype=float)
        theta0[27] = -4.
        theta0[30] = -8.
        theta0[31] = -8.
    if phase_active:
        theta0 = np.concatenate([theta0, np.zeros(len(HB_PHASE_PARAM_NAMES) - len(theta0))])
    auxiliary_phase_statistics = []
    if phase_active:
        auxiliary_phase_statistics = [_prepare_phase_statistics(view["obs_bundle"], view.get("phase_statistics"))
                                      for view in training_views]
    base_param_names=HB_PHASE_PARAM_NAMES if phase_active else (HB_SOURCE_FILTER_PARAM_NAMES if source_filter_active else HB_PARAM_NAMES)
    if observation_law in HB_OWN_MEASUREMENT_LAWS:
        names = ((HB_STATE_GENERATOR_PARAM_NAMES if state_conditioned else HB_GENERATOR_PARAM_NAMES) if generation_active else
                 (HB_RELATIONAL_PARAM_NAMES if observation_law == "relational_source_roles" else HB_OWN_MEASUREMENT_PARAM_NAMES))
        base_param_names=names[:len(base_param_names)]
        theta0=np.zeros_like(theta0);theta0[27]=-4.
    fitted_param_names=np.concatenate([base_param_names,np.asarray([
        f"noise_mixture_logit_{i}" for i in range(int(obs_bundle["noise_component_count"]))])]) if noise_active else base_param_names
    if noise_active:
        theta0=np.concatenate([theta0,np.zeros(int(obs_bundle["noise_component_count"]))])
        torch_bundle["_noise_base_parameter_count"]=len(base_param_names)
    phase_references_saved=[phase_reference_case[int(c)] for c in selected] if phase_active else []
    phase_channel_batch={}
    auxiliary_phase_channel_batches=[]
    if phase_active:
        stacked_reference=_stack_phase_references(phase_references_saved)
        phase_channel_batch=_typed_phase_batches(phase_statistics,stacked_reference)
        auxiliary_phase_channel_batches=[_typed_phase_batches(st,stacked_reference) for st in auxiliary_phase_statistics]
    outputs = {
        "param_theta": [], "initial_param_theta": [], "posterior": [], "estimate": [], "source_period": [], "group_mean": [],
        "deviation": [], "cohort_regime_prob": [], "cell_m0_prob": [], "cell_m1_prob": [], "cell_m2_prob": [], "cell_obs_loglik": [],
        "success": [], "optimizer_message": [], "optimization_iterations": [], "optimization_nfev": [],
        "objective_value": [], "gradient_norm": [], "fit_wall_time_s": [],
        "score_loss": [], "nll_sum": [], "crps_sum": [], "group_loss": [], "prior_loss": [],
        "reference_row_count": [], "independent_source_count": [], "effective_training_units": [],
        "training_group_count": [], "reference_log_dof": [], "background_reference_row_count": [],
        "posterior_score_loss": [], "prepool_score_loss": [], "bg_loss": [], "bg_nll_sum": [],
        "prepool_row_sum_error": [], "prepool_temperature_error": [], "fit_metadata_json": [],
        "log_prior_mu_base": [], "log_prior_sigma_base": [], "base_stats_json": [],
        "log_source_reference_potential": [], "source_reference_potential_stats_json": [],
    }

    if cohort_inference=="exact_local_scale":
        outputs.update({key:[] for key in HB_CELL_SCALE_DIAGNOSTICS})
    if joint_source_training:
        outputs.update(joint_source_encoder_coefficient=[],joint_source_encoder_initial_coefficient=[])
    if joint_wave_density_training:
        outputs.update(joint_wave_density_parameter=[],joint_wave_density_initial_parameter=[])
    generation_geometry = generation_payload_geometry(obs_bundle) if generation_active else None
    if generation_active:
        outputs.update(generation_loss=[], generation_elbo_group=[], generation_metadata_json=[])
    for phase_lane,case in enumerate(selected):
        case_clock = time.perf_counter()
        case_source_filter = source_filter_values[case] if source_filter_active else None
        case_phase = _typed_phase_lane(phase_channel_batch, phase_lane) if phase_active else None
        case_torch_bundle = _with_typed_observation_channels(
            torch_bundle, case_source_filter, case_phase, len(base_param_names), source_filter_policy)
        case_auxiliary_torch_bundles = auxiliary_torch_bundles
        if phase_active:
            case_auxiliary_torch_bundles = [
                _with_typed_observation_channels(base, None, _typed_phase_lane(channels, phase_lane),
                                                 len(base_param_names), source_filter_policy)
                for base, channels in zip(auxiliary_torch_bundles, auxiliary_phase_channel_batches)]
        constants = _case_constants(case, training_run, run_index, membership, reference, qualified,
                                    reference_source_id, independent_unit,
                                    np.asarray(obs_bundle["effective_dof"], dtype=float), period, torch_device,
                                    training_source_cells=base_source_allowed[case])
        native_base_train = np.asarray(constants["metadata"]["train"], dtype=bool)
        native_base_weight = np.asarray(constants["metadata"]["weight"], dtype=float)
        reference_base = reference_population_base(period, reference, native_base_train, reference_source_id,
                                                   independent_unit, membership, native_base_weight)
        reference_potential = reference_source_potential(period, reference, native_base_train, reference_source_id,
                                                         independent_unit, native_base_weight)
        pair_case=_source_equivalence_case(source_equivalence_pairs,int(case),base_source_allowed[case],torch_device)
        if len(pair_case["index"]):
            constants["equivalence_pair_index"]=torch.as_tensor(pair_case["index"],dtype=torch.long,device=torch_device)
            constants["equivalence_pair_weight"]=torch.as_tensor(pair_case["weight"],dtype=torch.float64,device=torch_device)
            constants["metadata"]["effective_training_units"]=max(int(constants["metadata"]["effective_training_units"]),pair_case["metadata"]["unit_count"])
        constants["metadata"]["source_equivalence"]=pair_case["metadata"]
        constants["posterior_source_training"]=bool(posterior_source_training)
        if generation_active:
            if int(case) not in generation_case:
                raise ValueError("generation_case lacks actual case_index " + str(int(case)))
            constants["generation_payload"] = _prepare_generation_case_payload(
                generation_case[int(case)], obs_bundle, int(case), torch_device,
                training_source_mask=base_source_allowed[case], training_run=training_run[case],
                geometry=generation_geometry)
            if state_conditioned and "source_context" not in constants["generation_payload"]:
                raise ValueError("state_conditioned_generator requires source_context[N,3] in every actual case payload")
            constants["metadata"]["generation"] = constants["generation_payload"]["metadata"]
        if observation_law in HB_OWN_MEASUREMENT_LAWS:
            constants["metadata"]["observation_law"]=observation_law
            constants["metadata"]["temperature_scope"]="own_measurement_BF_only; cohort_temperature_one"
            constants["metadata"]["source_presence_label_policy"]="none; qualification only selects source references"
        constants["source_conditional_law"]=str(source_conditional_law)
        constants["cohort_inference"]=cohort_inference
        if cohort_inference=="exact_local_scale":
            constants["metadata"]["cohort_inference"]=cohort_inference
            constants["metadata"]["scale_latent_scope"]="cell_local_scale_mixture"
            constants["metadata"]["sigma_summary_semantics"]="mean_cell_scale_responsibilities; not shared cohort sigma posterior"
        constants["reference_base"] = reference_base
        constants["reference_source_potential"] = reference_potential

        fg_weights, fg_masks, fg_global_info = _multiview_supervision_weights(view_entries, case, "reference", "fg_allowed")
        bg_weights, bg_masks, bg_global_info = _multiview_supervision_weights(view_entries, case, "background_reference", "background_allowed")
        state_weights, state_masks, state_global_info = _multiview_supervision_weights(view_entries, case, "state_reference", "state_allowed")
        uniform_weights, uniform_masks, uniform_global_info = _multiview_supervision_weights(view_entries, case, "state_reference", "uniform_allowed")

        constants["membership"] = torch.as_tensor(membership, dtype=torch.float64, device=torch_device)
        constants["native_train_mask"] = torch.as_tensor(np.asarray(constants["metadata"]["train"], dtype=bool), dtype=torch.bool, device=torch_device)
        constants["weight"] = _as_float_tensor(fg_weights[0], device=torch_device)
        constants["state_weight"] = _as_float_tensor(state_weights[0], device=torch_device)
        constants["metadata"]["weight"] = np.asarray(fg_weights[0], dtype=float)
        constants["metadata"]["train"] = np.asarray(fg_masks[0], dtype=bool)
        constants["metadata"]["foreground_reference_row_count_all_views"] = fg_global_info["reference_row_count"]
        constants["metadata"]["state_reference_row_count_all_views"] = state_global_info["reference_row_count"]
        constants["metadata"]["foreground_independent_source_count_all_views"] = fg_global_info["independent_source_count"]
        constants["metadata"]["state_independent_source_count_all_views"] = state_global_info["independent_source_count"]

        if background_reference is not None and background_allowed is not None:
            constants["bg_weight"] = _as_float_tensor(bg_weights[0], device=torch_device)
            constants["bg_target_mass"] = torch.as_tensor(target_period_mass(period, background_reference), dtype=torch.float64, device=torch_device)
            constants["bg_reference"] = torch.as_tensor(np.where(np.isfinite(background_reference), background_reference, period[0]), dtype=torch.float64, device=torch_device)
            constants["metadata"]["background_reference_row_count"] = int(bg_masks[0].sum())
            constants["metadata"]["background_reference_row_count_all_views"] = bg_global_info["reference_row_count"]
            constants["metadata"]["background_independent_source_count_all_views"] = bg_global_info["independent_source_count"]
        if waveform_supervision_case is not None:
            wave_case = waveform_supervision_case.get(int(case), {}) if isinstance(waveform_supervision_case, dict) else waveform_supervision_case[int(case)]
            for side in ["fg", "bg"]:
                item = wave_case.get(side) if isinstance(wave_case, dict) else None
                if item is not None and len(item.get("row_index", [])) > 0:
                    constants[side + "_wave_row_index"] = torch.as_tensor(np.asarray(item["row_index"], dtype=int), dtype=torch.long, device=torch_device)
                    constants[side + "_wave_loglik"] = torch.as_tensor(np.asarray(item["loglik"], dtype=float), dtype=torch.float64, device=torch_device)
                    constants[side + "_wave_weight"] = torch.as_tensor(np.asarray(item["weight"], dtype=float), dtype=torch.float64, device=torch_device)
                    constants[side + "_wave_reference_kind"] = str(item.get("reference_kind","posterior_distribution"))
                    constants["metadata"][side + "_waveform_reference_kind"] = constants[side + "_wave_reference_kind"]
                    constants["metadata"][side + "_waveform_reference_row_count"] = int(len(item["row_index"]))
                    constants["metadata"][side + "_waveform_independent_source_count"] = int(len(np.unique(np.asarray(item["source_id"]).astype(str))))
                    if "independent_unit" in item:
                        wave_units = int(len(np.unique(np.asarray(item["independent_unit"]).astype(str))))
                        constants["metadata"]["effective_training_units"] = max(
                            int(constants["metadata"]["effective_training_units"]), wave_units)
        if joint_source_cohort:
            bg_train=np.asarray(native_bg_allowed[case],dtype=bool)&base_source_allowed[case]
            bg_info=_supervision_weights(bg_train,native_bg_reference,np.isfinite(native_bg_reference),background_source_id,independent_unit)
            bg_base=reference_population_base(period,native_bg_reference,bg_info["train"],background_source_id,independent_unit,membership,bg_info["weight"])
            bg_rho=reference_source_potential(period,native_bg_reference,bg_info["train"],background_source_id,independent_unit,bg_info["weight"])
            if waveform_supervision_case is not None:
                for side,base,rho in (("fg",reference_base,reference_potential),("bg",bg_base,bg_rho)):
                    if not base["base_stats"]["active"]:
                        if reference_wave_population=="gaussian_marginal_mle":
                            mass,population_stats=fit_wave_reference_population_marginal(period,wave_case.get(side),maxiter=maxiter)
                        else:
                            mass=_wave_reference_population(wave_case.get(side))
                            population_stats={"active":mass is not None,"reference_kind":"uncertain_source_waveform_distribution"}
                        constants["metadata"].setdefault("wave_reference_population",{})[side]=population_stats
                        if mass is not None:
                            base["log_prior_mu_base"]=mass.copy()
                            base["base_stats"]=dict(population_stats)
                            rho["log_source_reference_potential"]=mass.copy()
                            rho["source_reference_potential_stats"]=dict(population_stats)
            bg_params={"log_prior_mu_base":bg_base["log_prior_mu_base"],"log_prior_sigma_base":bg_base["log_prior_sigma_base"],
                       "log_source_reference_potential":bg_rho["log_source_reference_potential"]}
            if background_phase_reference_case is not None:
                phase_reference=background_phase_reference_case[int(case)]
                if "trace_id" in phase_reference and not np.array_equal(np.asarray(phase_reference["trace_id"]).astype(str),trace_id):
                    raise ValueError("background phase reference source order differs from No input")
                if "training_run" in phase_reference and not np.array_equal(np.asarray(phase_reference["training_run"],dtype=bool),training_run[case]):
                    raise ValueError("background phase reference was calibrated under a different exclusion case")
                bg_params.update({"phase_log_prior":phase_reference["phase_log_prior"],"phase_kernel":phase_reference["phase_kernel"]})
                constants["metadata"]["background_phase_reference"]=phase_reference.get("metadata_json","provided_fold_legal_population")
            background_priors_saved.append(bg_params)
            constants["joint_source_cohort"]=True
            constants["background_params"]=bg_params
            bg_wave_sources=(len(np.unique(np.asarray(wave_case["bg"]["source_id"]).astype(str)))
                             if waveform_supervision_case is not None and wave_case.get("bg") is not None else 0)
            constants["metadata"]["background_prior_reference_sources"]=max(int(bg_info["independent_source_count"]),bg_wave_sources)
        if source_conditional_law=="reference_transport":
            reference_potential.update(reference_transport_period_kernel(period,reference_potential["log_source_reference_potential"]))
            if joint_source_cohort:
                bg_params["source_conditional_law"]="reference_transport"
                bg_params.update(reference_transport_period_kernel(period,bg_params["log_source_reference_potential"]))
        constants["source_equivalence_kind"]=str(source_equivalence_kind)
        if len(pair_case["index"]) and source_equivalence_kind=="reference_mean":
            ref_variance=np.full(len(reference),float(np.var(period)),dtype=float)
            exact=base_source_allowed[case]&qualified&np.isfinite(reference)
            ref_variance[exact]=0.
            if waveform_supervision_case is not None and wave_case.get("fg") is not None:
                item=wave_case["fg"];rows=np.asarray(item["row_index"],dtype=int)
                probability=np.exp(np.asarray(item["loglik"],dtype=float));probability/=probability.sum(1,keepdims=True)
                center=probability@period
                variance=np.sum(probability*(period[None,:]-center[:,None])**2,axis=1)
                replace_rows=~exact[rows];ref_variance[rows[replace_rows]]=variance[replace_rows]
            pair_variance=.5*np.sum(ref_variance[pair_case["index"]],axis=1)
            resolution_variance=float(np.mean(np.diff(period)**2)/12.)
            pair_variance=np.maximum(pair_variance,resolution_variance)
            constants["equivalence_pair_reference_variance"]=torch.as_tensor(pair_variance,dtype=torch.float64,device=torch_device)
            constants["metadata"]["source_equivalence_reference_variance_median"]=float(np.median(pair_variance))
        constants["target_mass"] = torch.as_tensor(target_period_mass(period, reference),
                                                   dtype=torch.float64, device=torch_device)
        constants["reference"] = torch.as_tensor(np.where(np.isfinite(reference), reference, period[0]),
                                                 dtype=torch.float64, device=torch_device)

        auxiliary_cases = []
        for view_index, view in enumerate(training_views):
            view_reference = np.asarray(view["reference"], dtype=float)
            view_bg_reference = np.asarray(view["background_reference"], dtype=float)
            view_run_index = np.asarray(view["obs_bundle"]["run_index"], dtype=int)
            view_effective_dof = np.asarray(view["obs_bundle"]["effective_dof"], dtype=float)
            view_geometry_rows = (training_run[case][view_run_index]
                                  & np.isfinite(view_effective_dof) & (view_effective_dof > 0.))
            view_reference_log_dof = float(np.mean(np.log(view_effective_dof[view_geometry_rows])))
            aux = {
                "reference_log_dof": view_reference_log_dof,
                "fg_weight": _as_float_tensor(fg_weights[view_index + 1], device=torch_device),
                "target_mass": torch.as_tensor(target_period_mass(period, view_reference), dtype=torch.float64, device=torch_device),
                "reference": torch.as_tensor(np.where(np.isfinite(view_reference), view_reference, period[0]), dtype=torch.float64, device=torch_device),
                "bg_weight": _as_float_tensor(bg_weights[view_index + 1], device=torch_device),
                "bg_target_mass": torch.as_tensor(target_period_mass(period, view_bg_reference), dtype=torch.float64, device=torch_device),
                "bg_reference": torch.as_tensor(np.where(np.isfinite(view_bg_reference), view_bg_reference, period[0]), dtype=torch.float64, device=torch_device),
                "state_weight": _as_float_tensor(state_weights[view_index + 1], device=torch_device),
                "state_target": torch.as_tensor(np.asarray(view["state_target_values"], dtype=int), dtype=torch.long, device=torch_device),
                "uniform_weight": _as_float_tensor(uniform_weights[view_index + 1], device=torch_device),
                "name": str(view["name"]),
                "fg_rows": int(fg_masks[view_index + 1].sum()),
                "bg_rows": int(bg_masks[view_index + 1].sum()),
                "state_rows": int(state_masks[view_index + 1].sum()),
                "uniform_rows": int(uniform_masks[view_index + 1].sum()),
                "reference_log_dof": view_reference_log_dof,
            }
            auxiliary_cases.append(aux)
        constants["metadata"]["auxiliary_view_summary"] = [
            {"name": aux["name"], "fg_rows": aux["fg_rows"], "bg_rows": aux["bg_rows"],
             "state_rows": aux["state_rows"], "uniform_rows": aux["uniform_rows"],
             "reference_log_dof": aux["reference_log_dof"]}
            for aux in auxiliary_cases
        ]

        n_group_total = int(membership.shape[0])
        global_valid_count = float(np.asarray(constants["valid_group"].cpu().numpy()).sum())

        def _attach_chunk_maps(chunk_list):
            mapped = []
            for chunk in chunk_list:
                cols = chunk["cols"]
                wave_maps = {}
                for side in ("fg", "bg"):
                    key = side + "_wave_row_index"
                    if key in constants:
                        rows_all = constants[key].detach().cpu().numpy()
                        sel = np.flatnonzero(np.isin(rows_all, cols))
                        local = np.searchsorted(cols, rows_all[sel])
                        wave_maps[side] = (sel, local)
                aux_cols = []
                for view in training_views:
                    view_run = np.asarray(view["obs_bundle"]["run_index"], dtype=int)
                    aux_cols.append(np.flatnonzero(np.isin(view_run, chunk["groups"])))
                item = dict(chunk)
                item["wave"] = wave_maps
                item["equivalence"]=_slice_equivalence_pair_map(pair_case["index"],cols)
                item["aux_cols"] = aux_cols
                mapped.append(item)
            return mapped

        def _evaluate_one_chunk(theta, chunk, include_prior, recover_cell_scales=True):
            cols = chunk["cols"]
            cb = _move_torch_tree(_slice_torch_bundle_rows(case_torch_bundle, cols), device)
            cc = _move_torch_tree(_slice_streaming_case_constants(constants, cols, chunk["groups"], chunk["wave"],chunk["equivalence"]), device)
            period_c = period_t.to(device)
            scale_c = scale_t.to(device)
            if joint_wave_density_training:
                from respi_conditional_source_density import joint_wave_density_constants
                cc=joint_wave_density_constants(density_spec,theta[clock_dimension:],cc,cols=cols)
                theta=theta[:clock_dimension]
            total_c, parts_c, observed_c, calibrated_c = _evaluate_hb_case(
                theta, cb, cc, period_c, scale_c, ablation_mode,
                float(lambda_crps), float(lambda_mean), float(prior_scale), float(spline_prior_scale),
                float(lambda_bg), float(lambda_state_native),
                group_valid_count_override=global_valid_count, include_prior=include_prior,
                lambda_source_equivalence=float(lambda_source_equivalence),lambda_generation=float(lambda_generation),recover_cell_scales=recover_cell_scales)
            auxiliary_parts = []
            for view_index, (view_torch, view_constants) in enumerate(zip(case_auxiliary_torch_bundles, auxiliary_cases)):
                acols = chunk["aux_cols"][view_index]
                if len(acols) == 0:
                    zero = torch.zeros((), dtype=torch.float64, device=device)
                    auxiliary_parts.append({key: zero for key in ("fg_loss", "bg_loss", "state_loss", "uniform_loss")})
                    continue
                vb = _move_torch_tree(_slice_torch_bundle_rows(view_torch, acols), device)
                vc = _move_torch_tree(_slice_streaming_view_constants(view_constants, acols), device)
                view_total, view_parts, _ = _evaluate_boundary_training_view(
                    theta, vb, vc, period_c, scale_c, ablation_mode,
                    float(lambda_crps), float(lambda_state), float(lambda_uniform))
                total_c = total_c + view_total
                auxiliary_parts.append(view_parts)
            return total_c, parts_c, observed_c, calibrated_c, auxiliary_parts

        def evaluate_composite_chunked(x):
            theta_value = np.asarray(x, dtype=float)
            total_value = 0.0
            grad_accum = np.zeros_like(theta_value)
            for chunk_index, chunk in enumerate(stream_train_chunks):
                theta = torch.as_tensor(theta_value.copy(), dtype=torch.float64, device=device).requires_grad_(True)
                with torch.enable_grad():
                    total_c, _, _, _, _ = _evaluate_one_chunk(theta, chunk, include_prior=(chunk_index == 0), recover_cell_scales=False)
                    grad_c = torch.autograd.grad(total_c, theta)[0]
                total_value += float(total_c.detach().cpu().numpy())
                grad_accum += grad_c.detach().cpu().numpy()
            return total_value, grad_accum

        def assemble_full_chunked(theta_fit):
            theta = torch.as_tensor(_to_numpy(theta_fit), dtype=torch.float64, device=device)
            stream_all_chunks = _attach_chunk_maps(_build_stream_run_chunks(
                run_index, np.arange(n_group_total), stream_rows_per_chunk, n_group_total,pair_index=pair_case["index"]))
            n_row_total = int(len(run_index))
            row_store = {"calibrated": {}, "observed": {}}
            group_store = {"calibrated": {}, "observed": {}}
            total_value = 0.0
            parts_sum = {}
            aux_parts_sum = {}
            with torch.no_grad():
                for chunk_index, chunk in enumerate(stream_all_chunks):
                    total_c, parts_c, observed_c, calibrated_c, aux_parts = _evaluate_one_chunk(
                        theta, chunk, include_prior=(chunk_index == 0))
                    total_value += float(total_c.detach().cpu().numpy())
                    for key, value in parts_c.items():
                        if key == "prior_loss" and chunk_index > 0:
                            continue
                        scalar = float(value.cpu().numpy())
                        if key in ("prepool_row_sum_error", "prepool_temperature_error"):
                            parts_sum[key] = max(parts_sum.get(key, 0.0), scalar)
                        else:
                            parts_sum[key] = parts_sum.get(key, 0.0) + scalar
                    for view_parts in aux_parts:
                        for key, value in view_parts.items():
                            aux_parts_sum[key] = aux_parts_sum.get(key, 0.0) + float(value.cpu().numpy())
                    cols = chunk["cols"]
                    for store_key, source in (("calibrated", calibrated_c), ("observed", observed_c)):
                        for key, value in source.items():
                            if not torch.is_tensor(value) or value.ndim == 0:
                                continue
                            arr = value.detach().cpu().numpy()
                            group_quantity=key in {"group_mean","calibrated_mean_target","cohort_regime_prob","cohort_mu_posterior","cohort_sigma_posterior","cohort_log_posterior","cohort_state_logprob","background_mu_posterior","background_sigma_posterior","background_phase_posterior","cohort_cell_scale_responsibility_mean","background_cell_scale_responsibility_mean","group_log_evidence","generation_elbo_group"}
                            if group_quantity and value.shape[0] == n_group_total:
                                group_store[store_key].setdefault(key, []).append((chunk["groups"], arr))
                            elif value.shape[0] == len(cols):
                                row_store[store_key].setdefault(key, []).append((cols, arr))
            calibrated_out = {}
            observed_out = {}
            for target, store in ((calibrated_out, row_store["calibrated"]), (observed_out, row_store["observed"])):
                for key, pieces in store.items():
                    first = pieces[0][1]
                    arr = np.zeros((n_row_total,) + first.shape[1:], dtype=first.dtype)
                    for cols_piece, value in pieces:
                        arr[cols_piece] = value
                    target[key] = torch.as_tensor(arr)
            for target, store in ((calibrated_out, group_store["calibrated"]), (observed_out, group_store["observed"])):
                for key, pieces in store.items():
                    first = pieces[0][1]
                    arr = first.copy()
                    for groups_piece, value in pieces:
                        arr[groups_piece] = value[groups_piece]
                    target[key] = torch.as_tensor(arr)
            parts_out = {key: torch.as_tensor(value, dtype=torch.float64) for key, value in parts_sum.items()}
            aux_out = [{key: torch.as_tensor(aux_parts_sum.get(key, 0.0), dtype=torch.float64)
                        for key in ("fg_loss", "bg_loss", "state_loss", "uniform_loss")}]
            total_out = torch.as_tensor(total_value, dtype=torch.float64)
            return total_out, parts_out, observed_out, calibrated_out, aux_out

        stream_train_chunks = []
        if streaming:
            stream_train_chunks = _attach_chunk_maps(_build_stream_run_chunks(
                run_index, np.flatnonzero(training_run[case]), stream_rows_per_chunk, n_group_total,pair_index=pair_case["index"]))

        if initial_parameters is not None and case in initial_parameters:
            theta_start = np.asarray(initial_parameters[case], dtype=float)
            if len(theta_start) < len(theta0):
                theta_start = np.pad(theta_start, (0, len(theta0) - len(theta_start)))
            if theta_start.shape != theta0.shape:
                raise ValueError("same-case initialization has an incompatible parameter layout")
            initialization_label = "same_case_parameter_inheritance_new_channels_zero"
        else:
            theta_start = theta0.copy()
            initialization_label = "deterministic_source_states_initialization_no_cross_case_warm_start"
        if source_conditional_law=="reference_transport":
            theta_start=theta_start.copy()
            theta_start[21:26]=0.
        if state_conditioned:
            # These indices were unused in the own43 source proposal. This is
            # a fresh conditional-recognition initialization, not a reinterpretation.
            theta_start = theta_start.copy()
            theta_start[HB_STATE_GENERATOR_A_INDEX] = 1. / np.sqrt(3.)
            theta_start[HB_STATE_GENERATOR_B_INDEX] = 0.
            theta_start[[29, 34, 35]] = 0.
            initialization_label += ";state_rank1_gate_unit_b_and_encoder_zero"
        outputs["initial_param_theta"].append(theta_start.copy())
        clock_dimension=len(theta_start);optimizer_start=theta_start.copy();source_geometry_t=None
        if joint_source_training:
            from respi_joint_generator import task_source_torch_score
            source_spec=joint_source_encoder_case[int(case)];source_geo=source_spec['score_geometry']
            source_geometry_t={key:torch.as_tensor(source_geo[key],dtype=torch.long if key=='table_code' else torch.float64,device=torch_device)
                for key in ('gram','harmonic_rhs','inverse','rank','table_value','table_derivative','table_code')}
            source_dof_t=torch.as_tensor(source_geo['observation_dof'],dtype=torch.float64,device=torch_device).clamp_min(1.).sqrt()
            source_precision=np.asarray(source_spec['precision'],float);source_rhs=np.asarray(source_spec['rhs'],float)
            source_cholesky=np.linalg.cholesky(source_precision)
            source_transform_t=torch.as_tensor(np.linalg.solve(source_cholesky.T,np.eye(len(source_rhs))),dtype=torch.float64,device=torch_device)
            source_precision_t=torch.as_tensor(source_precision,dtype=torch.float64,device=torch_device)
            source_rhs_t=torch.as_tensor(source_rhs,dtype=torch.float64,device=torch_device)
            source_initial=np.asarray(source_spec['initial_coefficient'],float)
            direction=source_cholesky.T@source_initial;direction/=np.linalg.norm(direction)
            optimizer_start=np.r_[theta_start,direction]
            def decode_source_direction(value):
                unit=value/torch.linalg.vector_norm(value).clamp_min(1e-300)
                v=source_transform_t@unit
                amplitude=(source_rhs_t@v)/(v@source_precision_t@v).clamp_min(1e-300)
                return amplitude*v

        density_spec=None
        if joint_wave_density_training:
            density_spec=joint_wave_density_case[int(case)]
            density_initial=np.asarray(density_spec["initial_parameter"],float)
            optimizer_start=np.r_[theta_start,density_initial]

        def evaluate_composite(theta, recover_cell_scales=True,source_coefficient=None,source_natural=None):
            current_constants=constants;source_penalty=theta.sum()*0.
            if joint_source_training:
                if source_coefficient is None:raise ValueError('joint source calibration requires its current coefficient')
                score=task_source_torch_score(source_coefficient,source_geometry_t,source_geo['table_step'])
                score=(score-score.max(dim=1,keepdim=True).values)/source_dof_t[:,None]
                payload=dict(constants['generation_payload'],encoder_message=score[:,:,None].expand(-1,-1,len(period_t)))
                current_constants=dict(constants,generation_payload=payload)
                source_penalty=.5*(source_coefficient@source_precision_t@source_coefficient-2.*source_rhs_t@source_coefficient+float(source_spec['constant']))
            if joint_wave_density_training:
                from respi_conditional_source_density import joint_wave_density_constants
                if source_natural is None:raise ValueError("joint wave calibration needs its current natural parameters")
                current_constants=joint_wave_density_constants(density_spec,source_natural,current_constants)
            total_native, parts_native, observed, calibrated = _evaluate_hb_case(
                theta, case_torch_bundle, current_constants, period_t, scale_t, ablation_mode,
                float(lambda_crps), float(lambda_mean), float(prior_scale), float(spline_prior_scale),
                float(lambda_bg), float(lambda_state_native),lambda_source_equivalence=float(lambda_source_equivalence),
                lambda_generation=float(lambda_generation),recover_cell_scales=recover_cell_scales)
            total = total_native+source_penalty
            if joint_source_training:parts_native['source_reconstruction_penalty']=source_penalty.detach()
            auxiliary_parts = []
            for view_torch, view_constants in zip(case_auxiliary_torch_bundles, auxiliary_cases):
                view_total, view_parts, _ = _evaluate_boundary_training_view(
                    theta, view_torch, view_constants, period_t, scale_t, ablation_mode,
                    float(lambda_crps), float(lambda_state), float(lambda_uniform))
                total = total + view_total
                auxiliary_parts.append(view_parts)
            return total, parts_native, observed, calibrated, auxiliary_parts

        def closure(x):
            value=torch.as_tensor(x,dtype=torch.float64,device=torch_device).clone().requires_grad_(True)
            theta=value[:clock_dimension] if joint_parameter_training else value
            with torch.enable_grad():
                source_coefficient=decode_source_direction(value[clock_dimension:]) if joint_source_training else None
                natural=value[clock_dimension:] if joint_wave_density_training else None
                total, _, _, _, _ = evaluate_composite(theta,recover_cell_scales=False,source_coefficient=source_coefficient,source_natural=natural)
                gradient=torch.autograd.grad(total,value)[0]
            return float(total.detach().cpu().numpy()),gradient.detach().cpu().numpy()

        streaming_validation = {}
        if streaming and streaming_validation_probes:
            probe_offset = 0.013 * np.sin(np.arange(len(theta_start), dtype=float) + 0.5)
            for label, probe in [("initial_theta", optimizer_start.copy()),
                                 ("perturbed_theta", theta_start.copy() + probe_offset)]:
                full_value, full_grad = closure(probe)
                stream_value, stream_grad = evaluate_composite_chunked(probe)
                streaming_validation[label] = {
                    "loss_abs_diff": float(abs(full_value - stream_value)),
                    "loss_rel_diff": float(abs(full_value - stream_value) / max(abs(full_value), 1e-300)),
                    "gradient_max_abs_diff": float(np.max(np.abs(full_grad - stream_grad))),
                    "gradient_max_rel_diff": float(np.max(np.abs(full_grad - stream_grad) / np.maximum(np.abs(full_grad), 1e-300))),
                }
            streaming_validation["train_chunk_count"] = int(len(stream_train_chunks))
            streaming_validation["stream_rows_per_chunk"] = int(stream_rows_per_chunk)
        elif streaming:
            streaming_validation = {
                "probes": "skipped_full_evaluation_infeasible_at_streaming_scale",
                "train_chunk_count": int(len(stream_train_chunks)),
                "stream_rows_per_chunk": int(stream_rows_per_chunk),
            }

        active_closure = evaluate_composite_chunked if streaming else closure
        progress={"accepted_iterations":0,"last_objective":None}
        def traced_closure(x):
            value,gradient=active_closure(x)
            progress["last_objective"]=float(value)
            return value,gradient
        def report_accepted_iteration(xk):
            progress["accepted_iterations"]+=1
            if progress["accepted_iterations"]%25==0:
                print("RESPI_HB_OPTIMIZER_PROGRESS",json.dumps({"case_index":int(case),
                    "accepted_iterations":progress["accepted_iterations"],"last_objective":progress["last_objective"],
                    "param_theta":np.asarray(xk[:clock_dimension] if joint_parameter_training else xk,float).tolist(),"source_direction":np.asarray(xk[clock_dimension:],float).tolist() if joint_source_training else [],"elapsed_fit_s":time.perf_counter()-case_clock}),flush=True)
        result = minimize(traced_closure, optimizer_start.copy(), jac=True, method="L-BFGS-B",callback=report_accepted_iteration,options={
            "maxiter": int(maxiter), "maxfun": max(int(maxiter) * 8, int(maxiter) + 20),
            "ftol":1e-13 if background_phase_reference_case is not None else 1e-10,
            "gtol":1e-7,"maxls":60 if background_phase_reference_case is not None else 20,
        })
        theta_fit_value=np.asarray(result.x[:clock_dimension] if joint_parameter_training else result.x,float)
        theta_fit = torch.as_tensor(theta_fit_value,dtype=torch.float64,device=torch_device)
        source_coefficient_fit=decode_source_direction(torch.as_tensor(result.x[clock_dimension:],dtype=torch.float64,device=torch_device)) if joint_source_training else None
        source_natural_fit=torch.as_tensor(result.x[clock_dimension:],dtype=torch.float64,device=torch_device) if joint_wave_density_training else None
        with torch.no_grad():
            if streaming:
                assembled_theta=torch.as_tensor(result.x,dtype=torch.float64,device=torch_device) if joint_wave_density_training else theta_fit
                total, parts, observed, calibrated, auxiliary_parts = assemble_full_chunked(assembled_theta)
            else:
                total, parts, observed, calibrated, auxiliary_parts = evaluate_composite(theta_fit,source_coefficient=source_coefficient_fit,source_natural=source_natural_fit)

        elapsed = time.perf_counter() - case_clock
        gradient_norm = float(np.linalg.norm(result.jac)) if hasattr(result, "jac") else float("nan")
        metadata = dict(constants["metadata"])
        metadata["weight"] = metadata["weight"].tolist()
        metadata["train"] = metadata["train"].tolist()
        metadata.update({
            "case_index": int(case), "objective_value": float(total.detach().cpu().numpy()),
            "score_loss": float(parts["score_loss"].cpu().numpy()),
            "nll_sum": float(parts["nll_sum"].cpu().numpy()),
            "crps_sum": float(parts["crps_sum"].cpu().numpy()),
            "posterior_score_loss": float(parts["posterior_score_loss"].cpu().numpy()),
            "prepool_score_loss": float(parts["prepool_score_loss"].cpu().numpy()),
            "bg_loss": float(parts["bg_loss"].cpu().numpy()), "bg_nll_sum": float(parts["bg_nll_sum"].cpu().numpy()),
            "native_state_loss": float(parts["native_state_loss"].cpu().numpy()),
            "boundary_fg_loss": float(sum(float(part["fg_loss"].cpu().numpy()) for part in auxiliary_parts)),
            "boundary_bg_loss": float(sum(float(part["bg_loss"].cpu().numpy()) for part in auxiliary_parts)),
            "boundary_state_loss": float(sum(float(part["state_loss"].cpu().numpy()) for part in auxiliary_parts)),
            "boundary_uniform_loss": float(sum(float(part["uniform_loss"].cpu().numpy()) for part in auxiliary_parts)),
            "group_loss": float(parts["group_loss"].cpu().numpy()),
            "reference_prior_loss": float(parts["reference_prior_loss"].cpu().numpy()),
            "fg_waveform_loss": float(parts["fg_waveform_loss"].cpu().numpy()),
            "bg_waveform_loss": float(parts["bg_waveform_loss"].cpu().numpy()),
            "waveform_reference_loss": float(parts["waveform_reference_loss"].cpu().numpy()),
            "source_equivalence_loss":float(parts["source_equivalence_loss"].cpu().numpy()),
            "lambda_source_equivalence":float(lambda_source_equivalence),
            "prior_loss": float(parts["prior_loss"].cpu().numpy()),
            "lambda_crps": float(lambda_crps), "lambda_mean": float(lambda_mean), "lambda_bg": float(lambda_bg),
            "lambda_state": float(lambda_state), "lambda_state_native": float(lambda_state_native), "lambda_uniform": float(lambda_uniform),
            "prior_scale": float(prior_scale), "spline_prior_scale": float(spline_prior_scale),
            "optimizer_success": bool(result.success), "optimizer_message": str(result.message),
            "optimization_iterations": int(result.nit), "optimization_nfev": int(result.nfev),
            "gradient_norm": gradient_norm, "fit_wall_time_s": elapsed,
            "initialization_policy": initialization_label,
        })
        if generation_active:
            metadata["generation_loss"] = float(parts["generation_loss"].cpu().numpy())
            metadata["lambda_generation"] = float(lambda_generation)
            outputs["generation_loss"].append(metadata["generation_loss"])
            outputs["generation_elbo_group"].append(_to_numpy(calibrated["generation_elbo_group"]))
            outputs["generation_metadata_json"].append(json.dumps(constants["generation_payload"]["metadata"], sort_keys=True))
        if streaming_validation:
            metadata["streaming_validation"] = streaming_validation
            metadata["streaming_mode"] = "whole_run_chunked_loss_gradient_accumulation_v1"
        if joint_source_training:
            metadata.update(joint_source_clock_training=True,source_optimizer_dimension=len(result.x),
                source_reconstruction_penalty=float(parts['source_reconstruction_penalty'].cpu().numpy()),
                source_prior_kind='training-only paired-wave MSE and identity ridge; exact global scale profiled',
                auxiliary_source_only_period_classifier_used=False)
            outputs['joint_source_encoder_coefficient'].append(_to_numpy(source_coefficient_fit))
            outputs['joint_source_encoder_initial_coefficient'].append(source_initial.copy())
        if joint_wave_density_training:
            metadata.update(joint_wave_clock_training=True,source_optimizer_dimension=len(result.x),
                source_density_training_law="current_full_clock_marginal_times_normalized_paired_wave_conditional",
                source_density_reference_sources=density_spec["source_count"],source_density_reference_units=density_spec["unit_count"],
                source_density_query_wave_rows_used=0,source_density_extra_power_used=False)
            outputs["joint_wave_density_parameter"].append(_to_numpy(source_natural_fit))
            outputs["joint_wave_density_initial_parameter"].append(density_initial.copy())
        outputs["param_theta"].append(theta_fit_value.copy())
        outputs["posterior"].append(_to_numpy(calibrated["posterior"]))
        outputs["estimate"].append(_to_numpy(calibrated["estimate"]))
        outputs["source_period"].append(_to_numpy(calibrated["source_period"]))
        outputs["group_mean"].append(_to_numpy(calibrated["group_mean"]))
        outputs["deviation"].append(_to_numpy(calibrated["deviation"]))
        outputs["cohort_regime_prob"].append(_to_numpy(observed["cohort_regime_prob"]))
        outputs["cell_m0_prob"].append(_to_numpy(observed["cell_m0_prob"]))
        outputs["cell_m1_prob"].append(_to_numpy(observed["cell_m1_prob"]))
        outputs["cell_m2_prob"].append(_to_numpy(observed["cell_m2_prob"]))
        outputs["cell_obs_loglik"].append(_to_numpy(observed["loglik"]))
        for key, value in [("success", bool(result.success)), ("optimizer_message", str(result.message)),
                           ("optimization_iterations", int(result.nit)), ("optimization_nfev", int(result.nfev)),
                           ("objective_value", float(total.detach().cpu().numpy())),
                           ("gradient_norm", gradient_norm), ("fit_wall_time_s", elapsed),
                           ("score_loss", metadata["score_loss"]), ("nll_sum", metadata["nll_sum"]),
                           ("crps_sum", metadata["crps_sum"]), ("group_loss", metadata["group_loss"]),
                           ("prior_loss", metadata["prior_loss"]),
                           ("reference_row_count", metadata["reference_row_count"]),
                           ("independent_source_count", metadata["independent_source_count"]),
                           ("effective_training_units", metadata["effective_training_units"]),
                           ("training_group_count", metadata["training_group_count"]),
                           ("reference_log_dof", metadata["reference_log_dof"])]:
            outputs[key].append(value)
        for key in ["posterior_score_loss", "prepool_score_loss", "bg_loss", "bg_nll_sum"]:
            outputs[key].append(metadata[key])
        outputs["background_reference_row_count"].append(metadata.get("background_reference_row_count", 0))
        outputs["prepool_row_sum_error"].append(float(parts["prepool_row_sum_error"].cpu().numpy()))
        outputs["prepool_temperature_error"].append(float(parts["prepool_temperature_error"].cpu().numpy()))
        outputs["fit_metadata_json"].append(json.dumps(metadata, sort_keys=True))
        if cohort_inference=="exact_local_scale":
            for key in HB_CELL_SCALE_DIAGNOSTICS:
                outputs[key].append(_to_numpy(calibrated[key]))
        outputs["log_prior_mu_base"].append(reference_base["log_prior_mu_base"])
        outputs["log_prior_sigma_base"].append(reference_base["log_prior_sigma_base"])
        outputs["base_stats_json"].append(json.dumps(reference_base["base_stats"], sort_keys=True))
        outputs["log_source_reference_potential"].append(reference_potential["log_source_reference_potential"])
        outputs["source_reference_potential_stats_json"].append(json.dumps(reference_potential["source_reference_potential_stats"], sort_keys=True))
        print("RESPI_HB_CASE", int(case), "success", bool(result.success), "nit", int(result.nit),
              "nfev", int(result.nfev), "objective", metadata["objective_value"],
              "grad", gradient_norm, "seconds", elapsed, flush=True)

    model = {
        "schema": np.asarray("respi_hb_noise_mixture_source_states_0.4.0-dev" if noise_active else (HB_PHASE_SCHEMA if phase_active else (HB_SOURCE_FILTER_SCHEMA if source_filter_active else HB_SCHEMA))),
        "readout_kind": np.asarray(HB_READOUT_KIND),
        "source_filter_policy":np.asarray(str(source_filter_policy)),
        "joint_source_cohort":np.asarray(bool(joint_source_cohort)),
        "posterior_source_training":np.asarray(bool(posterior_source_training)),
        "time_unit": np.asarray(str(obs_bundle.get("time_unit", "h"))),
        "observation_noise_policy":np.asarray(str(obs_bundle.get("observation_noise_policy","single_clock_profile_selected_tau"))),
        "noise_component_tau":np.asarray(obs_bundle.get("noise_component_tau",[]),dtype=float),
        "period": period,
        "period_scale": np.asarray(period_scale),
        "case_index": selected,
        "trace_id": trace_id,
        "run_names": run_names,
        "training_run": training_run[selected],
        "param_theta": np.stack(outputs["param_theta"]),
        "initial_param_theta": np.stack(outputs["initial_param_theta"]),
        "param_names": fitted_param_names,
        "bf_source_filter": source_filter_values[selected] if source_filter_active else np.asarray(0.),
        "log_prior_mu_base": np.stack(outputs["log_prior_mu_base"]),
        "log_prior_sigma_base": np.stack(outputs["log_prior_sigma_base"]),
        "base_stats_json": np.asarray(outputs["base_stats_json"], dtype=str),
        "log_source_reference_potential": np.stack(outputs["log_source_reference_potential"]),
        "source_reference_potential_stats_json": np.asarray(outputs["source_reference_potential_stats_json"], dtype=str),
        "reference_base_policy": np.asarray("reference_calibrated_population_base_v1"),
        "reference_wave_population":np.asarray(reference_wave_population),
        "source_reference_potential_policy": np.asarray("fold_legal_reference_period_distribution_v1"),
        "source_conditional_law":np.asarray(str(source_conditional_law)),
        "ablation_mode": np.asarray(str(ablation_mode)),
        "sigma_dispersion_fraction": HB_SIGMA_FRACTIONS,
        "posterior": np.stack(outputs["posterior"]),
        "estimate": np.stack(outputs["estimate"]),
        "source_period": np.stack(outputs["source_period"]),
        "group_mean": np.stack(outputs["group_mean"]),
        "calibrated_mean_target": np.stack(outputs["group_mean"]),
        "deviation": np.stack(outputs["deviation"]),
        "cohort_regime_prob": np.stack(outputs["cohort_regime_prob"]),
        "cell_m0_prob": np.stack(outputs["cell_m0_prob"]),
        "cell_m1_prob": np.stack(outputs["cell_m1_prob"]),
        "cell_m2_prob": np.stack(outputs["cell_m2_prob"]),
        "cell_obs_loglik": np.stack(outputs["cell_obs_loglik"]),
        "success": np.asarray(outputs["success"], dtype=bool),
        "optimizer_message": np.asarray(outputs["optimizer_message"]),
        "optimization_iterations": np.asarray(outputs["optimization_iterations"], dtype=int),
        "optimization_nfev": np.asarray(outputs["optimization_nfev"], dtype=int),
        "objective_value": np.asarray(outputs["objective_value"], dtype=float),
        "gradient_norm": np.asarray(outputs["gradient_norm"], dtype=float),
        "fit_wall_time_s": np.asarray(outputs["fit_wall_time_s"], dtype=float),
        "score_loss": np.asarray(outputs["score_loss"], dtype=float),
        "nll_sum": np.asarray(outputs["nll_sum"], dtype=float),
        "crps_sum": np.asarray(outputs["crps_sum"], dtype=float),
        "group_loss": np.asarray(outputs["group_loss"], dtype=float),
        "prior_loss": np.asarray(outputs["prior_loss"], dtype=float),
        "reference_row_count": np.asarray(outputs["reference_row_count"], dtype=int),
        "independent_source_count": np.asarray(outputs["independent_source_count"], dtype=int),
        "effective_training_units": np.asarray(outputs["effective_training_units"], dtype=int),
        "training_group_count": np.asarray(outputs["training_group_count"], dtype=int),
        "reference_log_dof": np.asarray(outputs["reference_log_dof"], dtype=float),
        "background_reference_row_count": np.asarray(outputs["background_reference_row_count"], dtype=int),
        "posterior_score_loss": np.asarray(outputs["posterior_score_loss"], dtype=float),
        "prepool_score_loss": np.asarray(outputs["prepool_score_loss"], dtype=float),
        "bg_loss": np.asarray(outputs["bg_loss"], dtype=float),
        "bg_nll_sum": np.asarray(outputs["bg_nll_sum"], dtype=float),
        "prepool_row_sum_error": np.asarray(outputs["prepool_row_sum_error"], dtype=float),
        "prepool_temperature_error": np.asarray(outputs["prepool_temperature_error"], dtype=float),
        "temperature_reference_policy": np.asarray("case_training_run_unlabeled_geometry_mean_log_dof"),
        "fit_metadata_json": np.asarray(outputs["fit_metadata_json"]),
        "source_refs_reference": reference,
        "source_refs_qualified": qualified,
        "source_refs_independent_unit": independent_unit,
        "source_refs_reference_source_id": reference_source_id,
        "lambda_crps": np.asarray(float(lambda_crps)),
        "lambda_mean": np.asarray(float(lambda_mean)),
        "lambda_bg": np.asarray(float(lambda_bg)),
        "lambda_state": np.asarray(float(lambda_state)),
        "lambda_state_native": np.asarray(float(lambda_state_native)),
        "lambda_uniform": np.asarray(float(lambda_uniform)),
        "lambda_source_equivalence":np.asarray(float(lambda_source_equivalence)),
        "source_equivalence_policy":np.asarray(("training_only_reference_variance_scaled_period_mean_v1" if source_equivalence_kind=="reference_mean" else "training_only_same_source_window_pre_and_post_JS_v1") if source_equivalence_pairs is not None else "none"),
        "source_equivalence_kind":np.asarray(str(source_equivalence_kind)),
        "prior_scale": np.asarray(float(prior_scale)),
        "spline_prior_scale": np.asarray(float(spline_prior_scale)),
        "fit_device": np.asarray(str(device)),
        "fit_wall_time_total_s": np.asarray(time.perf_counter() - start_clock),
        "initialization_policy": np.asarray("same_case_m2_parameter_name_inheritance_new_channels_deterministic" if initial_parameters is not None else "deterministic_source_states_initialization_no_cross_case_warm_start"),
    }
    if cohort_inference=="exact_local_scale":
        model.update({key:np.stack(outputs[key]) for key in HB_CELL_SCALE_DIAGNOSTICS})
        model.update({"cohort_inference":np.asarray(cohort_inference),
                      "scale_latent_scope":np.asarray("cell_local_scale_mixture"),
                      "sigma_summary_semantics":np.asarray("cohort_sigma_posterior is compatibility alias of average cell responsibilities; not a global sigma posterior"),
                      "cohort_inference_active":np.asarray(ablation_mode!="no_eb_hierarchy")})
    if observation_law in HB_OWN_MEASUREMENT_LAWS:
        model.update({"observation_law":np.asarray(observation_law),
                      "observation_cache_noise_policy":model["observation_noise_policy"],
                      "observation_noise_policy":np.asarray("own_null_plus_temperatured_count_evidence" if noise_active else "single_tau_own_measurement_roles"),
                      "observation_unused_parameter_index":((HB_STATE_GENERATOR_UNUSED if state_conditioned else HB_GENERATOR_UNUSED) if generation_active else (HB_RELATIONAL_UNUSED if observation_law == "relational_source_roles" else HB_OWN_MEASUREMENT_UNUSED)).copy(),
                      "measurement_temperature_scope":np.asarray("own_logBF1_logBF2_before_role_assignment; cohort_gamma0_gamma1_zero"),
                      "source_state_policy":np.asarray("state0=null+single_BG; state1=single_FG; state2=dual; no_presence_labels"),
                      "measurement_count_logit_index":np.asarray([27,-1,2]),
                      "noise_weight_policy":np.asarray("common_own_null+temperatured_count_measurement_log_evidence+reference_calibrated_noise_logits")})
    if generation_active:
        model.update(generation_active=np.asarray(True), lambda_generation=np.asarray(float(lambda_generation)),
                     generation_loss=np.asarray(outputs["generation_loss"], dtype=float),
                     generation_elbo_group=np.stack(outputs["generation_elbo_group"]),
                     generation_metadata_json=np.asarray(outputs["generation_metadata_json"]),
                     generation_payload_hash=np.asarray([generation_case[int(c)]["payload_hash"] for c in selected]),
                     generation_method=np.asarray([generation_case[int(c)].get("method", "fixed_decoder_coefficient_E_step") for c in selected]),
                     trajectory_encoder_parameter_index=np.asarray(29),
                     generation_payload_policy=np.asarray("explicit_current_input_fixed_E_step_required; no archived_batch_message_lookup"),
                     generation_raw_decoder_active=np.asarray(False))
    if state_conditioned:
        model.update(source_state_context_policy=np.asarray("current_No_decoder_kappa_loading_and_source_proposal_entropy_contrasts"),
                     source_state_hypernetwork_rank=np.asarray(1),
                     source_state_gate_parameter_index=HB_STATE_GENERATOR_A_INDEX.copy(),
                     source_state_role_parameter_index=HB_STATE_GENERATOR_B_INDEX.copy(),
                     source_state_encoder_gate_parameter_index=np.asarray(34),
                     source_state_initialization_policy=np.asarray("fresh own43-proposal refinement; a=1/sqrt(3), b=0, eta29=eta34=temperature35=0"))
    if joint_source_training:
        model.update(joint_source_encoder_coefficient=np.stack(outputs['joint_source_encoder_coefficient']),
            joint_source_encoder_initial_coefficient=np.stack(outputs['joint_source_encoder_initial_coefficient']),
            source_encoder_joint_optimization=np.asarray(True),
            source_encoder_objective=np.asarray('main joint FG/BG clock posterior NLL/CRPS/effect objective plus training-only paired-wave reconstruction prior; no standalone period classifier'))
    if joint_wave_density_training:
        model.update(joint_wave_density_parameter=np.stack(outputs["joint_wave_density_parameter"]),
            joint_wave_density_initial_parameter=np.stack(outputs["joint_wave_density_initial_parameter"]),
            source_wave_clock_joint_optimization=np.asarray(True),
            source_wave_clock_objective=np.asarray("marked joint T,wave or unmarked wave marginal under current full clock; original NLL CRPS group and BG objectives; source ridge once"))
    if noise_active:
        model["noise_base_parameter_count"]=np.asarray(len(base_param_names),dtype=int)
    if source_filter_delta_values is not None:
        model["source_filter_delta"]=source_filter_delta_values[selected]
        model["source_filter_delta_case_index"]=np.asarray(selected,dtype=int)
        model["source_filter_delta_indexing"]=np.asarray("model_case_index")
    if phase_active:
        for key in ("phase_grid", "fg_phase_mass", "bg_phase_mass"):
            model[key] = np.stack([item[key] for item in phase_references_saved])
        model["phase_reference_metadata_json"] = np.asarray([json.dumps(item.get("metadata", {}), sort_keys=True) for item in phase_references_saved])
        model["phase_role_policy"] = np.asarray("pi_periodic_uncertainty_convolved_fg_bg_log_ratio_antisymmetric_pair_v1")
    if joint_source_cohort:
        for key in ("log_prior_mu_base","log_prior_sigma_base","log_source_reference_potential"):
            model["background_"+key]=np.stack([v[key] for v in background_priors_saved])
    if background_phase_reference_case is not None:
        phase_references=[background_phase_reference_case[int(c)] for c in selected]
        model["background_phase_coupling"]=np.asarray(True)
        model["background_phase_log_prior"]=np.stack([r["phase_log_prior"] for r in phase_references])
        model["background_phase_kernel"]=np.asarray(phase_references[0]["phase_kernel"])
        model["background_phase_grid"]=np.asarray(phase_references[0]["phase_grid"])
        model["background_phase_dispersion"]=np.asarray(phase_references[0]["phase_dispersion"])
    if source_conditional_law=="reference_transport":
        model["reference_base_policy"]=np.asarray("reference_marginal_preserving_transport_v1")
        model["transport_bandwidth_fraction"]=np.asarray([.01,.03,.0625,.125,np.inf])
        model["cohort_location_parameterization"]=np.asarray("reference_transport_population_index")
    return model



def _harmonic_phase_channels_many(phase_statistics, phase_reference, record_chunk=64):
    """No-only role potentials for stacked case references, computed once.

    ``phase_reference`` carries ``[C, bins]`` FG/BG masses and one shared phase
    grid.  The single channel is a batched query; the conditional channel is
    built in record blocks so the transient query mass is never materialized
    for all records and references at once.  Pair channels are the same
    conditional minus its within-record transpose as the single-case wrapper.
    """
    from respi_hb_observation import hb_phase_role_log_ratio_many

    phase_grid = np.asarray(phase_reference["phase_grid"], dtype=np.float64)
    if phase_grid.ndim != 1:
        raise ValueError("phase reference grid must be shared one-dimensional")
    fg = np.atleast_2d(np.asarray(phase_reference["fg_phase_mass"], dtype=np.float64))
    bg = np.atleast_2d(np.asarray(phase_reference["bg_phase_mass"], dtype=np.float64))
    if fg.shape[1] != phase_grid.size or bg.shape[1] != phase_grid.size:
        raise ValueError("phase grid and reference masses disagree")
    cache_keys = ("calibrated_phase_reference_grid", "calibrated_phase_fg_mass",
                  "calibrated_phase_bg_mass", "calibrated_phase_single", "calibrated_phase_pair")
    present = [key in phase_statistics for key in cache_keys]
    if any(present):
        if not all(present):
            raise ValueError("calibrated phase cache is incomplete")
        cached_grid = np.asarray(phase_statistics[cache_keys[0]], dtype=np.float64)
        cached_fg = np.atleast_2d(np.asarray(phase_statistics[cache_keys[1]], dtype=np.float64))
        cached_bg = np.atleast_2d(np.asarray(phase_statistics[cache_keys[2]], dtype=np.float64))
        cached_single = np.asarray(phase_statistics[cache_keys[3]], dtype=np.float64)
        cached_pair = np.asarray(phase_statistics[cache_keys[4]], dtype=np.float64)
        if not np.array_equal(cached_grid, phase_grid):
            raise ValueError("calibrated phase cache does not cover the requested phase grid")
        if (cached_fg.shape != cached_bg.shape or cached_fg.shape[1] != phase_grid.size
                or fg.shape[0] != bg.shape[0] or cached_single.ndim != 3 or cached_pair.ndim != 4
                or cached_single.shape[0] != cached_fg.shape[0]
                or cached_pair.shape != cached_single.shape + (cached_single.shape[-1],)):
            raise ValueError("calibrated phase cache density/channel axes disagree")
        if ("single_h2_chi" in phase_statistics
                and cached_single.shape[1:] != np.asarray(phase_statistics["single_h2_chi"]).shape):
            raise ValueError("calibrated single-phase cache does not match the supplied No geometry")
        if ("cond_h2_chi" in phase_statistics
                and cached_pair.shape[1:] != np.asarray(phase_statistics["cond_h2_chi"]).shape):
            raise ValueError("calibrated pair-phase cache does not match the supplied No geometry")
        match = (np.all(fg[:, None, :] == cached_fg[None, :, :], axis=-1)
                 & np.all(bg[:, None, :] == cached_bg[None, :, :], axis=-1))
        if not np.all(np.any(match, axis=1)):
            raise ValueError("calibrated phase cache does not cover the requested FG/BG reference densities")
        rows = np.argmax(match, axis=1)
        return {"harmonic_phase_single": cached_single[rows],
                "harmonic_phase_pair": cached_pair[rows]}
    single = hb_phase_role_log_ratio_many(
        phase_statistics["single_h2_chi"], phase_statistics["single_h2_phase_var"],
        phase_statistics["single_h2_valid"], phase_grid, fg, bg,
        record_chunk=int(record_chunk))
    cond_chi = np.asarray(phase_statistics["cond_h2_chi"], dtype=np.float64)
    cond_variance = np.asarray(phase_statistics["cond_h2_phase_var"], dtype=np.float64)
    cond_valid = np.asarray(phase_statistics["cond_h2_valid"], dtype=bool)
    if cond_chi.ndim != 3:
        raise ValueError("conditional phase statistics must be [records, K, K]")
    count = int(fg.shape[0])
    pair = np.empty((count,) + cond_chi.shape, dtype=np.float64)
    for start in range(0, cond_chi.shape[0], int(record_chunk)):
        stop = min(start + int(record_chunk), cond_chi.shape[0])
        block = hb_phase_role_log_ratio_many(
            cond_chi[start:stop], cond_variance[start:stop], cond_valid[start:stop],
            phase_grid, fg, bg, record_chunk=stop - start)
        pair[:, start:stop] = block - block.swapaxes(2, 3)
    return {"harmonic_phase_single": single, "harmonic_phase_pair": pair}


def _noise_component_observation_bundles(bundle):
    """Expose each noise geometry with the shared raw No coordinates."""
    if "noise_component_count" not in bundle:
        return [bundle]
    count = int(bundle["noise_component_count"])
    tau = np.asarray(bundle["noise_component_tau"], dtype=float)
    if tau.shape != (count,):
        raise ValueError("noise component count and tau grid disagree")
    shared = {key: value for key, value in bundle.items() if not key.startswith("noise")}
    components = []
    for index in range(count):
        prefix = f"noise{index}__"
        current = dict(shared)
        current.update({key[len(prefix):]: value for key, value in bundle.items() if key.startswith(prefix)})
        current["tau_selected"] = np.full(len(bundle["trace_id"]), tau[index], dtype=float)
        current["tau_grid"] = tau[index:index+1]
        components.append(current)
    return components


def _check_typed_statistics(statistics, bundle, source_filter=False, require_signal_identity=False):
    """Check carried geometry and numerical No identity for explicit prediction caches."""
    for key in ("trace_id", "period", "time", "mask"):
        if key in statistics and not np.array_equal(np.asarray(statistics[key]), np.asarray(bundle[key])):
            raise ValueError("typed statistics differ from the current No input: " + key)
    tau_key = "source_tau" if source_filter else "tau_selected"
    if tau_key in statistics and not np.array_equal(
            np.asarray(statistics[tau_key], dtype=float), np.asarray(bundle["tau_selected"], dtype=float)):
        raise ValueError("typed statistics use a different noise tau")
    numerical_identity = False
    if "signal_sha256" in statistics:
        import hashlib
        current = hashlib.sha256(np.ascontiguousarray(bundle["signal"], dtype=np.float64).tobytes()).hexdigest()
        if str(np.asarray(statistics["signal_sha256"]).item()) != current:
            raise ValueError("typed statistics signal differs from the current No input")
        numerical_identity = True
    elif "signal" in statistics:
        if not np.array_equal(np.asarray(statistics["signal"]), np.asarray(bundle["signal"])):
            raise ValueError("typed statistics signal differs from the current No input")
        numerical_identity = True
    elif source_filter and "source_raw_basis" in statistics and "source_common_mask" in statistics:
        common = np.asarray(statistics["source_common_mask"], dtype=bool)
        expected = np.where(common, np.asarray(bundle["signal"]), 0.)
        if not np.array_equal(np.asarray(statistics["source_raw_basis"])[:, :, 0], expected):
            raise ValueError("source-filter statistics contain a different observed No signal")
        numerical_identity = True
    if require_signal_identity and not numerical_identity:
        raise ValueError("explicit typed prediction statistics require signal_sha256 or numerical No samples")
    return statistics


def _prepare_phase_statistics(bundle, statistics=None, require_signal_identity=False):
    from respi_hb_observation import build_hb_phase_statistics
    components = _noise_component_observation_bundles(bundle)
    supplied = statistics is not None
    if "noise_component_count" in bundle:
        if statistics is None:
            statistics = [build_hb_phase_statistics(component) for component in components]
        if not isinstance(statistics, (list, tuple)) or len(statistics) != len(components):
            raise ValueError("noise phase statistics must contain one dict for every tau component")
        return [_check_typed_statistics(value, component,
                    require_signal_identity=require_signal_identity and supplied)
                for value, component in zip(statistics, components)]
    if isinstance(statistics, (list, tuple)):
        if len(statistics) != 1:
            raise ValueError("a single-noise observation uses one phase-statistics dict")
        statistics = statistics[0]
    statistics = build_hb_phase_statistics(bundle) if statistics is None else statistics
    return _check_typed_statistics(statistics, bundle,
               require_signal_identity=require_signal_identity and supplied)


def _typed_phase_batches(statistics, references):
    if isinstance(statistics, (list, tuple)):
        return [_harmonic_phase_channels_many(value, references) for value in statistics]
    return _harmonic_phase_channels_many(statistics, references)


def _typed_phase_lane(channels, lane):
    if isinstance(channels, (list, tuple)):
        return [_typed_phase_lane(value, lane) for value in channels]
    return {key: value[lane] for key, value in channels.items()}


def _with_typed_observation_channels(bundle, source_filter, phase, base_count, policy):
    """Attach typed fields to their actual noise component, never only the top."""
    out = dict(bundle)
    if "_noise_components" in bundle:
        count = len(bundle["_noise_components"])
        if source_filter is not None and (source_filter.ndim != 3 or source_filter.shape[0] != count):
            raise ValueError("noise source-filter channel must be [tau, records, period]")
        if phase is not None and (not isinstance(phase, (list, tuple)) or len(phase) != count):
            raise ValueError("noise phase channels must be aligned with all tau components")
        components = []
        for index, component in enumerate(bundle["_noise_components"]):
            current = dict(component)
            device = current["bf_single"].device
            current["source_filter_policy"] = str(policy)
            if source_filter is not None:
                current["bf_source_filter"] = _as_float_tensor(source_filter[index], device=device)
            if phase is not None:
                for key, value in phase[index].items():
                    current[key] = _as_float_tensor(value, device=device)
            components.append(current)
        out["_noise_components"] = components
        out["_noise_base_parameter_count"] = int(base_count)
    else:
        device = out["bf_single"].device
        if source_filter is not None:
            out["bf_source_filter"] = _as_float_tensor(source_filter, device=device)
            out["source_filter_policy"] = str(policy)
        if phase is not None:
            for key, value in phase.items():
                out[key] = _as_float_tensor(value, device=device)
    return out


def _resolve_noise_typed_channels(bundle, model, row, cache, phase_statistics=None,
                                  source_filter_statistics=None):
    """Rebuild each tau's fields with the same case's legal reference law."""
    count = int(bundle["noise_component_count"])
    base_count = int(model.get("noise_base_parameter_count",
                     len(model["param_names"]) - count))
    if base_count <= len(HB_PARAM_NAMES):
        return None, None
    if cache.get("key") != id(bundle):
        components = _noise_component_observation_bundles(bundle)
        supplied = source_filter_statistics
        if supplied is None:
            supplied = [None] * count
        elif isinstance(supplied, dict) and count == 1:
            supplied = [supplied]
        if not isinstance(supplied, (list, tuple)) or len(supplied) != count:
            raise ValueError("noise source-filter statistics must contain one dict per tau")
        source_caches = []
        for component, statistics in zip(components, supplied):
            if statistics is None:
                source_caches.append({})
            else:
                source_caches.append({"key": id(component),
                    "stats": _check_typed_statistics(statistics, component, source_filter=True, require_signal_identity=True)})
        phase_stats = (_prepare_phase_statistics(bundle, phase_statistics, require_signal_identity=True)
                       if base_count == len(HB_PHASE_PARAM_NAMES) else None)
        cache.clear()
        cache.update(key=id(bundle), components=components, source_caches=source_caches,
                     phase_statistics=phase_stats)
    filtered = []
    archived = np.asarray(model.get("bf_source_filter", 0.))
    delta = np.asarray(model.get("source_filter_delta", []), dtype=float)
    filtering = archived.ndim >= 3 or delta.ndim == 4
    if filtering:
        if archived.ndim >= 3 and (archived.ndim != 4 or archived.shape[1] != count):
            raise ValueError("noise source-filter archive must carry [case,tau,records,period]")
        if delta.ndim != 4 or delta.shape[1:] != (count, 2, 2):
            raise ValueError("noise source-filter delta must carry [archive_case,tau,2,2]")
    reference = ({key: np.asarray(model[key][row]) for key in
                  ("phase_grid", "fg_phase_mass", "bg_phase_mass")}
                 if base_count == len(HB_PHASE_PARAM_NAMES) else None)
    phase = []
    for index, component in enumerate(cache["components"]):
        if filtering:
            current_model = dict(model, source_filter_delta=delta[:, index])
            if archived.ndim >= 3:
                current_model['bf_source_filter'] = archived[:, index]
            else:
                current_model.pop('bf_source_filter', None)
            filtered.append(_resolve_source_filter_channel(
                component, current_model, row, cache["source_caches"][index]))
        if reference is not None:
            phase.append(_harmonic_phase_channels(cache["phase_statistics"][index], reference))
    return (np.stack(filtered) if filtering else None,
            phase if reference is not None else None)


def _stack_phase_references(references):
    grid=np.asarray(references[0]["phase_grid"],dtype=float)
    if any(not np.array_equal(np.asarray(ref["phase_grid"]),grid) for ref in references):
        raise ValueError("batched phase references must share their phase grid")
    return {"phase_grid":grid,"fg_phase_mass":np.stack([r["fg_phase_mass"] for r in references]),
            "bg_phase_mass":np.stack([r["bg_phase_mass"] for r in references])}


def _harmonic_phase_channels(phase_statistics, phase_reference):
    """No-only role potentials calibrated by a case's reference phase densities."""
    if "calibrated_phase_reference_grid" in phase_statistics:
        channels = _harmonic_phase_channels_many(phase_statistics, phase_reference)
        return {key: value[0] for key, value in channels.items()}
    from respi_hb_observation import hb_phase_role_log_ratio
    common = (phase_reference["phase_grid"], phase_reference["fg_phase_mass"], phase_reference["bg_phase_mass"])
    single = hb_phase_role_log_ratio(phase_statistics["single_h2_chi"], phase_statistics["single_h2_phase_var"],
                                     phase_statistics["single_h2_valid"], *common)
    conditional = hb_phase_role_log_ratio(phase_statistics["cond_h2_chi"], phase_statistics["cond_h2_phase_var"],
                                          phase_statistics["cond_h2_valid"], *common)
    pair = conditional - conditional.swapaxes(1, 2)
    return {"harmonic_phase_single": single, "harmonic_phase_pair": pair}


def _resolve_harmonic_phase_channel(obs_bundle, model, row, stats_cache):
    if str(model.get("schema", "")) != HB_PHASE_SCHEMA:
        return {}
    if stats_cache.get("key") != id(obs_bundle):
        from respi_hb_observation import build_hb_phase_statistics
        stats_cache.clear()
        stats_cache.update({"key": id(obs_bundle), "stats": build_hb_phase_statistics(obs_bundle)})
    scalar=np.ndim(row)==0
    rows=np.atleast_1d(row).astype(int)
    references=[{key:np.asarray(model[key][r]) for key in ("phase_grid","fg_phase_mass","bg_phase_mass")} for r in rows]
    result=_harmonic_phase_channels_many(stats_cache["stats"],_stack_phase_references(references))
    return {key:value[0] for key,value in result.items()} if scalar else result


def _resolve_source_filter_channel(obs_bundle, model, row, stats_cache):
    """Rebuild the per-case source-filter channel for the supplied input.

    No-input OU statistics are built once per bundle and shared across cases;
    each case applies its own archived numeric delta.  The delta archive is
    indexed by actual case number when it follows the full-protocol layout and
    falls back to the aligned row only for identity layouts.  The archived
    bf_source_filter matrix is never substituted for a migrated input: archives
    without a numeric delta raise instead of reusing a stale channel.
    """
    archived_all = np.asarray(model.get("bf_source_filter", []))
    numeric_delta = np.asarray(model.get("source_filter_delta", []))
    if archived_all.ndim < 3 and numeric_delta.ndim < 3:
        return None
    # No shared observed peer support means no source-filter measurement.
    # Keep own/phase channels available instead of invoking an all-empty builder.
    from respi_hb_observation import _MIN_POINTS
    mask = np.asarray(obs_bundle["mask"], dtype=bool)
    member = np.asarray(obs_bundle["membership"], dtype=float)
    run = np.asarray(obs_bundle["run_index"], dtype=int)
    available = (member @ mask.astype(float))[run] - mask.astype(float)
    common_count = np.sum(mask & (available > 0.), axis=1)
    if not np.any(common_count >= _MIN_POINTS):
        return np.zeros((len(mask), len(obs_bundle["period"])), dtype=float)
    if "source_filter_delta" not in model or np.asarray(model["source_filter_delta"]).ndim < 3:
        raise ValueError("source-filter channel cannot be rebuilt: the archive carries no numeric "
                         "source_filter_delta; refusing to substitute the input-batch matrix")
    cache_key = id(obs_bundle)
    if stats_cache.get("key") != cache_key:
        from respi_hb_observation import build_source_filter_ou_statistics
        stats_cache.clear()
        stats_cache.update({"key": cache_key, "stats": build_source_filter_ou_statistics(obs_bundle)})
    from respi_hb_observation import apply_source_filter_ou,apply_source_filter_marginal
    delta_all = np.asarray(model["source_filter_delta"], dtype=float)
    case_number = int(np.asarray(model["case_index"])[row])
    n_model_rows = int(np.asarray(model["param_theta"]).shape[0])
    if "source_filter_delta_case_index" in model:
        delta_cases = np.asarray(model["source_filter_delta_case_index"], dtype=int)
        positions = np.flatnonzero(delta_cases == case_number)
        if len(delta_cases) != delta_all.shape[0] or len(positions) != 1:
            raise ValueError("source-filter delta case rows do not match the fitted archive")
        delta = np.asarray(delta_all[int(positions[0])], dtype=float)
    elif str(model.get("source_filter_delta_indexing", "")) == "model_case_index":
        delta = np.asarray(delta_all[row], dtype=float)
    elif delta_all.shape[0] == n_model_rows and case_number == row:
        delta = np.asarray(delta_all[row], dtype=float)
    elif case_number < delta_all.shape[0]:
        delta = np.asarray(delta_all[case_number], dtype=float)
    else:
        raise ValueError("source_filter_delta rows do not cover the actual case index")
    policy=str(model.get("source_filter_policy","legacy_single"))
    applied=(apply_source_filter_marginal(stats_cache["stats"],delta) if policy=="source_marginal_all"
             else apply_source_filter_ou(stats_cache["stats"],delta))
    recomputed = np.asarray(applied["bf_source_filter"], dtype=float)
    if recomputed.shape[0] != int(len(np.asarray(obs_bundle["trace_id"]))):
        raise ValueError("recomputed source-filter channel row count does not match the input bundle")
    return recomputed


def _predict_chunked_respi_hb(obs_bundle, model, rows, ablation_mode, device, stream_rows_per_chunk,
                              include_diagnostics, phase_statistics=None, source_filter_statistics=None,
                              generation_case=None,return_period_joint=False):
    """Whole-run chunked prediction sharing the exact fitted global parameters.

    Chunks never split a run, so cohort evidence and gating inside each chunk
    are identical to the unchunked evaluation; rows are reassembled by their
    original positions.
    """
    torch_device = torch.device(device if device == "cpu" or torch.cuda.is_available() else "cpu")
    compute_device = torch_device
    period = np.asarray(model["period"], dtype=float)
    period_scale = float(np.asarray(model["period_scale"]))
    run_index = np.asarray(obs_bundle["run_index"], dtype=int)
    membership = np.asarray(obs_bundle["membership"], dtype=float)
    n_group_total = int(membership.shape[0])
    n_row_total = int(len(run_index))
    cpu_bundle = _torch_observation_bundle(obs_bundle, torch.device("cpu"))
    cpu_bundle["source_filter_policy"]=str(model.get("source_filter_policy","legacy_single"))
    cpu_bundle["observation_law"]=str(model.get("observation_law","legacy"))
    model_schema = str(model.get("schema", ""))
    observation_law=str(model.get("observation_law","legacy"))
    cohort_inference=str(model.get("cohort_inference","loopy"))
    if cohort_inference not in HB_COHORT_INFERENCES:
        raise ValueError("unknown cohort inference: "+cohort_inference)
    if observation_law not in HB_OBSERVATION_LAWS:
        raise ValueError("unknown observation law: "+observation_law)
    noise_mixture = model_schema == "respi_hb_noise_mixture_source_states_0.4.0-dev"
    noise_base_count = int(model.get("noise_base_parameter_count",
                          len(model["param_names"]) - len(model.get("noise_component_tau", [])))) if noise_mixture else None
    if noise_mixture:
        cpu_bundle["_noise_base_parameter_count"] = noise_base_count
    chunks = _build_stream_run_chunks(run_index, np.arange(n_group_total), stream_rows_per_chunk, n_group_total)
    output = {"posterior": [], "estimate": [], "source_period": [], "group_mean": [],
              "calibrated_mean_target": [], "deviation": [], "cohort_regime_prob": [],
              "cell_m0_prob": [], "cell_m1_prob": [], "cell_m2_prob": [], "cell_obs_loglik": []}
    if include_diagnostics:
        output.update({"cohort_mu_posterior": [], "cohort_sigma_posterior": [],
                       "background_posterior": [], "delta_two_vs_one": [], "h2_dual_contrast": [],
                       "cell_state_logprob": [], "likelihood_temperature": []})
        if cohort_inference=="exact_local_scale":
            output.update({key:[] for key in HB_CELL_SCALE_DIAGNOSTICS})
    if return_period_joint:
        output.update(period_joint_marginal=[], period_joint_log_marginal=[],
                      group_log_evidence=[], used_joint_log_potential=[])
    sf_stats_cache = {}
    phase_stats_cache = {}
    noise_typed_cache = {}
    if not noise_mixture and source_filter_statistics is not None:
        sf_stats_cache.update(key=id(obs_bundle), stats=_check_typed_statistics(
            source_filter_statistics, obs_bundle, source_filter=True, require_signal_identity=True))
    if not noise_mixture and phase_statistics is not None:
        phase_stats_cache.update(key=id(obs_bundle), stats=_prepare_phase_statistics(
            obs_bundle, phase_statistics, require_signal_identity=True))
    phase_channels_batch={} if noise_mixture else _resolve_harmonic_phase_channel(obs_bundle,model,rows,phase_stats_cache)
    for phase_lane,row in enumerate(rows):
        group_keys = {"group_mean", "calibrated_mean_target", "cohort_regime_prob",
                      "cohort_mu_posterior", "cohort_sigma_posterior"}
        if cohort_inference=="exact_local_scale":
            group_keys.update({"background_mu_posterior","background_sigma_posterior",
                               "cohort_cell_scale_responsibility_mean","background_cell_scale_responsibility_mean"})
        if return_period_joint:
            group_keys.add("group_log_evidence")
        row_store = {key: [] for key in output if key not in group_keys}
        grp_store = {key: [] for key in output if key in group_keys}
        theta = torch.as_tensor(np.asarray(model["param_theta"][row]), dtype=torch.float64, device=compute_device)
        reference_log_dof = float(np.asarray(model.get("reference_log_dof", np.asarray(np.log(100.))))[row]) if "reference_log_dof" in model else float(np.log(100.))
        case_cpu_bundle = cpu_bundle
        if noise_mixture:
            sf_channel, phase_channels = _resolve_noise_typed_channels(
                obs_bundle, model, row, noise_typed_cache, phase_statistics, source_filter_statistics)
            case_cpu_bundle = _with_typed_observation_channels(
                cpu_bundle, sf_channel, phase_channels, noise_base_count,
                str(model.get("source_filter_policy", "legacy_single")))
            sf_channel = None
            phase_channels = {}
        else:
            sf_channel = _resolve_source_filter_channel(obs_bundle, model, row, sf_stats_cache) if model_schema in {HB_SOURCE_FILTER_SCHEMA, HB_PHASE_SCHEMA} else None
            phase_channels={key:value[phase_lane] for key,value in phase_channels_batch.items()}
        current_generation = None
        if observation_law in HB_GENERATOR_LAWS:
            actual_case = int(np.asarray(model["case_index"])[row])
            if generation_case is None or actual_case not in generation_case:
                raise ValueError("streamed generation prediction lacks the full-input validated actual-case payload")
            current_generation = generation_case[actual_case]
            if observation_law == "state_conditioned_generator":
                if "source_context" not in current_generation:
                    raise ValueError("streamed state recognition requires current source_context[N,3]")
                case_cpu_bundle = dict(case_cpu_bundle, source_context=current_generation["source_context"])
        with torch.no_grad():
            for chunk in chunks:
                cols = chunk["cols"]
                cb = _move_torch_tree(_slice_torch_bundle_rows(case_cpu_bundle, cols), compute_device)
                if sf_channel is not None:
                    cb["bf_source_filter"] = torch.as_tensor(
                        np.asarray(sf_channel)[cols], dtype=torch.float64, device=compute_device)
                for key, value in phase_channels.items():
                    cb[key] = torch.as_tensor(value[cols], dtype=torch.float64, device=compute_device)
                local_generation = (None if current_generation is None else _move_torch_tree(
                    _slice_generation_payload(current_generation, cols, chunk["groups"]), compute_device))
                period_t = cb["period"]
                observed = compute_hb_observation_loglik(cb, theta, ablation_mode=ablation_mode,reference_log_dof=reference_log_dof)
                params = dict(_split_calibrator_parameters(theta,observation_law), reference_log_dof=reference_log_dof,
                              source_conditional_law=str(model.get("source_conditional_law","gibbs")),cohort_inference=cohort_inference)
                if "log_prior_mu_base" in model:
                    params.update({"log_prior_mu_base": model["log_prior_mu_base"][row],
                                   "log_prior_sigma_base": model["log_prior_sigma_base"][row]})
                if "log_source_reference_potential" in model:
                    params.update({"log_source_reference_potential": model["log_source_reference_potential"][row]})
                calibrated=_calibrate_source_observation(observed,cb,period_t,params,ablation_mode,
                                                         bool(model.get("joint_source_cohort",False)),_archive_background_params(model,row),
                                                         return_period_joint=bool(return_period_joint),generation_payload=local_generation,
                                                         trajectory_encoder_weight=theta[29] if current_generation is not None else None)
                if "background_posterior" in calibrated:
                    observed["background_posterior"]=calibrated["background_posterior"]
                scale_t_unused = period_scale
                del scale_t_unused
                row_pairs = [("posterior", calibrated, "posterior"), ("estimate", calibrated, "estimate"),
                             ("source_period", calibrated, "source_period"),
                             ("deviation", calibrated, "deviation"), ("cell_m0_prob", observed, "cell_m0_prob"),
                             ("cell_m1_prob", observed, "cell_m1_prob"),
                             ("cell_m2_prob", observed, "cell_m2_prob"), ("cell_obs_loglik", observed, "loglik")]
                grp_pairs = [("group_mean", calibrated, "group_mean"), ("calibrated_mean_target", calibrated, "calibrated_mean_target"),
                             ("cohort_regime_prob", observed, "cohort_regime_prob")]
                if return_period_joint:
                    row_pairs += [(key,calibrated,key) for key in
                                  ("period_joint_marginal","period_joint_log_marginal","used_joint_log_potential")]
                    grp_pairs += [("group_log_evidence",calibrated,"group_log_evidence")]
                if include_diagnostics:
                    row_pairs += [("background_posterior", observed, "background_posterior"),
                                  ("delta_two_vs_one", observed, "delta_two_vs_one"),
                                  ("h2_dual_contrast", observed, "h2_dual_contrast"),
                                  ("cell_state_logprob", observed, "cell_state_logprob"),
                                  ("likelihood_temperature", calibrated, "likelihood_temperature")]
                    grp_pairs += [("cohort_mu_posterior", calibrated, "cohort_mu_posterior"),
                                  ("cohort_sigma_posterior", calibrated, "cohort_sigma_posterior")]
                    if cohort_inference=="exact_local_scale":
                        row_pairs += [(key,calibrated,key) for key in ("cell_scale_responsibility","background_cell_scale_responsibility")]
                        grp_pairs += [(key,calibrated,key) for key in ("background_mu_posterior","background_sigma_posterior",
                            "cohort_cell_scale_responsibility_mean","background_cell_scale_responsibility_mean")]
                for key, source, source_key in row_pairs:
                    row_store[key].append((cols, _to_numpy(source[source_key])))
                for key, source, source_key in grp_pairs:
                    grp_store[key].append((chunk["groups"], _to_numpy(source[source_key])))
        assembled = {}
        for key, pieces in row_store.items():
            first = pieces[0][1]
            arr = np.zeros((n_row_total,) + first.shape[1:], dtype=first.dtype)
            for cols_piece, value in pieces:
                arr[cols_piece] = value
            assembled[key] = arr
        for key, pieces in grp_store.items():
            first = pieces[0][1]
            arr = first.copy()
            for groups_piece, value in pieces:
                arr[groups_piece] = value[groups_piece]
            assembled[key] = arr
        for key in output:
            output[key].append(assembled[key])
    result = {key: np.stack(value) for key, value in output.items()}
    return result


def predict_respi_hb(frame_or_bundle, model, cases=None, device="cpu", include_diagnostics=False,
                     streaming=False, stream_rows_per_chunk=2048, phase_statistics=None,
                     source_filter_statistics=None,generation_payload=None,return_period_joint=False):
    """Predict complete period distributions for every supplied input record."""
    model_schema = str(model.get("schema", ""))
    observation_law=str(model.get("observation_law","legacy"))
    cohort_inference=str(model.get("cohort_inference","loopy"))
    if cohort_inference not in HB_COHORT_INFERENCES:
        raise ValueError("unknown cohort inference: "+cohort_inference)
    if observation_law not in HB_OBSERVATION_LAWS:
        raise ValueError("unknown observation law: "+observation_law)
    if observation_law in HB_OWN_MEASUREMENT_LAWS and "reference_log_dof" not in model:
        raise ValueError("own measurement archive lacks its fitted case reference_log_dof")
    generation_active = observation_law in HB_GENERATOR_LAWS
    state_conditioned = observation_law == "state_conditioned_generator"
    if generation_active and generation_payload is None:
        from respi_joint_generator import predict_reference_supervised_generator
        return predict_reference_supervised_generator(
            frame_or_bundle, model, cases=cases, device=device, include_diagnostics=include_diagnostics,
            streaming=streaming, stream_rows_per_chunk=stream_rows_per_chunk,
            phase_statistics=phase_statistics, source_filter_statistics=source_filter_statistics,
            return_period_joint=return_period_joint)
    if generation_active and not isinstance(generation_payload, dict):
        raise ValueError("reference_supervised_generator prediction requires generation_payload keyed by actual case_index for the current input")
    if not generation_active and generation_payload is not None:
        raise ValueError("generation_payload is only valid for reference_supervised_generator")
    if generation_active and (cohort_inference != "exact_local_scale" or str(model.get("source_conditional_law", "")) != "reference_transport"):
        raise ValueError("generator recognition archive must declare exact_local_scale/reference_transport")
    if return_period_joint and (cohort_inference != "exact_local_scale" or not bool(model.get("joint_source_cohort", False))):
        raise ValueError("return_period_joint requires active exact joint-source cohort inference")
    noise_mixture = model_schema == "respi_hb_noise_mixture_source_states_0.4.0-dev"
    noise_tau = np.asarray(model.get("noise_component_tau", []), dtype=float) if noise_mixture else None
    if noise_mixture and (noise_tau.ndim != 1 or len(noise_tau) == 0):
        raise ValueError("noise-mixture model archive has no declared noise_component_tau grid")
    if isinstance(frame_or_bundle, pd.DataFrame):
        period = np.asarray(model["period"], dtype=float)
        if noise_mixture:
            from respi_hb_observation import build_noise_mixture_hb_observation_bundle
            obs_bundle = build_noise_mixture_hb_observation_bundle(
                frame_or_bundle, period=period, tau_grid=noise_tau)
        else:
            from respi_hb_observation import build_hb_observation_bundle
            obs_bundle = build_hb_observation_bundle(frame_or_bundle, period=period, device=device)
    else:
        obs_bundle = frame_or_bundle

    if bool(model.get("background_phase_coupling",False)):
        obs_bundle=_background_phase_augmented_bundle(obs_bundle)
    torch_device = torch.device(device if device == "cpu" or torch.cuda.is_available() else "cpu")
    period = np.asarray(model["period"], dtype=float)
    period_scale = float(np.asarray(model["period_scale"]))

    saved_names = np.asarray(model.get("param_names", [])).astype(str)
    # Coupling-specific names describe the same fixed numeric slot29. Only the
    # exact alias for the declared law is canonicalized; all other slots and
    # noise-grid/layout checks stay strict. No trained parameter is changed.
    coupling_alias={"conditional_wave_density":"unused_extra_power_for_conditional_density",
                    "mixture_fg_marginal":"source_observation_mixture_logit",
                    "joint_sensor":"unused_extra_power_for_joint_sensor",
                    "joint_sensor_roles":"evidence_preserving_source_role_logit_weight"}
    alias=coupling_alias.get(str(model.get("source_recognition_coupling","product")))
    if observation_law=="reference_supervised_generator" and len(saved_names)>29 and alias is not None and saved_names[29]==alias:
        saved_names=saved_names.copy();saved_names[29]=HB_GENERATOR_PARAM_NAMES[29]
    if noise_mixture:
        noise_base_count = int(model.get("noise_base_parameter_count", len(saved_names) - len(noise_tau)))
        base_layouts = {len(HB_PARAM_NAMES): HB_PARAM_NAMES,
                        len(HB_SOURCE_FILTER_PARAM_NAMES): HB_SOURCE_FILTER_PARAM_NAMES,
                        len(HB_PHASE_PARAM_NAMES): HB_PHASE_PARAM_NAMES}
        base_names = base_layouts.get(noise_base_count)
        if base_names is not None and observation_law in HB_OWN_MEASUREMENT_LAWS:
            names = ((HB_STATE_GENERATOR_PARAM_NAMES if state_conditioned else HB_GENERATOR_PARAM_NAMES) if generation_active else
                 (HB_RELATIONAL_PARAM_NAMES if observation_law == "relational_source_roles" else HB_OWN_MEASUREMENT_PARAM_NAMES))
            base_names=names[:noise_base_count]
        if base_names is None:
            raise ValueError("noise-mixture archive has an unsupported typed base layout")
        expected_names = np.concatenate([base_names, np.asarray([
            f"noise_mixture_logit_{i}" for i in range(len(noise_tau))])])
        if (np.asarray(model["param_theta"]).shape[-1] != len(expected_names)
                or not np.array_equal(saved_names, expected_names)):
            raise ValueError("noise-mixture archive does not match its typed-base-plus-noise-logits parameter layout")
        if ("noise_component_count" not in obs_bundle
                or int(obs_bundle["noise_component_count"]) != len(noise_tau)
                or "noise_component_tau" not in obs_bundle
                or not np.array_equal(np.asarray(obs_bundle["noise_component_tau"], dtype=float), noise_tau)):
            raise ValueError("noise-mixture prediction requires all components in the model's stored tau order; a single-tau bundle is not valid")
        if ("noise_component_log_weight" not in obs_bundle
                or np.asarray(obs_bundle["noise_component_log_weight"]).shape
                != (len(obs_bundle["trace_id"]), len(noise_tau))):
            raise ValueError("noise-mixture observation weights do not match the trace/noise grid")
        missing = [f"noise{i}__{key}" for i in range(len(noise_tau))
                   for key in HB_OBSERVATION_TENSOR_KEYS if f"noise{i}__{key}" not in obs_bundle]
        if missing:
            raise ValueError("noise-mixture observation bundle has incomplete component statistics: " + missing[0])
    else:
        expected_names = HB_PHASE_PARAM_NAMES if model_schema == HB_PHASE_SCHEMA else (HB_SOURCE_FILTER_PARAM_NAMES if model_schema == HB_SOURCE_FILTER_SCHEMA else HB_PARAM_NAMES)
        if observation_law in HB_OWN_MEASUREMENT_LAWS:
            names = ((HB_STATE_GENERATOR_PARAM_NAMES if state_conditioned else HB_GENERATOR_PARAM_NAMES) if generation_active else
                 (HB_RELATIONAL_PARAM_NAMES if observation_law == "relational_source_roles" else HB_OWN_MEASUREMENT_PARAM_NAMES))
            expected_names=names[:len(expected_names)]
            if not np.array_equal(saved_names,expected_names):
                raise ValueError("own measurement archive parameter meanings do not match its base layout")
        if model_schema not in {HB_SCHEMA, HB_SOURCE_FILTER_SCHEMA, HB_PHASE_SCHEMA} or np.asarray(model["param_theta"]).shape[-1] != len(expected_names):
            raise ValueError("model archive schema/parameter layout does not match the source-states implementation; use archived predictions or matching code")
    case_ids = np.asarray(model["case_index"], dtype=int) if cases is None else np.asarray(cases, dtype=int)
    rows = pd.Index(np.asarray(model["case_index"], dtype=int)).get_indexer(case_ids)
    if np.any(rows < 0):
        raise ValueError("requested case is absent from the fitted model archive")
    ablation_mode = str(model.get("ablation_mode", "full"))

    if streaming:
        prepared_generation = None
        if generation_active:
            geometry = generation_payload_geometry(obs_bundle)
            prepared_generation = {}
            for actual_case in case_ids:
                if int(actual_case) not in generation_payload:
                    raise ValueError("generation_payload lacks requested actual case_index " + str(int(actual_case)))
                prepared_generation[int(actual_case)] = _prepare_generation_case_payload(
                    generation_payload[int(actual_case)], obs_bundle, int(actual_case), "cpu", geometry=geometry)
        streamed = _predict_chunked_respi_hb(obs_bundle, model, rows, ablation_mode, device,
                                             stream_rows_per_chunk, include_diagnostics,
                                             phase_statistics=phase_statistics,
                                             source_filter_statistics=source_filter_statistics,
                                             generation_case=prepared_generation,return_period_joint=bool(return_period_joint))
        streamed["case_index"] = case_ids
        streamed["trace_id"] = np.asarray(obs_bundle["trace_id"]).astype(str)
        streamed["run_names"] = np.asarray(obs_bundle["run_names"]).astype(str)
        return streamed

    torch_bundle = _torch_observation_bundle(obs_bundle, torch_device)
    if noise_mixture:
        torch_bundle["_noise_base_parameter_count"] = noise_base_count
    torch_bundle["source_filter_policy"]=str(model.get("source_filter_policy","legacy_single"))
    torch_bundle["observation_law"]=observation_law
    period_t = torch_bundle["period"]
    scale_t = torch.as_tensor(period_scale, dtype=torch.float64, device=torch_device)
    output = {"posterior": [], "estimate": [], "source_period": [], "group_mean": [],
              "calibrated_mean_target": [], "deviation": [], "cohort_regime_prob": [],
              "cell_m0_prob": [], "cell_m1_prob": [], "cell_m2_prob": [], "cell_obs_loglik": []}
    if include_diagnostics:
        output.update({"cohort_mu_posterior": [], "cohort_sigma_posterior": [],
                       "background_posterior": [], "delta_two_vs_one": [], "h2_dual_contrast": [],
                       "cell_state_logprob": [], "likelihood_temperature": []})
        if cohort_inference=="exact_local_scale":
            output.update({key:[] for key in HB_CELL_SCALE_DIAGNOSTICS})

    if return_period_joint:
        output.update(period_joint_marginal=[], period_joint_log_marginal=[],
                      group_log_evidence=[], used_joint_log_potential=[])
    generation_geometry = generation_payload_geometry(obs_bundle) if generation_active else None
    sf_stats_cache = {}
    phase_stats_cache = {}
    noise_typed_cache = {}
    if not noise_mixture and source_filter_statistics is not None:
        sf_stats_cache.update(key=id(obs_bundle), stats=_check_typed_statistics(
            source_filter_statistics, obs_bundle, source_filter=True, require_signal_identity=True))
    if not noise_mixture and phase_statistics is not None:
        phase_stats_cache.update(key=id(obs_bundle), stats=_prepare_phase_statistics(
            obs_bundle, phase_statistics, require_signal_identity=True))
    phase_channels_batch={} if noise_mixture else _resolve_harmonic_phase_channel(obs_bundle,model,rows,phase_stats_cache)
    for phase_lane,row in enumerate(rows):
        theta = torch.as_tensor(np.asarray(model["param_theta"][row]), dtype=torch.float64, device=torch_device)
        row_torch_bundle = torch_bundle
        if noise_mixture:
            sf_channel, phase_channels = _resolve_noise_typed_channels(
                obs_bundle, model, row, noise_typed_cache, phase_statistics, source_filter_statistics)
            row_torch_bundle = _with_typed_observation_channels(
                torch_bundle, sf_channel, phase_channels, noise_base_count,
                str(model.get("source_filter_policy", "legacy_single")))
        else:
            sf_channel = _resolve_source_filter_channel(obs_bundle, model, row, sf_stats_cache) if model_schema in {HB_SOURCE_FILTER_SCHEMA, HB_PHASE_SCHEMA} else None
            if sf_channel is not None:
                row_torch_bundle = dict(torch_bundle)
                row_torch_bundle["bf_source_filter"] = torch.as_tensor(
                    np.asarray(sf_channel), dtype=torch.float64, device=torch_device)
            phase_channels={key:value[phase_lane] for key,value in phase_channels_batch.items()}
            if phase_channels:
                row_torch_bundle = dict(row_torch_bundle)
                for key, value in phase_channels.items():
                    row_torch_bundle[key] = torch.as_tensor(value, dtype=torch.float64, device=torch_device)
        current_generation = None
        if generation_active:
            actual_case = int(np.asarray(model["case_index"])[row])
            if actual_case not in generation_payload:
                raise ValueError("generation_payload lacks actual case_index " + str(actual_case))
            current_generation = _prepare_generation_case_payload(
                generation_payload[actual_case], obs_bundle, actual_case, torch_device, geometry=generation_geometry)
            if state_conditioned:
                if "source_context" not in current_generation:
                    raise ValueError("state_conditioned_generator prediction requires current source_context[N,3]")
                row_torch_bundle = dict(row_torch_bundle, source_context=current_generation["source_context"])
        with torch.no_grad():
            reference_log_dof = float(np.asarray(model.get("reference_log_dof", np.asarray(np.log(100.))))[row]) if "reference_log_dof" in model else float(np.log(100.))
            observed = compute_hb_observation_loglik(row_torch_bundle, theta, ablation_mode=ablation_mode,reference_log_dof=reference_log_dof)
            params = dict(_split_calibrator_parameters(theta,observation_law), reference_log_dof=reference_log_dof,
                          source_conditional_law=str(model.get("source_conditional_law","gibbs")),cohort_inference=cohort_inference)
            if "log_prior_mu_base" in model:
                params.update({"log_prior_mu_base": model["log_prior_mu_base"][row],
                               "log_prior_sigma_base": model["log_prior_sigma_base"][row]})
            if "log_source_reference_potential" in model:
                params.update({"log_source_reference_potential": model["log_source_reference_potential"][row]})
            calibrated=_calibrate_source_observation(observed,row_torch_bundle,period_t,params,ablation_mode,
                                                     bool(model.get("joint_source_cohort",False)),_archive_background_params(model,row),
                                                     return_period_joint=bool(return_period_joint),generation_payload=current_generation,
                                                     trajectory_encoder_weight=theta[29] if generation_active else None)
            if "background_posterior" in calibrated:
                observed["background_posterior"]=calibrated["background_posterior"]
        if return_period_joint:
            for key in ("period_joint_marginal", "period_joint_log_marginal", "group_log_evidence", "used_joint_log_potential"):
                output[key].append(_to_numpy(calibrated[key]))
        for key in ["posterior", "estimate", "source_period", "group_mean", "calibrated_mean_target", "deviation"]:
            output[key].append(_to_numpy(calibrated[key]))
        for key, source in [("cohort_regime_prob", observed), ("cell_m0_prob", observed),
                           ("cell_m1_prob", observed), ("cell_m2_prob", observed)]:
            output[key].append(_to_numpy(source[key]))
        output["cell_obs_loglik"].append(_to_numpy(observed["loglik"]))
        if include_diagnostics:
            for key in ["cohort_mu_posterior", "cohort_sigma_posterior", "likelihood_temperature"]:
                output[key].append(_to_numpy(calibrated[key]))
            for key in ["background_posterior", "delta_two_vs_one", "h2_dual_contrast", "cell_state_logprob"]:
                output[key].append(_to_numpy(observed[key]))
            if cohort_inference=="exact_local_scale":
                for key in ("cell_scale_responsibility","background_cell_scale_responsibility","background_mu_posterior",
                            "background_sigma_posterior","cohort_cell_scale_responsibility_mean","background_cell_scale_responsibility_mean"):
                    output[key].append(_to_numpy(calibrated[key]))

    result = {key: np.stack(value) for key, value in output.items()}
    result["case_index"] = case_ids
    result["trace_id"] = np.asarray(obs_bundle["trace_id"]).astype(str)
    result["run_names"] = np.asarray(obs_bundle["run_names"]).astype(str)
    return result


LANDMARK_PARAM_NAMES = np.asarray([
    "gamma0", "gamma1",
    "sigma_disp_logit_0", "sigma_disp_logit_1", "sigma_disp_logit_2", "sigma_disp_logit_3", "sigma_disp_logit_4",
    "spline_weight_0", "spline_weight_1", "spline_weight_2", "spline_weight_3", "spline_weight_4",
])
LANDMARK_SCHEMA = "respi_hb_typed_landmark_0.4.0-dev"


def _landmark_output(theta, ll, dof, average, run_index, period, reference_log_dof, base=None):
    params = {"gamma0": theta[0], "gamma1": theta[1], "sigma_disp_logits": theta[2:7],
              "spline_weights": theta[7:12], "reference_log_dof": reference_log_dof}
    if base is not None: params.update(base)
    if len(theta)>len(LANDMARK_PARAM_NAMES):
        logstate=F.log_softmax(torch.stack([theta[0]*0.,theta[12],theta[13]]),dim=0)
        joint=torch.logsumexp(torch.stack([
            torch.zeros((len(ll),len(period),len(period)),dtype=ll.dtype,device=ll.device)+logstate[0],
            ll[:,:,None].expand(-1,-1,len(period))+logstate[1],
            ll[:,None,:].expand(-1,len(period),-1)+logstate[2]],dim=0),dim=0)
        return apply_joint_source_cohort_calibrator(joint,dof,average,run_index,period,params)
    return apply_hierarchical_cohort_calibrator(ll, dof, average, run_index, period, params)


def fit_respi_hb_landmark(source_log_likelihood, source_event_count, period, reference, qualified,
                          training_source, independent_unit, reference_source_id, cohort_id,
                          case_indices=None, maxiter=900, device="cpu", lambda_crps=1., lambda_mean=1.,
                          lambda_reference_prior=1., prior_scale=0.1, spline_prior_scale=0.1,
                          source_conditional_law="gibbs",posterior_source_training=False,joint_source_cohort=False):

    start_clock = time.perf_counter()
    if joint_source_cohort:
        posterior_source_training=True
    device = torch.device(device if device == "cpu" or torch.cuda.is_available() else "cpu")
    ll_all = np.asarray(source_log_likelihood, dtype=float)
    count_all = np.asarray(source_event_count, dtype=float)
    period = np.asarray(period, dtype=float)
    reference = np.asarray(reference, dtype=float)
    qualified = np.asarray(qualified, dtype=bool)
    training_source = np.asarray(training_source, dtype=bool)
    independent_unit = np.asarray(independent_unit).astype(str)
    reference_source_id = np.asarray(reference_source_id).astype(str)
    cohort_id = np.asarray(cohort_id).astype(str)
    run_index, run_names = pd.factorize(cohort_id, sort=True)
    run_index = np.asarray(run_index, dtype=int)
    run_names = np.asarray(run_names).astype(str)
    membership = (np.arange(len(run_names))[:, None] == run_index[None, :]).astype(float)
    average = membership / membership.sum(1, keepdims=True)
    # Population cohorts follow the observation contract; independent units
    # remain the reference budgets and outer holdouts, not extra pooling groups.
    reference_membership = membership.copy()
    reference_unit_names = run_names.copy()
    selected = np.arange(len(ll_all)) if case_indices is None else np.asarray(case_indices, dtype=int)
    period_t = torch.as_tensor(period, dtype=torch.float64, device=device)
    average_t = torch.as_tensor(average, dtype=torch.float64, device=device)
    run_t = torch.as_tensor(run_index, dtype=torch.long, device=device)
    membership_t = torch.as_tensor(membership, dtype=torch.float64, device=device)
    target_mass = torch.as_tensor(target_period_mass(period, reference), dtype=torch.float64, device=device)
    reference_t = torch.as_tensor(np.where(np.isfinite(reference), reference, period[0]), dtype=torch.float64, device=device)
    period_scale = float(np.sqrt(period[0] * period[-1]))
    outputs = {"param_theta": [], "posterior": [], "estimate": [], "source_period": [], "group_mean": [],
               "deviation": [], "cell_obs_loglik": [], "success": [], "optimizer_message": [],
               "optimization_iterations": [], "optimization_nfev": [], "objective_value": [], "gradient_norm": [],
               "fit_wall_time_s": [], "score_loss": [], "group_loss": [], "prior_loss": [], "reference_prior_loss": [],
               "reference_row_count": [], "independent_source_count": [], "effective_training_units": [], "fit_metadata_json": [],
               "log_prior_mu_base": [], "log_prior_sigma_base": [], "base_stats_json": [],
               "log_source_reference_potential": [], "source_reference_potential_stats_json": []}
    for case in selected:
        case_clock = time.perf_counter()
        ll_np = ll_all[case]
        dof_np = np.maximum(count_all[case], 1.)
        train_mask = training_source[case]
        info = _supervision_weights(train_mask, reference, qualified, reference_source_id, independent_unit)
        base = reference_population_base(period, reference, train_mask & qualified, reference_source_id, independent_unit, reference_membership, info["weight"])
        source_potential = reference_source_potential(period, reference, train_mask & qualified, reference_source_id, independent_unit, info["weight"])
        calibrator_extra = dict(base); calibrator_extra.update(source_potential)
        calibrator_extra["source_conditional_law"]=str(source_conditional_law)
        if source_conditional_law=="reference_transport":
            calibrator_extra.update(reference_transport_period_kernel(period,source_potential["log_source_reference_potential"]))
        geometry = train_mask & np.isfinite(dof_np) & (dof_np > 0.)
        reference_log_dof = float(np.mean(np.log(dof_np[geometry])))
        weight_t = torch.as_tensor(info["weight"], dtype=torch.float64, device=device)
        weighted = info["weight"] * info["train"]
        group_weight_sum = membership @ weighted
        group_ref_sum = membership @ (weighted * np.where(np.isfinite(reference), reference, 0.))
        valid_group = group_weight_sum > 0.
        group_reference = np.zeros(len(run_names), dtype=float)
        group_reference[valid_group] = group_ref_sum[valid_group] / group_weight_sum[valid_group]
        valid_values = group_reference[valid_group]
        grid_step = float(np.median(np.diff(period)))
        group_scale = float(np.sqrt(max(float(np.var(valid_values)) if len(valid_values) else 0., grid_step**2)))
        group_ref_t = torch.as_tensor(group_reference, dtype=torch.float64, device=device)
        reference_group_average = np.divide(membership * weighted[None, :], group_weight_sum[:, None],
                                            out=np.zeros_like(membership), where=group_weight_sum[:, None] > 0.)
        reference_group_average_t = torch.as_tensor(reference_group_average, dtype=torch.float64, device=device)
        valid_t = torch.as_tensor(valid_group, dtype=torch.bool, device=device)
        ll_t = torch.as_tensor(ll_np, dtype=torch.float64, device=device)
        dof_t = torch.as_tensor(dof_np, dtype=torch.float64, device=device)
        train_mask_t = torch.as_tensor(train_mask, dtype=torch.bool, device=device)

        def evaluate(theta):
            calibrated = _landmark_output(theta, ll_t, dof_t, average_t, run_t, period_t, reference_log_dof, calibrator_extra)
            posterior = calibrated["posterior"]
            log_posterior = calibrated["log_posterior"] if "log_posterior" in calibrated else torch.log(posterior.clamp_min(torch.finfo(torch.float64).tiny))
            nll = -torch.sum(target_mass * log_posterior, dim=1)
            crps = discrete_crps(posterior, period_t, reference_t, period_scale)
            posterior_score = torch.sum(weight_t * (nll + float(lambda_crps) * crps))
            prepool = _apply_independent_period_posterior(ll_t, dof_t, average_t, run_t, period_t,
                                                          theta[0], theta[1], reference_log_dof)
            pre_log = prepool["log_posterior"]
            pre_nll = -torch.sum(target_mass * pre_log, dim=1)
            pre_crps = discrete_crps(prepool["posterior"], period_t, reference_t, period_scale)
            prepool_score = torch.sum(weight_t * (pre_nll + float(lambda_crps) * pre_crps))
            reference_prior_loss = torch.zeros((), dtype=torch.float64, device=device)
            supervised_group_mean = reference_group_average_t @ calibrated["estimate"]
            group_z = (supervised_group_mean - group_ref_t) / group_scale
            valid_count = valid_t.to(torch.float64).sum()
            group_loss = torch.sum(valid_t.to(torch.float64) * group_z.square()) / valid_count.clamp_min(1.)
            group_loss = torch.where(valid_count > 0., group_loss, torch.zeros_like(group_loss))
            units = float(max(info["effective_training_units"], 1))
            ridge = float(prior_scale) / units
            spline_ridge = float(spline_prior_scale) / units
            second_difference = theta[7:10] - 2. * theta[8:11] + theta[9:12]
            prior = 0.5 * ridge * torch.sum(theta.square()) + 0.5 * spline_ridge * torch.sum(second_difference.square())
            total = posterior_score + (0. if posterior_source_training else 1.)*prepool_score + float(lambda_mean) * group_loss + prior
            return total, posterior_score + (0. if posterior_source_training else 1.)*prepool_score, group_loss, prior, reference_prior_loss, calibrated

        def objective(x):
            theta = torch.as_tensor(x, dtype=torch.float64, device=device).clone().requires_grad_(True)
            total, _, _, _, _, _ = evaluate(theta)
            total.backward()
            return float(total.detach().cpu()), theta.grad.detach().cpu().numpy().astype(float)

        theta0=np.zeros(len(LANDMARK_PARAM_NAMES)+(2 if joint_source_cohort else 0))
        if joint_source_cohort:
            theta0[12]=2.
        result = minimize(objective, theta0, jac=True, method="L-BFGS-B",
                                         options={"maxiter": int(maxiter), "gtol": 1e-7})
        theta_final = torch.as_tensor(result.x, dtype=torch.float64, device=device)
        with torch.no_grad():
            total, score, group_loss, prior, reference_prior_loss, calibrated = evaluate(theta_final)
        case_seconds = time.perf_counter() - case_clock
        metadata = {"reference_row_count": info["reference_row_count"],
                    "independent_source_count": info["independent_source_count"],
                    "effective_training_units": info["effective_training_units"]}
        metadata.update({"reference_log_dof": reference_log_dof, "group_mean_scale": group_scale,
                         "emission_kind": "landmark_renewal", "cohort_unit_count": int(len(run_names)),
                         "initialization_policy": "deterministic_zero_typed_landmark_no_cross_case_warm_start",
                         "reference_prior_diagnostic": "grouped_reference_marginal_diagnostic_not_objective_term",
                         "group_supervision_policy": "same_qualified_source_weighted_rows_for_prediction_and_reference"})
        outputs["param_theta"].append(result.x)
        for key in ["posterior", "estimate", "source_period", "group_mean", "deviation"]:
            outputs[key].append(_to_numpy(calibrated[key]))
        outputs["cell_obs_loglik"].append(ll_np)
        outputs["success"].append(bool(result.success))
        outputs["optimizer_message"].append(str(result.message))
        outputs["optimization_iterations"].append(int(result.nit))
        outputs["optimization_nfev"].append(int(result.nfev))
        outputs["objective_value"].append(float(total.detach().cpu()))
        outputs["gradient_norm"].append(float(np.linalg.norm(result.jac)))
        outputs["fit_wall_time_s"].append(case_seconds)
        outputs["score_loss"].append(float(score.detach().cpu()))
        outputs["group_loss"].append(float(group_loss.detach().cpu()))
        outputs["prior_loss"].append(float(prior.detach().cpu()))
        outputs["reference_prior_loss"].append(float(reference_prior_loss.detach().cpu()))
        outputs["reference_row_count"].append(info["reference_row_count"])
        outputs["independent_source_count"].append(info["independent_source_count"])
        outputs["effective_training_units"].append(info["effective_training_units"])
        outputs["fit_metadata_json"].append(json.dumps(metadata, sort_keys=True))
        outputs["log_prior_mu_base"].append(base["log_prior_mu_base"]); outputs["log_prior_sigma_base"].append(base["log_prior_sigma_base"])
        outputs["base_stats_json"].append(json.dumps(base["base_stats"], sort_keys=True))
        outputs["log_source_reference_potential"].append(source_potential["log_source_reference_potential"])
        outputs["source_reference_potential_stats_json"].append(json.dumps(source_potential["source_reference_potential_stats"], sort_keys=True))
        print("RESPI_HB_LANDMARK_CASE", int(case), "success", bool(result.success), "nit", int(result.nit),
              "nfev", int(result.nfev), "objective", float(total.detach().cpu()),
              "grad", float(np.linalg.norm(result.jac)), "seconds", case_seconds, flush=True)
    model = {key: np.asarray(value) for key, value in outputs.items()}
    model.update({"log_prior_mu_base": np.stack(outputs["log_prior_mu_base"]), "log_prior_sigma_base": np.stack(outputs["log_prior_sigma_base"]),
        "base_stats_json": np.asarray(outputs["base_stats_json"], dtype=str), "reference_base_policy": np.asarray("reference_calibrated_population_base_v1"),
        "log_source_reference_potential": np.stack(outputs["log_source_reference_potential"]),
        "source_reference_potential_stats_json": np.asarray(outputs["source_reference_potential_stats_json"], dtype=str),
        "source_reference_potential_policy": np.asarray("fold_legal_reference_period_distribution_v1"),
        "source_conditional_law":np.asarray(str(source_conditional_law)),
        "reference_membership": reference_membership, "reference_membership_names": np.asarray(reference_unit_names).astype(str),
        "schema": np.asarray(LANDMARK_SCHEMA), "emission_kind": np.asarray("landmark_renewal"),
                  "posterior_source_training":np.asarray(bool(posterior_source_training)),
                  "param_names":np.concatenate([LANDMARK_PARAM_NAMES,np.asarray(["target_clock_logit","other_clock_logit"])]) if joint_source_cohort else LANDMARK_PARAM_NAMES,
                  "joint_source_cohort":np.asarray(bool(joint_source_cohort)), "case_index": np.asarray(selected, dtype=int),
                  "period": period, "period_scale": np.asarray(period_scale), "time_unit": np.asarray("s"),
                  "source_id": reference_source_id, "independent_unit": independent_unit, "cohort_id": cohort_id,
                  "cohort_names": run_names, "run_index": run_index, "membership": membership,
                  "source_log_likelihood": ll_all[selected], "source_event_count": count_all[selected],
                  "training_source": training_source[selected], "reference": reference, "qualified": qualified,
                  "seed": np.asarray(12345), "fit_wall_time_entry_s": np.asarray(time.perf_counter() - start_clock)})
    if source_conditional_law=="reference_transport":
        model["reference_base_policy"]=np.asarray("reference_marginal_preserving_transport_v1")
        model["transport_bandwidth_fraction"]=np.asarray([.01,.03,.0625,.125,np.inf])
        model["cohort_location_parameterization"]=np.asarray("reference_transport_population_index")
    return model


def predict_respi_hb_landmark(model, cases=None, device="cpu"):
    device = torch.device(device if device == "cpu" or torch.cuda.is_available() else "cpu")
    case_ids = np.asarray(model["case_index"], dtype=int) if cases is None else np.asarray(cases, dtype=int)
    rows = pd.Index(np.asarray(model["case_index"], dtype=int)).get_indexer(case_ids)
    if np.any(rows < 0):
        raise ValueError("requested landmark case is absent from model")
    period = torch.as_tensor(np.asarray(model["period"], dtype=float), dtype=torch.float64, device=device)
    membership_np = np.asarray(model["membership"], dtype=float)
    average_np = membership_np / membership_np.sum(1, keepdims=True)
    average = torch.as_tensor(average_np, dtype=torch.float64, device=device)
    run_index = torch.as_tensor(np.asarray(model["run_index"], dtype=int), dtype=torch.long, device=device)
    output = {"posterior": [], "estimate": [], "source_period": [], "group_mean": [], "deviation": [], "cell_obs_loglik": []}
    for row in rows:
        theta = torch.as_tensor(np.asarray(model["param_theta"][row]), dtype=torch.float64, device=device)
        ll = torch.as_tensor(np.asarray(model["source_log_likelihood"][row]), dtype=torch.float64, device=device)
        dof = torch.as_tensor(np.maximum(np.asarray(model["source_event_count"][row]), 1.), dtype=torch.float64, device=device)
        metadata = json.loads(str(model["fit_metadata_json"][row]))
        base = None
        if "log_prior_mu_base" in model:
            base = {"log_prior_mu_base": model["log_prior_mu_base"][row],
                    "log_prior_sigma_base": model["log_prior_sigma_base"][row]}
        if "log_source_reference_potential" in model:
            base = {} if base is None else base
            base["log_source_reference_potential"] = model["log_source_reference_potential"][row]
        base={} if base is None else base
        base["source_conditional_law"]=str(model.get("source_conditional_law","gibbs"))
        with torch.no_grad():
            calibrated = _landmark_output(theta, ll, dof, average, run_index, period, float(metadata["reference_log_dof"]), base)
        for key in ["posterior", "estimate", "source_period", "group_mean", "deviation"]:
            output[key].append(_to_numpy(calibrated[key]))
        output["cell_obs_loglik"].append(np.asarray(model["source_log_likelihood"][row]))
    result = {key: np.stack(value) for key, value in output.items()}
    result["case_index"] = case_ids
    result["source_id"] = np.asarray(model["source_id"]).astype(str)
    return result


def save_respi_hb_model(model, path):
    path = Path(path)
    temporary = path.with_suffix(".pending.npz")
    np.savez_compressed(temporary, **model)
    temporary.replace(path)
    return path


import math
from typing import Dict, Optional

def _jc_log_normalize(x: torch.Tensor, dim: int) -> torch.Tensor:
    return x - torch.logsumexp(x, dim=dim, keepdim=True)


def _jc_group_sum(x: torch.Tensor, run_index: torch.Tensor, n_groups: int) -> torch.Tensor:
    out = torch.zeros((n_groups, x.shape[1]), dtype=x.dtype, device=x.device)
    return out.index_add(0, run_index, x)


def _jc_chunk_slices(n: int, chunk: int):
    for start in range(0, n, chunk):
        yield slice(start, min(start + chunk, n))


def _jc_cavity_log(
    messages: torch.Tensor,
    log_prior: torch.Tensor,
    run_index: torch.Tensor,
    n_groups: int,
) -> torch.Tensor:
    group = _jc_group_sum(messages, run_index, n_groups)
    return _jc_log_normalize(
        log_prior.unsqueeze(0) + group.index_select(0, run_index) - messages,
        dim=1,
    )


def _jc_pi_log(cavity_log,log_kernel,chunk):
    tiny=torch.finfo(cavity_log.dtype).tiny
    kernel=torch.exp(log_kernel)
    return torch.log((torch.exp(cavity_log)@kernel).clamp_min(tiny))


def _jc_ll_given_pi(pi_log,joint_loglik,mode,chunk):
    tiny=torch.finfo(joint_loglik.dtype).tiny
    offset=joint_loglik.flatten(1).max(dim=1).values
    value=torch.exp(joint_loglik-offset[:,None,None])
    prior=torch.exp(pi_log)
    if mode=="B":
        marginal=torch.bmm(prior[:,None,:],value).squeeze(1)
    elif mode=="F":
        marginal=torch.bmm(value,prior[:,:,None]).squeeze(2)
    else:
        raise ValueError("mode must be F or B")
    return torch.log(marginal.clamp_min(tiny))+offset[:,None]


def _jc_kernel_message(ll_log,log_kernel,chunk):
    tiny=torch.finfo(ll_log.dtype).tiny
    offset=ll_log.max(dim=1,keepdim=True).values
    value=torch.exp(ll_log-offset)@torch.exp(log_kernel).T
    return torch.log(value.clamp_min(tiny))+offset


def _jc_update_message(
    old: torch.Tensor,
    raw: torch.Tensor,
    damping: float,
    first: bool,
) -> torch.Tensor:
    if first:
        return _jc_log_normalize(raw, dim=1)
    return _jc_log_normalize((1.0 - damping) * old + damping * raw, dim=1)


def _jc_require_float(name: str, x: torch.Tensor, dtype: torch.dtype, device: torch.device) -> None:
    if not x.is_floating_point():
        raise TypeError(f"{name} must be floating point")
    if x.dtype != dtype:
        raise TypeError(f"{name} dtype {x.dtype} != {dtype}")
    if x.device != device:
        raise ValueError(f"{name} device {x.device} != {device}")


def dual_cohort_cavity_sum_product(
    joint_loglik: torch.Tensor,
    run_index: torch.Tensor,
    log_kernel_F: torch.Tensor,
    log_prior_F: torch.Tensor,
    log_kernel_B: torch.Tensor,
    log_prior_B: torch.Tensor,
    *,
    record_chunk: Optional[int] = None,
    n_rounds: int = 6,
    damping: float = 0.5,
) -> Dict[str, torch.Tensor]:
    """Run BG-first dual-cohort cavity sum-product with self messages removed."""
    if joint_loglik.ndim != 3:
        raise ValueError("joint_loglik must have shape [N, P, Q]")
    n, n_p, n_q = joint_loglik.shape
    if n < 1:
        raise ValueError("N must be positive")
    if run_index.ndim != 1 or run_index.shape[0] != n:
        raise ValueError("run_index must have shape [N]")
    if run_index.is_floating_point() or run_index.is_complex():
        raise TypeError("run_index must be integer valued")
    run_index = run_index.to(device=joint_loglik.device, dtype=torch.long)
    if int(run_index.min().item()) < 0:
        raise ValueError("run_index must be nonnegative")
    n_groups = int(run_index.max().item()) + 1

    if log_kernel_F.ndim != 2 or log_kernel_F.shape[1] != n_p:
        raise ValueError("log_kernel_F must have shape [A, P]")
    a_dim = log_kernel_F.shape[0]
    if a_dim < 1:
        raise ValueError("A must be positive")
    if log_prior_F.ndim != 1 or log_prior_F.shape[0] != a_dim:
        raise ValueError("log_prior_F must have shape [A]")
    if log_kernel_B.ndim != 2 or log_kernel_B.shape[1] != n_q:
        raise ValueError("log_kernel_B must have shape [B, Q]")
    b_dim = log_kernel_B.shape[0]
    if b_dim < 1:
        raise ValueError("B must be positive")
    if log_prior_B.ndim != 1 or log_prior_B.shape[0] != b_dim:
        raise ValueError("log_prior_B must have shape [B]")
    if n_p < 1 or n_q < 1:
        raise ValueError("P and Q must be positive")

    dtype = joint_loglik.dtype
    device = joint_loglik.device
    _jc_require_float("joint_loglik", joint_loglik, dtype, device)
    _jc_require_float("log_kernel_F", log_kernel_F, dtype, device)
    _jc_require_float("log_prior_F", log_prior_F, dtype, device)
    _jc_require_float("log_kernel_B", log_kernel_B, dtype, device)
    _jc_require_float("log_prior_B", log_prior_B, dtype, device)

    if n_rounds < 1:
        raise ValueError("n_rounds must be positive")
    if not (0.0 <= float(damping) <= 1.0):
        raise ValueError("damping must be in [0, 1]")
    if record_chunk is None:
        chunk = n
    else:
        if not isinstance(record_chunk, int) or record_chunk < 1:
            raise ValueError("record_chunk must be a positive int or None")
        chunk = min(int(record_chunk), n)

    m_f = torch.full((n, a_dim), -math.log(float(a_dim)), dtype=dtype, device=device)
    m_b = torch.full((n, b_dim), -math.log(float(b_dim)), dtype=dtype, device=device)

    for round_idx in range(n_rounds):
        # B update first, using the current F cavity.
        cav_f = _jc_cavity_log(m_f, log_prior_F, run_index, n_groups)
        pi_f = _jc_pi_log(cav_f, log_kernel_F, chunk)
        ll_b = _jc_ll_given_pi(pi_f, joint_loglik, "B", chunk)
        raw_b = _jc_kernel_message(ll_b, log_kernel_B, chunk)
        m_b = _jc_update_message(m_b, raw_b, float(damping), first=(round_idx == 0))

        # Then F update, using the just-updated B messages.
        cav_b = _jc_cavity_log(m_b, log_prior_B, run_index, n_groups)
        pi_b = _jc_pi_log(cav_b, log_kernel_B, chunk)
        ll_f = _jc_ll_given_pi(pi_b, joint_loglik, "F", chunk)
        raw_f = _jc_kernel_message(ll_f, log_kernel_F, chunk)
        m_f = _jc_update_message(m_f, raw_f, float(damping), first=(round_idx == 0))

    # Final cavities use the final messages and subtract each row's self message.
    cav_f = _jc_cavity_log(m_f, log_prior_F, run_index, n_groups)
    pi_f = _jc_pi_log(cav_f, log_kernel_F, chunk)
    cav_b = _jc_cavity_log(m_b, log_prior_B, run_index, n_groups)
    pi_b = _jc_pi_log(cav_b, log_kernel_B, chunk)

    group_f = _jc_group_sum(m_f, run_index, n_groups)
    group_b = _jc_group_sum(m_b, run_index, n_groups)
    fg_cohort = torch.exp(_jc_log_normalize(log_prior_F.unsqueeze(0) + group_f, dim=1))
    bg_cohort = torch.exp(_jc_log_normalize(log_prior_B.unsqueeze(0) + group_b, dim=1))

    fg_parts = []
    bg_parts = []
    logfg_parts=[]
    logbg_parts=[]
    logz_parts = []
    for sl in _jc_chunk_slices(n, chunk):
        log_joint = (
            joint_loglik[sl]
            + pi_f[sl].unsqueeze(2)
            + pi_b[sl].unsqueeze(1)
        )
        logz = torch.logsumexp(torch.logsumexp(log_joint, dim=2), dim=1)
        logfg=torch.logsumexp(log_joint,dim=2)-logz.unsqueeze(1)
        logbg=torch.logsumexp(log_joint,dim=1)-logz.unsqueeze(1)
        logfg_parts.append(logfg);logbg_parts.append(logbg)
        fg_parts.append(logfg.exp());bg_parts.append(logbg.exp())
        logz_parts.append(logz)

    return {
        "fg_marginal": torch.cat(fg_parts, dim=0),
        "bg_marginal": torch.cat(bg_parts, dim=0),
        "fg_log_marginal":torch.cat(logfg_parts,dim=0),
        "bg_log_marginal":torch.cat(logbg_parts,dim=0),
        "fg_cohort_posterior": fg_cohort,
        "bg_cohort_posterior": bg_cohort,
        "mF": m_f,
        "mB": m_b,
        "log_normalizer": torch.cat(logz_parts, dim=0),
    }


def _joint_source_grid(period,params):
    if str(params.get("source_conditional_law","normalized"))=="reference_transport":
        transport=params if "log_reference_transport_kernel" in params else reference_transport_period_kernel(_to_numpy(period),_to_numpy(params.get("log_source_reference_potential",np.zeros(len(period)))))
        logk=_as_float_tensor(transport["log_reference_transport_kernel"],device=period.device)
        mu=_as_float_tensor(transport["log_reference_transport_prior"],device=period.device)
        sigma=F.log_softmax(_as_float_tensor(params.get("sigma_disp_logits",np.zeros(len(HB_SIGMA_FRACTIONS))),device=period.device),dim=0)
        return logk.reshape(-1,len(period)),(mu[:,None]+sigma[None,:]).reshape(-1)
    logk=_period_logpi_within(period,params.get("sigma_dispersion_fraction",HB_SIGMA_FRACTIONS))
    rho=_as_float_tensor(params.get("log_source_reference_potential",np.zeros(len(period))),device=period.device)
    logk=logk+rho[None,None,:]
    logk=logk-torch.logsumexp(logk,dim=2,keepdim=True)
    spline=_as_float_tensor(params.get("spline_weights",np.zeros(5)),device=period.device)
    basis=_as_float_tensor(spline_design_matrix(_to_numpy(period),n_basis=len(spline)),device=period.device)
    mu=F.log_softmax(_as_float_tensor(params.get("log_prior_mu_base",np.zeros(len(period))),device=period.device)+basis@spline,dim=0)
    sigma=F.log_softmax(_as_float_tensor(params.get("log_prior_sigma_base",np.zeros(len(HB_SIGMA_FRACTIONS))),device=period.device)
                        +_as_float_tensor(params.get("sigma_disp_logits",np.zeros(len(HB_SIGMA_FRACTIONS))),device=period.device),dim=0)
    return logk.reshape(-1,len(period)),(mu[:,None]+sigma[None,:]).reshape(-1)


def replace_foreground_marginal(local_pair_loglik,foreground_message):
    """Conditional No BG|FG times one learned FG source potential.

    A row-constant foreground message replaces the No foreground marginal.
    The retained normalized BG|FG factor is not another independent FG sensor.
    Call only after any simultaneous-sensor multiplication for a physical source.
    """
    return local_pair_loglik-torch.logsumexp(local_pair_loglik,dim=2,keepdim=True)+foreground_message


def mix_foreground_marginal(local_pair_loglik, foreground_message, source_logit):
    # Competing conditional observation laws, not independent No sensors.
    # Keep No's BG|FG. Its normalized FG marginal and the normalized source
    # measurement form a linear pool with a learned logistic branch probability.
    # Linear pooling is established (Gneiting & Ranjan, arXiv:1106.1638); this
    # conditional graph construction does not assert automatic calibration.
    # Call after combining simultaneous sensors of one physical source.
    if source_logit is None:
        raise ValueError('source observation competition needs its learned logit')
    raw_fg = torch.logsumexp(local_pair_loglik, dim=2)
    raw_probability = raw_fg - torch.logsumexp(raw_fg, dim=1, keepdim=True)
    source_fg = foreground_message[:, :, 0]
    source_probability = source_fg - torch.logsumexp(source_fg, dim=1, keepdim=True)
    logit = torch.as_tensor(source_logit, dtype=local_pair_loglik.dtype,
                            device=local_pair_loglik.device).reshape(-1, 1)
    mixed = torch.logaddexp(F.logsigmoid(-logit) + raw_probability,
                           F.logsigmoid(logit) + source_probability)
    return local_pair_loglik - raw_fg[:, :, None] + mixed[:, :, None]


def apply_joint_source_cohort_calibrator(joint_loglik,effective_dof,average,run_index,period,foreground_params,background_params=None,log_components=None,log_single_bins=None,log_pair_bins=None,cohort_inference="loopy",return_period_joint=False,source_observation_grouping="independent_records",recover_cell_scales=True,source_recognition_message=None,source_recognition_coupling="product",source_recognition_logit=None):
    """Cavity inference with a declared mapping from observations to physical sources."""
    if return_period_joint and cohort_inference != "exact_local_scale":
        raise ValueError("return_period_joint requires exact_local_scale inference")
    device=joint_loglik.device
    period=_as_float_tensor(period,device=device)
    run_index=_as_index_tensor(run_index,device=device)
    average=_as_float_tensor(average,device=device)
    dof=_as_float_tensor(effective_dof,device=device).clamp_min(1.)
    beta=torch.exp(foreground_params["gamma0"]+foreground_params["gamma1"]*(torch.log(dof)-foreground_params["reference_log_dof"]))
    if source_observation_grouping not in {'independent_records','shared_within_run'}:
        raise ValueError('unknown physical source/observation mapping')
    if source_observation_grouping=='shared_within_run' and (cohort_inference!='exact_local_scale' or log_components is not None):
        raise ValueError('shared simultaneous sources use exact source-clock inference without a separate BG phase parent')
    kf,pf=_joint_source_grid(period,foreground_params)
    bg={"source_conditional_law":foreground_params.get("source_conditional_law","normalized")} if background_params is None else background_params
    kb,pb=_joint_source_grid(period,bg)
    phase_coupled=log_components is not None
    if source_recognition_coupling not in {"product","replace_fg_marginal","hierarchical_transport","mixture_fg_marginal","conditional_wave_density"}:
        raise ValueError("unknown source recognition coupling")
    if source_recognition_coupling in {"replace_fg_marginal","hierarchical_transport","mixture_fg_marginal","conditional_wave_density"} and (cohort_inference!="exact_local_scale" or phase_coupled or source_recognition_message is None):
        raise ValueError("foreground marginal replacement requires an explicit source message and exact local source inference")
    if cohort_inference=="exact_local_scale":
        if phase_coupled:
            raise ValueError("exact_local_scale does not infer a shared BG phase latent")
        from respi_hb_exact import exact_collapsed_dual_cohort_sum_product
        S=len(HB_SIGMA_FRACTIONS);M=len(period)
        component_F=kf.reshape(M,S,M);component_B=kb.reshape(M,S,M)
        prior_F=pf.reshape(M,S);prior_B=pb.reshape(M,S)
        mu_F=torch.logsumexp(prior_F,dim=1);mu_B=torch.logsumexp(prior_B,dim=1)
        weight_F=prior_F-mu_F[:,None];weight_B=prior_B-mu_B[:,None]
        mix_F=torch.logsumexp(component_F+weight_F[:,:,None],dim=1)
        mix_B=torch.logsumexp(component_B+weight_B[:,:,None],dim=1)
        local=joint_loglik*beta[:,None,None];source_run=run_index;observation_inverse=None
        source_local=(None if source_recognition_message is None else source_recognition_message if source_recognition_coupling=="conditional_wave_density" else source_recognition_message*beta[:,None,None])
        if source_observation_grouping=='shared_within_run':
            # Simultaneous sensors multiply observation factors for one shared
            # FG/BG period pair. The source prior enters once, not once per lead.
            source_run,observation_inverse=torch.unique(run_index,sorted=True,return_inverse=True)
            local=local.new_zeros((len(source_run),)+local.shape[1:]).index_add(0,observation_inverse,local)
            if source_local is not None:
                source_local=source_local.new_zeros((len(source_run),)+source_local.shape[1:]).index_add(0,observation_inverse,source_local)
        if source_recognition_coupling=="hierarchical_transport":
            from respi_hb_exact import exact_record_kernel_dual_cohort_sum_product
            # No source score is allowed to repeat its shared cohort bias N
            # times. Its centered private part enters the record's normalized
            # transport; its common part enters the source-cohort parent once.
            source_score=source_local[:,:,0]
            group_count=torch.bincount(source_run,minlength=average.shape[0]).to(source_score.dtype)
            common=source_score.new_zeros((average.shape[0],source_score.shape[1])).index_add(0,source_run,source_score)
            common=common/group_count.clamp_min(1.)[:,None]
            private=source_score-common.index_select(0,source_run)
            record_F=mix_F[None]+private[:,None,:]
            record_F=record_F-torch.logsumexp(record_F,dim=2,keepdim=True)
            group_F=mu_F[None]+torch.logsumexp(mix_F[None]+common[:,None,:],dim=2)
            component_record_F=(record_F[:,:,None,:]+(component_F+weight_F[:,:,None]-mix_F[:,None,:])[None] if recover_cell_scales else None)
            component_mass_B=(component_B+weight_B[:,:,None] if recover_cell_scales else None)
            belief=exact_record_kernel_dual_cohort_sum_product(local,source_run,record_F,group_F,mix_B,mu_B,
                record_component_log_mass_F=component_record_F,component_log_mass_B=component_mass_B,
                record_chunk=64,checkpoint_groups=True,return_period_joint=bool(return_period_joint))
        else:
            if source_recognition_coupling=="replace_fg_marginal":
                # Normalize AFTER multiplying simultaneous sensors: one physical
                # source has one No conditional BG|FG and one learned FG message.
                local=replace_foreground_marginal(local,source_local)
            elif source_recognition_coupling=="mixture_fg_marginal":
                local=mix_foreground_marginal(local,source_local,source_recognition_logit)
            elif source_recognition_coupling=="conditional_wave_density":
                # The learned density tilt corrects the No support once. Its
                # normalized training already used No; never add q0 again or
                # apply a signed source power / second measurement temperature.
                local=local+source_local
            belief=exact_collapsed_dual_cohort_sum_product(local,source_run,mix_F,mu_F,mix_B,mu_B,
                record_chunk=64,checkpoint_groups=True,component_log_kernel_F=component_F if recover_cell_scales else None,component_log_weight_F=weight_F if recover_cell_scales else None,
                component_log_kernel_B=component_B if recover_cell_scales else None,component_log_weight_B=weight_B if recover_cell_scales else None,
                return_period_joint=bool(return_period_joint))
        if observation_inverse is not None:
            for key in ('fg_marginal','bg_marginal','fg_log_marginal','bg_log_marginal','log_normalizer',
                        'fg_cell_scale_log_responsibility','fg_cell_scale_responsibility',
                        'bg_cell_scale_log_responsibility','bg_cell_scale_responsibility',
                        'period_joint_log_marginal','period_joint_marginal'):
                if key in belief:belief[key]=belief[key].index_select(0,observation_inverse)
    elif not phase_coupled:
        belief=dual_cohort_cavity_sum_product(joint_loglik*beta[:,None,None],run_index,kf,pf,kb,pb,record_chunk=64)
    else:
        components=log_components+(beta-1.)[None,:,None,None]*joint_loglik[None,:,:,:]
        logkernel=torch.log(_as_float_tensor(bg["phase_kernel"],device=device))
        phaseprior=_as_float_tensor(bg["phase_log_prior"],device=device)
        belief=source_state_period_phase_cavity_sum_product(components,run_index,kf,pf,kb,pb,
            log_single_bins,log_pair_bins,logkernel,phaseprior,record_chunk=16)
    posterior=belief["fg_marginal"];background=belief["bg_marginal"]
    estimate=posterior@period;group_mean=average@estimate
    nf=average.shape[0]-belief["fg_cohort_posterior"].shape[0]
    if nf>0:
        fprior=mu_F if cohort_inference=="exact_local_scale" else pf
        bprior=mu_B if cohort_inference=="exact_local_scale" else pb
        belief["fg_cohort_posterior"]=torch.cat([belief["fg_cohort_posterior"],torch.exp(fprior)[None,:].expand(nf,-1)],dim=0)
        belief["bg_cohort_posterior"]=torch.cat([belief["bg_cohort_posterior"],torch.exp(bprior)[None,:].expand(nf,-1)],dim=0)
    if cohort_inference=="exact_local_scale":
        fg_mu=belief["fg_cohort_posterior"];bg_mu=belief["bg_cohort_posterior"]
        if recover_cell_scales:
            fg_cell_scale=belief["fg_cell_scale_responsibility"];bg_cell_scale=belief["bg_cell_scale_responsibility"]
            present=average.sum(1)>0.
            fg_sigma=torch.where(present[:,None],average@fg_cell_scale,torch.full_like(average@fg_cell_scale,torch.nan))
            bg_sigma=torch.where(present[:,None],average@bg_cell_scale,torch.full_like(average@bg_cell_scale,torch.nan))
    else:
        fg_group=belief["fg_cohort_posterior"].reshape(-1,len(period),len(HB_SIGMA_FRACTIONS))
        bg_group=belief["bg_cohort_posterior"].reshape(-1,len(period),len(HB_SIGMA_FRACTIONS))
        fg_mu=fg_group.sum(2);bg_mu=bg_group.sum(2);fg_sigma=fg_group.sum(1);bg_sigma=bg_group.sum(1)
    result={"posterior":posterior,"estimate":estimate,"source_period":estimate,
            "group_mean":group_mean,"calibrated_mean_target":group_mean,"deviation":estimate-group_mean[run_index],
            "background_posterior":background,"background_period":background@period,
            "cohort_mu_posterior":fg_mu,"background_mu_posterior":bg_mu,
            "likelihood_temperature":beta}
    if cohort_inference!="exact_local_scale" or recover_cell_scales:
        result.update(cohort_sigma_posterior=fg_sigma,background_sigma_posterior=bg_sigma)
    if cohort_inference=="exact_local_scale" and recover_cell_scales:
        result.update(cell_scale_responsibility=fg_cell_scale,background_cell_scale_responsibility=bg_cell_scale,
                      cohort_cell_scale_responsibility_mean=fg_sigma,background_cell_scale_responsibility_mean=bg_sigma)
    if "fg_log_marginal" in belief:
        result["log_posterior"]=belief["fg_log_marginal"]
        result["background_log_posterior"]=belief["bg_log_marginal"]
    if return_period_joint:
        log_evidence = belief["group_log_evidence"]
        if len(log_evidence) < average.shape[0]:
            log_evidence = torch.cat([log_evidence, log_evidence.new_zeros(average.shape[0] - len(log_evidence))])
        result.update(period_joint_marginal=belief["period_joint_marginal"],
                      period_joint_log_marginal=belief["period_joint_log_marginal"],
                      group_log_evidence=log_evidence,
                      used_joint_log_potential=((local if observation_inverse is None else local.index_select(0,observation_inverse))
                          if cohort_inference=="exact_local_scale" else joint_loglik * beta[:, None, None]))
    if phase_coupled:
        phase=belief["bg_phase_cohort_posterior"]
        if nf>0:
            prior=F.softmax(_as_float_tensor(bg["phase_log_prior"],device=device),dim=0)
            phase=torch.cat([phase,prior[None,:].expand(nf,-1)],dim=0)
        result["background_phase_posterior"]=phase
    return result


def _source_joint_observation(observed,return_branches=False,stable=False):
    """Target-uninformative, target-only, and target-plus-background factors."""
    logstate=observed["cell_state_logprob"]
    n,k=observed["single_loglik"].shape
    uniform=-np.log(k)
    background=(observed["background_log_posterior"] if stable and "background_log_posterior" in observed
                else torch.log(observed["background_posterior"].clamp_min(torch.finfo(torch.float64).tiny)))
    branches=torch.stack([
        logstate[:,0,None,None]+uniform+background[:,None,:].expand(n,k,k),
        logstate[:,1,None,None]+observed["single_loglik"][:,:,None].expand(n,k,k)+uniform,
        logstate[:,2,None,None]+observed["two_clock_joint_loglik"]],dim=0)
    joint=torch.logsumexp(branches,dim=0)
    return (joint,branches) if return_branches else joint





def fit_wave_reference_population_marginal(period,item,maxiter=900):
    """Likelihood-deconvolved Gaussian source population, not a mean posterior.

    Every legal reference contributes log sum_T pi(T;mu,sigma)L_ref(T).
    A period-flat source measurement carries exactly no population information;
    it is not inserted as a uniformly distributed biological period observation.
    The variance floor is only the existing finite-grid resolution variance.
    """
    from scipy.optimize import minimize
    from scipy.special import logsumexp
    from scipy.stats import norm
    if item is None or not len(item.get('row_index',[])):
        return None,{'active':False,'reference_kind':'source_wave_measurement_marginal_gaussian_population'}
    p=np.asarray(period,float);ll=np.asarray(item['loglik'],float);weight=np.asarray(item['weight'],float)
    weight=weight/weight.sum();ll=ll-logsumexp(ll,axis=1,keepdims=True)
    metadata={'reference_kind':'source_wave_measurement_marginal_gaussian_population',
        'reference_row_count':len(ll),'effective_training_units':len(np.unique(np.asarray(item['independent_unit']).astype(str))),
        'independent_source_count':len(np.unique(np.column_stack([np.asarray(item['independent_unit']).astype(str),np.asarray(item['source_id']).astype(str)]),axis=0)),
        'reference_query_rows_used':0,'measurement_flat_rows':int(np.sum(np.ptp(ll,axis=1)==0.))}
    if np.all(np.ptp(ll,axis=1)==0.):
        return None,dict(metadata,active=False,reason='all source period measurements are uninformative')
    rbar=weight@np.exp(ll);rbar/=rbar.sum()
    mean=float(rbar@p);variance=float(rbar@((p-mean)**2))
    edges=np.empty(len(p)+1);edges[1:-1]=.5*(p[1:]+p[:-1]);edges[0]=p[0]-.5*(p[1]-p[0]);edges[-1]=p[-1]+.5*(p[-1]-p[-2])
    resolution=float(np.mean(np.diff(edges)**2/12.));initial=np.asarray([mean,.5*np.log(max(variance,resolution))])
    def objective(value,return_mass=False):
        mu,logscale=value;scale=np.exp(logscale);z=(edges-mu)/scale;pdf=norm.pdf(z)
        mass=np.diff(norm.cdf(z));active=mass>np.finfo(float).tiny
        derivative=np.column_stack([(pdf[:-1]-pdf[1:])/scale,z[:-1]*pdf[:-1]-z[1:]*pdf[1:]])
        derivative=np.where(active[:,None],derivative,0.);mass=np.maximum(mass,np.finfo(float).tiny);total=mass.sum()
        logmass=np.log(mass)-np.log(total);dlog=derivative/mass[:,None]-derivative.sum(0)[None]/total
        if return_mass:return logmass
        joint=ll+logmass[None];evidence=logsumexp(joint,axis=1);responsibility=np.exp(joint-evidence[:,None])
        return float(-weight@evidence),-weight@(responsibility@dlog)
    fit=minimize(objective,initial,jac=True,method='L-BFGS-B',bounds=[(float(p.min()),float(p.max())),(.5*np.log(resolution),None)],
        options={'maxiter':int(maxiter),'ftol':1e-12,'gtol':1e-8})
    logmass=objective(fit.x,True);mass=np.exp(logmass);fitted_mean=float(mass@p)
    metadata.update(active=True,success=bool(fit.success),iterations=int(fit.nit),
        rbar_mean_h=mean,rbar_variance_h2=variance,mean=fitted_mean,variance=float(mass@((p-fitted_mean)**2)),
        gaussian_location=float(fit.x[0]),gaussian_scale=float(np.exp(fit.x[1])),resolution_variance=resolution,
        rbar_negative_measurement_loglik=float(-weight@logsumexp(ll+np.log(rbar)[None],axis=1)),
        population_negative_measurement_loglik=float(fit.fun))
    return logmass,metadata

def _wave_reference_population(item):
    if item is None or not len(item.get("row_index",[])):
        return None
    ll=np.asarray(item["loglik"],dtype=float)
    weight=np.asarray(item["weight"],dtype=float)
    mass=np.sum(np.exp(ll)*weight[:,None],axis=0)
    mass=np.maximum(mass,np.finfo(float).tiny);mass/=mass.sum()
    return np.log(mass)


def _independent_joint_source_posterior(joint_loglik,dof,average,run,period,fgparams,bgparams):
    beta=torch.exp(fgparams["gamma0"]+fgparams["gamma1"]*(torch.log(dof.clamp_min(1.))-fgparams["reference_log_dof"]))
    rf=_as_float_tensor(fgparams.get("log_source_reference_potential",np.zeros(len(period))),device=period.device)
    rb=_as_float_tensor(bgparams.get("log_source_reference_potential",np.zeros(len(period))),device=period.device)
    score=beta[:,None,None]*joint_loglik+rf[None,:,None]+rb[None,None,:]
    logq=F.log_softmax(score.flatten(1),dim=1).reshape(score.shape)
    logpf=torch.logsumexp(logq,dim=2);logpb=torch.logsumexp(logq,dim=1)
    pf=logpf.exp();pb=logpb.exp();estimate=pf@period;mean=average@estimate;g=average.shape[0]
    mu=torch.full((g,len(period)),1./len(period),dtype=torch.float64,device=period.device)
    sigma=torch.full((g,len(HB_SIGMA_FRACTIONS)),1./len(HB_SIGMA_FRACTIONS),dtype=torch.float64,device=period.device)
    return {"posterior":pf,"log_posterior":logpf,"background_log_posterior":logpb,"estimate":estimate,"source_period":estimate,"group_mean":mean,"calibrated_mean_target":mean,
            "deviation":estimate-mean[run],"background_posterior":pb,"background_period":pb@period,
            "cohort_mu_posterior":mu,"cohort_sigma_posterior":sigma,"likelihood_temperature":beta}


def evidence_preserving_source_labels(logjoint,source_joint_score,weight):
    """Change source labels, preserving each unordered pair and its diagonal."""
    source_logit=source_joint_score-source_joint_score.transpose(-1,-2)
    role_logit=logjoint-logjoint.transpose(-1,-2)+weight*source_logit
    return torch.logaddexp(logjoint,logjoint.transpose(-1,-2))+F.logsigmoid(role_logit)


def _calibrate_source_observation(observed,bundle,period,params,mode,joint_source=False,background_params=None,
                                  return_period_joint=False,generation_payload=None,trajectory_encoder_weight=None,require_generation_joint=False,recover_cell_scales=True):
    law = observed.get("observation_law", "legacy")
    if law in HB_GENERATOR_LAWS:
        if generation_payload is None or trajectory_encoder_weight is None:
            raise ValueError("reference_supervised_generator requires this input's validated generation payload and encoder weight")
        if not joint_source or params.get("cohort_inference", "loopy") != "exact_local_scale" or mode != "full":
            raise ValueError("reference_supervised_generator requires full exact_local_scale joint-source inference")
        return_period_joint = bool(return_period_joint or require_generation_joint)
    if return_period_joint and (not joint_source or mode == "no_eb_hierarchy"):
        raise ValueError("return_period_joint requires active exact joint-source cohort inference")
    if law in HB_OWN_MEASUREMENT_LAWS:
        params=dict(params,gamma0=torch.zeros_like(_as_float_tensor(params["gamma0"])),
                    gamma1=torch.zeros_like(_as_float_tensor(params["gamma1"])))
    if law in HB_GENERATOR_LAWS and generation_payload.get("metadata",{}).get("source_recognition_coupling") in {"joint_sensor","joint_sensor_roles"}:
        if require_generation_joint:
            raise ValueError("the direct Schur sensor is an observation law, not a coefficient-generator ELBO")
        if "source_count_probability" not in generation_payload:
            raise ValueError("the typed Schur sensor needs this current input's count-state diagnostic")
        # Own-measurement beta has ALREADY been applied inside the old raw
        # observation. Here that old observation is discarded. Reuse its beta
        # value once on the new raw conditional GP density; params.gamma is
        # zero for this law and must not temper it again at the cohort layer.
        beta=observed["measurement_temperature"]
        logjoint=generation_payload["encoder_message"]*beta[:,None,None]
        if generation_payload["metadata"]["source_recognition_coupling"]=="joint_sensor_roles":
            # Conditional source labelling, not another observation factor.
            # At weight zero this is exactly the direct GP. For every ordered
            # pair, exp(L_new[F,B])+exp(L_new[B,F]) is conserved, and the
            # cofrequency diagonal is unchanged. Source features act only on
            # the label odds of the observed unordered pair.
            old_joint=_source_joint_observation(observed,stable=True)
            logjoint=evidence_preserving_source_labels(logjoint,old_joint,trajectory_encoder_weight)
        probability=generation_payload["source_count_probability"]
        logstate=torch.log(probability.clamp_min(torch.finfo(probability.dtype).tiny))
        fg=torch.logsumexp(logjoint,dim=2);bglog=torch.logsumexp(logjoint,dim=1)
        fg_norm=fg-torch.logsumexp(fg,dim=1,keepdim=True)
        bg_norm=bglog-torch.logsumexp(bglog,dim=1,keepdim=True)
        pair_norm=logjoint-torch.logsumexp(logjoint.flatten(1),dim=1)[:,None,None]
        group_probability=bundle["average"]@probability
        observed.update(loglik=fg-np.log(len(period)),single_loglik=fg_norm,
            two_clock_joint_loglik=pair_norm,two_clock_loglik=torch.logsumexp(pair_norm,dim=2),
            cell_state_logprob=logstate,cell_m0_prob=probability[:,0],cell_m1_prob=probability[:,1],cell_m2_prob=probability[:,2],
            cohort_regime_prob=group_probability[:,2],cohort_state_logprob=torch.log(group_probability.clamp_min(torch.finfo(probability.dtype).tiny)),
            background_posterior=bg_norm.exp(),background_log_posterior=bg_norm,
            source_sensor_measurement_temperature=beta,
            source_sensor_state_probability=probability)
        return apply_joint_source_cohort_calibrator(logjoint,bundle["effective_dof"],bundle["average"],bundle["run_index"],period,params,
            {} if background_params is None else background_params,cohort_inference=params.get("cohort_inference","loopy"),
            return_period_joint=return_period_joint,source_observation_grouping=bundle.get("source_observation_grouping","independent_records"),
            recover_cell_scales=recover_cell_scales)
    if joint_source:
        bg={} if background_params is None else background_params
        components=None
        stable=params.get("source_conditional_law")=="reference_transport" or "phase_log_prior" in bg
        if "phase_log_prior" in bg and mode!="no_eb_hierarchy":
            logjoint,components=_source_joint_observation(observed,return_branches=True,stable=True)
        else:
            logjoint=_source_joint_observation(observed,stable=stable)
        source_recognition_message=None;source_recognition_coupling="product";source_recognition_logit=None
        if law in HB_GENERATOR_LAWS:
            source_recognition_coupling=generation_payload.get("metadata",{}).get("source_recognition_coupling","product")
            if source_recognition_coupling in {"replace_fg_marginal","hierarchical_transport","mixture_fg_marginal","conditional_wave_density"} and require_generation_joint:
                raise ValueError("conditional source marginal replacement is recognition-only, not a coefficient-generator ELBO")
            message = generation_payload["encoder_message"]
            if message.shape != logjoint.shape:
                raise ValueError("generation encoder_message does not match the current recognition period axes")
            # A recognition feature, outside measurement temperature; not a second No likelihood.
            if law == "state_conditioned_generator":
                weight = observed["trajectory_encoder_weight"][:, None, None]
            else:
                weight = trajectory_encoder_weight
            if source_recognition_coupling=="conditional_wave_density":
                source_recognition_message=message
            elif source_recognition_coupling=="mixture_fg_marginal":
                # The same scalar is now a branch logit, never a signed source power.
                source_recognition_message=message
                source_recognition_logit=weight
            elif source_recognition_coupling in {"replace_fg_marginal","hierarchical_transport"}:
                source_recognition_message=weight*message
            else:
                logjoint = logjoint + weight * message
        if mode=="no_eb_hierarchy":
            independent=_independent_joint_source_posterior(logjoint,bundle["effective_dof"],bundle["average"],bundle["run_index"],period,params,bg)
            if params.get("cohort_inference","loopy")=="exact_local_scale":
                n=len(logjoint);g=bundle["average"].shape[0];S=len(HB_SIGMA_FRACTIONS)
                cell=logjoint.new_full((n,S),torch.nan);group=logjoint.new_full((g,S),torch.nan)
                independent.update(cell_scale_responsibility=cell,background_cell_scale_responsibility=cell,
                    cohort_cell_scale_responsibility_mean=group,background_cell_scale_responsibility_mean=group,
                    cohort_sigma_posterior=group,background_sigma_posterior=group)
            return independent
        return apply_joint_source_cohort_calibrator(logjoint,bundle["effective_dof"],bundle["average"],bundle["run_index"],period,params,bg,
            log_components=components,log_single_bins=bundle.get("single_background_phase_log_bins"),
            log_pair_bins=bundle.get("conditional_background_phase_log_bins"),cohort_inference=params.get("cohort_inference","loopy"),
            return_period_joint=return_period_joint,source_observation_grouping=bundle.get("source_observation_grouping","independent_records"),recover_cell_scales=recover_cell_scales,
            source_recognition_message=source_recognition_message,source_recognition_coupling=source_recognition_coupling,source_recognition_logit=source_recognition_logit)
    if mode=="no_eb_hierarchy":
        return _apply_independent_period_posterior(observed["loglik"],bundle["effective_dof"],bundle["average"],bundle["run_index"],period,
                                                  params["gamma0"],params["gamma1"],params["reference_log_dof"],params.get("log_source_reference_potential"))
    return apply_hierarchical_cohort_calibrator(observed["loglik"],bundle["effective_dof"],bundle["average"],bundle["run_index"],period,params)


def _archive_background_params(model,row):
    if not bool(model.get("joint_source_cohort",False)):
        return {}
    params={key:np.asarray(model['background_'+key][row]) for key in
            ("log_prior_mu_base","log_prior_sigma_base","log_source_reference_potential")}
    params["source_conditional_law"]=str(model.get("source_conditional_law","normalized"))
    if bool(model.get("background_phase_coupling",False)):
        params.update({"phase_log_prior":np.asarray(model["background_phase_log_prior"][row]),
                       "phase_kernel":np.asarray(model["background_phase_kernel"])})
    return params



import math
from typing import Dict, Optional





























from torch.utils.checkpoint import checkpoint

def _ls_lse(x,dim,keepdim=False):
    supported=torch.isfinite(x).any(dim=dim,keepdim=True)
    safe=torch.where(supported,x,torch.zeros_like(x))
    value=torch.logsumexp(safe,dim=dim,keepdim=True)
    value=torch.where(supported,value,torch.full_like(value,-torch.inf))
    if keepdim:
        return value
    dims=(dim,) if isinstance(dim,int) else tuple(dim)
    for axis in sorted((d if d>=0 else x.ndim+d for d in dims),reverse=True):
        value=value.squeeze(axis)
    return value


def _ls_norm(x,dim=1):
    z=_ls_lse(x,dim,keepdim=True)
    valid=torch.isfinite(z)
    return torch.where(valid,x-torch.where(valid,z,torch.zeros_like(z)),torch.full_like(x,-torch.inf))


def _ls_group_sum(x,run,groups):
    return x.new_zeros((groups,x.shape[1])).index_add(0,run,x)


def _ls_cavity(message,prior,run,groups):
    finite=torch.isfinite(message)
    value=torch.where(finite,message,torch.zeros_like(message))
    total=_ls_group_sum(value,run,groups)
    missing=_ls_group_sum((~finite).to(message.dtype),run,groups)
    other=missing[run]-(~finite).to(message.dtype)
    raw=prior[None,:]+total[run]-value
    return _ls_norm(torch.where(other>0.,torch.full_like(raw,-torch.inf),raw))


def _ls_damp(old,raw,amount,first):
    if first or amount==1.:
        return _ls_norm(raw)
    if amount==0.:
        return old
    return _ls_norm((1.-amount)*old+amount*raw)


def _ls_call(function,args,enabled):
    if enabled and torch.is_grad_enabled() and any(x.requires_grad for x in args):
        return checkpoint(function,*args,use_reentrant=False,preserve_rng_state=False)
    return function(*args)


def _ls_period_batch(cavity,kernel):
    return _ls_lse(cavity[:,:,None]+kernel[None,:,:],1)


def _ls_phase_message_batch(components,pi_f,pi_b,single,pair,kernel):
    weight=components+pi_f[None,:,:,None]+pi_b[None,:,None,:]
    # FG-only carries no background-phase observation, including in the tails.
    fg_only=_ls_lse(weight[1],(1,2))[:,None].expand(-1,kernel.shape[0])
    bg_q=_ls_lse(weight[0],1)
    bg_j=_ls_lse(bg_q[:,:,None]+single,1)
    bg_h=_ls_lse(bg_j[:,None,:]+kernel[None,:,:],2)
    pair_j=_ls_lse(weight[2,:,:,:,None]+pair,(1,2))
    pair_h=_ls_lse(pair_j[:,None,:]+kernel[None,:,:],2)
    return _ls_lse(torch.stack([bg_h,fg_only,pair_h]),0)


def _ls_adjusted_batch(components,cavity,single,pair,kernel):
    phase_j=_ls_lse(cavity[:,:,None]+kernel[None,:,:],1)
    single_ratio=_ls_lse(single+phase_j[:,None,:],2)
    pair_ratio=_ls_lse(pair+phase_j[:,None,None,:],3)
    return _ls_lse(torch.stack([components[0]+single_ratio[:,None,:],
                               components[1],components[2]+pair_ratio]),0)


def _ls_bg_message_batch(adjusted,pi_f,kernel):
    q=_ls_lse(adjusted+pi_f[:,:,None],1)
    return _ls_lse(q[:,None,:]+kernel[None,:,:],2)


def _ls_fg_message_batch(adjusted,pi_b,kernel):
    p=_ls_lse(adjusted+pi_b[:,None,:],2)
    return _ls_lse(p[:,None,:]+kernel[None,:,:],2)


def source_state_period_phase_cavity_sum_product(logComponents,run_index,logKF,logPriorF,
                                                logKB,logPriorB,logSingleBins,logPairBins,
                                                logPhaseKernel,logPriorPhase,*,record_chunk=16,
                                                n_rounds=6,damping=.5,checkpoint_chunks=True,
                                                return_messages=False,return_period=False):
    """Three source states, two period populations, one BG phase population.

    All contractions are log-sum-exp. Structural zeros retain zero derivatives;
    finite FG-only support is never replaced by an underflow floor. Cohort
    messages use H -> B -> F cavity updates. The returned normalizer is local.
    """
    _,n,p,q=logComponents.shape
    run=run_index.to(device=logComponents.device,dtype=torch.long)
    groups=int(run.max().item())+1
    kf=_ls_norm(logKF);kb=_ls_norm(logKB)
    pf=_ls_norm(logPriorF[None,:])[0];pb=_ls_norm(logPriorB[None,:])[0]
    ph=_ls_norm(logPriorPhase[None,:])[0]
    chunk=min(int(record_chunk),n)
    mf=logComponents.new_zeros((n,len(pf)))
    mb=logComponents.new_zeros((n,len(pb)))
    mh=logComponents.new_zeros((n,len(ph)))

    def period_message(cavity,kernel):
        return torch.cat([_ls_call(_ls_period_batch,(cavity[s:s+chunk],kernel),checkpoint_chunks)
                          for s in range(0,n,chunk)],dim=0)

    def adjusted_message(cavity):
        return torch.cat([_ls_call(_ls_adjusted_batch,
                          (logComponents[:,s:s+chunk],cavity[s:s+chunk],logSingleBins[s:s+chunk],
                           logPairBins[s:s+chunk],logPhaseKernel),checkpoint_chunks)
                          for s in range(0,n,chunk)],dim=0)

    for iteration in range(int(n_rounds)):
        cf=_ls_cavity(mf,pf,run,groups);cb=_ls_cavity(mb,pb,run,groups)
        pi_f=period_message(cf,kf);pi_b=period_message(cb,kb)
        raw_h=torch.cat([_ls_call(_ls_phase_message_batch,
                         (logComponents[:,s:s+chunk],pi_f[s:s+chunk],pi_b[s:s+chunk],
                          logSingleBins[s:s+chunk],logPairBins[s:s+chunk],logPhaseKernel),checkpoint_chunks)
                         for s in range(0,n,chunk)],dim=0)
        mh=_ls_damp(mh,raw_h,float(damping),iteration==0)
        ch=_ls_cavity(mh,ph,run,groups)
        adjusted=adjusted_message(ch)
        raw_b=torch.cat([_ls_call(_ls_bg_message_batch,
                         (adjusted[s:s+chunk],pi_f[s:s+chunk],kb),checkpoint_chunks)
                         for s in range(0,n,chunk)],dim=0)
        mb=_ls_damp(mb,raw_b,float(damping),iteration==0)
        cb=_ls_cavity(mb,pb,run,groups);pi_b=period_message(cb,kb)
        raw_f=torch.cat([_ls_call(_ls_fg_message_batch,
                         (adjusted[s:s+chunk],pi_b[s:s+chunk],kf),checkpoint_chunks)
                         for s in range(0,n,chunk)],dim=0)
        mf=_ls_damp(mf,raw_f,float(damping),iteration==0)

    cf=_ls_cavity(mf,pf,run,groups);cb=_ls_cavity(mb,pb,run,groups);ch=_ls_cavity(mh,ph,run,groups)
    pi_f=period_message(cf,kf);pi_b=period_message(cb,kb)
    adjusted=adjusted_message(ch)
    joint=adjusted+pi_f[:,:,None]+pi_b[:,None,:]
    z=_ls_lse(joint,(1,2))
    log_f=_ls_lse(joint,2)-z[:,None]
    log_b=_ls_lse(joint,1)-z[:,None]
    out={'fg_marginal':log_f.exp(),'bg_marginal':log_b.exp(),
         'fg_log_marginal':log_f,'bg_log_marginal':log_b,
         'fg_cohort_posterior':_ls_norm(pf[None,:]+_ls_group_sum(mf,run,groups)).exp(),
         'bg_cohort_posterior':_ls_norm(pb[None,:]+_ls_group_sum(mb,run,groups)).exp(),
         'bg_phase_cohort_posterior':_ls_norm(ph[None,:]+_ls_group_sum(mh,run,groups)).exp(),
         'log_normalizer':z}
    if return_messages:
        out.update({'mF':mf,'mB':mb,'mH':mh,'cavF':cf,'cavB':cb,'cavH':ch})
    if return_period:
        out['period_posterior']=(joint-z[:,None,None]).exp()
    return out


def _compute_own_measurement_roles(obs_bundle,theta,reference_log_dof,observation_law="own_measurement_roles"):
    """One own-waveform measurement; normalized conditional source labels."""
    example=obs_bundle["bf_single_h2"]
    device=example.device if torch.is_tensor(example) else (theta.device if torch.is_tensor(theta) else None)
    theta=_as_float_tensor(theta,device=device)
    if reference_log_dof is None:
        raise ValueError("own_measurement_roles requires the actual case reference_log_dof")
    own=_as_float_tensor(example,device=device)
    pair=_as_float_tensor(obs_bundle["bf_joint_h2_pair"],device=device)
    dof=_as_float_tensor(obs_bundle["effective_dof"],device=device).clamp_min(1.)
    reference=_as_float_tensor(reference_log_dof,device=device).reshape(())
    source_gate = None
    if observation_law == "state_conditioned_generator":
        if "source_context" not in obs_bundle:
            raise ValueError("state_conditioned_generator observation requires current source_context[N,3]")
        context = _as_float_tensor(obs_bundle["source_context"], device=device)
        if context.shape != (len(own), 3) or not bool(torch.isfinite(context).all()):
            raise ValueError("source_context requires finite current-record shape [N,3]")
        source_gate = context @ theta.index_select(0, _as_index_tensor(HB_STATE_GENERATOR_A_INDEX, device=device))
        beta = torch.exp(theta[14] + theta[15] * (torch.log(dof) - reference) + theta[35] * source_gate)
    else:
        beta=torch.exp(theta[14]+theta[15]*(torch.log(dof)-reference))
    b1=beta[:,None]*own
    b2=beta[:,None,None]*pair
    n,k=own.shape
    logk=torch.log(torch.as_tensor(float(k),dtype=torch.float64,device=device))
    count=F.log_softmax(torch.stack([theta[27],theta[2]*0.,theta[2]]),dim=0)
    role=(theta[28]+theta[26]*_as_float_tensor(obs_bundle["bf_own_perp_peer"],device=device)
          +theta[8]*_as_float_tensor(obs_bundle["own_peer_log_ratio"],device=device)
          +theta[12]*_as_float_tensor(obs_bundle["phase_align"],device=device)
          +theta[13]*_as_float_tensor(obs_bundle["alias_h2_penalty"],device=device)
          +theta[11]*(own-_as_float_tensor(obs_bundle["incoherent_peer_mean_bf"],device=device)))
    if len(theta)>36 and "bf_source_filter" in obs_bundle:
        role=role+F.softplus(theta[36])*_as_float_tensor(obs_bundle["bf_source_filter"],device=device)
    if len(theta)>37 and "harmonic_phase_single" in obs_bundle:
        role=role+theta[37]*_as_float_tensor(obs_bundle["harmonic_phase_single"],device=device)
    if source_gate is not None:
        zero = torch.zeros_like(own)
        features = torch.stack([torch.ones_like(own),
            _as_float_tensor(obs_bundle["bf_own_perp_peer"],device=device),
            _as_float_tensor(obs_bundle["own_peer_log_ratio"],device=device),
            _as_float_tensor(obs_bundle["phase_align"],device=device),
            _as_float_tensor(obs_bundle["alias_h2_penalty"],device=device),
            own-_as_float_tensor(obs_bundle["incoherent_peer_mean_bf"],device=device),
            _as_float_tensor(obs_bundle["bf_source_filter"],device=device) if "bf_source_filter" in obs_bundle else zero,
            _as_float_tensor(obs_bundle["harmonic_phase_single"],device=device) if "harmonic_phase_single" in obs_bundle else zero],dim=-1)
        role = role + source_gate[:, None] * (features @ theta.index_select(0, _as_index_tensor(HB_STATE_GENERATOR_B_INDEX, device=device)))
    fwl=_as_float_tensor(obs_bundle["bf_fwl_pair"],device=device)
    half=_as_float_tensor(obs_bundle["half_split_coherence"],device=device)
    antisym=(role[:,:,None]-role[:,None,:]+theta[6]*(fwl-fwl.transpose(1,2))
             +theta[7]*(half-half.transpose(1,2)))
    if observation_law == 'relational_source_roles':
        # A skew bilinear relation cannot be represented as unary score(p)-score(q).
        # Source identity depends on a private candidate AND its coherent partner.
        root = torch.sqrt(dof)[:, None]
        source_filter = (_as_float_tensor(obs_bundle['bf_source_filter'], device=device)
                         if 'bf_source_filter' in obs_bundle else torch.zeros_like(own))
        features = torch.stack([
            torch.asinh(_as_float_tensor(obs_bundle['bf_own_perp_peer'], device=device) / root),
            torch.asinh(_as_float_tensor(obs_bundle['bf_coherent_peer'], device=device) / root),
            torch.asinh(_as_float_tensor(obs_bundle['incoherent_peer_mean_bf'], device=device) / root),
            torch.asinh(source_filter / root),
            torch.asinh(_as_float_tensor(obs_bundle['own_peer_log_ratio'], device=device))], dim=-1)
        features = features - features.mean(dim=1, keepdim=True)
        coefficients = theta.index_select(0, _as_index_tensor(HB_RELATIONAL_ROLE_INDEX, device=device))
        matrix = torch.einsum('j,jab->ab', coefficients, _as_float_tensor(HB_RELATIONAL_ROLE_BASIS, device=device))
        relational = features @ matrix @ features.transpose(1, 2)
        # Explicit antisymmetrization keeps label probabilities normalized at FP64 precision.
        relational = .5 * (relational - relational.transpose(1, 2))
        antisym = antisym + relational
    if len(theta)>38 and "harmonic_phase_pair" in obs_bundle:
        phase_pair=_as_float_tensor(obs_bundle["harmonic_phase_pair"],device=device)
        antisym=antisym+theta[38]*.5*(phase_pair-phase_pair.transpose(1,2))
    null=count[0]+torch.zeros_like(b2)
    bg_only=(count[1]+F.logsigmoid(-role)+b1)[:,None,:].expand(n,k,k)
    fg_only=(count[1]+F.logsigmoid(role)+b1)[:,:,None].expand(n,k,k)
    dual=count[2]+np.log(2.)+F.logsigmoid(antisym)+b2
    branches=torch.stack([torch.logaddexp(null,bg_only),fg_only,dual],dim=0)-2.*logk
    measurement=torch.logsumexp(torch.stack([
        count[0].expand(n),count[1]+torch.logsumexp(b1,dim=1)-logk,
        count[2]+torch.logsumexp(b2.flatten(1),dim=1)-2.*logk]),dim=0)
    normalized=branches-measurement[None,:,None,None]
    state=torch.logsumexp(normalized.flatten(2),dim=2).T
    logbg=torch.logsumexp(normalized[0],dim=1)-state[:,0,None]
    single=torch.logsumexp(normalized[1],dim=2)-state[:,1,None]
    joint_two=normalized[2]-state[:,2,None,None]
    joint=torch.logsumexp(normalized,dim=0)
    average=_as_float_tensor(obs_bundle["average"],device=device)
    group_prob=average@state.exp()
    group_log=torch.log(group_prob.clamp_min(torch.finfo(torch.float64).tiny))
    one_evidence=torch.logsumexp(b1,dim=1)-logk
    two_evidence=torch.logsumexp(b2.flatten(1),dim=1)-2.*logk
    result = {"loglik":torch.logsumexp(joint,dim=2),"single_loglik":single,
            "two_clock_loglik":torch.logsumexp(joint_two,dim=2),"two_clock_joint_loglik":joint_two,
            "delta_two_vs_one":two_evidence-one_evidence,"h2_dual_contrast":two_evidence-one_evidence,
            "cohort_regime_prob":group_prob[:,2],"cell_m0_prob":state[:,0].exp(),
            "cell_m1_prob":state[:,1].exp(),"cell_m2_prob":state[:,2].exp(),
            "cell_state_logprob":state,"cohort_state_logprob":group_log,
            "background_posterior":logbg.exp(),"background_log_posterior":logbg,
            "background_confidence":torch.exp(logbg-logbg.max(dim=1,keepdim=True).values),
            "measurement_log_evidence":measurement,"measurement_temperature":beta,
            "observation_law":"own_measurement_roles"}
    if source_gate is not None:
        result.update(source_context_gate=source_gate,
                      trajectory_encoder_weight=theta[29] + theta[34] * source_gate,
                      role_assignment_single_logit=role, role_assignment_pair_logit=antisym)
    return result


def _compute_noise_mixture_observation(obs_bundle,theta,ablation_mode="full",observation_law="legacy",reference_log_dof=None):
    """Mix common-parameter source posteriors over No-only noise evidence.

    The component weights come from a common-null, source-count-marginal
    measurement model, not a uniform average of log Bayes factors. All three
    source states are mixed before the cohort layer and preserve their joint
    foreground/background mass.
    """
    logweight=obs_bundle["noise_component_log_weight"].T
    base_count=int(obs_bundle.get("_noise_base_parameter_count",len(HB_PARAM_NAMES)))
    core_theta=theta[:base_count]
    if observation_law=="legacy":
        if len(theta)==base_count+len(obs_bundle["_noise_components"]):
            logweight=logweight+theta[base_count:,None]
        logweight=F.log_softmax(logweight,dim=0)
        observed=[compute_hb_observation_loglik(component,core_theta,ablation_mode)
                  for component in obs_bundle["_noise_components"]]
    else:
        observed=[compute_hb_observation_loglik(
                    dict(component, source_context=obs_bundle.get("source_context")) if observation_law == "state_conditioned_generator" else component,
                    core_theta,ablation_mode,observation_law=observation_law,reference_log_dof=reference_log_dof)
                  for component in obs_bundle["_noise_components"]]
        measurement_by_noise=torch.stack([value["measurement_log_evidence"] for value in observed])
        logweight=obs_bundle["noise_component_log_null"].T+measurement_by_noise
        if len(theta)==base_count+len(obs_bundle["_noise_components"]):
            logweight=logweight+theta[base_count:,None]
        mixed_measurement=torch.logsumexp(logweight,dim=0)-torch.logsumexp(logweight-measurement_by_noise,dim=0)
        logweight=F.log_softmax(logweight,dim=0)
    branch=torch.stack([_source_joint_observation(value,return_branches=True,stable=True)[1]
                        for value in observed],dim=0)
    mixed=torch.logsumexp(branch+logweight[:,None,:,None,None],dim=0)
    state=torch.logsumexp(mixed.flatten(2),dim=2).T
    if "noise_no_input_information" in obs_bundle:
        uniform=state.T[:,:,None,None]-2.*np.log(mixed.shape[-1])
        mixed=torch.where(obs_bundle["noise_no_input_information"][None,:,None,None],uniform,mixed)
    joint=torch.logsumexp(mixed,dim=0)
    logbg=torch.logsumexp(mixed[0],dim=1)-state[:,0,None]
    single=torch.logsumexp(mixed[1],dim=2)-state[:,1,None]
    dual=mixed[2]-state[:,2,None,None]
    weight=logweight.exp()
    group_weight=obs_bundle["average"]@weight.T
    group_logweight=torch.log(group_weight.T.clamp_min(torch.finfo(group_weight.dtype).tiny))
    group_logweight=F.log_softmax(group_logweight,dim=0)
    group_state=torch.logsumexp(torch.stack([value["cohort_state_logprob"] for value in observed])
        +group_logweight[:,:,None],dim=0)
    result={"loglik":torch.logsumexp(joint,dim=2),"single_loglik":single,
        "two_clock_loglik":torch.logsumexp(dual,dim=2),"two_clock_joint_loglik":dual,
        "delta_two_vs_one":(weight*torch.stack([value["delta_two_vs_one"] for value in observed])).sum(0),
        "h2_dual_contrast":(weight*torch.stack([value["h2_dual_contrast"] for value in observed])).sum(0),
        "cohort_regime_prob":group_state[:,2].exp(),"cell_m0_prob":state[:,0].exp(),
        "cell_m1_prob":state[:,1].exp(),"cell_m2_prob":state[:,2].exp(),
        "cell_state_logprob":state,"cohort_state_logprob":group_state,
        "background_posterior":logbg.exp(),"background_log_posterior":logbg,
        "background_confidence":torch.exp(logbg-logbg.max(dim=1,keepdim=True).values)}
    if observation_law in HB_OWN_MEASUREMENT_LAWS:
        result["observation_law"]=observation_law
        result["measurement_temperature"]=observed[0]["measurement_temperature"]
        result["measurement_log_evidence"]=mixed_measurement
        result["measurement_log_evidence_by_noise"]=measurement_by_noise.T
        if observation_law == "state_conditioned_generator":
            result["source_context_gate"] = observed[0]["source_context_gate"]
            result["trajectory_encoder_weight"] = observed[0]["trajectory_encoder_weight"]
    return result



def _generation_hash_item(hasher, name, value):
    """Hash actual numerical inputs without storing a second waveform copy."""
    a = np.asarray(_to_numpy(value))
    if a.dtype.kind in "USO":
        data = json.dumps(a.astype(str).tolist(), ensure_ascii=True, separators=(",", ":")).encode("ascii")
        kind = "str"
    else:
        dtype = np.dtype("u1") if a.dtype.kind == "b" else (np.dtype("<i8") if a.dtype.kind in "iu" else np.dtype("<f8"))
        data = np.ascontiguousarray(a, dtype=dtype).tobytes()
        kind = dtype.str
    hasher.update(json.dumps([name, a.shape, kind], separators=(",", ":")).encode("ascii"))
    hasher.update(data)


def generation_payload_geometry(obs_bundle):
    """Identity of current No observations, not a trace-ID cache key."""
    import hashlib
    required = ("trace_id", "run_names", "run_index", "membership", "period", "time", "mask", "signal", "count")
    missing = [name for name in required if name not in obs_bundle]
    if missing:
        raise ValueError("generation payload geometry needs current No " + missing[0])
    h = hashlib.sha256()
    for name in required:
        _generation_hash_item(h, name, obs_bundle[name])
    for name in ("noise_component_tau", "tau_selected", "period_scale"):
        if name in obs_bundle:
            _generation_hash_item(h, name, obs_bundle[name])
    unit = str(np.asarray(obs_bundle.get("time_unit", "h")).item())
    h.update(unit.encode("utf-8"))
    return {"schema": "respi_hb_generation_geometry_v1", "input_sha256": h.hexdigest(),
            "n_record": len(obs_bundle["trace_id"]), "n_group": len(obs_bundle["run_names"]),
            "n_period": len(obs_bundle["period"]), "time_unit": unit}


def _generation_payload_hash(payload):
    import hashlib
    h = hashlib.sha256()
    header = {key: payload[key] for key in ("case_index", "geometry", "method", "metadata")}
    h.update(json.dumps(header, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode("ascii"))
    for name in ("expected_loglik", "encoder_message", "coefficient_kl", "loading_log_prior", "group_weight", "observed_count", "kappa", "source_context", "source_count_probability"):
        if name in payload:
            _generation_hash_item(h, name, payload[name])
    return h.hexdigest()


def prepare_generation_payload(obs_bundle, case_index, *, expected_loglik, encoder_message,
                               coefficient_kl, loading_log_prior, group_weight, observed_count,
                               method="fixed_decoder_coefficient_E_step", kappa=None, metadata=None,source_context=None,source_count_probability=None):
    """Package a fixed decoder E-step; no inference, fitting, or cache write.

    Matrices are N x P x P and group vectors use current run_names order. The
    encoder is already row-centered/count-scaled by the caller. Shared/private
    coefficient posteriors and loadings stay fixed during this recognition fit.
    """
    payload = {"case_index": int(case_index), "geometry": generation_payload_geometry(obs_bundle),
               "method": str(method), "metadata": {} if metadata is None else dict(metadata)}
    values = dict(expected_loglik=expected_loglik, encoder_message=encoder_message,
                  coefficient_kl=coefficient_kl, loading_log_prior=loading_log_prior,
                  group_weight=group_weight, observed_count=observed_count)
    payload.update({key: np.asarray(_to_numpy(value), dtype=np.float64).copy() for key, value in values.items()})
    if kappa is not None:
        payload["kappa"] = np.asarray(_to_numpy(kappa), dtype=np.float64).copy()
    if source_context is not None:
        payload["source_context"] = np.asarray(_to_numpy(source_context), dtype=np.float64).copy()
    if source_count_probability is not None:
        payload["source_count_probability"]=np.asarray(_to_numpy(source_count_probability),dtype=np.float64).copy()
    payload["payload_hash"] = _generation_payload_hash(payload)
    return payload


def _prepare_generation_case_payload(payload, obs_bundle, case_index, device,
                                     training_source_mask=None, training_run=None, geometry=None):
    """Validate once at fit/predict entry and detach the fixed E-step tensors."""
    required = ("case_index", "geometry", "payload_hash", "method", "metadata", "expected_loglik",
                "encoder_message", "coefficient_kl", "loading_log_prior", "group_weight", "observed_count")
    if not isinstance(payload, dict) or any(key not in payload for key in required):
        raise ValueError("generation payload requires case_index/geometry/payload_hash and the six decoder/weight arrays; use prepare_generation_payload")
    if int(payload["case_index"]) != int(case_index):
        raise ValueError("generation payload belongs to a different actual case_index")
    current = generation_payload_geometry(obs_bundle) if geometry is None else geometry
    if payload["geometry"] != current:
        raise ValueError("generation payload geometry/hash differs from current No time/mask/signal/IDs/run/period/noise grid")
    if str(payload["payload_hash"]) != _generation_payload_hash(payload):
        raise ValueError("generation payload_hash does not match its fixed E-step values")
    n = int(current["n_record"]); k = int(current["n_period"]); groups = int(current["n_group"])
    values = {}
    for key in ("expected_loglik", "encoder_message", "coefficient_kl", "loading_log_prior", "group_weight", "observed_count"):
        a = np.asarray(_to_numpy(payload[key]), dtype=float)
        expected_shape = (n, k, k) if key in ("expected_loglik", "encoder_message") else (groups,)
        if a.shape != expected_shape or not np.all(np.isfinite(a)):
            raise ValueError("generation " + key + " requires finite shape " + str(expected_shape))
        values[key] = a
    weight = values["group_weight"]
    counts = values["observed_count"]
    if np.any(weight < 0.) or np.any(counts < 0.) or np.any((weight > 0.) & (counts <= 0.)):
        raise ValueError("generation group weights must be nonnegative and active observed_count positive")
    run = np.asarray(obs_bundle["run_index"], dtype=int)
    actual_counts = np.bincount(run, weights=np.asarray(obs_bundle["count"], dtype=float), minlength=groups)
    if not np.array_equal(counts, actual_counts):
        raise ValueError("generation observed_count differs from actual No observations per group")
    if training_run is not None:
        train_group = np.asarray(training_run, dtype=bool)
        train_rows = np.asarray(training_source_mask, dtype=bool)
        forbidden = np.bincount(run, weights=(~train_rows).astype(float), minlength=groups) > 0.
        if np.any((weight > 0.) & (~train_group | forbidden)):
            raise ValueError("generation group_weight activates query/excluded No rows; global recognition training is training-group only")
    details = dict(payload["metadata"])
    coupling=details.get("source_recognition_coupling","product")
    if coupling not in {"product","replace_fg_marginal","hierarchical_transport","mixture_fg_marginal","conditional_wave_density","joint_sensor","joint_sensor_roles"}:
        raise ValueError("unknown source recognition coupling in generation payload")
    if coupling in {"replace_fg_marginal","hierarchical_transport","mixture_fg_marginal","conditional_wave_density"} and not np.array_equal(values["encoder_message"],np.broadcast_to(values["encoder_message"][:,:,:1],(n,k,k))):
        raise ValueError("foreground marginal replacement needs a foreground-only message, not a joint decoder score")
    details.update(active=True, method=str(payload["method"]), actual_case_index=int(case_index),
                   payload_hash=str(payload["payload_hash"]), geometry=dict(current),
                   active_training_group_count=int(np.count_nonzero(weight)),
                   coefficient_policy="fixed_E_step_during_global_recognition_update",
                   encoder_policy="recognition_feature_not_an_extra_No_likelihood")
    if "kappa" in payload:
        kappa = np.asarray(_to_numpy(payload["kappa"]), dtype=float)
        if kappa.shape != (groups, 2) or not np.all(np.isfinite(kappa)) or np.any((kappa < 0.) | (kappa > 1.)):
            raise ValueError("generation kappa metadata must be finite current-group x two-source values in [0,1]")
        details["kappa"] = kappa.tolist()
    # as_tensor may share storage, so clone after detach: callers cannot mutate
    # an active closure by changing their NumPy E-step arrays in place.
    result = {key: _as_float_tensor(value, device=device).detach().clone() for key, value in values.items()}
    if "source_context" in payload:
        context = np.asarray(_to_numpy(payload["source_context"]), dtype=float)
        if context.shape != (n, 3) or not np.isfinite(context).all():
            raise ValueError("generation source_context requires finite current-record shape [N,3]")
        result["source_context"] = _as_float_tensor(context, device=device).detach().clone()
        details["source_context_policy"] = "No-derived coherence/loading/proposal-entropy; fixed during recognition update"
    if "source_count_probability" in payload:
        probability=np.asarray(_to_numpy(payload["source_count_probability"]),float)
        if probability.shape!=(n,3) or not np.isfinite(probability).all() or np.any(probability<0.) or not np.allclose(probability.sum(1),1.,rtol=0.,atol=1e-10):
            raise ValueError("source sensor count probabilities require a normalized current-input [N,3] array")
        result["source_count_probability"]=_as_float_tensor(probability,device=device).detach().clone()
        details["source_count_policy"]="current_No_source_sensor_marginal_at_unit_measurement_temperature; not a measured biological label"
    if coupling in {"joint_sensor","joint_sensor_roles"}:
        details.update(encoder_policy="direct_conditional_No_GP_replaces_raw_observation_once",coefficient_policy="reference_calibrated_source_covariances_fixed_during_clock_fit")
    result["metadata"] = details
    return result


def _reference_generation_loss(calibrated, payload, run_index):
    """Negative structured ELBO, with only declared training groups weighted."""
    pair = calibrated["period_joint_marginal"]
    score = calibrated["used_joint_log_potential"]
    expected = payload["expected_loglik"]
    row_term = torch.sum(pair * (expected - score), dim=(1, 2))
    groups = len(payload["group_weight"])
    grouped = row_term.new_zeros(groups).index_add(0, run_index, row_term)
    elbo = (calibrated["group_log_evidence"] + grouped - payload["coefficient_kl"]
            + payload["loading_log_prior"])
    active = payload["group_weight"] > 0.
    loss = -torch.sum(payload["group_weight"][active] * elbo[active] / payload["observed_count"][active])
    return loss, elbo



def _slice_generation_payload(payload, cols, groups):
    """Restriction of a once-validated full-input E-step, never a new budget.

    Period tensors/context use the record axis. Group terms retain the global
    group axis, with absent-chunk contributions zeroed exactly once. No weight,
    KL, loading prior, geometry, case, or observed-count normalization is refit.
    """
    out = dict(payload)
    example = payload["expected_loglik"]
    rows = _as_index_tensor(cols, device=example.device)
    for key in ("expected_loglik", "encoder_message", "source_context", "source_count_probability"):
        if key in payload:
            out[key] = payload[key].index_select(0, rows)
    present = torch.zeros_like(payload["group_weight"], dtype=torch.bool)
    present[_as_index_tensor(groups, device=present.device)] = True
    for key in ("group_weight", "coefficient_kl", "loading_log_prior"):
        out[key] = torch.where(present, payload[key], torch.zeros_like(payload[key]))
    return out
