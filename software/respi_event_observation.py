"""Reference-trained event and circular source observations for the ReSPI clock.

Only a learned event detector and its training-only timing/clutter calibration
are reused. Legacy foreground priors, period temperatures, period posteriors,
source estimates and readout regressors are neither loaded nor evaluated.
"""
from pathlib import Path
import json
import numpy as np

QRS_PARAMETER_FIELDS = (
    "case_index", "period", "time_unit", "feature_options_json", "measurement_options_json",
    "measurement_channel_count", "training_window_duration", "learned_QRS_width",
    "learned_temporal_lags", "renewal_RR_variance", "renewal_timing_variance",
    "renewal_detector_precision", "renewal_detector_recall", "detector_joblib_path",
    "train_reference_source_count", "train_reference_unit_count")


def extract_reference_qrs_encoder_parameters(model_path):
    """Extract only measurement parameters; no legacy period prediction bank."""
    path=Path(model_path).resolve()
    with np.load(path,allow_pickle=False) as z:
        params={key:np.array(z[key],copy=True) for key in QRS_PARAMETER_FIELDS if key in z.files}
    detector=Path(str(params['detector_joblib_path']))
    params['detector_joblib_path']=np.asarray(str(detector if detector.is_absolute() else path.parent/detector))
    params['source_event_operator']=np.asarray('reference_QRS_detector_adjacent_renewal_observation')
    return params


def qrs_source_observations(observation_bundle,parameters,cases=None,include_interval_likelihood=True):
    """Encode current synchronous sensor No into a source-level renewal score.

    A bundle's signal is the supplied raw sensor matrix (the harmonic operator
    keeps raw values). IDs and reference files play no role in event detection.
    All sources are retained, including sources with no detected intervals.
    """
    import joblib
    from source_assignment_distribution import (_shared_landmark_preprocess,
        shared_landmark_event_features,_shared_landmark_events,shared_landmark_renewal_log_likelihood,
        _shared_landmark_unit_seconds)
    obs=observation_bundle;params=parameters
    unit=str(np.asarray(params['time_unit']).item())
    input_unit=str(np.asarray(obs.get('time_unit',unit)).item())
    conversion=_shared_landmark_unit_seconds(input_unit)/_shared_landmark_unit_seconds(unit)
    physical=dict(time=np.asarray(obs['time'],float)*conversion,signal=np.asarray(obs['signal'],float),
        mask=np.asarray(obs['mask'],bool),run_index=np.asarray(obs['run_index'],int),
        source_index=np.asarray(obs['run_index'],int),source_names=np.asarray(obs['run_names']).astype(str))
    period=np.asarray(params['period'],float)
    if not np.array_equal(period,np.asarray(obs['period'],float)):
        raise ValueError('QRS observation and current clock period supports differ')
    feature_options=json.loads(str(params.get('feature_options_json','{}')))
    measurement_options=json.loads(str(params.get('measurement_options_json','{}')))
    prepared=_shared_landmark_preprocess(physical,float(period.max()),int(params['measurement_channel_count']),feature_options=feature_options)
    saved=joblib.load(str(params['detector_joblib_path']));detectors=saved['models'] if isinstance(saved,dict) else saved
    ids=np.asarray(params['case_index'],int);selected=ids.copy() if cases is None else np.asarray(cases,int)
    positions=np.searchsorted(ids,selected)
    if (positions>=len(ids)).any() or not np.array_equal(ids[positions],selected):
        raise ValueError('actual QRS calibration case IDs must be present in the detector bank')
    S=len(prepared['times']);output=[];counts=[];times=[];peak_probability=[]
    maximum=max(1,int(np.ceil((prepared['time'][-1]-prepared['time'][0])/period.min()))+2)
    for case,row in zip(selected,positions):
        features=shared_landmark_event_features(prepared,float(params['learned_QRS_width'][row]),
            params['learned_temporal_lags'][row],feature_options=feature_options)
        number=np.asarray(list(map(len,features)));joined=np.concatenate(features,axis=0)
        probability=detectors[row].predict_proba(joined)[:,1].astype(np.float32)
        score=np.split(probability,np.cumsum(number)[:-1])
        likelihood=np.zeros((S,len(period)));event_count=np.zeros(S,int);event_time=np.full((S,maximum),np.nan)
        event_probability=np.full((S,maximum),np.nan)
        for source in range(S):
            actual=prepared['times'][source];peaks=_shared_landmark_events(score[source],actual,float(period.min()))
            moments=actual[peaks];event_count[source]=len(moments);event_time[source,:len(moments)]=moments
            event_probability[source,:len(moments)]=score[source][peaks]
            duration=(actual[-1]-actual[0]+float(np.median(np.diff(actual)))) if len(actual)>1 else float(params['training_window_duration'])
            if include_interval_likelihood:
                likelihood[source]=shared_landmark_renewal_log_likelihood(np.diff(moments),period,
                    float(params['renewal_RR_variance'][row]),float(params['renewal_timing_variance'][row]),
                    float(params['renewal_detector_precision'][row]),float(params['renewal_detector_recall'][row]),duration,
                    missed_clutter=measurement_options.get('missed_clutter',True))
        output.append(likelihood);counts.append(event_count);times.append(event_time);peak_probability.append(event_probability)
    return dict(case_index=selected,period=period,source_id=np.asarray(prepared['source_names']).astype(str),
        source_index=np.asarray(prepared['source_index'],int),source_log_likelihood=np.asarray(output),
        source_event_count=np.asarray(counts),source_information_count=np.maximum(np.asarray(counts)-1,0),
        source_event_time=np.asarray(times),source_event_probability=np.asarray(peak_probability),time_unit=np.asarray(unit),
        observation_kind=np.asarray('No_only_reference_QRS_renewal; no legacy period prior or posterior'))


def qrs_source_recognition_field(obs,event_observation,case):
    """One source message shared by its sensors, not duplicated per lead."""
    ids=np.asarray(event_observation['case_index'],int);row=np.flatnonzero(ids==int(case)).item()
    source_names=np.asarray(event_observation['source_id']).astype(str)
    if not np.array_equal(source_names,np.asarray(obs['run_names']).astype(str)):
        raise ValueError('current QRS source order differs from current No run/source order')
    owner=np.asarray(event_observation['source_index'],int)
    if not np.array_equal(owner,np.asarray(obs['run_index'],int)):
        raise ValueError('QRS and sensor observations do not identify the same physical source')
    score=np.asarray(event_observation['source_log_likelihood'][row],float)
    information=np.asarray(event_observation['source_information_count'][row],float)
    score=(score-score.max(1,keepdims=True))/np.sqrt(np.maximum(information,1.))[:,None]
    sensors=np.bincount(owner,minlength=len(source_names))
    return score[owner]/sensors[owner,None]
from sklearn.ensemble import HistGradientBoostingRegressor


class FullCorpusHistGradientBoostingRegressor(HistGradientBoostingRegressor):
    """Same estimator, fitting feature bins on every legal training point."""
    def _bin_data(self,X,is_training_data):
        if is_training_data:self._bin_mapper.subsample=None
        return super()._bin_data(X,is_training_data)


def circular_phase_source_features(transfer_statistics):
    """No-only delay/state inputs to a conditional circular source observable.

    State is the five orthonormal traceless coordinates of the normalized
    own/peer/quadrature OU covariance. No absolute time, source label, reference
    period, fitted population mean or query-reference view enters the features.
    """
    st=transfer_statistics
    covariance=np.asarray(st['source_statistics']['source_covariance'],float)
    trace=np.trace(covariance,axis1=1,axis2=2)
    c=covariance/np.maximum(trace,np.finfo(float).tiny)[:,None,None]
    state=np.column_stack([(c[:,0,0]-c[:,1,1])/np.sqrt(2.),
        (c[:,0,0]+c[:,1,1]-2*c[:,2,2])/np.sqrt(6.),
        np.sqrt(2.)*c[:,0,1],np.sqrt(2.)*c[:,0,2],np.sqrt(2.)*c[:,1,2]])
    raw=np.asarray(st['features'],float)
    return np.concatenate([raw,np.broadcast_to(state[:,None],(len(raw),raw.shape[1],5))],axis=2)


def reference_circular_phase_targets(transfer_statistics,reference_signal,reference_index,
                                     reference_period=None,reference_log_likelihood=None):
    """Phase targets from gathered legal source waves, not a query phase oracle.

    An author's scalar period supplies its original grid mass when known;
    otherwise the source's M0/H1/H2 measurement likelihood supplies period
    uncertainty. At each T the H1 phase location is fitted to the source in the
    original No OU metric. Averaging unit phasors retains that period ambiguity;
    no claim of integrating all Gaussian phase uncertainty is made.
    """
    from scipy.special import logsumexp
    from respi_hb_observation import (_layout_geometry,ou_whiten,_psd_inverse_and_rank,
        source_filter_ou_reference_statistics)
    from respi_hb_model import target_period_mass
    st=transfer_statistics;original=st['source_statistics'];idx=np.asarray(reference_index,int)
    values=np.asarray(reference_signal,float);time=np.asarray(st['time'],float)
    period=np.asarray(original['period'],float)
    assert values.shape==(len(idx),len(time))
    if reference_log_likelihood is None:
        measured=source_filter_ou_reference_statistics(original,values,idx)
        assert measured['reference_available'].all()
        logq=measured['reference_log_likelihood']
    else:
        logq=np.asarray(reference_log_likelihood,float)
        assert logq.shape==(len(idx),len(period)) and not np.isnan(logq).any() and not np.isposinf(logq).any() and np.isfinite(logq).any(1).all()
    q=np.exp(logq-logsumexp(logq,axis=1,keepdims=True))
    if reference_period is not None:
        scalar=np.asarray(reference_period,float)[idx];known=np.isfinite(scalar)
        if known.any():q[known]=target_period_mass(period,scalar[known])
    phase=np.exp(2j*np.pi*time[:,None]/period[None])
    target=np.zeros((len(idx),len(time),2));mask=np.zeros((len(idx),len(time)),bool);layout_cache={}
    for row,record in enumerate(idx):
        common=st['mask'][record]&np.isfinite(values[row]);mask[row]=common
        obs=np.flatnonzero(common);tau=float(original['source_tau'][record])
        key=(common.tobytes(),tau)
        if key not in layout_cache:
            _,trend,inverse,harmonic=_layout_geometry(time,common,tau,period)
            h=harmonic.reshape(len(obs),len(period),2)
            pinv,_=_psd_inverse_and_rank(np.einsum('tpi,tpj->pij',h,h,optimize=True))
            layout_cache[key]=(trend,inverse,h,pinv)
        trend,inverse,h,pinv=layout_cache[key]
        white=ou_whiten(np.where(common,values[row],0.)[None],time,common[None],np.asarray([tau]))[0,obs]
        residual=white-trend@(inverse@(trend.T@white))
        rhs=np.einsum('tpi,t->pi',h,residual,optimize=True)
        coefficient=np.einsum('pij,pj->pi',pinv,rhs,optimize=True)
        z=coefficient[:,0]-1j*coefficient[:,1]
        z=np.divide(z,abs(z),out=np.zeros_like(z),where=abs(z)>np.finfo(float).tiny)
        location=phase@(q[row]*z)
        target[row,:,0]=location.real;target[row,:,1]=location.imag
    return target,mask



def equivariant_circular_source_geometry(transfer_statistics,analytic_basis=None):
    """Own-carrier-relative complex delay coordinates, with SO(2) symmetry.

    The learner sees relative phase and Hermitian mixing state, never an
    absolute phase or a raw offset/trend. Its output is a relative FG phasor;
    multiplying by the current No carrier restores the physical source phase.
    """
    from scipy.signal import hilbert
    from source_assignment_unified import detrend
    st=transfer_statistics;base=st['source_statistics'];time=np.asarray(st['time'],float)
    mask=np.asarray(st['mask'],bool);raw=np.asarray(base['source_raw_basis'],float)
    n,t,_=raw.shape
    if analytic_basis is None:
        own=detrend(raw[:,:,0],time,mask);quadrature=np.zeros_like(own)
        for record in range(n):
            observed=np.flatnonzero(mask[record])
            if len(observed)<8:continue
            actual=time[observed];duration=actual[-1]-actual[0];coordinate=(actual-actual[0])/duration
            value=own[record,observed];spacing=np.diff(coordinate)
            if np.allclose(spacing,spacing[0],rtol=1e-10,atol=abs(spacing[0])*1e-12):
                quadrature[record,observed]=hilbert(value).imag
            else:
                window=1.+np.median(spacing[spacing>0.])
                modes=min(20,(len(observed)-1)//2,max(1,int(np.ceil(2.*window*duration/np.min(base['period'])))))
                angle=2.*np.pi*coordinate[:,None]*np.arange(1,modes+1)[None]/window
                cosine,sine=np.cos(angle),np.sin(angle);fourier=np.column_stack([cosine,sine])
                fourier-=fourier.mean(0,keepdims=True)
                coefficient=np.linalg.solve(fourier.T@fourier+1e-10*len(observed)*np.eye(2*modes),fourier.T@value)
                quadrature[record,observed]=sine@coefficient[:modes]-cosine@coefficient[modes:]
        analytic=np.stack([own+1j*quadrature,raw[:,:,1]+1j*raw[:,:,2]],axis=2)
    else:
        analytic=np.asarray(analytic_basis,np.complex128)
        assert analytic.shape==(n,t,2)
    analytic=np.where(mask[:,:,None],analytic,0.)
    own_energy=np.sum(abs(analytic[:,:,0])**2,axis=1)
    amplitude=np.sqrt(own_energy/np.maximum(mask.sum(1),1))
    z=analytic/np.maximum(amplitude,np.finfo(float).tiny)[:,None,None]
    carrier=np.divide(z[:,:,0],abs(z[:,:,0]),out=np.zeros((n,t),complex),where=abs(z[:,:,0])>np.finfo(float).tiny)
    location=time[:,None]-np.asarray(st['delays'])[None]
    right=np.searchsorted(time,location,side='right').clip(1,t-1);left=right-1
    fraction=(location-time[left])/(time[right]-time[left])
    available=mask[:,left]&mask[:,right]&(location[None]>=time[0])&(location[None]<=time[-1])
    delayed=(1.-fraction[None,:,:,None])*z[:,left,:]+fraction[None,:,:,None]*z[:,right,:]
    delayed=np.where(available[:,:,:,None],delayed,0.)
    central=int(np.argmin(abs(st['lag_fractions'])));assert float(st['lag_fractions'][central])==0.
    delayed[:,:,central]=z
    relative=delayed*np.conj(carrier)[:,:,None,None]
    local=np.stack([relative.real,relative.imag],axis=4).reshape(n,t,-1)
    energy=np.sum(abs(z)**2,axis=1);cross=np.sum(z[:,:,0]*np.conj(z[:,:,1]),axis=1)
    total=np.maximum(energy.sum(1),np.finfo(float).tiny)
    state=np.column_stack([(energy[:,0]-energy[:,1])/total,2.*cross.real/total,2.*cross.imag/total])
    features=np.concatenate([local,np.broadcast_to(state[:,None],(n,t,3))],axis=2)
    return dict(features=features,carrier=carrier,analytic_basis=analytic,
        representation='relative_carrier',feature_layout='17_complex_own_peer_delays_relative_to_own_carrier_plus_3_Hermitian_mixing_coordinates')

def fit_circular_phase_source_operator(transfer_statistics,reference_signal,reference_index,
        reference_source_id,independent_unit,reference_period=None,ridge=.1,maxiter=100,reference_log_likelihood=None,phase_representation='direct'):
    """Conditional mean of a source phasor, supervised only on permitted rows.

    Two deterministic full-sample histogram boosting regressors learn the real
    and imaginary circular coordinates. There is no scalar-period prediction
    head. This prototype uses no early-stopping/validation split or row sampling.
    """
    from sklearn.ensemble import HistGradientBoostingRegressor
    import time
    started=time.perf_counter();st=transfer_statistics;idx=np.asarray(reference_index,int)
    if phase_representation not in {'direct','relative_carrier'}:raise ValueError('unknown circular source phase representation')
    geometry=None
    if phase_representation=='relative_carrier':
        if 'equivariant_phase_geometry' not in st:st['equivariant_phase_geometry']=equivariant_circular_source_geometry(st)
        geometry=st['equivariant_phase_geometry'];features=geometry['features']
    else:
        features=st.get('circular_phase_features')
        if features is None:features=circular_phase_source_features(st)
    target,mask=reference_circular_phase_targets(st,reference_signal,idx,reference_period,reference_log_likelihood)
    if geometry is not None:
        relative_target=(target[:,:,0]+1j*target[:,:,1])*np.conj(geometry['carrier'][idx])
        target=np.stack([relative_target.real,relative_target.imag],axis=2)
    source=np.asarray(reference_source_id).astype(str)[idx];unit=np.asarray(independent_unit).astype(str)[idx]
    keys,code=np.unique(np.column_stack([unit,source]),axis=0,return_inverse=True)
    units,source_unit=np.unique(keys[:,0],return_inverse=True)
    weight=1./(len(units)*np.bincount(source_unit)[source_unit[code]]*np.bincount(code)[code])
    point_weight=np.broadcast_to(weight[:,None]/mask.sum(1)[:,None],mask.shape)[mask]
    point_weight/=point_weight.mean()
    x=np.asarray(features[idx][mask],np.float64);y=target[mask]
    models=[]
    for coordinate in range(2):
        model=FullCorpusHistGradientBoostingRegressor(loss='squared_error',max_iter=int(maxiter),
            max_leaf_nodes=15,min_samples_leaf=20,l2_regularization=float(ridge)/len(units),
            early_stopping=False,random_state=12345)
        model.fit(x,y[:,coordinate],sample_weight=point_weight);models.append(model)
    fitted=np.column_stack([model.predict(x) for model in models])
    training_loss=float(np.average(np.sum((fitted-y)**2,axis=1),weights=point_weight))
    return dict(models=models,source_operator='conditional_circular_mean_v1',phase_representation=phase_representation,
        feature_layout=(geometry['feature_layout'] if geometry is not None else '17_No_physical_delays_x_own_peer_quadrature_plus_5_tracefree_No_covariance'),
        lag_fractions=np.asarray(st['lag_fractions']).copy(),period_scale=float(st['period_scale']),
        summary=dict(reference_rows=len(idx),training_points=len(x),effective_training_units=len(units),
            independent_source_count=len(keys),training_circular_mse=training_loss,
            trees_per_coordinate=int(maxiter),max_leaf_nodes=15,training_split=False,
            input_sampling=False,binning_subsample=models[0]._bin_mapper.subsample,phase_representation=phase_representation,wall_time_s=time.perf_counter()-started))


def circular_phase_source_observations(transfer_statistics,operator,return_phase=False):
    """Current-No circular evidence, marginal over an unknown source phase.

    For m(t)=E[exp(i phi(t))|No], the recognition field is
    log I0(abs(sum_t m(t) exp(-2pi i t/T))). Source phase origin is integrated,
    not fixed by a population template. This is a learned conditional score,
    not a claim of independent noise at all overlapping delay windows.
    """
    from scipy.special import i0e
    st=transfer_statistics
    assert np.array_equal(st['lag_fractions'],operator['lag_fractions'])
    assert float(st['period_scale'])==float(operator['period_scale'])
    geometry=None
    if operator.get('phase_representation','direct')=='relative_carrier':
        if 'equivariant_phase_geometry' not in st:st['equivariant_phase_geometry']=equivariant_circular_source_geometry(st)
        geometry=st['equivariant_phase_geometry'];features=geometry['features']
    else:
        features=st.get('circular_phase_features')
        if features is None:features=circular_phase_source_features(st)
    n,t,d=features.shape;x=features.reshape(-1,d)
    m=np.column_stack([model.predict(x) for model in operator['models']]).reshape(n,t,2)
    norm=np.sqrt(np.sum(m*m,axis=2));m/=np.maximum(norm,1.)[:,:,None]
    z=m[:,:,0]+1j*m[:,:,1]
    if geometry is not None:z=z*geometry['carrier']
    z=np.where(st['mask'],z,0.)
    time=np.asarray(st['time'],float);period=np.asarray(st['source_statistics']['period'],float)
    result=z@np.exp(-2j*np.pi*time[:,None]/period[None])
    amplitude=abs(result);score=np.log(i0e(amplitude))+amplitude
    output=dict(period_log_score=score,source_count=st['mask'].sum(1),
        score_semantics='conditional_source_phase_origin_marginal_recognition; no raw-noise likelihood claim')
    if return_phase:output['source_phasor']=np.stack([z.real,z.imag],axis=-1)
    return output
def circular_source_observations(obs,parameters,cases=None):
    """Recompute circular source recognition from current No and learned trees."""
    import joblib
    from respi_hb_observation import build_source_filter_ou_statistics,build_temporal_source_transfer_statistics
    params=parameters;ids=np.asarray(params['case_index'],int)
    selected=ids.copy() if cases is None else np.asarray(cases,int)
    lookup={int(case):row for row,case in enumerate(ids)}
    if not np.isin(selected,ids).all():raise ValueError('circular parameters lack an actual requested calibration case')
    if not np.array_equal(params['period'],obs['period']):raise ValueError('circular and No period supports differ')
    scale=float(params['period_scale']);lag=np.asarray(params['lag_fractions'],float)
    st=build_temporal_source_transfer_statistics(build_source_filter_ou_statistics(obs),scale,lag)
    if str(np.asarray(params.get('phase_representation','direct')).item())=='direct':st['circular_phase_features']=circular_phase_source_features(st)
    scores=[]
    for case in selected:
        row=lookup[int(case)];operator=joblib.load(str(params['detector_joblib_path'][row]))
        scores.append(circular_phase_source_observations(st,operator)['period_log_score'])
    return dict(case_index=selected.copy(),period=np.asarray(obs['period']).copy(),
        trace_id=np.asarray(obs['trace_id']).astype(str),source_log_likelihood=np.asarray(scores),
        source_information_count=np.asarray(obs['effective_dof'],float),
        observation_kind=np.asarray('No_only_conditional_circular_phase_recognition'))


def circular_source_recognition_field(obs,measured,case):
    """One original record's phase message, on the same No information scale."""
    assert np.array_equal(measured['trace_id'],np.asarray(obs['trace_id']).astype(str))
    row=np.flatnonzero(np.asarray(measured['case_index'],int)==int(case)).item()
    score=np.asarray(measured['source_log_likelihood'][row],float)
    return (score-score.max(1,keepdims=True))/np.sqrt(np.maximum(obs['effective_dof'],1.))[:,None]


def _peak_positive_log(value):
    value=np.asarray(value,float)
    out=np.full(value.shape,-np.inf)
    np.log(value,out=out,where=value>0.)
    return out


def prepare_peak_renewal_basis(event_time,event_count,period,variance,duration,origin=None):
    """Fixed Gamma bases for finite-window true-peak renewal plus Poisson clutter.

    period is N x P (continuous reference T uses P=1). The infinite missed-cycle
    tail is retained analytically; only Gamma terms below floating precision on
    the finite observed window are replaced by their exact geometric tail limit.
    """
    from scipy.special import gammainc,gammaincc,gammaln
    count=np.asarray(event_count,int);times=np.asarray(event_time,float)
    n=len(count);k=int(np.max(count,initial=0));times=times[:,:k]
    t=np.asarray(period,float)
    if t.ndim==1:t=np.broadcast_to(t[None],(n,len(t))).copy()
    assert t.shape[0]==n and np.all(t>0.)
    d=np.broadcast_to(np.asarray(duration,float),(n,)).copy()
    start=np.zeros(n) if origin is None else np.broadcast_to(np.asarray(origin,float),(n,))
    valid=np.arange(k)[None]<count[:,None]
    position=np.where(valid,times-start[:,None],0.)
    assert np.all((position>=0.)|~valid) and np.all((position<=d[:,None])|~valid)
    v,inverse=np.unique(np.asarray(variance,float),return_inverse=True)
    shape=t[None]**2/v[:,None,None];scale=v[:,None,None]/t[None]
    order=int(np.floor(np.max(d[:,None]/t)))+1
    z=d[None,:,None]/scale
    eps=np.finfo(float).eps
    while max(float(gammainc(order*shape,z).max()),float(gammainc(order*shape+1.,z).max()))>=eps:
        order+=1
    cycles=np.arange(1,order+1,dtype=float)
    a=shape[...,None]*cycles;theta=scale[...,None]
    difference=position[:,None,:]-position[:,:,None]
    pair=(np.arange(k)[:,None]<np.arange(k)[None,:])[None]&valid[:,:,None]&valid[:,None,:]
    safe=np.where(pair,difference,1.)
    x=safe[None,:,None,:,:,None]
    logpdf=((a[...,None,None,:]-1.)*np.log(x)-x/theta[...,None,None,:]
            -gammaln(a)[...,None,None,:]-a[...,None,None,:]*np.log(theta[...,None,None,:]))
    first=position[None,:,None,:,None]/scale[...,None,None]
    last=(d[:,None]-position)[None,:,None,:,None]/scale[...,None,None]
    sf_first=gammaincc(a[...,None,:],first);sf_last=gammaincc(a[...,None,:],last)
    sf_d=gammaincc(a,d[None,:,None,None]/theta)
    sf_d_plus=gammaincc(a+1.,d[None,:,None,None]/theta)
    excess=np.maximum(cycles[None,None,None]*t[None,:,:,None]*sf_d_plus
                       -d[None,:,None,None]*sf_d,0.)
    return {"gamma_log_pdf":logpdf,"gamma_log_sf_first":_peak_positive_log(sf_first),
        "gamma_log_sf_last":_peak_positive_log(sf_last),"gamma_log_excess":_peak_positive_log(excess),
        "regime_variance_index":inverse,"variance":np.asarray(variance,float),
        "event_count":count,"valid_peak":valid,"valid_pair":pair,"period":t,
        "duration":d,"cycles":cycles,"tail_order":order,
        "gamma_tail_error_tolerance":eps,"n_event_capacity":k}


def peak_renewal_components(basis,clutter_rate,recall,uninformative_rate,mark_log_ratio=None,mark_clutter_log_density=None):
    """Exact log-domain sum of all true/clutter peak assignments on each window."""
    from scipy.special import logsumexp
    rate=np.asarray(clutter_rate,float);rho=np.asarray(recall,float)
    assert np.all(rate>0.) and np.all((rho>0.)&(rho<1.))
    index=basis["regime_variance_index"];m=basis["cycles"];k=basis["n_event_capacity"]
    t=basis["period"];d=basis["duration"];count=basis["event_count"]
    logg=np.log(rho)[:,None]+(m[None]-1.)*np.log1p(-rho)[:,None]
    tail=basis["tail_order"]*np.log1p(-rho)
    pair=logsumexp(basis["gamma_log_pdf"][index]+logg[:,None,None,None,None,:],axis=-1)
    pair=np.where(basis["valid_pair"][None,:,None],pair,-np.inf)
    first=np.logaddexp(logsumexp(basis["gamma_log_sf_first"][index]
        +logg[:,None,None,None,:],axis=-1),tail[:,None,None,None])
    last=np.logaddexp(logsumexp(basis["gamma_log_sf_last"][index]
        +logg[:,None,None,None,:],axis=-1),tail[:,None,None,None])
    first=np.minimum(first,0.);last=np.minimum(last,0.)
    zerofinite=logsumexp(basis["gamma_log_excess"][index]+logg[:,None,None,:],axis=-1)
    zerofinite+=np.log(rho)[:,None,None]-np.log(t)[None]
    zerotail=tail[:,None,None]+np.log1p(rho[:,None,None]*(basis["tail_order"]-d[None,:,None]/t[None]))
    zero=np.minimum(np.logaddexp(zerofinite,zerotail),0.)
    lograte=np.log(rate);alpha=[]
    for event in range(k):
        initial=first[...,event]+np.log(rho)[:,None,None]-np.log(t)[None]-lograte[:,None,None]
        if event:
            previous=np.stack(alpha,axis=-1)
            incoming=logsumexp(previous+pair[...,:event,event]-lograte[:,None,None,None],axis=-1)
            initial=np.logaddexp(initial,incoming)
        if mark_log_ratio is not None:initial=initial+mark_log_ratio[None,:,None,event]
        alpha.append(np.where(basis["valid_peak"][None,:,None,event],initial,-np.inf))
    ratio=zero if not k else np.logaddexp(zero,logsumexp(np.stack(alpha,axis=-1)+last,axis=-1))
    base=-rate[:,None,None]*d[None,:,None]+count[None,:,None]*lograte[:,None,None]
    active=(base+ratio).transpose(1,0,2)
    noinfo=-float(uninformative_rate)*d+count*np.log(float(uninformative_rate))
    if mark_clutter_log_density is not None:
        mark_sum=np.sum(np.where(basis["valid_peak"],mark_clutter_log_density,0.),axis=1)
        active=active+mark_sum[:,None,None];noinfo=noinfo+mark_sum
    return {"active_log_likelihood":active,"uninformative_log_likelihood":noinfo,
            "zero_true_peak_log_probability":zero.transpose(1,0,2),
            "detected_interval_log_density":pair.transpose(1,0,2,3,4),
            "initial_interval_log_survival":first.transpose(1,0,2,3),
            "last_interval_log_survival":last.transpose(1,0,2,3)}


def peak_renewal_source_posterior(components,period_prior,quality_probability,uninformative_probability,period):
    """One period/quality/detection-state posterior belongs to each physical source."""
    from scipy.special import logsumexp
    prior=np.asarray(period_prior,float);quality=np.asarray(quality_probability,float)
    p0=float(uninformative_probability)
    active=(components["active_log_likelihood"]+np.log1p(-p0)+np.log(quality)[None,:,None]
            +np.log(prior)[None,None])
    noinfo=components["uninformative_log_likelihood"][:,None]+np.log(p0)+np.log(prior)[None]
    normal=logsumexp(np.concatenate([active,noinfo[:,None]],axis=1),axis=(1,2))
    posterior=np.exp(logsumexp(active,axis=1)-normal[:,None])+np.exp(noinfo-normal[:,None])
    qm=np.exp(logsumexp(active,axis=2)-normal[:,None])
    null=np.exp(logsumexp(noinfo,axis=1)-normal)
    estimate=posterior@period
    standard_deviation=np.sqrt(np.maximum(posterior@(period**2)-estimate**2,0.))
    return {"posterior":posterior,"estimate":estimate,"informative_probability":1.-null,
        "foreground_null_probability":null,"event_quality_posterior":qm,
        "regime_posterior":np.column_stack([qm,null]),"posterior_standard_deviation":standard_deviation,
        "log_evidence":normal}


def _peak_torch_basis(basis):
    import torch
    index=basis["regime_variance_index"]
    output={key:torch.as_tensor(basis[key][index],dtype=torch.float64) for key in
        ["gamma_log_pdf","gamma_log_sf_first","gamma_log_sf_last","gamma_log_excess"]}
    output.update({key:torch.as_tensor(basis[key],dtype=(torch.bool if key in
        ["valid_peak","valid_pair"] else torch.float64)) for key in
        ["valid_peak","valid_pair","event_count","period","duration","cycles"]})
    output.update(tail_order=basis["tail_order"],n_event_capacity=basis["n_event_capacity"])
    return output


def _peak_torch_safe_logsumexp(value,dim=-1):
    import torch
    good=torch.isfinite(value).any(dim=dim,keepdim=True)
    safe=torch.where(good,value,torch.zeros_like(value))
    total=torch.logsumexp(safe,dim=dim)
    return torch.where(good.squeeze(dim),total,torch.full_like(total,-torch.inf))


def peak_renewal_components_torch(basis,clutter_rate,recall,uninformative_rate,mark_log_ratio=None,mark_clutter_log_density=None):
    """Same finite-window recurrence, differentiable only through rate/retention."""
    import torch
    rho=recall;rate=clutter_rate;t=basis["period"];d=basis["duration"]
    logg=torch.log(rho)[:,None]+(basis["cycles"][None]-1.)*torch.log1p(-rho)[:,None]
    tail=basis["tail_order"]*torch.log1p(-rho)
    pair=torch.logsumexp(basis["gamma_log_pdf"]+logg[:,None,None,None,None,:],dim=-1)
    pair=pair.masked_fill(~basis["valid_pair"][None,:,None],-torch.inf)
    first=torch.logaddexp(torch.logsumexp(basis["gamma_log_sf_first"]
        +logg[:,None,None,None,:],dim=-1),tail[:,None,None,None]).clamp(max=0.)
    last=torch.logaddexp(torch.logsumexp(basis["gamma_log_sf_last"]
        +logg[:,None,None,None,:],dim=-1),tail[:,None,None,None]).clamp(max=0.)
    zfinite=torch.logsumexp(basis["gamma_log_excess"]+logg[:,None,None,:],dim=-1)
    zfinite=zfinite+torch.log(rho)[:,None,None]-torch.log(t)[None]
    ztail=tail[:,None,None]+torch.log1p(rho[:,None,None]*(basis["tail_order"]-d[None,:,None]/t[None]))
    zero=torch.logaddexp(zfinite,ztail).clamp(max=0.)
    lograte=torch.log(rate);alpha=[];k=basis["n_event_capacity"]
    for event in range(k):
        current=first[...,event]+torch.log(rho)[:,None,None]-torch.log(t)[None]-lograte[:,None,None]
        if event:
            incoming=_peak_torch_safe_logsumexp(torch.stack(alpha,dim=-1)+pair[...,:event,event]
                                                -lograte[:,None,None,None],dim=-1)
            current=torch.logaddexp(current,incoming)
        if mark_log_ratio is not None:current=current+mark_log_ratio[None,:,None,event]
        alpha.append(torch.where(basis["valid_peak"][None,:,None,event],current,
                                 torch.full_like(current,-torch.inf)))
    ratio=zero if not k else torch.logaddexp(zero,_peak_torch_safe_logsumexp(
        torch.stack(alpha,dim=-1)+last,dim=-1))
    base=-rate[:,None,None]*d[None,:,None]+basis["event_count"][None,:,None]*lograte[:,None,None]
    noinfo=-uninformative_rate*d+basis["event_count"]*torch.log(uninformative_rate)
    active=(base+ratio).permute(1,0,2)
    if mark_clutter_log_density is not None:
        mark_sum=torch.where(basis["valid_peak"],mark_clutter_log_density,torch.zeros_like(mark_clutter_log_density)).sum(dim=1)
        active=active+mark_sum[:,None,None];noinfo=noinfo+mark_sum
    return active,noinfo


def fit_peak_renewal_quality(event_time,event_count,reference_period,duration,weights,
        reference_rr_variance,reference_timing_variance,reference_precision,reference_recall,
        *,maxiter=900,progress=False,mark_probability=None,initial_parameters=None):
    """Original source/unit scope, one exact marginal objective, optional peak marks."""
    import os,torch
    from scipy.special import expit,logit,softmax
    from scipy.optimize import minimize
    torch.set_num_threads(int(os.cpu_count()))
    count=np.asarray(event_count,int);target=np.asarray(reference_period,float)
    d=np.broadcast_to(np.asarray(duration,float),target.shape)
    weight=np.asarray(weights,float);weight=weight/weight.sum()
    multipliers=np.asarray([1.,1.,1.,4.]);r=len(multipliers)
    variance=float(reference_rr_variance)+2.*float(reference_timing_variance)
    basis=prepare_peak_renewal_basis(event_time,count,target[:,None],variance*multipliers,d)
    tb=_peak_torch_basis(basis);tw=torch.as_tensor(weight,dtype=torch.float64)
    eps=np.finfo(float).eps
    empirical_false=(1.-float(reference_precision))*count/d
    excess=np.maximum(count-float(reference_recall)*d/target,0.)/d
    rates=np.maximum(np.asarray([np.quantile(empirical_false,.25),np.median(empirical_false),
        max(float(np.max(excess)),float(np.max(empirical_false))),np.median(empirical_false)]),eps)
    empirical_recall=np.clip(float(reference_precision)*count*target/d,expit(-16.),expit(16.))
    recalls=np.asarray([np.quantile(empirical_recall,.75),np.min(empirical_recall),
        np.quantile(empirical_recall,.75),np.median(empirical_recall)])
    p0=float((np.sum(count<2)+.5)/(len(count)+1.))
    initial=np.r_[np.log(rates),logit(recalls),np.zeros(r-1),
        np.log(max(float(np.average(count/d,weights=weight)),eps)),logit(p0)]
    bounds=[(-30.,10.)]*r+[(-16.,16.)]*r+[(-16.,16.)]*(r-1)+[(-30.,10.),(-16.,16.)]
    if initial_parameters is not None:
        old=initial_parameters;pi=np.asarray(old["event_quality_probability"])
        initial=np.r_[np.log(old["event_clutter_rate"]),logit(old["event_recall"]),
            np.log(pi[:-1])-np.log(pi[-1]),np.log(old["event_uninformative_rate"]),
            logit(old["event_uninformative_probability"])]
    quality_size=len(initial);marked=mark_probability is not None;mark_data=None;tmark=None
    if marked:
        initial_quality=np.clip(initial,np.asarray(bounds)[:,0],np.asarray(bounds)[:,1])
        initial_component=peak_renewal_components(basis,np.exp(initial_quality[:r]),
            expit(initial_quality[r:2*r]),np.exp(initial_quality[-2]))
        initial_pi=softmax(np.r_[initial_quality[2*r:3*r-1],0.])
        responsibility=peak_renewal_true_probabilities(basis,initial_component,np.exp(initial_quality[:r]),
            expit(initial_quality[r:2*r]),initial_pi,float(expit(initial_quality[-1])))
        mark_data=prepare_peak_mark_observations(np.asarray(mark_probability)[:,:basis["n_event_capacity"]],count)
        x=mark_data["value"];valid=mark_data["valid"]
        w=weight[:,None]*valid
        true_weight=w*responsibility;false_weight=w*(1.-responsibility)
        mean_f=float(np.sum(true_weight*x)/max(float(true_weight.sum()),eps))
        mean_c=float(np.sum(false_weight*x)/max(float(false_weight.sum()),eps))
        mu_c=min(mean_f,mean_c);delta=max(abs(mean_f-mean_c),eps)
        pooled=float(np.sum(true_weight*(x-mean_f)**2+false_weight*(x-mean_c)**2)/max(float(w.sum()),eps))
        scale=max(float(np.sqrt(3.*pooled)/np.pi),np.sqrt(eps))
        mark_scale_center=np.log(scale)
        initial=np.r_[initial,mu_c,np.log(delta),np.log(scale)]
        bounds+=[(-40.,40.),(-16.,6.),(-16.,8.)]
        tmark={k:torch.as_tensor(mark_data[k],dtype=(torch.bool if k in
            ["valid","right_censored"] else torch.float64)) for k in ["value","valid","right_censored"]}
        tmark.update(lower=float(mark_data["lower"]),upper=float(mark_data["upper"]))
    initial=np.clip(initial,np.asarray(bounds)[:,0],np.asarray(bounds)[:,1]);last={}
    def objective(array):
        theta=torch.tensor(array,dtype=torch.float64,requires_grad=True)
        rate=torch.exp(theta[:r]);rho=torch.sigmoid(theta[r:2*r])
        pi=torch.log_softmax(torch.cat([theta[2*r:3*r-1],torch.zeros(1,dtype=torch.float64)]),dim=0)
        rate0=torch.exp(theta[quality_size-2])
        lp0=torch.nn.functional.logsigmoid(theta[quality_size-1])
        lp1=torch.nn.functional.logsigmoid(-theta[quality_size-1])
        ratio=None;mark_clutter=None
        if marked:
            ratio,mark_clutter=peak_logistic_mark_density_torch(tmark,theta[quality_size],
                torch.exp(theta[quality_size+1]),torch.exp(theta[quality_size+2]))
        active,noinfo=peak_renewal_components_torch(tb,rate,rho,rate0,ratio,mark_clutter)
        periodic=torch.logsumexp(active[:,:,0]+pi[None],dim=1)
        value=-torch.sum(tw*torch.logaddexp(lp1+periodic,lp0+noinfo))
        if marked:
            # One very weak source-equivalent log-scale prior; fixed before LOSO.
            value=value+(theta[quality_size+2]-mark_scale_center)**2/(32.*len(count))
        value.backward();gradient=theta.grad.detach().numpy().copy()
        loss=float(value.detach());last["loss"]=loss
        return loss,gradient
    initial_loss=objective(initial)[0];iteration=[0]
    def callback(array):
        iteration[0]+=1
        if progress and iteration[0]%25==0:
            print("MARKED_PEAK_MLE" if marked else "PEAK_RENEWAL_QUALITY_MLE",
                iteration[0],"weighted_negative_log_likelihood",last["loss"],flush=True)
    fit=minimize(objective,initial,jac=True,method="L-BFGS-B",bounds=bounds,
        options={"maxiter":min(200,int(maxiter)),"ftol":1e-10},callback=callback)
    x=fit.x
    parameters={"event_model":("finite_window_marked_gamma_renewal_poisson_clutter_v1" if marked else
                              "finite_window_stationary_gamma_renewal_poisson_clutter_v1"),
        "event_clutter_rate":np.exp(x[:r]),"event_recall":expit(x[r:2*r]),
        "event_quality_probability":softmax(np.r_[x[2*r:3*r-1],0.]),
        "event_uninformative_rate":float(np.exp(x[quality_size-2])),
        "event_uninformative_probability":float(expit(x[quality_size-1])),
        "event_effective_interval_variance":variance,"event_variance_multiplier":multipliers,
        "event_tail_tolerance":np.finfo(float).eps}
    if marked:
        parameters.update(event_mark_model="selected_right_censored_ordered_shared_scale_logistic_v1",
            event_mark_mu_clutter=float(x[quality_size]),
            event_mark_mean_separation=float(np.exp(x[quality_size+1])),
            event_mark_scale=float(np.exp(x[quality_size+2])),
            event_mark_lower=float(mark_data["lower"]),event_mark_upper=float(mark_data["upper"]),
            event_mark_probability_resolution=float(mark_data["probability_resolution"]))
    summary={"n_legal_training_sources":len(count),"continuous_reference_periods":True,
        "initial_weighted_negative_log_likelihood":initial_loss,
        "final_weighted_negative_log_likelihood":float(fit.fun),"nit":int(fit.nit),
        "nfev":int(fit.nfev),"success":bool(fit.success),"message":str(fit.message),
        "n_free_parameters":len(initial),"maxiter_used":min(200,int(maxiter)),
        "source_unit_balanced_weights":True,"gamma_basis_tail_order":basis["tail_order"],
        "detector_or_reference_variance_refit":False,
        "recall_support":"logistic (0,1); numerical bounds only; no 0.25 cutoff",
        "time_noise_definition":"observed renewal interval effective variance; fixed original RR+2timing",
        "marked_observation":marked,
        "mark_initialization":"unmarked train-RR-conditioned exact forward/backward responsibilities" if marked else "none",
        "mark_density":"shared-scale ordered logistic, selected at detector .5, numeric saturation tail mass" if marked else "none",
        "mark_scale_prior":"log-scale centered at train initialization; sd4; one source equivalent" if marked else "none"}
    return parameters,summary


def qrs_source_peak_marks(observation_bundle,parameters,event_observation,actual_case):
    """Evaluate the original detector only at cached peaks; no new peak search."""
    import joblib
    from source_assignment_distribution import (_shared_landmark_preprocess,
        shared_landmark_event_features,_shared_landmark_unit_seconds)
    obs=observation_bundle;params=parameters
    unit=str(np.asarray(params["time_unit"]).item())
    conversion=_shared_landmark_unit_seconds(str(np.asarray(obs.get("time_unit",unit)).item()))/_shared_landmark_unit_seconds(unit)
    physical=dict(time=np.asarray(obs["time"],float)*conversion,signal=np.asarray(obs["signal"],float),
        mask=np.asarray(obs["mask"],bool),run_index=np.asarray(obs["run_index"],int),
        source_index=np.asarray(obs["run_index"],int),source_names=np.asarray(obs["run_names"]).astype(str))
    prepared=_shared_landmark_preprocess(physical,float(np.max(params["period"])),
        int(params["measurement_channel_count"]),feature_options=json.loads(str(params.get("feature_options_json","{}"))))
    assert np.array_equal(prepared["source_names"],event_observation["source_id"])
    ids=np.asarray(params["case_index"],int);row=int(np.flatnonzero(ids==int(actual_case))[0])
    saved=joblib.load(str(params["detector_joblib_path"]));detectors=saved["models"] if isinstance(saved,dict) else saved
    features=shared_landmark_event_features(prepared,float(params["learned_QRS_width"][row]),
        params["learned_temporal_lags"][row],feature_options=json.loads(str(params.get("feature_options_json","{}"))))
    count=np.asarray(event_observation["source_event_count"][0],int)
    times=np.asarray(event_observation["source_event_time"][0],float)
    selected=[]
    for source in range(len(count)):
        target=times[source,:count[source]];actual=prepared["times"][source]
        index=np.searchsorted(actual,target)
        assert np.all(index<len(actual)) and np.allclose(actual[index],target,rtol=0.,atol=1e-10)
        selected.append(features[source][index])
    output=np.full(times.shape,np.nan,dtype=float)
    if count.sum():
        probability=detectors[row].predict_proba(np.concatenate(selected,axis=0))[:,1].astype(np.float32)
        pieces=np.split(probability,np.cumsum(count)[:-1])
        for source,value in enumerate(pieces):output[source,:count[source]]=value
    return output[None]


def prepare_peak_mark_observations(probability,event_count):
    """Selected float32 detector marks, with right-censoring at numeric saturation."""
    from scipy.special import logit
    p=np.asarray(probability,float);count=np.asarray(event_count,int)
    valid=np.arange(p.shape[1])[None]<count[:,None]
    assert np.all(p[valid]>=.5) and np.all(p[valid]<=1.)
    eps=float(np.finfo(np.float32).eps)
    safe=np.where(valid,p,.75)
    mark=logit(np.clip(safe,eps,1.-eps))
    return {"value":mark,"valid":valid,"right_censored":valid&(safe>=1.-eps),
        "lower":0.,"upper":float(logit(1.-eps)),"probability_resolution":eps}


def peak_logistic_mark_density(mark_data,mu_clutter,mean_separation,scale):
    """Shared-scale, ordered Logistic marks conditional on peak selection.

    Above the float32 saturation point the observation is a tail mass, not an
    infinite logit density. This preserves a normalized mark law and bounded,
    monotone true/clutter evidence without a hand-set clipping threshold.
    """
    x=mark_data["value"];lower=float(mark_data["lower"]);upper=float(mark_data["upper"])
    def one(mu):
        z=(x-float(mu))/float(scale)
        density=-np.log(float(scale))-np.logaddexp(0.,z)-np.logaddexp(0.,-z)
        normalization=-np.logaddexp(0.,(lower-float(mu))/float(scale))
        censored=-np.logaddexp(0.,(upper-float(mu))/float(scale))-normalization
        logp=np.where(mark_data["right_censored"],censored,density-normalization)
        return np.where(mark_data["valid"],logp,0.)
    clutter=one(mu_clutter);foreground=one(float(mu_clutter)+float(mean_separation))
    return foreground-clutter,clutter


def peak_logistic_mark_density_torch(mark_data,mu_clutter,mean_separation,scale):
    import torch
    x=mark_data["value"];lower=mark_data["lower"];upper=mark_data["upper"]
    def one(mu):
        z=(x-mu)/scale
        density=-torch.log(scale)-torch.nn.functional.softplus(z)-torch.nn.functional.softplus(-z)
        normalization=-torch.nn.functional.softplus((lower-mu)/scale)
        censored=-torch.nn.functional.softplus((upper-mu)/scale)-normalization
        logp=torch.where(mark_data["right_censored"],censored,density-normalization)
        return torch.where(mark_data["valid"],logp,torch.zeros_like(logp))
    clutter=one(mu_clutter);foreground=one(mu_clutter+mean_separation)
    return foreground-clutter,clutter


def peak_renewal_true_probabilities(basis,components,clutter_rate,recall,quality_probability,uninformative_probability):
    """Exact train-reference-conditioned peak responsibilities for mark initialization."""
    from scipy.special import logsumexp
    assert basis["period"].shape[1]==1
    rate=np.asarray(clutter_rate);rho=np.asarray(recall)
    pair=components["detected_interval_log_density"].transpose(1,0,2,3,4)
    first=components["initial_interval_log_survival"].transpose(1,0,2,3)
    last=components["last_interval_log_survival"].transpose(1,0,2,3)
    zero=components["zero_true_peak_log_probability"].transpose(1,0,2)
    k=basis["n_event_capacity"];t=basis["period"];alpha=[]
    for event in range(k):
        value=first[...,event]+np.log(rho)[:,None,None]-np.log(t)[None]-np.log(rate)[:,None,None]
        if event:value=np.logaddexp(value,logsumexp(np.stack(alpha,axis=-1)
            +pair[...,:event,event]-np.log(rate)[:,None,None,None],axis=-1))
        alpha.append(np.where(basis["valid_peak"][None,:,None,event],value,-np.inf))
    if not k:return np.empty((len(t),0))
    a=np.stack(alpha,axis=-1);beta=[None]*k
    for event in range(k-1,-1,-1):
        value=last[...,event]
        if event+1<k:value=np.logaddexp(value,logsumexp(pair[...,event,event+1:]
            -np.log(rate)[:,None,None,None]+np.stack(beta[event+1:],axis=-1),axis=-1))
        beta[event]=np.where(basis["valid_peak"][None,:,None,event],value,-np.inf)
    b=np.stack(beta,axis=-1)
    ratio=np.logaddexp(zero,logsumexp(a+last,axis=-1))
    active=components["active_log_likelihood"][:,:,0]+np.log1p(-uninformative_probability)+np.log(quality_probability)[None]
    noinfo=components["uninformative_log_likelihood"]+np.log(uninformative_probability)
    normal=logsumexp(np.column_stack([active,noinfo]),axis=1)
    quality=np.exp(active-normal[:,None]).T[:,:,None,None]
    conditional=np.exp(a+b-ratio[...,None])
    return np.minimum(np.sum(quality*conditional,axis=0)[:,0],1.)
