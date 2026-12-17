"""Normalized conditional reference-wave density and period evidence correction.

q(f,T|No) proportional to q0(T|No) p_ref(f|T) exp(h'f - f'Df/2).
The fixed p_ref is a declared M0/H1/H2 Gaussian harmonic working model on
the same OU/trend residual coordinates. D=Z Z' is PSD. Gaussian integrals
are analytic; models are mixed after integration. The nonlinear conditional
normalizer is used in training, not just a paired-wave reconstruction MSE.

Only the instantaneous own/LOO-peer/quadrature spatial channels are used:
no learned delay response or absolute candidate-frequency feature. Natural
mean and rank2 precision depend on five normalized covariance-state features.
There is no rule excluding equal FG/BG frequencies. This is a conditional
working density on normalized reference waves, not an exact raw-No model.
"""
import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import logsumexp
from respi_hb_observation import (_layout_geometry, ou_whiten,
    source_filter_ou_reference_statistics, _MIN_POINTS)


def source_density_geometry(source_statistics):
    st = source_statistics
    covariance = np.asarray(st['source_covariance'], float)
    scale = np.sqrt(np.maximum(covariance[:, 0, 0], np.finfo(float).tiny))
    code = np.asarray(st['source_geometry_index'], int)
    n = len(code); p = len(st['period']); good = code >= 0
    inv1 = np.zeros((n, p, 2, 2)); inv2 = np.zeros((n, p, 4, 4))
    rank1 = np.zeros((n, p), int); rank2 = np.zeros((n, p), int)
    inv1[good] = np.asarray(st['source_inverse_h1'])[code[good]]
    inv2[good] = np.asarray(st['source_inverse_h2'])[code[good]]
    rank1[good] = np.asarray(st['source_rank_h1'])[code[good]]
    rank2[good] = np.asarray(st['source_rank_h2'])[code[good]]
    trace = np.trace(covariance, axis1=1, axis2=2)
    c = covariance / np.maximum(trace, np.finfo(float).tiny)[:, None, None]
    state = np.column_stack([(c[:,0,0]-c[:,1,1])/np.sqrt(2.),
        (c[:,0,0]+c[:,1,1]-2*c[:,2,2])/np.sqrt(6.),
        np.sqrt(2.)*c[:,0,1],np.sqrt(2.)*c[:,0,2],np.sqrt(2.)*c[:,1,2]])
    return {'gram':covariance/scale[:,None,None]**2,
        'harmonic_rhs':np.asarray(st['source_rhs_h2'],float)/scale[:,None,None,None],
        'inverse_h1':inv1,'inverse_h2':inv2,'rank_h1':rank1,'rank_h2':rank2,
        'dof':np.maximum(np.asarray(st['source_count'],float)-2.,1.),
        'scale':scale,'state':state,'valid':good}


def source_reference_density_statistics(source_statistics, values, index):
    index = np.asarray(index, int); values = np.asarray(values, float)
    st = source_statistics; time = np.asarray(st['time']); period = np.asarray(st['period'])
    common = np.asarray(st['source_common_mask'])[index]
    if values.shape != common.shape or np.any(common & ~np.isfinite(values)):
        raise ValueError('this source-density prototype requires reference measurements on all current No-common coordinates; partial-reference marginalization is not silently approximated')
    measured = source_filter_ou_reference_statistics(st, values, index)
    energy = measured['reference_energy']
    if np.any(energy <= np.finfo(float).tiny):
        raise ValueError('a permitted source-density reference has zero residual energy')
    scale = np.sqrt(np.asarray(st['source_covariance'])[index,0,0])
    cross = measured['reference_cross']/np.sqrt(energy)[:,None]/scale[:,None]
    projection1 = np.zeros((len(index),len(period))); projection2 = np.zeros_like(projection1)
    reference_rhs=np.zeros((len(index),len(period),4))
    cache = {}; harmonic_period = np.column_stack([period,period/2.]).reshape(-1)
    for row, record in enumerate(index):
        mask = common[row]; observed = np.flatnonzero(mask)
        if len(observed) < _MIN_POINTS:
            raise ValueError('source-density reference has insufficient observed coordinates')
        tau = float(st['source_tau'][record]); key = (mask.tobytes(),tau)
        if key not in cache:
            _,trend,ti,h = _layout_geometry(time,mask,tau,harmonic_period)
            code = int(st['source_geometry_index'][record])
            cache[key] = trend,ti,h.reshape(len(observed),len(period),4),code
        trend,ti,h,code = cache[key]
        white = ou_whiten(np.where(mask,values[row],0.)[None,:,None],time,mask[None],np.asarray([tau]))[0,observed,0]
        ref = white-trend@(ti@(trend.T@white));ref=ref/np.sqrt(energy[row])
        rhs = np.einsum('tpk,t->pk',h,ref)
        reference_rhs[row]=rhs
        projection1[row] = np.einsum('pi,pij,pj->p',rhs[:,:2],st['source_inverse_h1'][code],rhs[:,:2])
        projection2[row] = np.einsum('pi,pij,pj->p',rhs,st['source_inverse_h2'][code],rhs)
    return {'cross':cross,'harmonic_rhs':reference_rhs,'projection_h1':np.clip(projection1,0.,1.),
        'projection_h2':np.clip(projection2,0.,1.)}


def reference_gp_log_density(fraction, dof, rank1, rank2, projection1, projection2):
    log2pi = np.log(2.*np.pi); variance = fraction/dof
    log0 = -.5*(dof*np.log(1./dof)+dof+dof*log2pi)
    def component(rank, projection):
        signal = (1.-fraction)/np.maximum(rank,1.)
        var = variance[:,None]
        logdet = dof[:,None]*np.log(var)+rank*np.log1p(signal/var)
        quadratic = (1.-projection)/var+projection/(var+signal)
        return -.5*(logdet+quadratic+dof[:,None]*log2pi)
    log1=component(rank1,projection1);log2=component(rank2,projection2)
    return np.logaddexp(np.logaddexp(log0[:,None],log1),log2)-np.log(3.)


def gaussian_tilt_log_integral(kcc, kcv, kvv, sigma):
    import torch
    small = kvv+sigma[...,None,None]*torch.eye(2,dtype=kvv.dtype,device=kvv.device)
    factor = torch.linalg.cholesky(small)
    solved = torch.cholesky_solve(kcv[...,None],factor)[...,0]
    quadratic = (kcc-torch.sum(kcv*solved,dim=-1))/sigma
    logdet = 2.*torch.log(torch.diagonal(factor,dim1=-2,dim2=-1)).sum(-1)-2.*torch.log(sigma)
    return .5*(quadratic-logdet)


def natural_source_log_integral(parameters, gram, rhs, inverse1, inverse2,
                                rank1, rank2, dof, gate, noise_fraction):
    import torch
    dimension = gram.shape[-1]; n_gate = gate.shape[-1]
    split = n_gate*dimension
    mean = parameters[:split].reshape(n_gate,dimension)
    precision = parameters[split:].reshape(n_gate,dimension,2)
    c = gate@mean; v = torch.einsum('ng,gdr->ndr',gate,precision)
    gv = torch.einsum('nde,ner->ndr',gram,v)
    gcc = torch.einsum('nd,nde,ne->n',c,gram,c)
    gcv = torch.einsum('nd,ndr->nr',c,gv)
    gvv = torch.einsum('ndr,nds->nrs',v,gv)
    sigma = noise_fraction/dof
    log0 = gaussian_tilt_log_integral(gcc/dof,gcv/dof[:,None],gvv/dof[:,None,None],sigma)
    jc = torch.einsum('npkd,nd->npk',rhs,c)
    jv = torch.einsum('npkd,ndr->npkr',rhs,v)
    def harmonic(inverse,rank,cross_c,cross_v):
        pcc=torch.einsum('npk,npkl,npl->np',cross_c,inverse,cross_c)
        pcv=torch.einsum('npkr,npkl,npl->npr',cross_v,inverse,cross_c)
        pvv=torch.einsum('npkr,npkl,npls->nprs',cross_v,inverse,cross_v)
        signal=(1.-noise_fraction)/rank.clamp_min(1.)
        kcc=sigma[:,None]*gcc[:,None]+signal*pcc
        kcv=sigma[:,None,None]*gcv[:,None,:]+signal[:,:,None]*pcv
        kvv=sigma[:,None,None,None]*gvv[:,None,:,:]+signal[:,:,None,None]*pvv
        return gaussian_tilt_log_integral(kcc,kcv,kvv,sigma[:,None])
    log1=harmonic(inverse1,rank1,jc[:,:,:2],jv[:,:,:2])
    log2=harmonic(inverse2,rank2,jc,jv)
    return torch.logsumexp(torch.stack([log0[:,None].expand_as(log1),log1,log2]),dim=0)-np.log(3.)


def conditional_source_density_loss(parameters, gram, rhs, inverse1, inverse2,
                                     rank1, rank2, dof, gate, cross, log_base,
                                     weight, noise_fraction, penalty_metric, penalty):
    import torch
    d=gram.shape[-1];g=gate.shape[-1];split=g*d
    mean=parameters[:split].reshape(g,d);precision=parameters[split:].reshape(g,d,2)
    c=gate@mean;v=torch.einsum('ng,gdr->ndr',gate,precision)
    sigma=noise_fraction/dof
    linear=torch.sum(c*cross,dim=1)/torch.sqrt(sigma)
    quadratic=torch.einsum('ndr,nd->nr',v,cross).square().sum(1)/sigma
    log_i=natural_source_log_integral(parameters,gram,rhs,inverse1,inverse2,rank1,rank2,dof,gate,noise_fraction)
    normalizer=torch.logsumexp(log_base+log_i,dim=1)
    ridge=.5*penalty*(torch.einsum('gd,de,ge->',mean,penalty_metric,mean)
        +torch.einsum('gdr,de,ger->',precision,penalty_metric,precision))
    return weight@(normalizer-linear+.5*quadratic)+ridge


def fit_conditional_source_density(source_statistics, geometry, reference_signal,
                                    reference_index, reference_source_id, independent_unit,
                                    raw_observation_loglik, maxiter=900, device='cpu'):
    import torch
    index=np.asarray(reference_index,int);reference=source_reference_density_statistics(source_statistics,reference_signal,index)
    source=np.asarray(reference_source_id).astype(str)[index];unit=np.asarray(independent_unit).astype(str)[index]
    keys,code=np.unique(np.column_stack([unit,source]),axis=0,return_inverse=True)
    units,source_unit=np.unique(keys[:,0],return_inverse=True)
    weight=1./(len(units)*np.bincount(source_unit)[source_unit[code]]*np.bincount(code)[code])
    dof=geometry['dof'][index];rank1=geometry['rank_h1'][index];rank2=geometry['rank_h2'][index]
    log_base=np.asarray(raw_observation_loglik,float)[index]
    log_base=log_base-logsumexp(log_base,axis=1,keepdims=True)
    eps=np.finfo(float).eps
    def prior_objective(fraction):
        likelihood=reference_gp_log_density(fraction,dof,rank1,rank2,reference['projection_h1'],reference['projection_h2'])
        return -float(weight@(logsumexp(likelihood,axis=1)-np.log(likelihood.shape[1])))
    prior=minimize_scalar(prior_objective,bounds=(eps,1.-eps),method='bounded',
        options={'maxiter':int(maxiter),'xatol':1e-10})
    fraction=float(prior.x)
    ref_density=reference_gp_log_density(fraction,dof,rank1,rank2,reference['projection_h1'],reference['projection_h2'])
    baseline_wave_nll=-float(weight@logsumexp(log_base+ref_density,axis=1))
    state=geometry['state'][index];center=weight@state;gate=np.column_stack([np.ones(len(index)),state-center])
    G=geometry['gram'][index];J=geometry['harmonic_rhs'][index];penalty=.1/len(units)
    average=np.einsum('n,nab->ab',weight,G);eig,U=np.linalg.eigh(average+penalty*np.eye(3))
    R=(U/np.sqrt(eig)[None])@U.T
    transformed_gram=np.einsum('ad,nde,eb->nab',R.T,G,R,optimize=True)
    transformed_rhs=np.einsum('npkd,de->npke',J,R,optimize=True)
    transformed_cross=reference['cross']@R
    tensor=lambda x:torch.as_tensor(x,dtype=torch.float64,device=device)
    args=(tensor(transformed_gram),tensor(transformed_rhs),tensor(geometry['inverse_h1'][index]),
        tensor(geometry['inverse_h2'][index]),tensor(rank1),tensor(rank2),tensor(dof),tensor(gate),
        tensor(transformed_cross),tensor(log_base),tensor(weight),fraction,tensor(R.T@R),penalty)
    mean=np.zeros((6,3));precision=np.zeros((6,3,2));initial_scale=np.sqrt(fraction*float(weight@(1./dof)))
    physical=np.zeros((3,2));physical[1,0]=initial_scale;physical[2,1]=initial_scale
    precision[0]=np.linalg.solve(R,physical)
    initial=np.r_[mean.reshape(-1),precision.reshape(-1)]
    def objective(values):
        parameters=tensor(values).detach().clone().requires_grad_(True)
        value=conditional_source_density_loss(parameters,*args)
        gradient=torch.autograd.grad(value,parameters)[0]
        return float(value.detach().cpu()),gradient.detach().cpu().numpy()
    initial_value=objective(initial)[0]
    result=minimize(objective,initial,method='L-BFGS-B',jac=True,
        options={'maxiter':int(maxiter),'ftol':1e-11,'gtol':1e-7})
    final,gradient=objective(result.x)
    mean=(R@result.x[:18].reshape(6,3).T).T
    precision=np.einsum('de,ger->gdr',R,result.x[18:].reshape(6,3,2))
    return {'natural_mean_coefficient':mean,'natural_precision_loading':precision,
        'state_center':center,'reference_noise_fraction':fraction,
        'success':bool(result.success),'iterations':int(result.nit),
        'gradient_norm':float(np.max(abs(gradient))),'initial_relative_objective':initial_value,
        'relative_objective':float(final),'baseline_wave_nll':baseline_wave_nll,
        'reference_prior_nll':float(prior.fun),'reference_prior_success':bool(prior.success),
        'training_reference_rows':len(index),'independent_source_count':len(keys),'effective_training_units':len(units),
        'period_targets_used_in_tilt':False,'raw_base_field':'unpooled current-No cell_obs_loglik; no final posterior/estimate',
        'working_model':'normalized Gaussian M0/H1/H2 conditional wave-density tilt; rank2 PSD precision'}


def predict_conditional_source_density(geometry, model, device='cpu'):
    import torch
    tensor=lambda x:torch.as_tensor(x,dtype=torch.float64,device=device)
    state=geometry['state'];gate=np.column_stack([np.ones(len(state)),state-np.asarray(model['state_center'])])
    parameters=np.r_[np.asarray(model['natural_mean_coefficient']).reshape(-1),np.asarray(model['natural_precision_loading']).reshape(-1)]
    with torch.no_grad():
        log_i=natural_source_log_integral(tensor(parameters),tensor(geometry['gram']),tensor(geometry['harmonic_rhs']),
            tensor(geometry['inverse_h1']),tensor(geometry['inverse_h2']),tensor(geometry['rank_h1']),tensor(geometry['rank_h2']),
            tensor(geometry['dof']),tensor(gate),float(model['reference_noise_fraction']))
    result=log_i.cpu().numpy();result[~geometry['valid']]=0.
    return result


def conditional_wave_source_observations(obs_bundle, parameters, cases=None):
    import pandas as pd
    from respi_hb_observation import build_source_filter_ou_statistics
    period=np.asarray(obs_bundle['period']);ids=np.asarray(parameters['case_index'],int)
    selected=ids.copy() if cases is None else np.asarray(cases,int)
    rows=pd.Index(ids).get_indexer(selected)
    if (rows<0).any() or not np.array_equal(period,np.asarray(parameters['period'])):
        raise ValueError('conditional source sensor misses the actual case or period coordinates')
    source=build_source_filter_ou_statistics(obs_bundle);geometry=source_density_geometry(source)
    local=str(np.asarray(parameters.get('source_density_feature_law','global_spatial_unmarked_v1')).item())=='period_local_harmonic_covariance_marked_v1'
    local_geometry=period_local_source_geometry(geometry) if local else None
    scores=[]
    for row in rows:
        model={key:np.asarray(parameters[key])[row] for key in ['natural_mean_coefficient','natural_precision_loading','state_center','reference_noise_fraction']}
        if local:
            model['reference_model_log_prior']=np.asarray(parameters['reference_model_log_prior'])[row]
            scores.append(predict_period_local_source_density(local_geometry,model,device='cpu'))
        else:
            scores.append(predict_conditional_source_density(geometry,model,device='cpu'))
    return {'case_index':selected,'trace_id':np.asarray(obs_bundle['trace_id']).copy(),
        'period':period.copy(),'source_log_correction':np.stack(scores),
        'observation_kind':np.asarray('normalized conditional source-wave GP density correction; No-only; no old period posterior')}


def conditional_wave_source_field(obs_bundle, observation, case):
    import pandas as pd
    if not np.array_equal(np.asarray(observation['trace_id']),np.asarray(obs_bundle['trace_id'])):
        raise ValueError('conditional wave source observation rows differ from current No')
    row=pd.Index(np.asarray(observation['case_index'],int)).get_loc(int(case))
    return np.asarray(observation['source_log_correction'])[row]


def period_local_source_geometry(geometry):
    rhs=geometry['harmonic_rhs'];inv1=geometry['inverse_h1'];inv2=geometry['inverse_h2']
    g1=np.einsum('npkd,npkl,nple->npde',rhs[:,:,:2],inv1,rhs[:,:,:2],optimize=True)
    g2=np.einsum('npkd,npkl,nple->npde',rhs,inv2,rhs,optimize=True)
    trace1=np.trace(g1,axis1=2,axis2=3);trace2=np.trace(g2,axis1=2,axis2=3)
    harmonic_fraction=np.clip((trace2-trace1)/np.maximum(trace2,np.finfo(float).tiny),0.,1.)
    def gate(g,extra):
        c=g/np.maximum(np.trace(g,axis1=2,axis2=3),np.finfo(float).tiny)[:,:,None,None]
        state=np.stack([(c[:,:,0,0]-c[:,:,1,1])/np.sqrt(2.),
            (c[:,:,0,0]+c[:,:,1,1]-2*c[:,:,2,2])/np.sqrt(6.),
            np.sqrt(2.)*c[:,:,0,1],np.sqrt(2.)*c[:,:,0,2],np.sqrt(2.)*c[:,:,1,2]],axis=2)
        return np.concatenate([np.ones(state.shape[:2]+(1,)),state,extra[:,:,None]],axis=2)
    return {'gram_h1':g1,'gram_h2':g2,'gate_h1':gate(g1,np.zeros_like(trace1)),
        'gate_h2':gate(g2,harmonic_fraction),'dof':geometry['dof'],
        'rank_h1':geometry['rank_h1'],'rank_h2':geometry['rank_h2'],
        'valid':geometry['valid'],'feature_law':'period_local_harmonic_covariance_marked_v1'}


def reference_gp_components(fraction,dof,rank1,rank2,projection1,projection2):
    variance=fraction/dof;log2pi=np.log(2.*np.pi)
    log0=-.5*(dof*np.log(1./dof)+dof+dof*log2pi)
    def harmonic(rank,projection):
        signal=(1.-fraction)/np.maximum(rank,1.);var=variance[:,None]
        return -.5*(dof[:,None]*np.log(var)+rank*np.log1p(signal/var)
            +(1.-projection)/var+projection/(var+signal)+dof[:,None]*log2pi)
    return log0,harmonic(rank1,projection1),harmonic(rank2,projection2)


def fit_reference_model_mixture(log0,log1,log2,known,target,weight,maxiter=900):
    component=np.stack([np.broadcast_to(log0[:,None],log1.shape),log1,log2],axis=2)
    def objective(values):
        log_prior=np.r_[values,0.];log_prior-=logsumexp(log_prior)
        joint=component+log_prior[None,None,:]
        per_period=logsumexp(joint,axis=2)
        responsibility=np.exp(joint-per_period[:,:,None])
        known_score=np.sum(target*per_period,axis=1)
        unmarked_score=logsumexp(per_period,axis=1)-np.log(per_period.shape[1])
        period_mass=np.exp(per_period-logsumexp(per_period,axis=1,keepdims=True))
        average_responsibility=np.where(known[:,None],np.einsum('np,npm->nm',target,responsibility),np.einsum('np,npm->nm',period_mass,responsibility))
        score=np.where(known,known_score,unmarked_score)
        gradient=-(weight@average_responsibility-np.exp(log_prior))[:2]
        return -float(weight@score),gradient
    limit=-np.log(np.finfo(float).eps)
    fitted=minimize(objective,np.zeros(2),method='L-BFGS-B',jac=True,bounds=[(-limit,limit)]*2,
        options={'maxiter':int(maxiter),'ftol':1e-12,'gtol':1e-8})
    prior=np.r_[fitted.x,0.];prior-=logsumexp(prior)
    return prior,{'reference_mixture_success':bool(fitted.success),'reference_mixture_iterations':int(fitted.nit),
        'reference_mixture_nll':float(fitted.fun)}


def period_local_density_terms(parameters,gram1,gram2,gate1,gate2,rank1,rank2,dof,noise_fraction,model_log_prior=None):
    import torch
    dimension=gram1.shape[-1];n_gate=gate1.shape[-1];split=n_gate*dimension
    mean=parameters[:split].reshape(n_gate,dimension)
    precision=parameters[split:].reshape(n_gate,dimension,2)
    sigma=noise_fraction/dof
    def harmonic(gram,gate,rank):
        c=torch.einsum('npg,gd->npd',gate,mean)
        v=torch.einsum('npg,gdr->npdr',gate,precision)
        gv=torch.einsum('npde,nper->npdr',gram,v)
        gcc=torch.einsum('npd,npde,npe->np',c,gram,c)
        gcv=torch.einsum('npd,npdr->npr',c,gv)
        gvv=torch.einsum('npdr,npds->nprs',v,gv)
        kernel_scale=sigma[:,None]+(1.-noise_fraction)/rank.clamp_min(1.)
        log_i=gaussian_tilt_log_integral(kernel_scale*gcc,kernel_scale[:,:,None]*gcv,
            kernel_scale[:,:,None,None]*gvv,sigma[:,None])
        return log_i,c,v
    log1,c1,v1=harmonic(gram1,gate1,rank1);log2,c2,v2=harmonic(gram2,gate2,rank2)
    # M0 has no clock-specific tilt. A reference with no periodic information
    # keeps the original measurement support, rather than fabricating a source.
    prior=(log1.new_full((3,),-np.log(3.)) if model_log_prior is None else model_log_prior)
    log_i=torch.logsumexp(torch.stack([torch.zeros_like(log1),log1,log2])+prior[:,None,None],dim=0)
    return log_i,c1,v1,c2,v2


def marked_period_local_density_loss(parameters,gram1,gram2,gate1,gate2,rank1,rank2,dof,
        cross1,cross2,log_ref0,log_ref1,log_ref2,log_base,known,target,weight,
        noise_fraction,penalty_metric,penalty,model_log_prior=None):
    import torch
    log_i,c1,v1,c2,v2=period_local_density_terms(parameters,gram1,gram2,gate1,gate2,rank1,rank2,dof,noise_fraction,model_log_prior)
    sigma=noise_fraction/dof
    def phi(c,v,cross):
        linear=torch.sum(c*cross,dim=2)/torch.sqrt(sigma)[:,None]
        quadratic=torch.einsum('npdr,npd->npr',v,cross).square().sum(2)/sigma[:,None]
        return linear-.5*quadratic
    phi1=phi(c1,v1,cross1);phi2=phi(c2,v2,cross2)
    prior=(log_ref1.new_full((3,),-np.log(3.)) if model_log_prior is None else model_log_prior)
    log_data=torch.logsumexp(torch.stack([log_ref0[:,None].expand_as(log_ref1),
        log_ref1+phi1,log_ref2+phi2])+prior[:,None,None],dim=0)
    normalizer=torch.logsumexp(log_base+log_i,dim=1)
    complete=normalizer-torch.sum(target*(log_base+log_data),dim=1)
    unmarked=normalizer-torch.logsumexp(log_base+log_data,dim=1)
    d=gram1.shape[-1];g=gate1.shape[-1];split=g*d
    mean=parameters[:split].reshape(g,d);precision=parameters[split:].reshape(g,d,2)
    ridge=.5*penalty*(torch.einsum('gd,de,ge->',mean,penalty_metric,mean)
        +torch.einsum('gdr,de,ger->',precision,penalty_metric,precision))
    return weight@torch.where(known,complete,unmarked)+ridge


def fit_period_local_source_density(source_statistics,geometry,local_geometry,reference_signal,
        reference_index,reference_source_id,independent_unit,raw_observation_loglik,
        reference_period,qualified,noise_fraction=None,maxiter=900,device='cpu'):
    import torch
    from respi_hb_model import target_period_mass
    index=np.asarray(reference_index,int);ref=source_reference_density_statistics(source_statistics,reference_signal,index)
    source=np.asarray(reference_source_id).astype(str)[index];unit=np.asarray(independent_unit).astype(str)[index]
    keys,code=np.unique(np.column_stack([unit,source]),axis=0,return_inverse=True)
    units,source_unit=np.unique(keys[:,0],return_inverse=True)
    weight=1./(len(units)*np.bincount(source_unit)[source_unit[code]]*np.bincount(code)[code])
    known=np.asarray(qualified,bool)[index]&np.isfinite(np.asarray(reference_period)[index])
    safe_reference=np.where(known,np.asarray(reference_period)[index],source_statistics['period'][0])
    target=target_period_mass(source_statistics['period'],safe_reference)
    J=geometry['harmonic_rhs'][index];inv1=geometry['inverse_h1'][index];inv2=geometry['inverse_h2'][index]
    rh=ref['harmonic_rhs']
    cross1=np.einsum('npkd,npkl,npl->npd',J[:,:,:2],inv1,rh[:,:,:2],optimize=True)
    cross2=np.einsum('npkd,npkl,npl->npd',J,inv2,rh,optimize=True)
    dof=geometry['dof'][index];rank1=geometry['rank_h1'][index];rank2=geometry['rank_h2'][index]
    if noise_fraction is None:
        def prior_objective(fraction):
            likelihood=reference_gp_log_density(fraction,dof,rank1,rank2,ref['projection_h1'],ref['projection_h2'])
            return -float(weight@(logsumexp(likelihood,axis=1)-np.log(likelihood.shape[1])))
        eps=np.finfo(float).eps
        prior_fit=minimize_scalar(prior_objective,bounds=(eps,1.-eps),method='bounded',options={'maxiter':int(maxiter),'xatol':1e-10})
        noise_fraction=float(prior_fit.x)
    ref0,ref1,ref2=reference_gp_components(noise_fraction,dof,rank1,rank2,ref['projection_h1'],ref['projection_h2'])
    model_prior,model_prior_summary=fit_reference_model_mixture(ref0,ref1,ref2,known,target,weight,maxiter=maxiter)
    log_base=np.asarray(raw_observation_loglik,float)[index];log_base-=logsumexp(log_base,axis=1,keepdims=True)
    penalty=.1/len(units);average=np.einsum('n,nab->ab',weight,geometry['gram'][index]);eigen,U=np.linalg.eigh(average+penalty*np.eye(3));R=(U/np.sqrt(eigen)[None])@U.T
    g1=np.einsum('ad,npde,eb->npab',R.T,local_geometry['gram_h1'][index],R,optimize=True)
    g2=np.einsum('ad,npde,eb->npab',R.T,local_geometry['gram_h2'][index],R,optimize=True)
    cross1=cross1@R;cross2=cross2@R
    tensor=lambda x:torch.as_tensor(x,dtype=torch.float64,device=device)
    args=(tensor(g1),tensor(g2),tensor(local_geometry['gate_h1'][index]),tensor(local_geometry['gate_h2'][index]),
        tensor(rank1),tensor(rank2),tensor(dof),tensor(cross1),tensor(cross2),tensor(ref0),tensor(ref1),tensor(ref2),
        tensor(log_base),torch.as_tensor(known,dtype=torch.bool,device=device),tensor(target),tensor(weight),float(noise_fraction),tensor(R.T@R),penalty,tensor(model_prior))
    mean=np.zeros((7,3));precision=np.zeros((7,3,2));s=np.sqrt(noise_fraction*float(weight@(1./dof)));physical=np.zeros((3,2));physical[1,0]=s;physical[2,1]=s;precision[0]=np.linalg.solve(R,physical)
    initial=np.r_[mean.reshape(-1),precision.reshape(-1)]
    def objective(values):
        parameter=tensor(values).detach().clone().requires_grad_(True)
        value=marked_period_local_density_loss(parameter,*args)
        gradient=torch.autograd.grad(value,parameter)[0]
        return float(value.detach().cpu()),gradient.detach().cpu().numpy()
    start=objective(initial)[0]
    result=minimize(objective,initial,method='L-BFGS-B',jac=True,
        options={'maxiter':int(maxiter),'ftol':1e-11,'gtol':1e-7})
    value,gradient=objective(result.x)
    mean=(R@result.x[:21].reshape(7,3).T).T
    precision=np.einsum('de,ger->gdr',R,result.x[21:].reshape(7,3,2))
    zero_value=objective(np.zeros_like(initial))[0]
    return {'natural_mean_coefficient':mean,'natural_precision_loading':precision,
        'reference_noise_fraction':float(noise_fraction),'reference_model_log_prior':model_prior,
        **model_prior_summary,'source_density_feature_law':'period_local_harmonic_covariance_marked_v1',
        'success':bool(result.success),'iterations':int(result.nit),'gradient_norm':float(np.max(abs(gradient))),
        'initial_joint_reference_nll':float(start),'zero_tilt_joint_reference_nll':float(zero_value),
        'joint_reference_nll':float(value),'training_reference_rows':len(index),'independent_source_count':len(keys),
        'effective_training_units':len(units),'observed_period_marks':int(known.sum()),
        'period_coordinate_features_used':False,'learned_temporal_filter_used':False}


def predict_period_local_source_density(local_geometry,model,device='cpu'):
    import torch
    tensor=lambda x:torch.as_tensor(x,dtype=torch.float64,device=device)
    parameters=np.r_[np.asarray(model['natural_mean_coefficient']).reshape(-1),np.asarray(model['natural_precision_loading']).reshape(-1)]
    with torch.no_grad():
        result=period_local_density_terms(tensor(parameters),tensor(local_geometry['gram_h1']),tensor(local_geometry['gram_h2']),
            tensor(local_geometry['gate_h1']),tensor(local_geometry['gate_h2']),tensor(local_geometry['rank_h1']),
            tensor(local_geometry['rank_h2']),tensor(local_geometry['dof']),float(model['reference_noise_fraction']),
            tensor(model['reference_model_log_prior']) if 'reference_model_log_prior' in model else None)[0].cpu().numpy()
    result[~local_geometry['valid']]=0.
    return result



def prepare_joint_wave_density_spec(source_statistics, reference_signal, reference_index,
        reference_source_id, independent_unit, reference_period, qualified, model):
    # Legal paired waves for joint (T,f)|No composite likelihood calibration.
    # No raw/tempered source base is frozen here. The current complete clock
    # marginal supplies q(T|No) on each objective evaluation. Existing marks add
    # their already present period score; the wave term is log p(f|T,No).
    # Unmarked waves marginalize T against that same current clock posterior.
    from respi_hb_model import target_period_mass
    idx=np.asarray(reference_index,int);st=source_statistics
    geometry=source_density_geometry(st);local=period_local_source_geometry(geometry)
    measured=source_reference_density_statistics(st,reference_signal,idx)
    source=np.asarray(reference_source_id).astype(str)[idx]
    unit=np.asarray(independent_unit).astype(str)[idx]
    keys,code=np.unique(np.column_stack([unit,source]),axis=0,return_inverse=True)
    units,source_unit=np.unique(keys[:,0],return_inverse=True)
    weight=1./(len(units)*np.bincount(source_unit)[source_unit[code]]*np.bincount(code)[code])
    known=np.asarray(qualified,bool)[idx]&np.isfinite(np.asarray(reference_period)[idx])
    safe=np.where(known,np.asarray(reference_period)[idx],st['period'][0])
    J=geometry['harmonic_rhs'][idx];rh=measured['harmonic_rhs']
    cross1=np.einsum('npkd,npkl,npl->npd',J[:,:,:2],geometry['inverse_h1'][idx],rh[:,:,:2],optimize=True)
    cross2=np.einsum('npkd,npkl,npl->npd',J,geometry['inverse_h2'][idx],rh,optimize=True)
    fraction=float(model['reference_noise_fraction'])
    log0,log1,log2=reference_gp_components(fraction,geometry['dof'][idx],
        geometry['rank_h1'][idx],geometry['rank_h2'][idx],measured['projection_h1'],measured['projection_h2'])
    return {'geometry':local,'row_index':idx,'cross_h1':cross1,'cross_h2':cross2,
        'log_ref0':log0,'log_ref1':log1,'log_ref2':log2,'weight':weight,'known':known,
        'target':target_period_mass(st['period'],safe),'noise_fraction':fraction,
        'model_log_prior':np.asarray(model['reference_model_log_prior'],float),
        'initial_parameter':np.r_[np.asarray(model['natural_mean_coefficient']).ravel(),
            np.asarray(model['natural_precision_loading']).ravel()],
        'penalty':.1/len(units),'source_count':len(keys),'unit_count':len(units)}


def joint_wave_density_constants(spec, parameter, constants, cols=None):
    # Current differentiable source factor, including exact whole-run slicing.
    # Globally balanced source weights are never renormalized per chunk. The
    # source ridge enters the existing include_prior branch once per objective.
    # The f-conditional density subtracts log I(T); a second raw-No score or
    # source power is not inserted into the graph or the training target.
    import torch
    import pandas as pd
    geo=spec['geometry'];rows=np.arange(len(geo['dof'])) if cols is None else np.asarray(cols,int)
    tensor=lambda x:torch.as_tensor(x,dtype=torch.float64,device=parameter.device)
    log_i,c1,v1,c2,v2=period_local_density_terms(parameter,
        tensor(geo['gram_h1'][rows]),tensor(geo['gram_h2'][rows]),
        tensor(geo['gate_h1'][rows]),tensor(geo['gate_h2'][rows]),
        tensor(geo['rank_h1'][rows]),tensor(geo['rank_h2'][rows]),
        tensor(geo['dof'][rows]),spec['noise_fraction'],tensor(spec['model_log_prior']))
    valid=torch.as_tensor(geo['valid'][rows],dtype=torch.bool,device=parameter.device)
    log_i=torch.where(valid[:,None],log_i,torch.zeros_like(log_i))
    selected=np.flatnonzero(np.isin(spec['row_index'],rows))
    local=pd.Index(rows).get_indexer(spec['row_index'][selected])
    assert (local>=0).all()
    index=torch.as_tensor(local,dtype=torch.long,device=parameter.device)
    sigma=tensor(spec['noise_fraction']/geo['dof'][spec['row_index'][selected]])
    def phi(c,v,cross):
        c=c.index_select(0,index);v=v.index_select(0,index)
        linear=torch.sum(c*cross,dim=2)/torch.sqrt(sigma)[:,None]
        quadratic=torch.einsum('npdr,npd->npr',v,cross).square().sum(2)/sigma[:,None]
        return linear-.5*quadratic
    phi1=phi(c1,v1,tensor(spec['cross_h1'][selected]))
    phi2=phi(c2,v2,tensor(spec['cross_h2'][selected]))
    ref1=tensor(spec['log_ref1'][selected]);ref2=tensor(spec['log_ref2'][selected])
    data=torch.logsumexp(torch.stack([tensor(spec['log_ref0'][selected])[:,None].expand_as(ref1),
        ref1+phi1,ref2+phi2])+tensor(spec['model_log_prior'])[:,None,None],dim=0)
    payload=dict(constants['generation_payload'],encoder_message=log_i[:,:,None].expand(-1,-1,log_i.shape[1]))
    wave={'row_index':index,'log_conditional':data-log_i.index_select(0,index),
        'known':torch.as_tensor(spec['known'][selected],dtype=torch.bool,device=parameter.device),
        'target':tensor(spec['target'][selected]),'weight':tensor(spec['weight'][selected])}
    return dict(constants,generation_payload=payload,joint_density_wave=wave,
        joint_density_prior=.5*float(spec['penalty'])*parameter.square().sum())


def joint_wave_density_conditional_loss(log_posterior, wave):
    "Marked joint likelihood or unmarked source-wave marginal likelihood."
    import torch
    logq=log_posterior.index_select(0,wave['row_index'])
    conditional=wave['log_conditional']
    marked=-torch.sum(wave['target']*conditional,dim=1)
    unmarked=-torch.logsumexp(logq+conditional,dim=1)
    return wave['weight']@torch.where(wave['known'],marked,unmarked)



def reference_latent_clock_targets(source_statistics, reference_signal, reference_index,
        reference_source_id, independent_unit, reference_period, qualified,
        reference_prior=None, maxiter=900):
    # Reference-only E step. The observed source wave and original period marks
    # are not replaced as evaluation data. These are posterior latent-clock
    # moments used exclusively inside the permitted source calibration rows.
    from scipy.linalg import solve_triangular
    from respi_hb_model import target_period_mass
    st=source_statistics;idx=np.asarray(reference_index,int);values=np.asarray(reference_signal,float)
    geometry=source_density_geometry(st);measured=source_reference_density_statistics(st,values,idx)
    source=np.asarray(reference_source_id).astype(str)[idx];unit=np.asarray(independent_unit).astype(str)[idx]
    keys,code=np.unique(np.column_stack([unit,source]),axis=0,return_inverse=True)
    units,source_unit=np.unique(keys[:,0],return_inverse=True)
    weight=1./(len(units)*np.bincount(source_unit)[source_unit[code]]*np.bincount(code)[code])
    known=np.asarray(qualified,bool)[idx]&np.isfinite(np.asarray(reference_period)[idx])
    safe=np.where(known,np.asarray(reference_period)[idx],st['period'][0])
    marks=target_period_mass(st['period'],safe)
    dof=geometry['dof'][idx];r1=geometry['rank_h1'][idx];r2=geometry['rank_h2'][idx]
    if reference_prior is None:
        def prior_loss(fraction):
            ll=reference_gp_log_density(fraction,dof,r1,r2,measured['projection_h1'],measured['projection_h2'])
            return -float(weight@(logsumexp(ll,axis=1)-np.log(ll.shape[1])))
        eps=np.finfo(float).eps
        prior_fit=minimize_scalar(prior_loss,bounds=(eps,1.-eps),method='bounded',options={'maxiter':int(maxiter),'xatol':1e-10})
        fraction=float(prior_fit.x)
    else:
        fraction=float(reference_prior['reference_noise_fraction'])
    l0,l1,l2=reference_gp_components(fraction,dof,r1,r2,measured['projection_h1'],measured['projection_h2'])
    mixing_cached=reference_prior is not None and 'reference_model_log_prior' in reference_prior
    if not mixing_cached:
        prior,prior_summary=fit_reference_model_mixture(l0,l1,l2,known,marks,weight,maxiter=maxiter)
    else:
        prior=np.asarray(reference_prior['reference_model_log_prior'],float)
        prior_summary={'reference_GP_prior_reused':True}
    component=np.stack([np.broadcast_to(l0[:,None],l1.shape),l1,l2],axis=2)+prior[None,None,:]
    marginal=logsumexp(component,axis=2)
    period_mass=np.where(known[:,None],marks,np.exp(marginal-logsumexp(marginal,axis=1,keepdims=True)))
    mixture=np.exp(component-marginal[:,:,None])*period_mass[:,:,None]
    variance=fraction/dof
    signal1=(1.-fraction)/np.maximum(r1,1.);signal2=(1.-fraction)/np.maximum(r2,1.)
    shrink1=signal1/(signal1+variance[:,None]);shrink2=signal2/(signal2+variance[:,None])
    expected=(mixture[:,:,1]*(shrink1**2*measured['projection_h1']+r1*variance[:,None]*shrink1)
        +mixture[:,:,2]*(shrink2**2*measured['projection_h2']+r2*variance[:,None]*shrink2)).sum(1)
    higher=(mixture[:,:,2]*(shrink2**2*np.maximum(measured['projection_h2']-measured['projection_h1'],0.)
        +(r2-r1)*variance[:,None]*shrink2)).sum(1)
    expected_higher=float(weight@higher);expected_total=float(weight@expected)
    no_clock_probability=float(weight@mixture[:,:,0].sum(1))
    time=np.asarray(st['time']);P=len(st['period']);harmonic=np.column_stack([st['period'],st['period']/2.]).reshape(-1)
    means=np.full(values.shape,np.nan);mean_energy=np.zeros(len(idx));roundtrip=0.;cache={}
    for row,record in enumerate(idx):
        mask=np.asarray(st['source_common_mask'][record],bool);observed=np.flatnonzero(mask)
        tau=float(st['source_tau'][record]);key=(mask.tobytes(),tau)
        if key not in cache:
            _,trend,ti,h=_layout_geometry(time,mask,tau,harmonic)
            W=ou_whiten(np.eye(len(time))[None],time,mask[None],np.asarray([tau]))[0,observed][:,observed]
            cache[key]=trend,ti,h.reshape(len(observed),P,4),W
        trend,ti,h,W=cache[key];g=int(st['source_geometry_index'][record]);rhs=measured['harmonic_rhs'][row]
        a1=np.einsum('pij,pj->pi',st['source_inverse_h1'][g],rhs[:,:2])*((mixture[row,:,1]*shrink1[row])[:,None])
        a2=np.einsum('pij,pj->pi',st['source_inverse_h2'][g],rhs)*((mixture[row,:,2]*shrink2[row])[:,None])
        mean=np.einsum('tpi,pi->t',h[:,:,:2],a1)+np.einsum('tpi,pi->t',h,a2)
        means[row,observed]=solve_triangular(W,mean,lower=True,check_finite=False)
        mean_energy[row]=mean@mean
        roundtrip=max(roundtrip,float(np.max(abs(W@means[row,observed]-mean))))
    if np.any(mean_energy>expected+1e-9):raise ArithmeticError('latent posterior mean energy exceeds its second moment')
    return {'mean':means,'expected_energy':expected,'reference_noise_fraction':fraction,
        'posterior_higher_harmonic_energy':expected_higher,
        'posterior_h2_fraction':expected_higher/max(expected_total,np.finfo(float).tiny),
        'posterior_no_clock_probability':no_clock_probability,
        'reference_model_log_prior':prior,'posterior_mean_energy':float(weight@mean_energy),
        'posterior_expected_energy':float(weight@expected),'OU_inverse_roundtrip_error':roundtrip,
        'training_reference_rows':len(idx),'known_period_rows':int(known.sum()),
        'reference_GP_prior_reused':bool(reference_prior is not None and mixing_cached),
        'reference_GP_noise_reused':reference_prior is not None,'reference_GP_mixing_reused':bool(mixing_cached),**prior_summary,
        'target_kind':'reference_only_latent_M0_H1_H2_clock_posterior; original marks unchanged; unknown T marginalized'}
