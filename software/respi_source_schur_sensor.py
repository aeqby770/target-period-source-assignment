
"""Source-specific raw-No spectral covariance and conditional Schur scores.

The working sensor observes own/LOO-peer OU residuals directly. Its covariance
is R/d + C_F tensor K_F(T_F) + C_B tensor K_B(T_B). M0 replaces a periodic
kernel by white covariance of the same total source energy. Four source-count
states, including equal foreground/background frequencies, remain supported.

The score is log p(own,peer|T_F,T_B) - log p(peer|T_F,T_B), not a second
likelihood measured on a reconstructed foreground mean. Low-rank Gaussian
determinants and quadratic forms are exact for this stated working sensor.
No claim that its Gaussian source/noise assumptions are exact biology is made.
"""
import numpy as np
from scipy.special import logsumexp
from respi_hb_observation import _layout_geometry
from respi_conditional_source_density import source_density_geometry


def _psd_root(matrix, inverse=False):
    a=np.asarray(matrix,float);value,vector=np.linalg.eigh(.5*(a+np.swapaxes(a,-1,-2)))
    tolerance=np.finfo(float).eps*max(a.shape[-2:])*np.maximum(np.max(np.abs(value),axis=-1,keepdims=True),np.finfo(float).tiny)
    if np.any(value < -32.*tolerance):
        raise ArithmeticError('a source-sensor covariance is not positive semidefinite')
    good=value>tolerance;rank=good.sum(-1)
    scale=np.sqrt(np.maximum(value,0.))
    if inverse:scale=np.divide(1.,scale,out=np.zeros_like(scale),where=good)
    return (vector*scale[...,None,:])@np.swapaxes(vector,-1,-2),rank


def build_schur_sensor_geometry(source_statistics):
    # No-only coordinates. Each complete input cohort is prepared before an
    # optional OOF row restriction, so peers are not rebuilt on query subsets.
    st=source_statistics;base=source_density_geometry(st)
    time=np.asarray(st['time'],float);period=np.asarray(st['period'],float)
    code=np.asarray(st['source_geometry_index'],int);N=len(code);P=len(period)
    rhs=np.zeros((N,P,4,2));layouts={}
    harmonic=np.column_stack([period,period/2.]).reshape(-1)
    for group in np.unique(code[code>=0]):
        rows=np.flatnonzero(code==group);mask=np.asarray(st['source_geometry_mask'][group],bool)
        tau=float(st['source_geometry_tau'][group]);observed=np.flatnonzero(mask)
        _,trend,ti,h=_layout_geometry(time,mask,tau,harmonic)
        design=h.reshape(len(observed),P,4).transpose(1,0,2)
        h1=design[:,:,:2];h2=design[:,:,2:]
        gram1=np.einsum('pti,ptj->pij',h1,h1)
        root1,rank1=_psd_root(gram1,inverse=True)
        inverse1=root1@root1
        projection=inverse1@np.einsum('pti,ptj->pij',h1,h2)
        extra=h2-h1@projection
        root2,rank_extra=_psd_root(np.einsum('pti,ptj->pij',extra,extra),inverse=True)
        transform=np.zeros((P,4,4));transform[:,:2,:2]=root1
        transform[:,:2,2:]=-projection@root2;transform[:,2:,2:]=root2
        basis=design@transform
        rhs[rows]=np.einsum('pab,npac->npbc',transform,base['harmonic_rhs'][rows,:,:,:2])
        layouts[int(group)]={'basis':basis,'self_gram':np.einsum('pti,ptj->pij',basis,basis),
            'cross_gram':np.einsum('pti,qtj->pqij',basis,basis),'rank_h1':rank1,'rank_extra':rank_extra,
            'dof':float(len(observed)-trend.shape[1]),'trend':trend,'trend_inverse':ti,
            'mask':mask,'observed':observed,'tau':tau,'transform':transform}
    return {'gram':base['gram'][:,:2,:2].copy(),'rhs':rhs,'layout_index':code,
        'layouts':layouts,'valid':base['valid'],'period':period.copy(),
        'trace_id':np.asarray(st['trace_id']).astype(str),'source_statistics':st}


def _harmonic_weights(layout, fraction):
    r1=np.asarray(layout['rank_h1']);r2=np.asarray(layout['rank_extra'])
    first=(1.-float(fraction))*(r1>0);second=float(fraction)*(r2>0)
    total=first+second;total=np.where(total>0.,total,1.)
    a=np.sqrt(np.divide(first,total*np.maximum(r1,1.)))
    b=np.sqrt(np.divide(second,total*np.maximum(r2,1.)))
    return np.column_stack([a,a,b,b])


def schur_kernel_factors(layout, loading_F, loading_B, noise, h2_F, h2_B, device='cpu'):
    """Period-pair factors shared by all records in one No coordinate layout."""
    import torch
    tensor=lambda x:torch.as_tensor(x,dtype=torch.float64,device=device)
    LF=tensor(loading_F);LB=tensor(loading_B);R=tensor(noise);inverse=torch.linalg.inv(R)
    d=float(layout['dof']);P=len(layout['rank_h1']);sf=tensor(_harmonic_weights(layout,h2_F));sb=tensor(_harmonic_weights(layout,h2_B))
    gg=tensor(layout['self_gram']);cross=tensor(layout['cross_gram'])
    ff=gg*sf[:,:,None]*sf[:,None,:];bb=gg*sb[:,:,None]*sb[:,None,:]
    fb=cross*sf[:,None,:,None]*sb[None,:,None,:]
    spatialF=LF.T@inverse@LF;spatialB=LB.T@inverse@LB;spatialFB=LF.T@inverse@LB
    af=d*torch.einsum('ab,pij->paibj',spatialF,ff).reshape(P,8,8)
    ab=d*torch.einsum('ab,pij->paibj',spatialB,bb).reshape(P,8,8)
    both=d*torch.einsum('ab,pqij->pqaibj',spatialFB,fb).reshape(P,P,8,8)
    top=torch.cat([af[:,None].expand(-1,P,-1,-1),both],dim=-1)
    bottom=torch.cat([both.transpose(-1,-2),ab[None].expand(P,-1,-1,-1)],dim=-1)
    matrix=torch.eye(16,dtype=torch.float64,device=device)+torch.cat([top,bottom],dim=-2)
    chol=torch.linalg.cholesky(matrix);inv_joint=torch.cholesky_inverse(chol)
    logdet_joint=2.*torch.log(torch.diagonal(chol,dim1=-2,dim2=-1)).sum(-1)
    varianceF=(LF[1]*LF[1]).sum();varianceB=(LB[1]*LB[1]).sum()
    rootF=torch.sqrt(varianceF.clamp_min(0.));rootB=torch.sqrt(varianceB.clamp_min(0.));r=R[1,1]
    pf=d/r*varianceF*ff;pb=d/r*varianceB*bb;pc=d/r*rootF*rootB*fb
    ptop=torch.cat([pf[:,None].expand(-1,P,-1,-1),pc],dim=-1)
    pbottom=torch.cat([pc.transpose(-1,-2),pb[None].expand(P,-1,-1,-1)],dim=-1)
    pmatrix=torch.eye(8,dtype=torch.float64,device=device)+torch.cat([ptop,pbottom],dim=-2)
    pchol=torch.linalg.cholesky(pmatrix);inv_peer=torch.cholesky_inverse(pchol)
    logdet_peer=2.*torch.log(torch.diagonal(pchol,dim1=-2,dim2=-1)).sum(-1)
    return {'inverse_noise':inverse,'noise':R,'dof':d,'scale_F':sf,'scale_B':sb,
        'transform_F':d*(LF.T@inverse),'transform_B':d*(LB.T@inverse),
        'peer_transform_F':d/r*rootF,'peer_transform_B':d/r*rootB,
        'inverse_joint_update':inv_joint,'logdet_joint_update':logdet_joint,
        'inverse_peer_update':inv_peer,'logdet_peer_update':logdet_peer}


def schur_conditioned_score(gram, rhs, factors, return_marginals=False):
    """Conditional density with only the common d*log(2*pi)/2 omitted."""
    import torch
    inverse=factors['inverse_noise'];R=factors['noise'];d=factors['dof'];device=R.device
    gram=torch.as_tensor(gram,dtype=torch.float64,device=device);rhs=torch.as_tensor(rhs,dtype=torch.float64,device=device)
    xf=rhs*factors['scale_F'][None,:,:,None];xb=rhs*factors['scale_B'][None,:,:,None]
    zf=torch.einsum('ac,nphc->npah',factors['transform_F'],xf).reshape(len(gram),rhs.shape[1],8)
    zb=torch.einsum('ac,nphc->npah',factors['transform_B'],xb).reshape(len(gram),rhs.shape[1],8)
    P=rhs.shape[1]
    z=torch.cat([zf[:,:,None].expand(-1,-1,P,-1),zb[:,None].expand(-1,P,-1,-1)],dim=-1)
    quad=torch.einsum('npqi,pqij,npqj->npq',z,factors['inverse_joint_update'],z)
    pf=factors['peer_transform_F']*xf[:,:,:,1];pb=factors['peer_transform_B']*xb[:,:,:,1]
    zp=torch.cat([pf[:,:,None].expand(-1,-1,P,-1),pb[:,None].expand(-1,P,-1,-1)],dim=-1)
    pquad=torch.einsum('npqi,pqij,npqj->npq',zp,factors['inverse_peer_update'],zp)
    logdet=torch.linalg.slogdet(R)[1]
    joint_base=-.5*d*(logdet-2.*np.log(d)+torch.einsum('ij,nji->n',inverse,gram))
    peer_base=-.5*d*(torch.log(R[1,1])-np.log(d)+gram[:,1,1]/R[1,1])
    joint=joint_base[:,None,None]+.5*(quad-factors['logdet_joint_update'][None])
    peer=peer_base[:,None,None]+.5*(pquad-factors['logdet_peer_update'][None])
    return {'joint':joint,'peer':peer,'conditional':joint-peer} if return_marginals else joint-peer


def source_own_kernel_factors(layout,variance_F,variance_B,noise_variance,h2_F,h2_B,device='cpu'):
    # One individual's measured curve, two source clocks. The LOO peer is not
    # assigned this individual's period; it enters the normalized label context.
    import torch
    tensor=lambda x:torch.as_tensor(x,dtype=torch.float64,device=device)
    vf=tensor(variance_F);vb=tensor(variance_B);r=tensor(noise_variance);d=float(layout['dof'])
    sf=tensor(_harmonic_weights(layout,h2_F));sb=tensor(_harmonic_weights(layout,h2_B))
    gg=tensor(layout['self_gram']);cc=tensor(layout['cross_gram']);P=len(sf)
    ff=gg*sf[:,:,None]*sf[:,None,:];bb=gg*sb[:,:,None]*sb[:,None,:]
    fb=cc*sf[:,None,:,None]*sb[None,:,None,:]
    af=d/r*vf*ff;ab=d/r*vb*bb;cross=d/r*torch.sqrt(vf.clamp_min(0.))*torch.sqrt(vb.clamp_min(0.))*fb
    top=torch.cat([af[:,None].expand(-1,P,-1,-1),cross],dim=-1)
    bottom=torch.cat([cross.transpose(-1,-2),ab[None].expand(P,-1,-1,-1)],dim=-1)
    matrix=torch.eye(8,dtype=torch.float64,device=device)+torch.cat([top,bottom],dim=-2)
    chol=torch.linalg.cholesky(matrix)
    return {'inverse_update':torch.cholesky_inverse(chol),
        'logdet_update':2.*torch.log(torch.diagonal(chol,dim1=-2,dim2=-1)).sum(-1),
        'transform_F':d/r*torch.sqrt(vf.clamp_min(0.)),'transform_B':d/r*torch.sqrt(vb.clamp_min(0.)),
        'scale_F':sf,'scale_B':sb,'dof':d,'noise_variance':r}


def source_own_score(gram,rhs,factors):
    import torch
    r=factors['noise_variance'];device=r.device;d=factors['dof']
    gram=torch.as_tensor(gram,dtype=torch.float64,device=device);rhs=torch.as_tensor(rhs,dtype=torch.float64,device=device)
    f=factors['transform_F']*rhs[:,:,:,0]*factors['scale_F'][None]
    b=factors['transform_B']*rhs[:,:,:,0]*factors['scale_B'][None];P=rhs.shape[1]
    z=torch.cat([f[:,:,None].expand(-1,-1,P,-1),b[:,None].expand(-1,P,-1,-1)],dim=-1)
    quadratic=torch.einsum('npqi,pqij,npqj->npq',z,factors['inverse_update'],z)
    base=-.5*d*(torch.log(r)-np.log(d)+gram[:,0,0]/r)
    return base[:,None,None]+.5*(quadratic-factors['logdet_update'][None])


def schur_sensor_observations(geometry, parameters, rows=None, device='cpu', record_chunk=64,return_joint=True):
    """No-only direct source sensor; no source curve or period label is read."""
    import torch
    selected=np.arange(len(geometry['gram'])) if rows is None else np.asarray(rows,int)
    P=len(geometry['period']);out=np.zeros((len(selected),P,P)) if return_joint else None;state=np.zeros((len(selected),3))
    foreground=np.full((len(selected),P),1./P);background=np.full_like(foreground,1./P)
    CF=np.asarray(parameters['foreground_covariance'],float);CB=np.asarray(parameters['background_covariance'],float)
    noise=np.asarray(parameters['noise_covariance'],float);LF=_psd_root(CF)[0];LB=_psd_root(CB)[0]
    pF=float(parameters['foreground_null_probability']);pB=float(parameters['background_null_probability'])
    eps=np.finfo(float).eps;pF=np.clip(pF,eps,1.-eps);pB=np.clip(pB,eps,1.-eps)
    prior=np.asarray([pF*pB,(1.-pF)*pB,pF*(1.-pB),(1.-pF)*(1.-pB)])
    logprior=np.log(prior);state[:]=np.asarray([prior[0]+prior[2],prior[1],prior[3]])
    hF=float(parameters['foreground_h2_fraction']);hB=float(parameters['background_h2_fraction'])
    measurement_mode=str(np.asarray(parameters.get('sensor_measurement_mode','conditional_own_given_peer')).item())
    if measurement_mode not in {'conditional_own_given_peer','own_marginal'}:raise ValueError('unknown source sensor measurement mode')
    with torch.no_grad():
        for group in np.unique(geometry['layout_index'][selected]):
            if group<0:continue
            local=np.flatnonzero(geometry['layout_index'][selected]==group);layout=geometry['layouts'][int(group)]
            if measurement_mode=='own_marginal':
                factors=[source_own_kernel_factors(layout,0.,0.,noise[0,0]+CF[0,0]+CB[0,0],hF,hB,device),
                    source_own_kernel_factors(layout,CF[0,0],0.,noise[0,0]+CB[0,0],hF,hB,device),
                    source_own_kernel_factors(layout,0.,CB[0,0],noise[0,0]+CF[0,0],hF,hB,device),
                    source_own_kernel_factors(layout,CF[0,0],CB[0,0],noise[0,0],hF,hB,device)]
            else:
                factors=[schur_kernel_factors(layout,np.zeros((2,2)),np.zeros((2,2)),noise+CF+CB,hF,hB,device),
                    schur_kernel_factors(layout,LF,np.zeros((2,2)),noise+CB,hF,hB,device),
                    schur_kernel_factors(layout,np.zeros((2,2)),LB,noise+CF,hF,hB,device),
                    schur_kernel_factors(layout,LF,LB,noise,hF,hB,device)]
            for start in range(0,len(local),int(record_chunk)):
                pos=local[start:start+int(record_chunk)];idx=selected[pos]
                prior_t=torch.as_tensor(logprior,dtype=torch.float64,device=device)[:,None,None,None]
                if measurement_mode=='own_marginal':
                    components=torch.stack([source_own_score(geometry['gram'][idx],geometry['rhs'][idx],item) for item in factors])+prior_t
                else:
                    values=[schur_conditioned_score(geometry['gram'][idx],geometry['rhs'][idx],item,return_marginals=True) for item in factors]
                    joint=torch.stack([value['joint'] for value in values])+prior_t
                    peer=torch.stack([value['peer'] for value in values])+prior_t
                    # Condition the complete mixture, including count weights.
                    components=joint-torch.logsumexp(peer,dim=0)[None]
                mixture=torch.logsumexp(components,dim=0)
                evidence=torch.logsumexp(mixture.flatten(1),dim=1)
                probability=torch.exp(torch.logsumexp(components.flatten(2),dim=2)-evidence[None])
                state[pos]=torch.stack([probability[0]+probability[2],probability[1],probability[3]],dim=1).cpu().numpy()
                if return_joint:
                    out[pos]=(mixture-mixture.amax(dim=(1,2),keepdim=True)).cpu().numpy()
                else:
                    foreground[pos]=torch.exp(torch.logsumexp(mixture,dim=2)-evidence[:,None]).cpu().numpy()
                    background[pos]=torch.exp(torch.logsumexp(mixture,dim=1)-evidence[:,None]).cpu().numpy()
    if return_joint:
        logq=out-logsumexp(out,axis=(1,2),keepdims=True)
        foreground=np.exp(logsumexp(logq,axis=2));background=np.exp(logsumexp(logq,axis=1))
    return {'source_joint_loglik':out,'source_state_probability':state,
        'posterior':foreground,'background_posterior':background,
        'trace_id':geometry['trace_id'][selected],'period':geometry['period'].copy(),
        'observation_kind':'current_No_conditional_multichannel_source_spectral_GP; no_reconstructed_wave_measurement'}



def _source_budget(index, source_id, independent_unit, n_record):
    index=np.asarray(index,int);weight=np.zeros(n_record)
    if not len(index):return weight,0,0
    source=np.asarray(source_id).astype(str)[index];unit=np.asarray(independent_unit).astype(str)[index]
    keys,code=np.unique(np.column_stack([unit,source]),axis=0,return_inverse=True)
    units,source_unit=np.unique(keys[:,0],return_inverse=True)
    weight[index]=1./(len(units)*np.bincount(source_unit)[source_unit[code]]*np.bincount(code)[code])
    return weight,len(keys),len(units)


def _positive_noise(matrix):
    a=np.asarray(matrix,float);value,vector=np.linalg.eigh(.5*(a+a.T))
    floor=np.finfo(float).eps*max(float(np.trace(a)),1.)
    return (vector*np.maximum(value,floor))@vector.T


def fit_reference_schur_sensor(source_statistics, foreground_values, foreground_index,
        foreground_source_id, independent_unit, reference_period, qualified,
        training_source_mask, query_mask, background_values=None, background_index=None,
        background_source_id=None, background_reference_period=None, background_qualified=None,
        foreground_reference_prior=None, background_reference_prior=None,
        maxiter=900, device='cpu', sensor_geometry=None,sensor_measurement_mode='conditional_own_given_peer'):
    """Paired-source loading second moments, not a deployed mean reconstructor.

    Per-record reference posterior first/second moments identify a local loading;
    only its source-specific second moment is shared at deployment. Reference
    missingness is retained: a row can teach one source without inventing the
    other source waveform. Every original legal FG and BG source budget enters.
    Single's unlabelled residual background is calibrated below against its
    existing training FG marks, never renamed as a measured BG reference.
    """
    from respi_hb_observation import ou_whiten
    from respi_conditional_source_density import reference_latent_clock_targets
    st=source_statistics;N=len(st['trace_id']);time=np.asarray(st['time']);P=len(st['period'])
    fi=np.asarray(foreground_index,int);bi=np.asarray([] if background_index is None else background_index,int)
    allowed=np.asarray(training_source_mask,bool);query=np.asarray(query_mask,bool)
    if not len(fi) or np.any(~allowed[fi]) or np.any(query[fi]) or np.any(~allowed[bi]) or np.any(query[bi]):
        raise ValueError('Schur source calibration requires legal source rows only; query views are excluded')
    wf,nf,uf=_source_budget(fi,foreground_source_id,independent_unit,N)
    bg_id=foreground_source_id if background_source_id is None else background_source_id
    wb,nb,ub=_source_budget(bi,bg_id,independent_unit,N)
    fq=np.asarray(qualified,bool)&allowed;safe=np.where(fq,reference_period,np.nan)
    fg=reference_latent_clock_targets(st,foreground_values,fi,foreground_source_id,independent_unit,
        safe,fq,reference_prior=foreground_reference_prior,maxiter=maxiter)
    bg=None
    if len(bi):
        bq=np.zeros(N,bool) if background_qualified is None else np.asarray(background_qualified,bool)&allowed
        br=np.full(N,np.nan) if background_reference_period is None else np.where(bq,background_reference_period,np.nan)
        bg=reference_latent_clock_targets(st,background_values,bi,bg_id,independent_unit,
            br,bq,reference_prior=background_reference_prior,maxiter=maxiter)
    fm=np.full((N,len(time)),np.nan);bm=np.full_like(fm,np.nan);ef=np.zeros(N);eb=np.zeros(N)
    fm[fi]=fg['mean'];ef[fi]=fg['expected_energy']
    if bg is not None:bm[bi]=bg['mean'];eb[bi]=bg['expected_energy']
    hasF=np.zeros(N,bool);hasB=np.zeros(N,bool);hasF[fi]=True;hasB[bi]=True
    union=np.union1d(fi,bi);wu=(wf+wb)/float(1+bool(len(bi)))
    geo=source_density_geometry(st);CF=np.zeros((2,2));CB=np.zeros((2,2));R=np.zeros((2,2))
    ridge=.1/max(uf,ub,1);minimum_residual_eigenvalue=np.inf
    for record in union:
        mask=np.asarray(st['source_common_mask'][record],bool);seen=np.flatnonzero(mask)
        g=int(st['source_geometry_index'][record]);tau=float(st['source_tau'][record])
        if sensor_geometry is not None:
            cached_layout=sensor_geometry['layouts'][g];trend=cached_layout['trend'];ti=cached_layout['trend_inverse']
        else:
            _,trend,ti,_=_layout_geometry(time,mask,tau,np.asarray(st['period']))
        x=np.asarray(st['source_raw_basis'][record,:,:2])/geo['scale'][record]
        f=np.where(mask,fm[record],0.) if hasF[record] else np.zeros(len(time))
        b=np.where(mask,bm[record],0.) if hasB[record] else np.zeros(len(time))
        values=np.column_stack([x,f,b]);white=ou_whiten(values[None],time,mask[None],np.asarray([tau]))[0,seen]
        residual=white-trend@(ti@(trend.T@white));Y=residual[:,:2];means=residual[:,2:]
        V=np.asarray([[ef[record],float(means[:,0]@means[:,1])],
                      [float(means[:,0]@means[:,1]),eb[record]]])
        cross=means.T@Y;loading=np.linalg.solve(V+ridge*np.eye(2),cross)
        expected=Y.T@Y-loading.T@cross-cross.T@loading+loading.T@V@loading
        expected=.5*(expected+expected.T)
        minimum_residual_eigenvalue=min(minimum_residual_eigenvalue,float(np.linalg.eigvalsh(expected).min()))
        CF+=wf[record]*ef[record]*np.outer(loading[0],loading[0])
        CB+=wb[record]*eb[record]*np.outer(loading[1],loading[1])
        R+=wu[record]*expected
    CF=.5*(CF+CF.T);CB=.5*(CB+CB.T);R=_positive_noise(R)
    # Own-channel units are the current No OU residual energy, not FG counts.
    normalizer=float((CF+CB+R)[0,0]);CF/=normalizer;CB/=normalizer;R/=normalizer
    pF=(uf*float(fg['posterior_no_clock_probability'])+.5)/(uf+1.)
    pB=(ub*float(bg['posterior_no_clock_probability'])+.5)/(ub+1.) if bg is not None else .5
    parameters={'foreground_covariance':CF,'background_covariance':CB,'noise_covariance':R,
        'foreground_h2_fraction':float(np.clip(fg['posterior_h2_fraction'],0.,1.)),
        'background_h2_fraction':float(np.clip(bg['posterior_h2_fraction'],0.,1.)) if bg is not None else .5,
        'foreground_null_probability':float(pF),'background_null_probability':float(pB)}
    nuisance=None
    if bg is None:
        if not np.all(fq[fi]&np.isfinite(np.asarray(reference_period)[fi])):
            raise ValueError('the current no-BG-wave calibration route needs the existing training FG period marks; it does not create point labels for unknown-wave datasets')
        geometry=build_schur_sensor_geometry(st) if sensor_geometry is None else sensor_geometry
        nuisance=fit_unlabelled_background_covariance(geometry,parameters,R,fi,
            np.asarray(reference_period)[fi],wf[fi],uf,maxiter=maxiter,device=device,sensor_measurement_mode=sensor_measurement_mode)
        parameters.update(background_covariance=nuisance['background_covariance'],noise_covariance=nuisance['noise_covariance'])
    summary={'foreground_reference_rows':len(fi),'background_reference_rows':len(bi),
        'foreground_independent_sources':nf,'background_independent_sources':nb,
        'foreground_training_units':uf,'background_training_units':ub,'query_reference_rows_used':0,
        'calibration_kind':'paired_reference_posterior_loading_second_moments; direct_No_source_covariances',
        'sensor_measurement_mode':sensor_measurement_mode,'covariance_calibration_mode_independent':bg is not None,
        'no_reconstructed_wave_period_likelihood':True,'minimum_expected_residual_eigenvalue':minimum_residual_eigenvalue,
        'normalization_own_channel':normalizer,'loading_ridge':ridge,
        'background_reference_kind':'measured_source_wave' if bg is not None else 'unlabelled_periodic_nuisance_and_noise; no_BG_gold',
        'foreground_reference_GP_noise':float(fg['reference_noise_fraction']),
        'foreground_reference_GP_model_log_prior':np.asarray(fg['reference_model_log_prior']).tolist(),
        'foreground_reference_GP_reused':bool(fg['reference_GP_prior_reused']),
        'background_reference_GP_noise':None if bg is None else float(bg['reference_noise_fraction']),
        'background_reference_GP_model_log_prior':None if bg is None else np.asarray(bg['reference_model_log_prior']).tolist()}
    if nuisance is not None:summary['unlabelled_background_fit']={key:value for key,value in nuisance.items() if key not in {'background_covariance','noise_covariance'}}
    return {'parameters':parameters,'summary':summary}


def fit_unlabelled_background_covariance(geometry, parameters, remainder_covariance,
        reference_index, reference_period, weight, training_units, maxiter=900, device='cpu',sensor_measurement_mode='conditional_own_given_peer'):
    """Partition an unlabelled periodic remainder from white noise using FG marks.

    C_B + R equals the observed source-regression remainder. A three-parameter
    Cholesky matrix partitions this PSD budget, so no BG waveform/period is
    invented. Conditional raw-No density is marginalized over the original
    complete BG period grid; FG labels keep their original target mass.
    """
    import torch
    from scipy.optimize import minimize
    from respi_hb_model import target_period_mass
    idx=np.asarray(reference_index,int);target=target_period_mass(geometry['period'],np.asarray(reference_period,float))
    tensor=lambda x:torch.as_tensor(x,dtype=torch.float64,device=device)
    CF_value=np.asarray(parameters['foreground_covariance']);LF=tensor(_psd_root(CF_value)[0]);CF=tensor(CF_value)
    root=tensor(_psd_root(_positive_noise(remainder_covariance))[0]);I=torch.eye(2,dtype=torch.float64,device=device)
    pF=float(parameters['foreground_null_probability']);pB=float(parameters['background_null_probability'])
    prior=tensor(np.log([pF*pB,(1.-pF)*pB,pF*(1.-pB),(1.-pF)*(1.-pB)]))
    groups=[]
    for code in np.unique(geometry['layout_index'][idx]):
        if code<0:continue
        loc=np.flatnonzero(geometry['layout_index'][idx]==code);rows=idx[loc]
        groups.append((geometry['layouts'][int(code)],geometry['gram'][rows],geometry['rhs'][rows],tensor(target[loc]),tensor(np.asarray(weight)[loc])))
    penalty=.1/max(int(training_units),1)
    def decode(theta):
        if sensor_measurement_mode=='own_marginal':
            fraction=torch.sigmoid(theta[0]);return torch.sqrt(fraction)*root,(1.-fraction)*(root@root.T)
        zero=theta[0]*0.;L=torch.stack([torch.stack([theta[0].exp(),zero]),torch.stack([theta[1],theta[2].exp()])])
        chol=torch.linalg.cholesky(I+L.T@L)
        LB=torch.linalg.solve_triangular(chol,(root@L).T,upper=False).T
        R=root@torch.linalg.inv(I+L@L.T)@root.T
        return LB,R
    def objective(value):
        theta=tensor(value).detach().clone().requires_grad_(True);LB,R=decode(theta);CB=LB@LB.T
        total=.5*penalty*theta.square().sum()
        for layout,gram,rhs,mass,w in groups:
            zero=LF*0.
            specs=[(zero,zero,R+CF+CB),(LF,zero,R+CB),(zero,LB,R+CF),(LF,LB,R)]
            marginal=[]
            for loadingF,loadingB,noise in specs:
                if sensor_measurement_mode=='own_marginal':
                    factors=source_own_kernel_factors(layout,(loadingF[0]*loadingF[0]).sum(),(loadingB[0]*loadingB[0]).sum(),noise[0,0],
                        parameters['foreground_h2_fraction'],parameters['background_h2_fraction'],device)
                    marginal.append(source_own_score(gram,rhs,factors))
                else:
                    factors=schur_kernel_factors(layout,loadingF,loadingB,noise,
                        parameters['foreground_h2_fraction'],parameters['background_h2_fraction'],device)
                    marginal.append(schur_conditioned_score(gram,rhs,factors,return_marginals=True))
            if sensor_measurement_mode=='own_marginal':
                conditional=torch.logsumexp(torch.stack(marginal)+prior[:,None,None,None],dim=0)
            else:
                j=torch.stack([item['joint'] for item in marginal])+prior[:,None,None,None]
                p=torch.stack([item['peer'] for item in marginal])+prior[:,None,None,None]
                conditional=torch.logsumexp(j,dim=0)-torch.logsumexp(p,dim=0)
            density_F=torch.logsumexp(conditional,dim=2)-np.log(len(geometry['period']))
            total=total-(w*(mass*density_F).sum(1)).sum()
        gradient=torch.autograd.grad(total,theta)[0]
        return float(total.detach().cpu()),gradient.detach().cpu().numpy()
    initial=np.zeros(1 if sensor_measurement_mode=='own_marginal' else 3);limit=-np.log(np.finfo(float).eps)
    bounds=[(-limit,limit)] if len(initial)==1 else [(-limit,limit),(-np.exp(limit/2.),np.exp(limit/2.)),(-limit,limit)]
    result=minimize(objective,initial,jac=True,method='L-BFGS-B',
        bounds=bounds,
        options={'maxiter':int(maxiter),'ftol':1e-11,'gtol':1e-7,'maxls':40})
    with torch.no_grad():LB,R=decode(tensor(result.x));CB=LB@LB.T
    return {'background_covariance':CB.cpu().numpy(),'noise_covariance':R.cpu().numpy(),
        'success':bool(result.success),'iterations':int(result.nit),'objective':float(result.fun),
        'gradient_norm':float(np.linalg.norm(result.jac)),'optimizer_message':str(result.message),
        'training_reference_rows':len(idx),'existing_FG_marks_only':True,'background_period_grid_marginalized':True,
        'parameter_count':len(initial),'source_noise_partition_parameter':result.x.tolist(),'sensor_measurement_mode':sensor_measurement_mode}



SCHUR_SENSOR_PARAMETER_NAMES=('foreground_covariance','background_covariance','noise_covariance',
    'foreground_h2_fraction','background_h2_fraction','foreground_null_probability','background_null_probability')


def schur_source_event_observations(obs,parameters,cases=None,device='cpu'):
    # Current-input geometry only. No reference file, source label, saved
    # prediction or original trace/run lookup is an inference argument.
    import pandas as pd
    from respi_hb_observation import build_source_filter_ou_statistics
    ids=np.asarray(parameters['case_index'],int)
    selected=ids.copy() if cases is None else np.asarray(cases,int)
    position=pd.Index(ids).get_indexer(selected)
    if (position<0).any() or not np.array_equal(parameters['period'],obs['period']):
        raise ValueError('Schur source parameters miss an actual case or use a different period grid')
    geometry=build_schur_sensor_geometry(build_source_filter_ou_statistics(obs));joint=[];count=[]
    for row in position:
        model={key:np.asarray(parameters[key])[row] for key in SCHUR_SENSOR_PARAMETER_NAMES}
        model['sensor_measurement_mode']=np.asarray(parameters.get('sensor_measurement_mode','conditional_own_given_peer'))
        measured=schur_sensor_observations(geometry,model,device=device)
        joint.append(measured['source_joint_loglik']);count.append(measured['source_state_probability'])
    return {'case_index':selected.copy(),'trace_id':np.asarray(obs['trace_id']).astype(str),
        'period':np.asarray(obs['period']).copy(),'source_joint_loglik':np.asarray(joint),
        'source_state_probability':np.asarray(count),
        'observation_kind':np.asarray('individual_own_source_GP; peer_only_source_label_context' if str(np.asarray(parameters.get('sensor_measurement_mode','conditional_own_given_peer')).item())=='own_marginal' else 'direct_current_No_own_peer_conditional_Schur_GP; source_count_mixture_conditioned_before_period_readout')}



def source_reference_wave_values(protocol,obs,rows,side,root,bundle=None):
    # Same declared source/time mapping as the original calibration reader.
    # The caller has already restricted rows to this case's permitted budget.
    from pathlib import Path
    import pandas as pd
    rows=np.asarray(rows,int);time=np.asarray(obs['time'])
    if bundle is not None:
        with np.load(bundle,allow_pickle=False) as z:
            ri=pd.Index(z['trace_id']).get_indexer(np.asarray(obs['trace_id'])[rows]);ti=pd.Index(z['time']).get_indexer(time)
            if (ri<0).any() or (ti<0).any():raise ValueError('source-wave bundle misses declared No records/timestamps')
            return z['signal'][ri][:,ti]
    path=Path(root)/str(protocol[side+'_waveform_path']);key=str(protocol[side+'_waveform_value_key'])
    order=pd.Index(protocol['trace_id']).get_indexer(obs['trace_id'])
    if str(protocol[side+'_waveform_format'])=='parquet':
        idkey=str(protocol[side+'_waveform_id_column']);tkey=str(protocol[side+'_waveform_time_column'])
        ids=np.asarray(protocol[side+'_waveform_source_id'])[order][rows].astype(str)
        frame=pd.read_parquet(path,columns=[idkey,tkey,key],filters=[(idkey,'in',np.unique(ids).tolist())])
        pivot=frame.pivot_table(index=idkey,columns=tkey,values=key,aggfunc='first');pivot.index=pivot.index.astype(str)
        return pivot.reindex(index=ids,columns=time).to_numpy(dtype=float)
    with np.load(path,allow_pickle=False) as z:
        ri=np.asarray(protocol[side+'_waveform_index'])[order][rows];ti=pd.Index(z[str(protocol[side+'_waveform_time_column'])]).get_indexer(time)
        if (ri<0).any() or (ti<0).any():raise ValueError('source-wave mapping misses declared No records/timestamps')
        values=z[key][ri][:,ti];count_key=str(protocol.get('waveform_count_key',''))
        if count_key:values=np.where(ti[None]<z[count_key][ri,None],values,np.nan)
        return values



def _marked_source_basis(time,mask,tau,period):
    # Training source marks locate Fourier subspaces, not new data or a new
    # prediction grid. No unobserved pure-source waveform is called measured.
    _,trend,ti,h=_layout_geometry(time,mask,tau,np.asarray([period,period/2.]))
    design=h.reshape(len(trend),4);first=design[:,:2];second=design[:,2:]
    root,_=_psd_root(first.T@first,inverse=True);inverse=root@root
    projection=inverse@(first.T@second);extra=second-first@projection
    extra_root,_=_psd_root(extra.T@extra,inverse=True)
    return np.column_stack([first@root,extra@extra_root]),trend,ti


def fit_point_period_schur_sensor(source_statistics,reference_period,qualified,
        background_reference_period,background_qualified,foreground_source_id,background_source_id,
        independent_unit,training_source_mask,query_mask):
    # The controlled protocol supplies two period marks, not source curves.
    # Source-labelled coefficient posterior moments calibrate the same sensor.
    from respi_hb_observation import ou_whiten
    st=source_statistics;N=len(st['trace_id']);time=np.asarray(st['time'])
    allowed=np.asarray(training_source_mask,bool)&~np.asarray(query_mask,bool)
    fm=allowed&np.asarray(qualified,bool)&np.isfinite(reference_period)
    bm=allowed&np.asarray(background_qualified,bool)&np.isfinite(background_reference_period)
    if not np.array_equal(fm,bm) or not fm.any():
        raise ValueError('this point-only route uses co-labelled FG/BG periods; unmatched source marks are not silently discarded')
    rows=np.flatnonzero(fm);wf,nf,uf=_source_budget(rows,foreground_source_id,independent_unit,N)
    wb,nb,ub=_source_budget(rows,background_source_id,independent_unit,N);wr=(wf+wb)/2.
    base=source_density_geometry(st);CF=np.zeros((2,2));CB=np.zeros((2,2));R=np.zeros((2,2));higherF=0.;higherB=0.;ridge=.1/max(uf,ub,1);minimum_dof=np.inf
    for record in rows:
        mask=np.asarray(st['source_common_mask'][record],bool);seen=np.flatnonzero(mask);tau=float(st['source_tau'][record])
        F,trend,ti=_marked_source_basis(time,mask,tau,float(reference_period[record]));B,_,_=_marked_source_basis(time,mask,tau,float(background_reference_period[record]));design=np.column_stack([F,B]);d=float(len(seen)-trend.shape[1])
        white=ou_whiten((np.asarray(st['source_raw_basis'][record,:,:2])/base['scale'][record])[None],time,mask[None],np.asarray([tau]))[0,seen]
        Y=white-trend@(ti@(trend.T@white));G=design.T@design;cross=design.T@Y;V=np.linalg.inv(G+ridge*np.eye(8));mean=V@cross
        rss=Y.T@Y-mean.T@cross-cross.T@mean+mean.T@G@mean;effective=float(np.trace(G@V));denom=max(d-effective,np.finfo(float).eps*d);minimum_dof=min(minimum_dof,denom)
        noise=_positive_noise(.5*(rss+rss.T)/denom)
        fg=mean[:4].T@G[:4,:4]@mean[:4]+float(np.trace(G[:4,:4]@V[:4,:4]))*noise
        bg=mean[4:].T@G[4:,4:]@mean[4:]+float(np.trace(G[4:,4:]@V[4:,4:]))*noise
        fg_high=mean[2:4].T@G[2:4,2:4]@mean[2:4]+float(np.trace(G[2:4,2:4]@V[2:4,2:4]))*noise
        bg_high=mean[6:8].T@G[6:8,6:8]@mean[6:8]+float(np.trace(G[6:8,6:8]@V[6:8,6:8]))*noise
        CF+=wf[record]*fg;CB+=wb[record]*bg;R+=wr[record]*d*noise
        higherF+=wf[record]*float(fg_high[0,0]);higherB+=wb[record]*float(bg_high[0,0])
    hF=float(np.clip(higherF/max(float(CF[0,0]),np.finfo(float).tiny),0.,1.));hB=float(np.clip(higherB/max(float(CB[0,0]),np.finfo(float).tiny),0.,1.))
    normalization=float((CF+CB+R)[0,0]);CF/=normalization;CB/=normalization;R=_positive_noise(R/normalization)
    parameters={'foreground_covariance':CF,'background_covariance':CB,'noise_covariance':R,
        'foreground_h2_fraction':hF,'background_h2_fraction':hB,
        'foreground_null_probability':.5/(uf+1.),'background_null_probability':.5/(ub+1.)}
    summary={'foreground_reference_rows':len(rows),'background_reference_rows':len(rows),
        'foreground_independent_sources':nf,'background_independent_sources':nb,'foreground_training_units':uf,'background_training_units':ub,
        'query_reference_rows_used':0,'calibration_kind':'original_point_period_marked_Fourier_loading_posterior_second_moments',
        'foreground_reference_kind':'original_point_period_marks; no_source_wave','background_reference_kind':'original_point_period_marks; no_source_wave',
        'source_waveforms_used':False,'no_reconstructed_wave_period_likelihood':True,'loading_ridge':ridge,
        'minimum_residual_effective_dof':minimum_dof,'normalization_own_channel':normalization,
        'foreground_reference_GP_noise':None,'foreground_reference_GP_model_log_prior':None,
        'background_reference_GP_noise':None,'background_reference_GP_model_log_prior':None}
    return {'parameters':parameters,'summary':summary}
