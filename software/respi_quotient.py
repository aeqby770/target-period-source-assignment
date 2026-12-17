"""ReSPI: projective inference of source-labelled clocks.

A record has an unknown gain for every source. Eliminate gains by variable
projection at each frequency pair. Normalize the unordered clock law before
assigning the two labels. Between-record contrast and mean are a second
coordinate chart of the same observation; their identifiable contribution is
determined by the training sources' relative contrast energies.
A second, continuous time coordinate uses only experimentally transferable
between-run and within-run contrasts. Its median and interval are the same
monotone pushforward; the carrier reconstruction remains in observation time.

Only the sampling times, the mask, the mixed signal and its within-run peers
are input at prediction. Neither the cohort name nor any pairing of test arms
is an input to the estimator.
"""
from functools import lru_cache
import os
import time
import json
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import softmax
from threadpoolctl import threadpool_limits
from respi_source_graph import _weights,make_source_graph
from respi_joint_trajectory import joint_period_quantiles

LAW="projective_source_clock"
# 0: absent; 1: nonoscillatory relaxation; 2..: the complete period grid.
_EPS=np.finfo(float).eps

def _unit(z):
    norm=np.linalg.norm(z,axis=-1,keepdims=True)
    return np.divide(z,norm,out=np.zeros_like(z),where=norm>0.)

def _center(x,t):
    u=t-t.mean()
    return x-x.mean(axis=-1,keepdims=True)-(x@u)[:,None]*(u/(u@u))[None]

def _direction(z):
    return np.divide(z,np.abs(z),out=np.zeros_like(z),where=np.abs(z)>0)

def _group(y,mask,run):
    """P Y and (I-P)Y are defined separately at every observed coordinate."""
    _,rid=np.unique(run,return_inverse=True)
    count=np.zeros((rid.max()+1,y.shape[1]))
    np.add.at(count,rid,mask)
    mean=np.zeros_like(count)
    np.add.at(mean,rid,np.where(mask,y,0.))
    np.divide(mean,count,out=mean,where=count>0.)
    return mean[rid],rid

def _mean_group(a,group):
    _,idx,cnt=np.unique(group,return_inverse=True,return_counts=True)
    result=np.zeros((len(cnt),)+a.shape[1:],dtype=a.dtype)
    np.add.at(result,idx,a)
    result/=cnt.reshape((-1,)+(1,)*(a.ndim-1))
    return result[idx]

def _dispersion(values,time_axis,groups):
    """Normalized energy in the between-record contrast space, per source.
    Center on an arbitrary member before averaging to preserve exact rank zero.
    A single global change in the reference sensor gain cancels from the ratio.
    """
    energy=[]
    for label in np.unique(groups):
        x=values[groups==label]
        valid=np.isfinite(x).all(axis=0)
        if len(x)<2 or valid.sum()<3:continue
        z=_center(x[:,valid],time_axis[valid])
        total=np.sum(z*z)
        if total>0.:
            v=z-z[:1]
            energy.append(np.sum((v-v.mean(0))**2)/total)
    return float(np.mean(energy)) if energy else np.nan

def _carrier(t,period):
    """Physical sine/cosine columns; a separate non-oscillatory state."""
    grid=np.asarray(period)
    phi=(2.*np.pi/grid[:,None])*t[None]
    onset=np.vstack((np.zeros((2,len(t))),phi))
    basis=np.stack((np.cos(onset),np.sin(onset),np.cos(2*onset),np.sin(2*onset)),2)
    x=(t-t.min())/np.ptp(t)
    basis[:2]=0.
    basis[1,:,0]=np.exp(-x)
    basis[1,:,1]=x*np.exp(-x)
    return basis

@lru_cache(maxsize=32)
def _layout(times,grid,harmonics=2):
    """The Gram systems depend only on the observation mask and the clock grid."""
    t=np.asarray(times)
    basis=_carrier(t,grid);u=t-t.mean()
    z=basis-basis.mean(1,keepdims=True)
    z-=((z.transpose(0,2,1)@u)[:,None,:]*u[None,:,None])/(u@u)
    h=z.transpose(0,2,1).copy();h[1]=_unit(h[1])
    if harmonics==1:h[:,2:,:]=0.
    count=len(h)
    a,b=np.triu_indices(count)
    out={'a':a,'b':b,'h':h}
    for size in (2,4):
        x=h[:,:size];flat=x.reshape(-1,len(t))
        gram=(flat@flat.T).reshape(count,size,count,size).transpose(0,2,1,3)
        d=gram[np.arange(count),np.arange(count)]
        block=np.concatenate((np.concatenate((d[a],gram[a,b]),axis=2),
                              np.concatenate((gram[b,a],d[b]),axis=2)),axis=1)
        # Coincident clocks and a shared harmonic are genuine rank deficiencies.
        # The orthogonal projector remains unique on their column space.
        out[size]=(np.linalg.pinv(d,hermitian=True,rcond=1.e-10),
                   np.linalg.pinv(block,hermitian=True,rcond=1.e-10))
    return out

def _rhs(raw,t,geom):
    z=_unit(_center(raw,t))
    return (z@geom['h'].reshape(-1,len(t)).T).reshape(len(z),-1,4)

def _fit_energy(rhs,inv):
    b=np.einsum('npi,pij->npj',rhs,inv,optimize=True)
    return np.clip((rhs*b).sum(-1),0.,1.),b

def _joint_energy(rhs,geom,d):
    a,b=geom['a'],geom['b']
    x=np.concatenate((rhs[:,a,:d],rhs[:,b,:d]),2)
    return _fit_energy(x,geom[d][1])

def _partial(gain,alone):
    # The partial coefficient of determination is a squared cosine on the
    # quotient by the other clock. A rank-zero complement has no direction.
    return np.clip((gain-alone)/np.maximum(1.-alone,64.*_EPS),0.,1.)

def _surprise(power,n):
    return -np.log1p(-power*n/(n+1.))

def _mixed_stats(raw,t,geom):
    rhs=_rhs(raw,t,geom)
    e1,coef=_fit_energy(rhs[:,:,:2],geom[2][0])
    e2,_=_fit_energy(rhs,geom[4][0])
    return rhs,e1,e2,coef

def _isolated(time_axis,period,values):
    """Scale-free calibration measurement for a waveform without a point label."""
    target=np.zeros((len(values),len(period)+2))
    mask=np.isfinite(values)
    masks,inv=np.unique(mask,axis=0,return_inverse=True)
    for g,valid in enumerate(masks):
        ix=np.flatnonzero(inv==g);t=time_axis[valid]
        if len(t)<5:continue
        geom=_layout(tuple(t),tuple(period))
        _,e1,e2,_=_mixed_stats(values[ix][:,valid],t,geom)
        # The effective duration is in cycles, not in digitizer samples.
        cycles=np.ptp(t)/np.exp(np.mean(np.log(period)))
        score=cycles*(_surprise(e1,len(t))+_surprise(e2,len(t)))*.5
        score[:,0]=0.;score[:,2:]-=np.log(len(period))
        target[ix]=softmax(score,axis=1)
    return target

def _anchors(labels,valid,signal,rows,time_axis,grid,n):
    q=np.zeros((n,len(grid)+2))
    if len(rows):q[rows]=_isolated(time_axis,grid,signal)
    values=labels[valid]
    # Linear interpolation retains the mean of a continuous reference inside
    # the supported interval. No class boundary rounds a small shift away.
    hi=np.searchsorted(grid,values).clip(1,len(grid)-1)
    w=np.clip((values-grid[hi-1])/(grid[hi]-grid[hi-1]),0.,1.)
    q[valid]=0.;idx=np.flatnonzero(valid)
    q[idx,hi+1]=1.-w;q[idx,hi+2]=w
    return q

def _smoothing(grid,q,weight):
    marginal=weight@q[:,2:]
    if marginal.sum()==0.:return np.eye(len(grid)+2)
    marginal/=marginal.sum()
    sd=np.sqrt(marginal@((grid-marginal@grid)**2))
    neff=1./np.sum(weight**2)
    h=np.hypot(np.median(np.diff(grid)),sd*neff**(-.2))
    op=np.eye(len(grid)+2)
    # Heavy tails keep the full declared support open to an unfamiliar clock.
    k=(1.+((grid[:,None]-grid[None])/h)**2/3.)**-2.
    op[2:,2:]=k/k.sum(1,keepdims=True)
    return op

def _training_prior(period,q,weights):
    """Independent and co-occurrence densities learned on calibrated traces."""
    p=len(period)+2;prior=[];ops=[]
    base=np.r_[1.,1.,np.full(len(period),1./len(period))]/3.
    for side in range(2):
        w=weights[side];op=_smoothing(period,q[side],w)
        total=1./(w@w) if w.sum()>0 else 0.
        a=((w@q[side])@op)*total+base
        prior.append(a/a.sum());ops.append(op)
    product=np.outer(*prior)
    both=np.sqrt(weights[0]*weights[1])
    if both.sum()>0:
        both/=both.sum()
        empirical=ops[0].T@(q[0].T@(both[:,None]*q[1]))@ops[1]
        product=(empirical+product*(both@both))/(1.+both@both)
    return np.stack(prior),product

def _odds(logmass):
    return logmass-logmass.mean(-1,keepdims=True)

def _charts(params):
    d=params['source_dispersion']
    if not params['directed_background_enabled']:return 0.,0
    if not np.isfinite(d).all() or d.sum()==0.:return 1.,0
    # Complementary leverage of two source directions in the contrast space.
    share=1.-((d[0]-d[1])/(d[0]+d[1]))**2
    return float(share),int(d[1]>d[0])

def _chart_features(signal,t,geom,grid,group,prior):
    _,e1,e2,b=_mixed_stats(signal,t,geom)
    z=_direction(b[:,:,0]-1j*b[:,:,1]);peer=_mean_group(z,group)
    location=np.r_[0.,0.,np.log(grid/np.exp(np.mean(np.log(grid))))]
    fixed=np.stack((np.arange(len(grid)+2)>1,np.arange(len(grid)+2)==1,location,
                    location**2,_odds(np.log(prior))),-1)
    h=_surprise(e1,len(t));hh=_surprise(e2,len(t))
    return np.concatenate((np.stack((e1,h,hh,_mean_group(e1,group),_mean_group(h,group),
                (z*peer.conj()).real,np.abs(peer)),2),np.broadcast_to(fixed,(len(e1),)+fixed.shape)),axis=-1)

def _label_shape(coef):
    fundamental=coef[:,:,0]-1j*coef[:,:,1]
    second=coef[:,:,2]-1j*coef[:,:,3]
    first=_direction(fundamental);u=_direction(second)*first.conj()**2
    # All ratios within a component cancel that component's own positive gain.
    balance=np.abs(second)/np.maximum(np.hypot(np.abs(fundamental),np.abs(second)),1e-150)
    return first,u,balance


def _pair_features(y,contrast,common,t,geom,grid,group,params):
    a,b=geom['a'],geom['b'];n=len(t)
    rhs,e,h,_=_mixed_stats(y,t,geom)
    jf,_=_joint_energy(rhs,geom,2)
    jh,beta=_joint_energy(rhs,geom,4)
    # FWL evidence for an additional clock after projecting the competitor.
    # This is invariant to adding any signal in the competitor's subspace.
    x=_partial(jf,e[:,b]);z=_partial(jf,e[:,a])
    u=_partial(jh,h[:,b]);v=_partial(jh,h[:,a])
    aa,bb=e[:,a],e[:,b]
    contrast_e=_mixed_stats(contrast,t,geom)[1]
    common_e=_mixed_stats(common,t,geom)[1]
    left,shape_a,h2a=_label_shape(beta[:,:,:4])
    right,shape_b,h2b=_label_shape(beta[:,:,4:])
    peer_a=_mean_group(left,group);peer_b=_mean_group(right,group)
    lock_a=(left*peer_a.conj()).real;lock_b=(right*peer_b.conj()).real
    # Source identity has no accesses to ||y||, the fitted gains, the
    # brighter of the two clocks, or treatment and record identifiers.
    mean=np.exp(np.mean(np.log(grid)))
    logt=np.r_[0.,0.,np.log(grid/mean)]
    freq=np.r_[0.,0.,1./grid]
    both=(a>1)&(b>1)
    pair_prior=params['clock_pair_density'];pri=params['clock_density']
    pa=pair_prior[a,b];pb=pair_prior[b,a]
    odds=np.log(pri[0])-np.log(pri[1])
    ordered=np.log(pa)-np.log(pb)
    length=np.abs(freq[a]-freq[b])*np.ptp(t)*both
    delta=logt[a]-logt[b]
    shape=(len(y),len(a))
    symmetric=np.stack((
        _surprise(jf,n),_surprise(jh,n),jf,jh,
        np.maximum(aa,bb),np.minimum(aa,bb),
        np.maximum(x,z),np.minimum(x,z),np.minimum(u,v),np.maximum(u,v),
        _surprise(np.minimum(x,z),n),_surprise(np.minimum(u,v),n),
        _mean_group(jf,group),_mean_group(_surprise(jf,n),group),
        _mean_group(np.minimum(x,z),group),
        np.maximum(contrast_e[:,a],contrast_e[:,b]),
        np.maximum(common_e[:,a],common_e[:,b]),
        (left*right.conj()).real,lock_a+lock_b),axis=-1)
    time_features=np.stack((np.log((pa+pb)*.5),
        np.log(pri[0,a]*pri[1,b]+pri[1,a]*pri[0,b]),logt[a]+logt[b],
        logt[a]**2+logt[b]**2, np.abs(delta), np.log1p(length),
        (a==b)&both,both,(a==0).astype(float)+(b==0),(a==1).astype(float)+(b==1)),axis=-1)
    U=np.concatenate((symmetric,np.broadcast_to(time_features,shape+(time_features.shape[1],))),2)
    antisym=np.stack((lock_a-lock_b,np.abs(peer_a)-np.abs(peer_b),
        (left*right.conj()).imag,shape_a.real-shape_b.real,shape_a.imag-shape_b.imag,
        h2a-h2b,_mean_group(h2a-h2b,group),
        np.abs(_mean_group(shape_a,group))-np.abs(_mean_group(shape_b,group))),axis=2)
    orient=np.stack((ordered,odds[a]-odds[b],delta,np.sign(delta)*both,
        logt[a]**2-logt[b]**2,(a==0).astype(float)-(b==0),
        (a==1).astype(float)-(b==1)),axis=1)
    V=np.concatenate((antisym,np.broadcast_to(orient,shape+(orient.shape[1],))),2)
    V[:,a==b]=0.
    return U,V

def _fields(data,rows,params,*,harmonics=2):
    grid=params['period'];time_axis=data['time'];group=data['run_index'][rows]
    signal=data['signal'][rows];mask=data['mask'][rows]&np.isfinite(signal)
    common,rid=_group(signal,mask,group)
    contrast=np.where(mask,signal-common,0.);common=np.where(mask,common,0.)
    lam,private=_charts(params)
    pair=np.full(len(rows),lam)
    if params['directed_background_enabled']:
        # A singleton has no between-record contrast.
        pair[np.bincount(rid)[rid]<2]=1.
    components={}
    masks,inv=np.unique(mask,axis=0,return_inverse=True)
    for k,valid in enumerate(masks):
        where=np.flatnonzero(inv==k)
        t=time_axis[valid];geom=_layout(tuple(t),tuple(grid),harmonics)
        # Keep whole runs together for phase concentration and peer statistics.
        if np.any(pair[where]>0):
            groups=group[where]
            for subset in _tiles(groups,160):
                pos=where[subset]
                if not np.any(pair[pos]>0.):continue
                X,Y=_pair_features(signal[pos][:,valid],contrast[pos][:,valid],common[pos][:,valid],
                                   t,geom,grid,group[pos],params)
                for name,value in (('unordered',X),('identity',Y)):
                    if name not in components:components[name]=np.zeros((len(rows),)+value.shape[1:],np.float32)
                    components[name][pos]=value
                del X,Y
        if np.any(pair[where]<1.):
            fg,bg=(contrast,common) if private==0 else (common,contrast)
            if not params['directed_background_enabled']:fg=signal
            for side,raw in enumerate((fg,bg)):
                if side==1 and not params['directed_background_enabled']:continue
                name='axis'+str(side);v=_chart_features(raw[where][:,valid],t,geom,grid,
                    group[where],params['clock_density'][side])
                if name not in components:components[name]=np.zeros((len(rows),)+v.shape[1:],np.float32)
                components[name][where]=v
    return components,pair

def _tiles(run,budget):
    groups,inverse,counts=np.unique(run,return_inverse=True,return_counts=True)
    order=np.argsort(inverse,kind='stable')
    total=0;start=0
    for amount in counts:
        if total and total+int(amount)>budget:
            yield order[start:start+total]
            start+=total;total=0
        total+=int(amount)
    if total:yield order[start:start+total]

def _device():
    selected=os.environ.get('RESPI_DEVICE','auto').lower()
    if selected=='cpu':return 'cpu'
    if selected=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('Requested CUDA device is unavailable')
    if torch.cuda.is_available() and (selected=='cuda' or torch.cuda.mem_get_info()[0]>3*1024**3):
        return 'cuda'
    return 'cpu'

def _tensor(a,device):
    return torch.as_tensor(np.ascontiguousarray(a),device=device)

def _pairs(period,device):
    a,b=np.triu_indices(len(period)+2)
    return _tensor(a,device),_tensor(b,device)

def _structure(fields,pair,period,device):
    # Pack the two directions together only after the unordered normalization.
    a,b=_pairs(period,device)
    return ({name:_tensor(x,device) for name,x in fields.items()},_tensor(pair,device),a,b,len(period)+2)

def _law(st,theta):
    fields,mix,a,b,p=st
    n=len(mix);d=theta['axis0'].dtype
    def project(key):
        return torch.matmul(fields[key],theta[key].to(fields[key].dtype)).to(d)
    state=torch.zeros((n,p),device=mix.device,dtype=d)
    forward=reverse=None;axis=None;fg=state;bg=state
    if 'unordered' in fields:
        U=project('unordered');V=project('identity')
        union=torch.softmax(U+(a!=b)*np.log(2.),dim=1)
        f=union*torch.sigmoid(V);r=union*torch.sigmoid(-V)
        forward=f;reverse=r
        # Triangular storage counts a double clock once; both orientations
        # on its diagonal give the same marginal.
        fg0=state.index_add(1,a,f).index_add(1,b,r)
        bg0=state.index_add(1,b,f).index_add(1,a,r)
        fg=mix[:,None]*fg0;bg=mix[:,None]*bg0
    if 'axis0' in fields:
        one=torch.softmax(project('axis0'),1)
        if 'axis1' in fields:two=torch.softmax(project('axis1'),1)
        else:
            two=state.clone();two[:,0]=1.
        axis=(one,two)
        fg=fg+(1.-mix[:,None])*one;bg=bg+(1.-mix[:,None])*two
    return (fg,bg),forward,reverse,axis

def _weight(source,unit,mask):
    result=np.zeros(len(mask))
    if mask.any():result[mask]=_weights(source[mask],unit[mask])
    return result

def _project(mass):
    return mass[...,2:]+mass[...,:2].sum(-1,keepdims=True)/(mass.shape[-1]-2)

def _basis_init():
    # Start with one normalized likelihood per chart and diffuse role odds.
    u=np.zeros(29);u[0]=2.;u[1]=1.;u[19]=1.
    v=np.zeros(15);v[8]=1.
    f=np.zeros(12);f[1]=2.;f[2]=1.;f[-1]=1.
    return dict(unordered=u,identity=v,axis0=f.copy(),axis1=f.copy())

def _fit_law(fields,pair,q,weight,groups,period,maxiter,progress,*,group_loss=True):
    """Proper distribution scores plus centered cohort transport.

    For errors e_g of the predicted group locations, Var_w(e_g) equals
    half the weighted mean of all squared errors in pairwise group changes.
    No pair labels, perturbation names or query summaries enter training.
    """
    device=_device()
    state=_structure(fields,pair,period,device)
    # Double-precision contractions keep line-search function and gradient consistent.
    full,mix,a,b,p=state
    state=({k:v.double() for k,v in full.items()},mix,a,b,p)
    del full
    labels=_tensor(q,device);wt=_tensor(weight,device)
    defaults=_basis_init();active=list(fields)
    lengths=np.cumsum([0]+[len(defaults[name]) for name in active])
    x0=np.concatenate([defaults[n] for n in active])
    y=_tensor(period,device);step=float(np.median(np.diff(period)))
    target=_project(labels)
    group_id=_tensor(np.unique(groups,return_inverse=True)[1],device)
    count=int(group_id.max().item())+1
    cohort=torch.zeros((2,count),dtype=torch.float64,device=device).index_add_(1,group_id,wt)
    moment=(target@y)
    center=(wt*moment).sum(1,keepdims=True)
    unit=(step**2+(wt*(moment-center)**2).sum(1)).sqrt()
    denom=float(sum(weight.sum(1)>0))
    effective=1./np.sum(weight**2)*denom
    both=torch.sqrt(wt[0]*wt[1])
    paired=('unordered' in fields and float(both.sum().item())>0)
    if paired:
        both=both/both.sum()
        # Pair labels occupy a triangular clock space; identity supervision
        # is a signed comparison, not an additional measurement of power.
        ftarget=labels[0][:,a]*labels[1][:,b];rtarget=labels[0][:,b]*labels[1][:,a]
        off=a!=b
        ftarget[:,~off]*=.5;rtarget[:,~off]*=.5
    base={k:_tensor(arr,device) for k,arr in defaults.items()}
    calls=0
    def value_gradient(arr):
        nonlocal calls
        calls+=1
        par=torch.tensor(arr,dtype=torch.float64,device=device,requires_grad=True)
        pars=dict(base)
        for i,k in enumerate(active):pars[k]=par[lengths[i]:lengths[i+1]]
        marginal,forward,reverse,axis=_law(state,pars)
        result=torch.stack(marginal)
        nll=-(labels*result.clamp_min(1.e-200).log()).sum(-1)
        law=_project(result)
        cdf=(law-target).cumsum(-1)
        transport=step*cdf.square().sum(-1)/unit[:,None]
        error=(law@y-moment)/unit[:,None]
        pooled=torch.zeros_like(cohort).index_add(1,group_id,wt*error)/cohort.clamp_min(1.e-100)
        pooled=pooled-(cohort*pooled).sum(1,keepdims=True)
        loss=((wt*(nll+transport)).sum()+float(group_loss)*(cohort*pooled.square()).sum())/denom
        if paired:
            if axis is not None:
                first,second=axis
                forward=mix[:,None]*forward+(1.-mix[:,None])*first[:,a]*second[:,b]*torch.where(off,1.,.5)
                reverse=mix[:,None]*reverse+(1.-mix[:,None])*first[:,b]*second[:,a]*torch.where(off,1.,.5)
            pair_loss=-(ftarget*forward.clamp_min(1.e-200).log()+rtarget*reverse.clamp_min(1.e-200).log()).sum(-1)
            loss=loss+.5*(both*pair_loss).sum()
        # A unit Gaussian prior is centered on the lower-dimensional carrier law.
        loss=loss+.5*torch.sum((par-_tensor(x0,device))**2)/effective
        loss.backward()
        return float(loss.detach()),par.grad.cpu().numpy()
    start=time.perf_counter()
    optimum=minimize(value_gradient,x0,jac=True,method='L-BFGS-B',options=dict(
        maxiter=int(maxiter),ftol=1.e-8,gtol=1.e-5,maxls=30))
    for i,k in enumerate(active):defaults[k]=optimum.x[lengths[i]:lengths[i+1]].copy()
    report=dict(iterations=int(optimum.nit),objective_calls=calls,loss=float(optimum.fun),
         stop=str(optimum.message),converged=bool(optimum.success),active_parameters=len(x0),
         optimizer_seconds=time.perf_counter()-start,device=device)
    if progress:print('PROJECTIVE_FIELD',json.dumps(report),flush=True)
    return defaults,report


def _spectral_contrasts(data, rows, period):
    """Coordinates of the temporal quotient in the population and contrast spaces.

    The group acts on records at their own observation times. Every coordinate is
    invariant to the positive scale and offset of an individual input.
    """
    y = data['signal'][rows]
    valid = data['mask'][rows] & np.isfinite(y)
    y = np.where(valid, y, 0.)
    t = data['time']
    group = data['run_index'][rows]
    n = valid.sum(axis=1)
    center = (t-(valid@t/n)[:, None])*valid
    detrend = _unit(center)
    dc = y-valid*(y.sum(axis=1)/n)[:, None]
    baseline = _unit(dc-detrend*(detrend*dc).sum(axis=1,keepdims=True))
    shared, group_id = _group(baseline, valid, group)
    private = np.where(valid, baseline-shared, 0.)
    carrier = np.exp((-2j*np.pi*t[:, None])/period[None])
    phase = _direction(_unit(dc)@carrier)
    angle = np.concatenate((phase.real,phase.imag),axis=1)
    energy = 2.*np.abs(private@carrier)**2/n[:, None]
    size = np.linalg.norm(private,axis=1,keepdims=True)
    # Each contrast spectrum receives one power of residual magnitude. This
    # lies between equal-cell and variance weighting and vanishes for silence.
    local = np.divide(energy,size**2,out=np.zeros_like(energy),where=size>np.sqrt(_EPS))
    power = _mean_group(local*size,group_id)
    span = np.where(valid,t,-np.inf).max(1)-np.where(valid,t,np.inf).min(1)
    cycles = _mean_group(span, group_id)/np.exp(np.mean(np.log(period)))
    maximum = power.max(1,keepdims=True)
    shape = np.divide(power,maximum,out=np.zeros_like(power),where=maximum>np.sqrt(_EPS))
    location = softmax(2.*cycles[:,None]*shape,axis=1)@period
    def tangent(x):
        d = x-_mean_group(x,group_id)
        scale = np.sqrt(_mean_group(np.sum(d*d,axis=1),group_id))
        return np.divide(d,scale[:,None],out=np.zeros_like(d),where=scale[:,None]>np.sqrt(_EPS))
    return np.column_stack((tangent(angle),tangent(local))),location,maximum[:,0]>np.sqrt(_EPS)


def _positive_similarity(x,y):
    den = np.linalg.norm(x)*np.linalg.norm(y)
    return float(np.clip(x@y/den,0.,1.)) if den>_EPS else 0.


def _learn_transport(data,rows,scalar,period,base):
    """Estimate independent displacements along and across peer groups.

    A blocked hat-matrix identity measures transfer to other groups with the
    same ridge penalty, without another optimization or any held-out data.
    """
    ngrid=len(period)
    weights=np.zeros((2,3*ngrid))
    # Group shift fraction, spectral offset, contrast fraction, target RMS.
    gains=np.zeros((2,4))
    reports=[]
    if np.any(np.isfinite(scalar)):
        X,center,active=_spectral_contrasts(data,rows,period)
    for s in (0,1):
        ok=np.isfinite(scalar[s])
        obs=scalar[s,ok]
        _,g,cnt=np.unique(data['run_index'][rows[ok]],return_inverse=True,return_counts=True)
        detail=dict(points=int(len(obs)),groups=int(len(cnt)))
        reports.append(detail)
        if len(cnt)<2 or not np.any(cnt>1):
            continue
        mu=np.bincount(g,weights=obs)/cnt
        residual=obs-mu[g]
        scale=np.sqrt(np.mean(residual**2))
        phys=base[s,ok]
        fitted=np.sqrt(np.mean((phys-_mean_group(phys,g))**2))
        detail.update(within_reference=float(scale),within_physical=float(fitted))
        if scale<=np.sqrt(_EPS)*np.mean(period) or scale<=fitted:
            continue
        deficit=1.-fitted/scale
        # The spectral origin refers to the independent groups, each counted once.
        centers=np.bincount(g,weights=center[ok])/cnt
        glabel=mu-mu.mean()
        norm=np.sqrt(np.mean(glabel**2)+scale**2)
        transfer=_positive_similarity(centers-centers.mean(),glabel)*np.std(mu)/norm if active[ok].all() else 0.
        offset=np.mean(mu-centers)
        # Standardized, balanced contrasts. The pooled variance supplies one
        # effective residual for runs with few labels.
        D=X[ok]-_mean_group(X[ok],g)
        F=D/np.sqrt(cnt[g,None])
        b=residual/np.sqrt(np.bincount(g,weights=residual**2)[g]+scale**2)
        ridge=np.sum(F*F)/np.sqrt(len(obs))
        if ridge<=_EPS:
            continue
        normal=F.T@F+np.eye(F.shape[1])*ridge
        inverse=np.linalg.solve(normal,F.T)
        beta=inverse@b
        raw=F@beta
        cv=raw.copy()
        for grp in range(len(cnt)):
            take=g==grp
            e=np.eye(cnt[grp])-F[take]@inverse[:,take]
            cv[take]=b[take]-np.linalg.solve(e,b[take]-raw[take])
        rho=_positive_similarity(cv,b)
        weights[s]=beta
        gains[s]=[deficit*transfer,offset,deficit*rho,scale]
        detail.update(deficit=float(deficit),population_affinity=float(transfer),
                      held_group_agreement=rho,regularizer=float(ridge))
    return dict(transport_gains=gains,transport_direction=weights),reports


def _displacements(data,rows,parameters,pre):
    """Translations of the two ordered timing marginals, in time units."""
    gains=parameters['transport_gains']
    change=np.zeros_like(pre)
    if not np.any(gains[:,[0,2]]):
        return change
    X,center,active=_spectral_contrasts(data,rows,parameters['period'])
    run=data['run_index'][rows]
    signal=X@parameters['transport_direction'].T
    signal-=_mean_group(signal,run)
    scale=np.sqrt(_mean_group(signal*signal,run))
    direction=np.divide(signal,scale,out=np.zeros_like(signal),where=scale>np.sqrt(_EPS))
    location=_mean_group(pre.T,run)
    intercept=gains[:,0]*(center[:,None]+gains[:,1]-location)
    innovation=gains[:,2]*(gains[:,3]*direction-(pre.T-location))
    return (np.where(active[:,None],intercept,0.)+np.where(scale>np.sqrt(_EPS),innovation,0.)).T


def _transport_distribution(data,rows,model,mass):
    """Translate a calibrated distribution with a monotone, endpoint-fixed map.

    Each bin stores its exact transported probability; quantiles are evaluated
    on the continuous pushforward, not rounded back to the stored grid.
    """
    grid=model['period']
    h=joint_period_quantiles(grid,mass.reshape(-1,len(grid)),[.025,.05,.5,.95,.975])
    q=h.reshape(2,len(rows),-1)
    mid=q[:,:,2]
    step=_displacements(data, rows, model, mid)
    target=np.clip(mid+step,grid[0]+_EPS**.5*np.ptp(grid),grid[-1]-_EPS**.5*np.ptp(grid))
    edges=np.r_[grid[0],.5*(grid[:-1]+grid[1:]),grid[-1]]
    mu=(edges[1:]+edges[:-1])*.5
    square=(edges[1:]**2+edges[1:]*edges[:-1]+edges[:-1]**2)/3.
    first=mass@mu;second=mass@square
    affected=(step!=0.)
    if np.any(affected):
        a,b=grid[0],grid[-1]
        m=mid[affected,None];z=target[affected,None]
        lower=(z-a)/(m-a);upper=(b-z)/(b-m)
        old=q[affected]
        q[affected]=z+(old-m)*np.where(old<m,lower,upper)
        back=m+(edges-z)/np.where(edges<z,lower,upper)
        back=np.clip(back,a,b)
        idx=np.searchsorted(edges,back,side='right').clip(1,len(grid))-1
        w=mass[affected]
        cumulative=np.column_stack((np.zeros(len(w)),w.cumsum(1)))
        i=np.arange(len(w))[:,None]
        mapped=cumulative[i,idx]+w[i,idx]*(back-edges[idx])/(edges[idx+1]-edges[idx])
        mapped[:,0]=0.;mapped[:,-1]=1.
        dst=np.maximum(np.diff(mapped,axis=1),0.)
        mass[affected]=dst/dst.sum(1,keepdims=True)
        # Exact piecewise-uniform moments, including the bin that contains m.
        x0=edges[:-1];x1=edges[1:];k=np.clip(m,x0,x1)
        h=(k-x0)/(x1-x0)
        l=z+(x0-m)*lower;r=z+(k-m)*lower
        v=z+(k-m)*upper;u=z+(x1-m)*upper
        first[affected]=np.sum(w*(h*(l+r)+(1.-h)*(v+u))*.5,axis=1)
        second[affected]=np.sum(w*(h*(l*l+l*r+r*r)+(1.-h)*(v*v+v*u+u*u))/3.,axis=1)
    return mass,q,np.sqrt(np.maximum(second-first**2,0.))


def _locations(marginal,period):
    flat=np.stack([_project(x.detach().cpu().numpy()) for x in marginal])
    return joint_period_quantiles(period,flat.reshape(-1,len(period)),[.5]).reshape(2,-1)



def fit_reference_trajectory(data,*,training,reference,qualified,fg_rows,fg_values,
        bg_reference,bg_qualified,bg_rows,bg_values,initial_parameters,source_id,unit,
        bg_source_id,maxiter=900,progress=False,checkpoint_path=None,streaming=False,
        stream_rows_per_chunk=512,**kwargs):
    """Fit one factorization using calibration observations and permitted views."""
    started=time.perf_counter()
    training=np.asarray(training,bool);rows=np.flatnonzero(training)
    n=len(rows);grid=np.asarray(data['period'],float);time_axis=np.asarray(data['time'],float)
    group=np.asarray(data['run_index'])[rows]
    local=np.full(len(training),-1,int);local[rows]=np.arange(n)
    background=bool(initial_parameters.get('directed_background_enabled',True))
    q=[];weight=[];spreads=[];used=[];scalar=np.full((2,n),np.nan)
    for side,(truth,good,observed,wave,source) in enumerate(((reference,qualified,fg_rows,fg_values,source_id),
            (bg_reference,bg_qualified,bg_rows,bg_values,bg_source_id))):
        ids=local[np.asarray(observed,int)]
        if np.any(ids<0):raise ValueError('Reference outside calibration partition')
        v=np.asarray(truth,float)[rows]
        valid=np.asarray(good,bool)[rows]&np.isfinite(v)
        scalar[side,valid]=v[valid]
        wave=np.asarray(wave,float)
        anchor=_anchors(v,valid,wave,ids,time_axis,grid,n)
        spreads.append(_dispersion(wave,time_axis,group[ids]))
        valid_rows=anchor.sum(1)>0
        src=np.asarray(source)[rows].astype(str)
        weight.append(_weight(src,np.asarray(unit)[rows].astype(str),valid_rows))
        q.append(anchor)
        used.append(dict(scalar=int(valid.sum()),waveform=len(ids),total=int(valid_rows.sum())))
    q=np.stack(q);weight=np.stack(weight)
    if not weight.any():raise ValueError('A source reference is required for calibration')
    prior,joint_prior=_training_prior(grid,q,weight)
    params={'period':grid,'directed_background_enabled':background,
        'source_graph_generation':LAW,'observation_factor_kind':LAW,'topology':'paired_individual_sources',
        'noise_tau_policy':'sampling_grid_contrasts','source_period_readout':'continuous_CDF_source_period_median',
        'clock_density':prior,'clock_pair_density':joint_prior,'source_dispersion':np.asarray(spreads)}
    with threadpool_limits(limits=1,user_api='blas'):
        fields,pair=_fields(data,rows,params)
        extraction=time.perf_counter()-started
        if progress:print('SOURCE_QUOTIENT_INPUT',n,'groups',len(np.unique(group)),'law',LAW,
            'contrast_energy',spreads,'pair_leverage',_charts(params)[0],'geometry_seconds',extraction,flush=True)
        coeff,report=_fit_law(fields,pair,q,weight,group,grid,maxiter,progress)
        pre=np.zeros((2,n))
        if np.isfinite(scalar).any():
            with torch.no_grad():
                device=_device()
                st=_structure(fields,pair,grid,device)
                theta={k:_tensor(v,device) for k,v in coeff.items()}
                pre=_locations(_law(st,theta)[0],grid)
                del st,theta
        transport,contrast_report=_learn_transport(data,rows,scalar,grid,pre)
        params.update(transport)
    params.update({'contrast_coefficient_'+k:v for k,v in coeff.items()})
    out=dict(generation=LAW,calibration_records=n,calibration_runs=len(np.unique(group)),
        source_dispersion=[float(t) if np.isfinite(t) else None for t in spreads],
        reference_counts=used,pair_leverage=_charts(params)[0],query_reference_rows_used=0,
        contrast_transfer=contrast_report,maxiter=int(maxiter),used_optimizer_iterations=report['iterations'],solver=report,
        geometry_seconds=extraction,fit_seconds=time.perf_counter()-started,
        period_points=len(grid),full_support=True,trajectory_rule='analytical full-state contraction')
    if checkpoint_path is not None:
        dest=Path(checkpoint_path)
        dest.parent.mkdir(exist_ok=True,parents=True)
        pending=dest.with_suffix('.pending.npz')
        np.savez_compressed(pending,**params,fit_summary_json=np.asarray(json.dumps(out)),
                            frozen_source_id=np.asarray(os.environ.get('RESPI_FROZEN_SOURCE_ID','')))
        pending.replace(dest)
    return params,out

@lru_cache(maxsize=32)
def _decoder(times,grid,paired):
    """Joint carrier and local tangent, in observation units.

    Eliminate the same intercept and slope as the clock profiles. One unit
    of diagonal precision bounds the minimum-energy solution near coincidence.
    """
    t=np.asarray(times);f=_carrier(t,grid)
    x=(t-t.mean())/np.ptp(t)
    slope=x[None,:,None]*f[:,:,:2];slope[:2]=0.
    H=np.concatenate((f,slope),2)
    H-=H.mean(axis=1,keepdims=True)
    H-=((H.transpose(0,2,1)@x)[:,None,:]*x[None,:,None])/(x@x)
    p=len(H);flat=H.transpose(0,2,1).copy().reshape(p*6,len(t))
    gram=(flat@flat.T).reshape(p,6,p,6).transpose(0,2,1,3)
    single=gram[np.arange(p),np.arange(p)]
    A=single+np.eye(6)
    if not paired:return flat,np.linalg.inv(A),None
    # Remove the companion's complete column space without shrinkage.
    # Regularize only the surviving target coordinates, so a change in the
    # companion gain alone cannot enter this conditional estimate.
    z=gram@np.linalg.pinv(single,hermitian=True,rcond=1.e-10)[None]
    left=np.linalg.inv(A[:,None]-z@gram.swapaxes(2,3))
    right=-left@z
    # When clocks coincide, only the sum is identified. Use the symmetric
    # minimum-energy representative and preserve the collision in the law.
    ids=np.arange(p)
    left[ids,ids]=np.linalg.inv(2*single+np.eye(6))
    right[ids,ids]=0.
    return flat,left,right

def _coeff(signal,t,grid):
    flat,left,_=_decoder(tuple(t),tuple(grid),False)
    rhs=(_center(signal,t)@flat.T).reshape(len(signal),-1,6)
    return np.einsum('npk,pjk->npj',rhs,left,optimize=True)[:,:,None,:]

def _gain_moments(beta,weight):
    """Rao-Blackwellize over all clock pairs before evaluating the time grid."""
    z=beta[:,:,:,0]-1j*beta[:,:,:,1]
    h=beta[:,:,:,2]-1j*beta[:,:,:,3]
    d=beta[:,:,:,4]-1j*beta[:,:,:,5]
    bw=weight.copy();bw[:,:2]=0.
    amp0=np.abs(z)**2;amp2=np.abs(d)**2;amp1=2.*(z.conj()*d).real
    root=np.sqrt(amp0+amp2/12.)
    direction=np.divide(bw,root,out=np.zeros_like(bw),where=root>0)
    return (np.stack(((bw*z).sum(2),(bw*h).sum(2),(bw*d).sum(2),
                    (direction*z).sum(2),(direction*d).sum(2)),axis=2),
            np.stack(((bw*amp0).sum((1,2)),(bw*amp1).sum((1,2)),(bw*amp2).sum((1,2))),axis=1),
            (weight[:,1,:,None]*beta[:,1,:,:2]).sum(1))

def _power_hist(left,right,weights):
    a=(left[:,:,:,:2]**2).sum(3);b=(right[:,:,:,:2]**2).sum(3).swapaxes(1,2)
    total=a+b
    fraction=np.divide(a,total,out=np.full_like(total,.5),where=total>0.)
    index=np.rint(4.*fraction).astype(int)+5*np.arange(len(total))[:,None,None]
    return np.bincount(index.ravel(),weights=weights.ravel(),minlength=len(total)*5).reshape(-1,5)

def _demodulate(t,valid_time,period,moments,rhythmic):
    z,energy,relax=moments
    u=(t-valid_time.mean())/np.ptp(valid_time)
    phase=np.exp((2j*np.pi/period[:,None])*t)
    m=z[:,2:,:]
    carrier=m[:,:,0]@phase+(m[:,:,2]@phase)*u
    direction=m[:,:,3]@phase+(m[:,:,4]@phase)*u
    waveform=(carrier+m[:,:,1]@(phase**2)).real
    tau=(t-valid_time.min())/np.ptp(valid_time)
    waveform+=relax@np.stack([np.exp(-tau),tau*np.exp(-tau)])
    angle=np.unwrap(np.angle(direction),axis=-1)
    angle=np.where((rhythmic>0.)[:,None]&(np.abs(direction)>0.),angle,np.nan)
    rms=np.sqrt(np.maximum(energy@np.stack([np.ones_like(u),u,u*u]),0.))
    sel=np.searchsorted(t,valid_time);tc=valid_time-valid_time.mean()
    decay=-(np.log(np.maximum(rms[:,sel],np.finfo(float).tiny))@tc)/(tc@tc)
    decay=np.where(np.any(rms>0.,axis=1),decay,0.)
    return angle,rms,waveform,decay

def _readouts(data,rows,parameters,distribution,posterior):
    """Shared/private linear coordinates and unconstrained two-clock coordinates."""
    marginal,forward,reverse,axis=distribution
    n=len(rows);time_axis=data['time'];grid=parameters['period'];p=len(grid)+2
    y=data['signal'][rows];mask=data['mask'][rows]&np.isfinite(y);runs=data['run_index'][rows]
    common,_=_group(y,mask,runs)
    lam,private=_charts(parameters)
    raw=(y-common,common) if private==0 else (common,y-common)
    if not parameters['directed_background_enabled']:raw=(y,np.zeros_like(y))
    out={'regime_posterior':np.zeros((n,5)),'activity_posterior':np.zeros((n,4))}
    for name in ('foreground','background'):
        for key in ('phase_instantaneous_rad','amplitude_envelope_rms','waveform_mean_approx'):
            out[name+'_'+key]=np.empty((n,len(time_axis)))
        out[name+'_damping_rate']=np.empty(n)
        out['_'+name+'_initial']=np.empty((n,4))
    a,b=np.triu_indices(p)
    masks,key=np.unique(mask,axis=0,return_inverse=True)
    for j,valid in enumerate(masks):
        t=time_axis[valid];local=np.flatnonzero(key==j)
        for start in range(0,len(local),96):
            ix=local[start:start+96];r=posterior[ix]
            joint=np.zeros((len(ix),p,p))
            if forward is not None:
                joint[:,a,b]=forward[ix]*r[:,None];joint[:,b,a]+=reverse[ix]*r[:,None]
            if axis is not None:
                joint+=axis[0][ix,:,None]*axis[1][ix,None,:]*(1.-r[:,None,None])
            # The chart mixture governs identity and time, not brightness.
            # In a rank-separated chart each measured axis has one source;
            # otherwise profile each conditional gain on the original signal.
            parts=[[],[]]
            for leverage in np.unique(r):
                at=np.flatnonzero(r==leverage);sub=ix[at]
                if leverage==0.:
                    gains=[_coeff(raw[j][sub][:,valid],t,grid) for j in (0,1)]
                else:
                    flat,left,right=_decoder(tuple(t),tuple(grid),True)
                    rhs=(_center(y[sub][:,valid],t)@flat.T).reshape(len(sub),p,6)
                    beta=(np.einsum('npk,pqjk->npqj',rhs,left,optimize=True)+
                          np.einsum('nqk,pqjk->npqj',rhs,right,optimize=True))
                    gains=(beta,beta)
                out['regime_posterior'][sub]=_power_hist(gains[0],gains[1],joint[at])
                for side in (0,1):
                    w=joint[at] if side==0 else joint[at].swapaxes(1,2)
                    if leverage==0.:w=w.sum(axis=2,keepdims=True)
                    moments=_gain_moments(gains[side],w)
                    if not parts[side]:parts[side]=[np.zeros((len(ix),)+v.shape[1:],v.dtype) for v in moments]
                    for dest,value in zip(parts[side],moments):dest[at]=value
            out['activity_posterior'][ix]=np.column_stack((joint[:,0,0],joint[:,1:,0].sum(1),
                                      joint[:,0,1:].sum(1),joint[:,1:,1:].sum((1,2))))
            for side,name in enumerate(('foreground','background')):
                moments=parts[side]
                # Group descriptors summarize decoded records; there is no
                # shared initial phase imposed on different observations.
                z=moments[0].sum(axis=1)
                c0=z[:,0]-z[:,2]*t.mean()/np.ptp(t)
                out['_'+name+'_initial'][ix]=np.column_stack((c0.real,-c0.imag,z[:,1].real,-z[:,1].imag))
                angle,rms,wave,decay=_demodulate(time_axis,t,grid,moments,marginal[side][ix,2:].sum(1))
                out[name+'_phase_instantaneous_rad'][ix]=angle
                out[name+'_amplitude_envelope_rms'][ix]=rms
                out[name+'_waveform_mean_approx'][ix]=wave
                out[name+'_damping_rate'][ix]=decay
    return out

@torch.no_grad()
def _block(data,rows,params,device):
    fields,pair=_fields(data,rows,params)
    state=_structure(fields,pair,params['period'],device)
    theta={k:_tensor(params['contrast_coefficient_'+k],device) for k in _basis_init()}
    marginal,f,r,axis=_law(state,theta)
    marg=tuple(x.cpu().numpy() for x in marginal)
    joint=(marg,None if f is None else f.cpu().numpy(),None if r is None else r.cpu().numpy(),
           None if axis is None else tuple(x.cpu().numpy() for x in axis))
    result=_readouts(data,rows,params,joint,pair)
    grid=params['period']
    transport,interval,timing_sd=_transport_distribution(data,rows,params,np.stack([_project(t) for t in marg]))
    for side,name in enumerate(('foreground','background')):
        state_prob=marg[side];mass=transport[side]
        point=interval[side]
        result['posterior' if side==0 else 'background_period_posterior']=mass
        result[name+'_null_probability']=state_prob[:,0]
        result[name+'_active_prob']=1.-state_prob[:,0]
        result[name+'_rhythmicity_prob']=state_prob[:,2:].sum(1)
        result[name+'_period_point_estimate']=point[:,2]
        result[name+'_period_interval_90']=point[:,[1,3]]
        result[name+'_period_interval_95']=point[:,[0,4]]
        result[name+'_period_sd']=timing_sd[side]
        result[name+'_phase_reference_rad']=result[name+'_phase_instantaneous_rad'][:,0]
        # Phase concentration is a posterior property, independent of gain.
        z=2.*np.pi/grid
        rate=np.sqrt(np.maximum(mass@(z*z)-(mass@z)**2,0.))
        result[name+'_coherence_rate']=rate
        result[name+'_coherence_per_cycle']=rate*point[:,2]
        result[name+'_initial_phase_gate_prob']=state_prob[:,2:].sum(1)
        result[name+'_phase_quadrature_mass']=(state_prob[:,2:].sum(1)>0.).astype(float)
        result[name+'_amplitude_quadrature_mass']=(state_prob[:,1:].sum(1)>0.).astype(float)
    result['estimate']=result['foreground_period_point_estimate']
    return result

def predict_joint_trajectory_observations(data,parameters,*,maxiter=900,tolerance=1.e-8,
        progress=False,prediction_mask=None,streaming=None):
    """One pass through complete peer groups; no treatment-arm identifiers."""
    run=np.asarray(data['run_index']);n=len(run);g=len(data['run_names'])
    eligible=np.ones(n,bool) if prediction_mask is None else np.asarray(prediction_mask,bool)
    rows=np.flatnonzero(np.isin(run,np.unique(run[eligible])))
    device=_device();start=time.perf_counter()
    result={'trace_id':data['trace_id'],'run_names':data['run_names'],'run_index':run,
            'graph':make_source_graph(data,'paired_individual_sources'),'context_summary':[]}
    with threadpool_limits(limits=1,user_api='blas'):
        for current in _tiles(run[rows],384):
            block=rows[current]
            part=_block(data,block,parameters,device)
            for key,value in part.items():
                if key not in result:result[key]=np.full((n,)+value.shape[1:],np.nan)
                result[key][block]=value
    means=np.full(g,np.nan);coherence=np.full((g,2),np.nan)
    for code in np.unique(run[rows]):
        at=rows[run[rows]==code]
        means[code]=np.mean(result['estimate'][at])
        probability=float(np.mean(result['foreground_rhythmicity_prob'][at]))
        coherence[code]=[1.-probability,probability]
        result['context_summary'].append(dict(run=str(data['run_names'][code]),n_record=len(at),
            common_chart=float(1.-_charts(parameters)[0]) if len(at)>1 else 0.,
            foreground_rhythmic_probability=probability))
    for name in ('foreground','background'):
        moment=result.pop('_'+name+'_initial')
        mean=np.full((g,4),np.nan);cov=np.full((g,4,4),np.nan)
        for code in np.unique(run[rows]):
            x=moment[rows[run[rows]==code]]
            mean[code]=x.mean(axis=0);x=x-mean[code]
            cov[code]=x.T@x/len(x)
        result[name+'_group_initial_mean']=mean
        result[name+'_group_initial_covariance']=cov
    result['foreground_coherence_posterior']=coherence
    result['group_mean']=means;result['deviation']=result['estimate']-means[run]
    if progress:print('SOURCE_QUOTIENT_PREDICT',len(rows),len(np.unique(run[rows])),
                      time.perf_counter()-start,device,flush=True)
    return result
