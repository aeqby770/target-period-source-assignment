"""Joint physical trajectories, reference teachers and source-partition learning.

The private continuous-time correlation process has unit stationary source
variance. A shared, gated initial mean is propagated only from t=0; subsequent
innovations remain private. Each physical No has one generative observation
factor, augmented by its legal source-resolved views during calibration.
"""
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from numba import njit,prange
from scipy.special import logsumexp,expit
from scipy.linalg import cho_factor,cho_solve
from scipy.optimize import minimize
from scipy.stats import t as student_t
from respi_source_graph import (GRAPH_SCHEMA,_weights,_period_mass,_probability,
    prepare_source_graph_observations,source_state_layout,directed_period_states,
    directed_observation_statistics,directed_role_features,directed_supervision,
    directed_scale_loglik,make_source_graph)

JOINT_TRAJECTORY_GENERATION="joint_multiview_partition_initial_parent_v8"
REFERENCE_TRAJECTORY_GENERATION="record_local_coherent_NIG_joint_source_clock"
INITIAL_GATE=np.asarray([[0.,0.],[1.,0.],[0.,1.],[1.,1.]])
INITIAL_MASK=np.repeat(INITIAL_GATE,4,axis=1)


def population_student_period_prior(period,reference,qualified,source,unit,
        wave_rows=None,wave_mass=None):
    """Independent-unit predictive t law; wave-only information stays a density."""
    point=np.asarray(reference,float);good=np.asarray(qualified,bool)&np.isfinite(point)
    available=good.copy();n=len(point);p=len(period)
    mass=np.full((n,p),1./p)
    if wave_rows is not None:
        rr=np.asarray(wave_rows,int);mass[rr]=wave_mass;available[rr]=True
    if good.any():mass[good]=_period_mass(period,point[good])
    rows=np.flatnonzero(available)
    if not len(rows):
        return np.full(p,1./p),{"reference_rows":0,"distribution":"uniform; no legal source reference"}
    weights=_weights(np.asarray(source)[rows].astype(str),np.asarray(unit)[rows].astype(str))
    first=mass[rows]@period;second=mass[rows]@(np.asarray(period)**2)
    scalar=good[rows];first[scalar]=point[rows][scalar];second[scalar]=point[rows][scalar]**2
    mean=float(weights@first);raw_variance=float(weights@second-mean*mean)
    _,ui=np.unique(np.asarray(unit)[rows].astype(str),return_inverse=True)
    unit_weight=np.bincount(ui,weights=weights)
    effective_units=float(1./np.sum(unit_weight*unit_weight))
    degrees=max(effective_units-1.,1.)
    quantization=float(np.mean(np.diff(period)**2)/12.)
    variance=(raw_variance+quantization)*effective_units/max(effective_units-1.,1.)
    scale=float(np.sqrt(variance*(1.+1./effective_units)))
    logmass=student_t.logpdf(period,df=degrees,loc=mean,scale=scale)
    prior=_probability(logmass)
    return prior,{"reference_rows":len(rows),"qualified_scalar_rows":int(good.sum()),
        "wave_density_rows":int(np.sum(available&~good)),
        "physical_sources":len(np.unique(np.column_stack([np.asarray(unit)[rows],np.asarray(source)[rows]]),axis=0)),
        "independent_units":len(unit_weight),"effective_units":effective_units,"nu_pop":degrees,
        "location":mean,"predictive_scale":scale,"distribution":"location-scale Student-t; no uniform tail clipping"}


def joint_state_prior(states,period,parameters):
    f=states["foreground_index"];b=states["background_index"]
    fm=states["foreground_mode"];bm=states["background_mode"]
    prior=-np.log(3.)-(fm==2)*0.
    prior=prior+(fm==2)*np.log(parameters["foreground_period_prior"])[np.maximum(f,0)]
    if bool(parameters.get("directed_background_enabled",True)):
        prior=prior-np.log(3.)+(bm==2)*np.log(parameters["background_period_prior"])[np.maximum(b,0)]
    return prior


def joint_observation_statistics_subset(statistics,rows):
    """Preserve globally formed LOO observations while selecting exact record RHS."""
    current=dict(statistics);rows=np.asarray(rows,int)
    for name in ("trace_id","run_index","source_raw_basis","source_residual_basis","source_common_mask",
            "source_covariance","source_nuisance_coefficient","source_quality","source_rhs_h1",
            "source_rhs_h2","source_geometry_index","source_tau","source_count","source_dof",
            "source_coverage","source_available"):
        current[name]=np.asarray(statistics[name])[rows]
    return current


def joint_role_normalization_streamed(data,parameters,states,rows,weights,aux_rows,*,chunk_rows=512,
        statistics=None):
    """The same global weighted center/variance; all records and source states retained."""
    from respi_source_graph import _directed_data_subset
    if statistics is None:statistics=directed_observation_statistics(data)
    rows=np.asarray(rows,int);weights=np.asarray(weights,float);center=None;names=None
    for start in range(0,len(rows),int(chunk_rows)):
        at=np.arange(start,min(start+int(chunk_rows),len(rows)));selected=rows[at]
        current=_directed_data_subset(data,selected)
        x,phase,gate,names=joint_role_features(current,parameters,states,
            statistics=joint_observation_statistics_subset(statistics,selected))
        mode=np.asarray([names.index(k) for k in
            ("FG_aperiodic","FG_periodic","BG_aperiodic","BG_periodic","both_contributing")])
        aux=np.flatnonzero(np.isin(selected,aux_rows))
        x[aux[:,None,None],np.arange(x.shape[1])[None,:,None],mode[None,None,:]]=0.
        if center is None:center=np.zeros(x.shape[2])
        center+=np.einsum("n,nsd->d",weights[at],x,optimize=True)/x.shape[1]
        del x,phase,gate,current
    variance=np.zeros_like(center)
    for start in range(0,len(rows),int(chunk_rows)):
        at=np.arange(start,min(start+int(chunk_rows),len(rows)));selected=rows[at]
        current=_directed_data_subset(data,selected)
        x,phase,gate,_=joint_role_features(current,parameters,states,
            statistics=joint_observation_statistics_subset(statistics,selected))
        aux=np.flatnonzero(np.isin(selected,aux_rows))
        x[aux[:,None,None],np.arange(x.shape[1])[None,:,None],mode[None,None,:]]=0.
        variance+=np.einsum("n,nsd->d",weights[at],(x-center)**2,optimize=True)/x.shape[1]
        del x,phase,gate,current
    scale=np.sqrt(variance);scale=np.where(scale>np.finfo(float).eps,scale,1.)
    return center,scale,names

def joint_role_features(data,parameters,states,*,statistics=None):
    features,phase,gate,names=directed_role_features(data,parameters,states,statistics=statistics)
    keep=np.asarray(["legal_reference_period_support" not in name for name in names])
    return features[:,:,keep],phase,gate,[name for name,k in zip(names,keep) if k]


def joint_role_energy(features,phase,gate,parameters):
    from scipy.special import i0e
    x=(features-parameters["directed_feature_center"])/parameters["directed_feature_scale"]
    beta=parameters["directed_field_coefficient"];pc=parameters["directed_phase_coefficient"]
    lg=np.einsum("nsck,ck->nsc",gate,parameters["directed_phase_gate"],optimize=True)
    concentration=np.linalg.norm(pc,axis=1)[None,None]*np.linalg.norm(phase,axis=3)
    energy=np.einsum("nsck,ck->nsc",phase,pc,optimize=True)-np.log(i0e(concentration))-concentration
    mixture=np.logaddexp(-np.logaddexp(0.,lg),-np.logaddexp(0.,-lg)+energy).sum(axis=2)
    return np.einsum("nsd,d->ns",x,beta,optimize=True)+mixture



def joint_quadratic_basis(layout):
    """Per physical channel, P2 orthogonal to its actual diffuse [1,t] design."""
    cached=layout.get("joint_quadratic_basis")
    if cached is not None:return cached
    t=np.asarray(layout["time"],float)[layout["observed"]]
    basis=np.zeros((len(t),len(layout["views"])))
    for view in range(len(layout["views"])):
        at=np.flatnonzero(layout["obs_view"]==view);u=t[at]
        coordinate=(2.*u-u.min()-u.max())/np.ptp(u)
        raw=.5*(3.*coordinate*coordinate-1.)
        x=np.asarray(layout["trend"])[at,2*view:2*view+2]
        residual=raw-x@np.linalg.solve(x.T@x,x.T@raw)
        basis[at,view]=residual/np.sqrt(np.mean(residual*residual))
    layout["joint_quadratic_basis"]=np.ascontiguousarray(basis)
    return layout["joint_quadratic_basis"]


def joint_period_quantiles(period,mass,levels):
    """One bounded piecewise-uniform CDF for point and interval readouts."""
    period=np.asarray(period,float);mass=np.asarray(mass,float);levels=np.asarray(levels,float)
    edges=np.r_[period[0],.5*(period[:-1]+period[1:]),period[-1]]
    cumulative=np.cumsum(mass,axis=1)
    at=np.sum(cumulative[:,:,None]<levels[None,None],axis=1).clip(0,len(period)-1)
    row=np.arange(len(mass))[:,None];before=(cumulative-mass)[row,at]
    return edges[at]+(edges[at+1]-edges[at])*(levels[None]-before)/mass[row,at]


def joint_record_layout(data,row,foreground=None,background=None):
    raw=[np.asarray(data["signal"][row]),foreground,background]
    masks=[np.asarray(data["mask"][row],bool)]
    masks.extend([np.zeros(len(data["time"]),bool) if y is None else np.isfinite(y)
                  for y in raw[1:]])
    tau=float(data["tau_selected"][row])
    layout=source_state_layout(data["time"],masks,tau)
    values=np.zeros((3,len(data["time"])))
    for v,y in enumerate(raw):
        if y is not None:values[v]=np.where(np.isfinite(y),y,0.)
    actual=layout["views"][layout["obs_view"]]
    observed=values[actual,layout["observed"]]/float(data["signal_scale"] if "signal_scale" in data else 1.)
    key=(tuple(mask.tobytes() for mask in masks),tuple(layout["tau"]),tuple(layout["views"]))
    return layout,np.ascontiguousarray(observed),key


@njit(cache=True)
def _joint_source_transition(delta,period_pair,modes,rates,higher):
    f=np.zeros((8,8));q=np.zeros(8)
    for ss in range(2):
        shape=np.asarray([1.-higher[ss],1.-higher[ss],higher[ss],higher[ss]])
        decay=np.exp(-rates[ss]*delta)
        for j in range(2):
            angle=2.*np.pi*(j+1)*delta/period_pair[ss] if modes[ss]==2 else 0.
            co=decay*np.cos(angle);si=decay*np.sin(angle);a=4*ss+2*j
            f[a,a]=co;f[a,a+1]=si;f[a+1,a]=-si;f[a+1,a+1]=co
            q[a]=shape[2*j]*(-np.expm1(-2.*rates[ss]*delta));q[a+1]=q[a]
    return f,q


@njit(cache=True)
def _joint_path_statistics(times,obs_time,obs_view,views,values,trend,tau,
        period_pair,modes,coherence,aperiodic,damping,higher,snr,ref_projection,ref_noise,group_scale,quadratic,quad_variance,cycle_coherence):
    """Shared-source multi-view innovations, all No/trend/initial-mean RHS."""
    n=len(values);nv=len(views);nd=2*nv;nq=quadratic.shape[1];d=8+nv+nq;width=n+nd+8
    shape=np.asarray([1.-higher[0],1.-higher[0],higher[0],higher[0],
                      1.-higher[1],1.-higher[1],higher[1],higher[1]])
    p=np.zeros((d,d));p[:8,:8]=np.diag(shape)
    for v in range(nv):
        p[8+v,8+v]=1.
        if nq>0:p[8+nv+v,8+nv+v]=1.
    x=np.zeros((d,width));gram=np.zeros((nd+8,nd+8))
    cross=np.zeros((n,nd+8));energy=np.zeros(n);logdet=0.;position=0
    periodic_rate=coherence/period_pair if cycle_coherence else coherence
    rates=np.asarray([periodic_rate[0] if modes[0]==2 else aperiodic[0],
                      periodic_rate[1] if modes[1]==2 else aperiodic[1]])
    for k in range(len(times)):
        if k>0:
            delta=times[k]-times[k-1];fs,qs=_joint_source_transition(delta,period_pair,modes,rates,higher)
            f=np.eye(d);q=np.zeros(d);f[:8,:8]=fs;q[:8]=qs
            for v in range(nv):
                alpha=0. if tau[v]<=0. else np.exp(-delta/tau[v])
                f[8+v,8+v]=alpha;q[8+v]=1.-alpha*alpha
            p=f@p@f.T+np.diag(q);p=.5*(p+p.T);x=f@x
        while position<len(obs_time) and obs_time[position]==k:
            v=obs_view[position];actual=views[v];h=np.zeros(d);base=np.zeros(8)
            weight=np.zeros((2,4));noise=1.
            if actual==0:
                gain=np.sqrt(snr)
                weight[0,0]=gain[0];weight[0,2]=gain[0]
                weight[1,0]=gain[1];weight[1,2]=gain[1]
            elif actual==1:weight[0]=ref_projection[0];noise=ref_noise[0]
            else:weight[1]=ref_projection[1];noise=ref_noise[1]
            for ss in range(2):
                envelope=np.exp(-damping[ss]*times[k]) if modes[ss]>0 else 0.
                h[4*ss:4*ss+4]=weight[ss]*envelope
                for j in range(2):
                    angle=2.*np.pi*(j+1)*times[k]/period_pair[ss] if modes[ss]==2 else 0.
                    scale=envelope*np.exp(-rates[ss]*times[k])*np.sqrt(shape[4*ss+2*j])*group_scale
                    cosine=weight[ss,2*j];sine=weight[ss,2*j+1]
                    base[4*ss+2*j]=scale*(cosine*np.cos(angle)-sine*np.sin(angle))
                    base[4*ss+2*j+1]=scale*(cosine*np.sin(angle)+sine*np.cos(angle))
            h[8+v]=np.sqrt(noise)
            if nq>0:h[8+nv+v]=np.sqrt(noise*quad_variance)*quadratic[position,v]
            raw=np.empty(width);raw[:n]=values[:,position];raw[n:n+nd]=trend[position];raw[n+nd:]=base
            ph=p@h;variance=h@ph;innovation=raw-h@x
            x+=np.outer(ph/variance,innovation);p-=np.outer(ph,ph)/variance;p=.5*(p+p.T)
            zy=innovation[:n]/np.sqrt(variance);zd=innovation[n:]/np.sqrt(variance)
            gram+=np.outer(zd,zd);cross+=np.outer(zy,zd);energy+=zy*zy
            logdet+=np.log(variance);position+=1
    gd=gram[:nd,:nd];inverse=np.linalg.inv(gd);cx=gram[:nd,nd:]
    beta=cross[:,:nd]@inverse
    quadratic=energy-np.sum(beta*cross[:,:nd],axis=1)
    linear=cross[:,nd:]-beta@cx
    precision=gram[nd:,nd:]-cx.T@inverse@cx
    return quadratic,logdet+np.linalg.slogdet(gd)[1],linear,.5*(precision+precision.T)


@njit(cache=True,parallel=True)
def _joint_grid_statistics(times,obs_time,obs_view,views,values,trend,tau,
        period,fi,bi,fm,bm,coherence,aperiodic,damping,higher,snr,ref_projection,ref_noise,group_scale,quadratic_basis,quad_variance,cycle_coherence):
    n=len(values);s=len(fi);r=len(snr)
    quadratic=np.empty((n,s,r));linear=np.empty((n,s,r,8))
    determinant=np.empty((s,r));precision=np.empty((s,r,8,8))
    for path in prange(s*r):
        j=path//r;k=path%r;per=np.asarray([period[max(0,fi[j])],period[max(0,bi[j])]])
        modes=np.asarray([fm[j],bm[j]])
        q,ld,b,g=_joint_path_statistics(times,obs_time,obs_view,views,values,trend,tau,
            per,modes,coherence,aperiodic,damping,higher,snr[k],ref_projection,ref_noise,group_scale,
            quadratic_basis,quad_variance,cycle_coherence)
        determinant[j,k]=ld;precision[j,k]=g
        for i in range(n):
            quadratic[i,j,k]=q[i];linear[i,j,k]=b[i]
    return quadratic,determinant,linear,precision


def joint_layout_statistics(layout,values,parameters,states):
    quadratic=joint_quadratic_basis(layout)
    enabled=bool(parameters.get("joint_cycle_coherence",False))
    if not enabled:quadratic=quadratic[:,:0]
    variance=1./float(parameters["joint_quadratic_precision"]) if enabled else 0.
    return _joint_grid_statistics(layout["union_time"],layout["obs_time"],layout["obs_view"],
        layout["views"],np.ascontiguousarray(values),layout["trend"],layout["tau"],
        np.asarray(parameters["period"]),states["foreground_index"],states["background_index"],
        states["foreground_mode"],states["background_mode"],parameters["directed_coherence_rate"],
        parameters["directed_aperiodic_rate"],parameters["directed_damping_rate"],parameters["directed_h2"],
        parameters["directed_regime_snr"],joint_reference_projection(parameters),
        parameters["joint_reference_noise"],float(np.sqrt(parameters["directed_scale_variance"])),
        quadratic,variance,enabled)


def expected_group_residual(quadratic,linear,precision,mean,covariance):
    gated_mean=INITIAL_MASK*np.asarray(mean)[None]
    second=(np.asarray(covariance)+np.outer(mean,mean))[None]*INITIAL_MASK[:,:,None]*INITIAL_MASK[:,None,:]
    result=(quadratic[:,:,:,None]-2.*np.einsum("nsrd,cd->nsrc",linear,gated_mean,optimize=True)+
        np.einsum("srab,cab->src",precision,second,optimize=True)[None])
    return np.maximum(result,0.)


def initial_gate_log_prior(parameters):
    probability=np.asarray(parameters.get("joint_initial_gate_probability",[.5,.5]))
    return np.sum(INITIAL_GATE*np.log(probability)[None]+(1.-INITIAL_GATE)*np.log1p(-probability)[None],axis=1)


def joint_component_loglik(statistics,mean,covariance,parameters,df):
    q,ld,b,g=statistics
    residual=expected_group_residual(q,b,g,mean,covariance)
    return directed_scale_loglik(residual,ld[None,:,:,None],float(df),
        parameters["directed_scale_df"],parameters["directed_scale_variance"]),residual


def joint_parent_update(batches,posteriors,mean,covariance,parameters,temperature=1.):
    precision=np.eye(8);linear=np.zeros(8)
    for batch,probability in zip(batches,posteriors):
        q,ld,b,g=batch["statistics"]
        residual=expected_group_residual(q,b,g,mean,covariance)
        weight=probability*float(temperature)*(parameters["directed_scale_df"]+batch["df"])/(
            parameters["directed_scale_df"]*parameters["directed_scale_variance"]+residual)
        summed=weight.sum(axis=0)
        for c in range(4):
            mask=INITIAL_MASK[c]
            precision+=np.einsum("sr,srab->ab",summed[:,:,c],g,optimize=True)*np.outer(mask,mask)
            linear+=np.einsum("nsr,nsrd->d",weight[:,:,:,c],b,optimize=True)*mask
    covariance=np.linalg.inv(precision);mean=covariance@linear
    return mean,.5*(covariance+covariance.T)


def no_group_posterior(batches,role_scores,states,parameters,maxiter=8,tolerance=1e-6):
    """No-only initial-state Gaussian; references are never arguments here."""
    prior=(joint_state_prior(states,parameters["period"],parameters)[:,None,None]+
        np.log(parameters["regime_probability"])[None,:,None]+initial_gate_log_prior(parameters)[None,None])
    mean=np.zeros(8);covariance=np.zeros((8,8));history=[];probabilities=[]
    # A zero-variance mean bootstrap avoids a symmetric zero-mean gate trap.
    for outer in range(int(maxiter)+1):
        probabilities=[];normalizer=0.
        for batch,role in zip(batches,role_scores):
            ll,_=joint_component_loglik(batch["statistics"],mean,covariance,parameters,batch["df"])
            logits=parameters["directed_temperature"]*ll+prior[None]+role[:,:,None,None]
            logz=logsumexp(logits,axis=(1,2,3));normalizer+=float(logz.sum())
            probabilities.append(np.exp(logits-logz[:,None,None,None]))
        new_mean,new_covariance=joint_parent_update(batches,probabilities,mean,covariance,parameters,
            temperature=parameters["directed_temperature"])
        change=float(np.max(abs(new_mean-mean)))
        history.append({"iteration":outer,"conditional_log_normalizer":normalizer,"mean_change":change})
        mean=new_mean;covariance=new_covariance
        if outer>0 and change<tolerance:break
    # Read the posterior at the saved parent, not the previous coordinate.
    probabilities=[];logits_list=[]
    for batch,role in zip(batches,role_scores):
        ll,_=joint_component_loglik(batch["statistics"],mean,covariance,parameters,batch["df"])
        logits=parameters["directed_temperature"]*ll+prior[None]+role[:,:,None,None]
        probabilities.append(np.exp(logits-logsumexp(logits,axis=(1,2,3),keepdims=True)))
        logits_list.append(logits)
    return {"mean":mean,"covariance":covariance,"posterior":probabilities,
        "logits":logits_list,"history":history,"bootstrap":"No-only Gaussian initial-mean information update"}


def joint_dynamic_vector(parameters):
    span=float(parameters["joint_time_span"])
    gates=np.asarray(parameters.get("joint_initial_gate_probability",[.5,.5]))
    regime=np.log(parameters["regime_probability"]);regime-=regime.mean()
    if parameters.get("joint_positive_dynamics",False):
        value=np.r_[.5*np.log(parameters["directed_regime_snr"]).ravel(),
            np.log(parameters["directed_coherence_rate"]*(1. if parameters.get("joint_cycle_coherence",False) else span)),
            np.log(parameters["directed_damping_rate"]*span),
            np.arcsin(np.sqrt(parameters["directed_h2"])),
            np.log(parameters["directed_aperiodic_rate"]*span),
            np.log([parameters["directed_scale_df"],parameters["directed_scale_variance"]]),
            parameters["joint_reference_projection"].ravel(),np.log(parameters["joint_reference_noise"]),
            regime,np.log(gates)-np.log1p(-gates)]
        if parameters.get("joint_cycle_coherence",False):
            value=np.r_[value,np.log(parameters["joint_quadratic_precision"])]
        if parameters.get("joint_local_source_coefficients",False):
            value=np.r_[value,parameters["joint_local_source_log_kappa"]]
        return value
    return np.r_[np.sqrt(parameters["directed_regime_snr"]).ravel(),
        parameters["directed_coherence_rate"]*span,parameters["directed_damping_rate"]*span,
        np.arcsin(np.sqrt(parameters["directed_h2"])),parameters["directed_aperiodic_rate"]*span,
        np.log([parameters["directed_scale_df"],parameters["directed_scale_variance"]]),
        parameters["joint_reference_gain"],np.log(parameters["joint_reference_noise"]),
        regime,np.log(gates)-np.log1p(-gates)]


def joint_dynamic_size(parameters):
    size=38 if parameters.get("joint_cycle_coherence",False) else 37 if parameters.get("joint_positive_dynamics",False) else 31
    return size+2 if parameters.get("joint_local_source_coefficients",False) else size


def joint_dynamic_locations(parameters):
    return (30,35) if parameters.get("joint_positive_dynamics",False) else (24,29)


def joint_reference_projection(parameters):
    if "joint_reference_projection" in parameters:return np.asarray(parameters["joint_reference_projection"],float)
    gain=np.asarray(parameters["joint_reference_gain"],float)
    return np.column_stack([gain,np.zeros(2),gain,np.zeros(2)])


def unpack_joint_dynamic(vector,parameters):
    value=np.asarray(vector,float);span=float(parameters["joint_time_span"]);out=dict(parameters)
    if parameters.get("joint_positive_dynamics",False):
        out.update(directed_regime_snr=np.exp(2.*value[:10]).reshape(5,2),
            directed_coherence_rate=np.exp(value[10:12])/(1. if parameters.get("joint_cycle_coherence",False) else span),directed_damping_rate=np.exp(value[12:14])/span,
            directed_h2=np.sin(value[14:16])**2,directed_aperiodic_rate=np.exp(value[16:18])/span,
            directed_scale_df=float(np.exp(value[18])),directed_scale_variance=float(np.exp(value[19])),
            joint_reference_projection=value[20:28].reshape(2,4).copy(),joint_reference_noise=np.exp(value[28:30]),
            regime_probability=_probability(value[30:35]),joint_initial_gate_probability=expit(value[35:37]))
        if parameters.get("joint_cycle_coherence",False):
            out["joint_quadratic_precision"]=float(np.exp(value[37]))
        if parameters.get("joint_local_source_coefficients",False):
            start=joint_dynamic_size(parameters)-2
            out["joint_local_source_log_kappa"]=value[start:start+2].copy()
        return out
    out.update(directed_regime_snr=value[:10].reshape(5,2)**2,directed_coherence_rate=value[10:12]/span,
        directed_damping_rate=value[12:14]/span,directed_h2=np.sin(value[14:16])**2,
        directed_aperiodic_rate=value[16:18]/span,directed_scale_df=float(np.exp(value[18])),
        directed_scale_variance=float(np.exp(value[19])),joint_reference_gain=value[20:22],
        joint_reference_noise=np.exp(value[22:24]),regime_probability=_probability(value[24:29]),
        joint_initial_gate_probability=expit(value[29:31]))
    return out


def joint_dynamic_bounds(parameters=None):
    if parameters is not None and parameters.get("joint_positive_dynamics",False):
        bounds=[(-20.,20.)]*14+[(0.,.5*np.pi)]*2+[(-20.,20.)]*2+[
            (-8.,12.),(-30.,30.)]+[(None,None)]*8+[(-30.,30.)]*2+[(None,None)]*5+[(-20.,20.)]*2
        return bounds+([(-20.,20.)] if parameters.get("joint_cycle_coherence",False) else [])+([(-20.,20.)]*2 if parameters.get("joint_local_source_coefficients",False) else [])
    return [(0.,None)]*14+[(0.,.5*np.pi)]*2+[(0.,None)]*2+[
        (-8.,12.),(-30.,30.)]+[(0.,None)]*2+[(-30.,30.)]*2+[(None,None)]*5+[(-20.,20.)]*2

def torch_joint_loglik(dynamic,parameters,layout,values,period_pair,modes,regime_index,
        initial_gate,group_mean,group_covariance,return_geometry=False):
    """Differentiable SAME multi-view source covariance and diffuse-trend factor."""
    import torch
    dtype=torch.float64;device=dynamic.device
    t=torch.as_tensor(layout["time"][layout["observed"]],dtype=dtype,device=device)
    actual=torch.as_tensor(layout["views"][layout["obs_view"]],dtype=torch.long,device=device)
    tau=torch.as_tensor(layout["tau"][layout["obs_view"]],dtype=dtype,device=device)
    trend=torch.as_tensor(layout["trend"],dtype=dtype,device=device)
    y=torch.as_tensor(values,dtype=dtype,device=device)
    period=torch.as_tensor(period_pair,dtype=dtype,device=device)
    mode=torch.as_tensor(modes,dtype=torch.long,device=device)
    ri=torch.as_tensor(regime_index,dtype=torch.long,device=device)
    gate=torch.as_tensor(initial_gate,dtype=dtype,device=device)
    mean=torch.as_tensor(group_mean,dtype=dtype,device=device)
    covariance=torch.as_tensor(group_covariance,dtype=dtype,device=device)
    count=len(period);length=len(t);nd=trend.shape[1]
    # Initial-parent gates and record values change RHS, not the covariance.
    key=np.column_stack([np.asarray(period_pair),np.asarray(modes),np.asarray(regime_index)])
    _,unique_rows,inverse_rows=np.unique(key,axis=0,return_index=True,return_inverse=True)
    unique=torch.as_tensor(unique_rows,dtype=torch.long,device=device)
    inverse=torch.as_tensor(inverse_rows,dtype=torch.long,device=device)
    if y.ndim==1:y=y[None].expand(count,-1)
    if mean.ndim==1:mean=mean[None].expand(count,-1)
    if covariance.ndim==2:covariance=covariance[None].expand(count,-1,-1)
    delta=t[:,None]-t[None,:];absolute=abs(delta)
    same=actual[:,None]==actual[None,:]
    positive=tau>0.;safe_tau=torch.where(positive,tau,torch.ones_like(tau))
    noise_correlation=torch.where(positive[:,None],torch.exp(-absolute/safe_tau[:,None]),
                                  torch.eye(length,dtype=dtype,device=device))*same
    span=float(parameters["joint_time_span"]);positive=parameters.get("joint_positive_dynamics",False)
    if positive:
        amplitude=torch.exp(dynamic[:10]).reshape(5,2)[ri]
        coherence=torch.exp(dynamic[10:12])/(1. if parameters.get("joint_cycle_coherence",False) else span);damping=torch.exp(dynamic[12:14])/span
        aperiodic=torch.exp(dynamic[16:18])/span;reference=dynamic[20:28].reshape(2,4)
        reference_noise=torch.exp(dynamic[28:30])
    else:
        amplitude=dynamic[:10].reshape(5,2)[ri]
        coherence=dynamic[10:12]/span;damping=dynamic[12:14]/span;aperiodic=dynamic[16:18]/span
        reference=torch.stack([torch.stack([dynamic[20],dynamic[20]*0.,dynamic[20],dynamic[20]*0.]),
            torch.stack([dynamic[21],dynamic[21]*0.,dynamic[21],dynamic[21]*0.])])
        reference_noise=torch.exp(dynamic[22:24])
    noise_variance=torch.cat([torch.ones(1,dtype=dtype,device=device),reference_noise])[actual]
    matrix=(noise_variance[:,None]*noise_correlation)[None].expand(len(unique_rows),-1,-1).clone()
    if parameters.get("joint_cycle_coherence",False):
        basis=torch.as_tensor(joint_quadratic_basis(layout),dtype=dtype,device=device)
        noise_by_view=torch.cat([torch.ones(1,dtype=dtype,device=device),reference_noise])[
            torch.as_tensor(layout["views"],dtype=torch.long,device=device)]
        matrix=matrix+torch.exp(-dynamic[37])*(basis*noise_by_view[None])@basis.T
    angle_h=dynamic[14:16];higher=torch.sin(angle_h)**2;scale=torch.exp(dynamic[19])
    designs=[]
    for ss in range(2):
        periodic=mode[:,ss]==2;present=(mode[:,ss]>0).to(dtype)
        coherent=coherence[ss]/period[:,ss] if parameters.get("joint_cycle_coherence",False) else coherence[ss]
        rate=torch.where(periodic,coherent,aperiodic[ss])
        omega=torch.where(periodic,2.*np.pi/period[:,ss],torch.zeros(count,dtype=dtype,device=device))
        zero=torch.zeros_like(amplitude[:,ss])
        no_weight=torch.stack([amplitude[:,ss],zero,amplitude[:,ss],zero],dim=1)
        weight=torch.where((actual[None,:,None]==0),no_weight[:,None,:],
            torch.where(actual[None,:,None]==ss+1,reference[ss][None,None,:],
                        torch.zeros((),dtype=dtype,device=device)))
        envelope=present[:,None]*torch.exp(-damping[ss]*t)[None]
        weight=weight*envelope[:,:,None]
        initial=torch.exp(-rate[:,None]*t[None])*torch.sqrt(scale)*gate[:,ss,None]
        source_design=[]
        for harmonic in range(2):
            phase=(harmonic+1)*omega[:,None]*t[None]
            angle=(harmonic+1)*omega[unique,None,None]*delta[None]
            cosine=weight[:,:,2*harmonic];sine=weight[:,:,2*harmonic+1]
            cov_cosine=cosine[unique];cov_sine=sine[unique]
            q=(1.-higher[ss]) if harmonic==0 else higher[ss]
            matrix=matrix+q*torch.exp(-rate[unique,None,None]*absolute[None])*(
                torch.cos(angle)*(cov_cosine[:,:,None]*cov_cosine[:,None,:]+cov_sine[:,:,None]*cov_sine[:,None,:])+
                torch.sin(angle)*(cov_cosine[:,:,None]*cov_sine[:,None,:]-cov_sine[:,:,None]*cov_cosine[:,None,:]))
            root=torch.cos(angle_h[ss]) if harmonic==0 else torch.sin(angle_h[ss])
            source_design.extend([initial*root*(cosine*torch.cos(phase)-sine*torch.sin(phase)),
                initial*root*(cosine*torch.sin(phase)+sine*torch.cos(phase))])
        designs.append(torch.stack(source_design,dim=2))
    design=torch.cat(designs,dim=2)
    residual=y-torch.einsum("btd,bd->bt",design,mean)
    xx=trend[None].expand(count,-1,-1)
    rhs=torch.cat([residual[:,:,None],xx,design],dim=2)
    unique_chol=torch.linalg.cholesky(matrix)
    chol=unique_chol[inverse]
    inverse_rhs=torch.cholesky_solve(rhs,chol)
    ir=inverse_rhs[:,:,0];ix=inverse_rhs[:,:,1:1+nd];ib=inverse_rhs[:,:,1+nd:]
    gram=torch.einsum("ti,btj->bij",trend,ix);chol_gram=torch.linalg.cholesky(gram)
    xr=torch.einsum("ti,bt->bi",trend,ir);xb=torch.einsum("ti,btj->bij",trend,ib)
    inv_xr=torch.cholesky_solve(xr[:,:,None],chol_gram)[:,:,0]
    inv_xb=torch.cholesky_solve(xb,chol_gram)
    quadratic=torch.sum(residual*ir,dim=1)-torch.sum(xr*inv_xr,dim=1)
    precision=torch.einsum("bti,btj->bij",design,ib)-torch.einsum("bki,bkj->bij",xb,inv_xb)
    quadratic=quadratic+torch.einsum("bij,bji->b",precision,covariance)
    quadratic=quadratic.clamp_min(0.)
    logdet=2.*torch.log(torch.diagonal(chol,dim1=-2,dim2=-1)).sum(dim=1)
    logdet+=2.*torch.log(torch.diagonal(chol_gram,dim1=-2,dim2=-1)).sum(dim=1)
    nu=torch.exp(dynamic[18]);df=float(length-nd)
    loglik=(-.5*logdet+torch.lgamma(.5*(nu+df))-torch.lgamma(.5*nu)+.5*nu*torch.log(nu*scale)-
            .5*(nu+df)*torch.log(nu*scale+quadratic)-.5*df*np.log(np.pi))
    if return_geometry:
        return {"loglik":loglik,"quadratic":quadratic,"logdet":logdet,"chol":chol,
            "inverse_x":ix,"chol_gram":chol_gram,"design":design,"residual":residual,
            "trend":trend,"mean":mean,"covariance":covariance,"time":t,"actual_view":actual,
            "higher":higher,"coherence":coherence,"aperiodic":aperiodic,"damping":damping,
            "amplitude":amplitude,"reference_projection":reference,"scale":scale,"df":df,
            "unique_rows":unique,"inverse_rows":inverse,"unique_chol":unique_chol,
            "unique_chol_gram":chol_gram[unique],"unique_inverse_x":ix[unique]}
    return loglik,quadratic,logdet


def torch_joint_role_energy(role,features,phase,gate,center,scale):
    import torch
    dtype=torch.float64;d=features.shape[-1]
    x=(torch.as_tensor(features,dtype=dtype)-torch.as_tensor(center,dtype=dtype))/torch.as_tensor(scale,dtype=dtype)
    ph=torch.as_tensor(phase,dtype=dtype);gc=torch.as_tensor(gate,dtype=dtype)
    pc=role[d:d+4].reshape(2,2);pg=role[d+4:d+10].reshape(2,3)
    lg=torch.einsum("bck,ck->bc",gc,pg)
    concentration=torch.linalg.vector_norm(pc,dim=1)[None]*torch.linalg.vector_norm(ph,dim=2)
    energy=torch.einsum("bck,ck->bc",ph,pc)-torch.log(torch.special.i0e(concentration))-concentration
    phase_energy=torch.logaddexp(torch.nn.functional.logsigmoid(-lg),
                                torch.nn.functional.logsigmoid(lg)+energy).sum(dim=1)
    return x@role[:d]+phase_energy,torch.exp(role[-1])


def build_joint_no_batches(data,parameters,states,rows=None):
    selected=np.arange(len(data["trace_id"])) if rows is None else np.asarray(rows,int)
    batches=[]
    for source in data["layouts"]:
        rr=source["record_index"][np.isin(source["record_index"],selected)]
        if not len(rr):continue
        layout=source_state_layout(data["time"],[source["mask"]],source["tau"])
        values=np.ascontiguousarray(data["signal"][rr][:,layout["observed"]]/parameters["signal_scale"])
        statistics=joint_layout_statistics(layout,values,parameters,states)
        batches.append({"record_index":rr,"layout":layout,"values":values,"statistics":statistics,
            "df":layout["n_observed"]-layout["n_trend"]})
    return batches


def infer_joint_no_contexts(data,parameters,states,batches,features,phase,gate,maxiter=8):
    n=len(data["trace_id"]);s=len(states["foreground_index"]);r=len(parameters["regime_probability"])
    roles=joint_role_energy(features,phase,gate,parameters)
    if parameters.get('joint_local_source_coefficients',False):
        import torch
        from respi_local_source_gpu import fixed_local_source_scores
        cuda_batches=[dict(batch,statistics=tuple(torch.as_tensor(np.ascontiguousarray(v),dtype=torch.float64,device='cuda') for v in batch['statistics'])) for batch in batches]
        score,_=fixed_local_source_scores(data,parameters,states,cuda_batches,torch.as_tensor(roles,dtype=torch.float64,device='cuda'))
        posterior=np.full((n,s,r,4),np.nan);logits=np.full_like(posterior,np.nan)
        selected=np.concatenate([batch['record_index'] for batch in batches])
        logits[selected]=score[selected].cpu().numpy();posterior[selected]=torch.softmax(score[selected].reshape(len(selected),-1),1).reshape(len(selected),s,r,4).cpu().numpy()
        parents={int(run):{'mean':np.zeros(8),'covariance':np.zeros((8,8))} for run in np.unique(data['run_index'][selected])}
        reports=[{'run':str(data['run_names'][run]),'n_record':int(np.sum(data['run_index'][selected]==run)),
            'coefficient_law':'record-local Normal-Inverse-Gamma jointly collapsed with clock',
            'coefficient_fit_uses_query_reference':False,'shared_run_coefficient':False} for run in parents]
        return {'posterior':posterior,'logits':logits,'parent':parents,'reports':reports}
    posterior=np.full((n,s,r,4),np.nan);logits=np.full_like(posterior,np.nan)
    parents={};reports=[]
    for run in np.unique(data["run_index"]):
        group=[];role=[]
        for batch in batches:
            position=np.flatnonzero(data["run_index"][batch["record_index"]]==run)
            if not len(position):continue
            q,ld,b,g=batch["statistics"];rr=batch["record_index"][position]
            sub=dict(batch,record_index=rr,values=batch["values"][position],
                statistics=(q[position],ld,b[position],g))
            group.append(sub);role.append(roles[rr])
        if not group:continue
        result=no_group_posterior(group,role,states,parameters,maxiter=maxiter)
        parents[int(run)]={"mean":result["mean"],"covariance":result["covariance"]}
        for batch,probability,score in zip(group,result["posterior"],result["logits"]):
            posterior[batch["record_index"]]=probability;logits[batch["record_index"]]=score
        reports.append({"run":str(data["run_names"][run]),"n_record":sum(len(a["record_index"]) for a in group),
            "initial_mean":result["mean"].tolist(),"initial_covariance":result["covariance"].tolist(),
            "CAVI_history":result["history"],"references_used_in_parent":0})
    return {"posterior":posterior,"logits":logits,"parent":parents,"reports":reports}


def joint_multiview_statistics(parameters,states,requests):
    """Exact MV geometry, one shared multi-RHS scan per identical physical layout."""
    groups={}
    for i,request in enumerate(requests):
        layout=request["layout"]
        key=tuple(np.asarray(layout[name]).tobytes() for name in
            ("time","union_time","observed","obs_time","obs_view","views","tau","trend"))
        groups.setdefault(key,[]).append(i)
    result=[None]*len(requests)
    for indices in groups.values():
        allowed=np.unique(np.concatenate([requests[i]["allowed_index"] for i in indices]))
        subset={key:np.asarray(value)[allowed] for key,value in states.items()}
        values=np.stack([requests[i]["values"] for i in indices])
        q,ld,b,g=joint_layout_statistics(requests[indices[0]]["layout"],values,parameters,subset)
        for local,i in enumerate(indices):
            at=np.searchsorted(allowed,requests[i]["allowed_index"])
            result[i]=(q[local:local+1,at],ld[at],b[local:local+1,at],g[at])
    return result

def joint_multiview_teacher(data,parameters,states,row,foreground,background,target,parent,*,statistics=None):
    """Exact legal-label support restriction, not candidate/grid pruning."""
    constraint=np.asarray(target,float).copy()
    if foreground is not None:constraint[states["foreground_mode"]==0]=-np.inf
    if background is not None:constraint[states["background_mode"]==0]=-np.inf
    allowed=np.flatnonzero(np.isfinite(constraint));assert len(allowed)
    subset={key:np.asarray(value)[allowed] for key,value in states.items()}
    scaled=dict(data,signal_scale=parameters["signal_scale"])
    layout,values,key=joint_record_layout(scaled,int(row),foreground,background)
    if statistics is None:statistics=joint_layout_statistics(layout,values.reshape(1,-1),parameters,subset)
    ll,_=joint_component_loglik(statistics,parent["mean"],parent["covariance"],parameters,
        layout["n_observed"]-layout["n_trend"])
    prior=(joint_state_prior(subset,parameters["period"],parameters)[:,None,None]+
        np.log(parameters["regime_probability"])[None,:,None]+initial_gate_log_prior(parameters)[None,None])
    scores=ll[0]+prior+constraint[allowed,None,None]
    normalizer=float(logsumexp(scores));probability=np.exp(scores-normalizer)
    full=np.zeros((len(states["foreground_index"]),len(parameters["regime_probability"]),4))
    fullscore=np.full_like(full,-np.inf);full[allowed]=probability;fullscore[allowed]=scores
    return {"posterior":full,"logits":fullscore,"log_normalizer":normalizer,"constraint":constraint,
        "layout":layout,"values":values,"df":layout["n_observed"]-layout["n_trend"],
        "evaluated_states":len(allowed),"allowed_index":allowed,"full_source_states":len(states["foreground_index"]),
        "support_rule":"original grid; only impossible legal-label/presence states excluded"}


def _joint_top_finite(value,k=4):
    flat=np.asarray(value,float).ravel();valid=np.flatnonzero(np.isfinite(flat))
    count=min(int(k),len(valid))
    if not count:return np.empty(0,np.int64)
    local=np.argpartition(flat[valid],len(valid)-count)[-count:]
    return valid[local[np.argsort(-flat[valid[local]],kind="stable")]]


def _joint_mass_quadrature(probability,mandatory,strata=8):
    """Exact mandatory point masses plus deterministic residual-mass strata."""
    mass=np.asarray(probability,float).ravel();remaining=mass.copy();remaining[mandatory]=0.
    result={int(i):float(mass[i]) for i in mandatory if mass[i]>0.}
    rest=float(remaining.sum())
    if rest>0.:
        cdf=np.cumsum(remaining);cuts=(np.arange(strata)+.5)/strata*rest
        selected=np.searchsorted(cdf,cuts,side="left").clip(0,len(mass)-1)
        ids,count=np.unique(selected,return_counts=True)
        for j,number in zip(ids,count):result[int(j)]=result.get(int(j),0.)+rest*float(number)/strata
    total=sum(result.values())
    return {key:value/total for key,value in result.items()}


def joint_teacher_sparse(teacher):
    """Lossless allowed-state storage; impossible source states are implicit zero/-inf."""
    if teacher is None or "posterior_allowed" in teacher:return teacher
    allowed=teacher["allowed_index"]
    out={key:value for key,value in teacher.items() if key not in ("posterior","logits")}
    out["posterior_allowed"]=teacher["posterior"][allowed].copy()
    out["logits_allowed"]=teacher["logits"][allowed].copy()
    return out


def joint_teacher_dense(teacher):
    """Transient full support for existing deterministic quadrature routines."""
    if teacher is None or "posterior" in teacher:return teacher
    shape=(int(teacher["full_source_states"]),)+teacher["posterior_allowed"].shape[1:]
    probability=np.zeros(shape);score=np.full(shape,-np.inf);allowed=teacher["allowed_index"]
    probability[allowed]=teacher["posterior_allowed"];score[allowed]=teacher["logits_allowed"]
    return dict(teacher,posterior=probability,logits=score)

def compact_joint_candidates(states,no_logits,target,swapped,teacher=None,strata=8):
    """A full-partition quadrature, preserving old Z exactly at refresh."""
    teacher=joint_teacher_dense(teacher)
    score=np.asarray(no_logits,float);s,r,c=score.shape;flat=score.ravel()
    normalizer=float(logsumexp(flat));probability=np.exp(flat-normalizer)
    true_logits=score+target[:,None,None];true_z=float(logsumexp(true_logits))
    true_probability=np.exp(true_logits-true_z)
    swap_logits=score+swapped[:,None,None];swap_z=float(logsumexp(swap_logits))
    swap_probability=np.exp(swap_logits-swap_z)
    teacher_probability=probability if teacher is None else teacher["posterior"].ravel()
    teacher_score=score if teacher is None else teacher["logits"]
    teacher_z=normalizer if teacher is None else teacher["log_normalizer"]
    mandatory=np.r_[_joint_top_finite(flat),_joint_top_finite(true_logits),
        _joint_top_finite(swap_logits),_joint_top_finite(teacher_score)]
    lookup={(int(f),int(b)):i for i,(f,b) in enumerate(zip(states["foreground_index"],states["background_index"]))}
    source_probability=probability.reshape(s,r,c).sum(axis=(1,2))
    best_state=int(np.argmax(source_probability))
    best_f=int(states["foreground_index"][best_state]);best_b=int(states["background_index"][best_state])
    periodic_f=states["foreground_index"][states["foreground_index"]>=0]
    periodic_b=states["background_index"][states["background_index"]>=0]
    fallback_f=int(periodic_f[0]) if len(periodic_f) else -2
    fallback_b=int(periodic_b[0]) if len(periodic_b) else -2
    best_f=best_f if best_f>=0 else fallback_f;best_b=best_b if best_b>=0 else fallback_b
    max_f=int(periodic_f.max()) if len(periodic_f) else -2
    max_b=int(periodic_b.max()) if len(periodic_b) else -2
    pairs=[(f,b) for f in [-2,-1,best_f] for b in [-2,-1,best_b]]
    pairs.extend([(max_f,best_b),(best_f,max_b),(max_f,max_b)])
    for state in np.unique(mandatory//(r*c)):
        pairs.append((int(states["background_index"][state]),int(states["foreground_index"][state])))
    for pair in pairs:
        state=lookup.get(pair)
        if state is not None:
            rc=int(np.argmax(score[state]));mandatory=np.r_[mandatory,state*r*c+rc]
    mandatory=np.unique(mandatory.astype(np.int64))
    teacher_quadrature=_joint_mass_quadrature(teacher_probability,mandatory,strata)
    mandatory=np.unique(np.r_[mandatory,np.asarray(list(teacher_quadrature),np.int64)])
    # ONE positive quadrature measure serves model, truth and swapped partitions.
    # Stratify by the exact label/swap likelihood values. Each stratum preserves
    # its complete old posterior mass, so old Z, Z_truth and Z_swap all match.
    pair_values=np.column_stack([target,swapped])
    values,state_stratum=np.unique(pair_values,axis=0,return_inverse=True)
    log_probability=flat-normalizer
    log_weight={int(j):float(log_probability[j]) for j in mandatory}
    unrestricted=bool(np.all(target==0.) and np.all(swapped==0.))
    for category in range(len(values)):
        state_rows=np.flatnonzero(state_stratum==category)
        indices=(state_rows[:,None]*(r*c)+np.arange(r*c)[None]).ravel()
        remaining=indices[~np.isin(indices,mandatory)]
        if not len(remaining):continue
        logmass=float(logsumexp(log_probability[remaining]))
        if not np.isfinite(logmass):continue
        conditional=np.exp(log_probability[remaining]-logmass);cdf=np.cumsum(conditional)
        count=int(strata) if unrestricted or not np.isfinite(values[category]).any() else max(2,int(strata)//2)
        position=np.searchsorted(cdf,(np.arange(count)+.5)/count,side="left").clip(0,len(remaining)-1)
        chosen,multiplicity=np.unique(remaining[position],return_counts=True)
        for j,number in zip(chosen,multiplicity):
            contribution=logmass+np.log(float(number)/count)
            log_weight[int(j)]=float(np.logaddexp(log_weight.get(int(j),-np.inf),contribution))
    selected=np.asarray(sorted(log_weight),np.int64)
    lw=np.asarray([log_weight[int(j)] for j in selected]);lw-=logsumexp(lw)
    state=selected//(r*c);regime=(selected//c)%r;gate_index=selected%c
    truth_lw=lw+target[state]+normalizer-true_z
    swap_lw=lw+swapped[state]+normalizer-swap_z
    assert abs(float(logsumexp(truth_lw)))<1e-10
    assert abs(float(logsumexp(swap_lw)))<1e-10
    teacher_weight=np.asarray([teacher_quadrature.get(int(j),0.) for j in selected])
    assert abs(float(teacher_weight.sum())-1.)<1e-12
    return {"flat_index":selected,"state_index":state,"regime_index":regime,"gate_index":gate_index,
        "log_model_weight":lw,"target_log_mass":target[state],"swap_log_mass":swapped[state],
        "model_weight":np.exp(lw),"truth_weight":np.exp(truth_lw),"swap_weight":np.exp(swap_lw),
        "teacher_weight":teacher_weight,"old_no_score":flat[selected],"old_no_logz":normalizer,
        "old_truth_logz":true_z,"old_swap_logz":swap_z,
        "old_teacher_score":np.asarray(teacher_score).ravel()[selected],
        "old_teacher_logz":float(teacher_z),"teacher_constraint":
            np.zeros(len(selected)) if teacher is None else teacher["constraint"][state],
        "n_configurations":len(selected),"full_configuration_count":s*r*c,
        "partition_rule":"one positive label-stratified measure for model/truth/swap; full-mass residual quadrature"}


def torch_segment_logsumexp(values,index,count):
    import torch
    maximum=torch.full((count,),-torch.inf,dtype=values.dtype,device=values.device)
    maximum=maximum.scatter_reduce(0,index,values,reduce="amax",include_self=True)
    present=torch.isfinite(maximum);safe=torch.where(present,maximum,torch.zeros_like(maximum))
    total=torch.zeros(count,dtype=values.dtype,device=values.device).scatter_add(
        0,index,torch.exp(values-safe[index]))
    return torch.where(present,safe+torch.log(total.clamp_min(torch.finfo(values.dtype).tiny)),
                       torch.zeros_like(safe))


def candidate_partition_loss(no_score,no_gen_score,mv_gen_score,pack):
    """ONE target for dynamic and role parameters; full-Z refresh constants kept."""
    import torch
    dtype=no_score.dtype;device=no_score.device
    index=torch.as_tensor(pack["record_index"],dtype=torch.long,device=device)
    n=int(pack["n_record"])
    old=torch.as_tensor(pack["old_no_score"],dtype=dtype,device=device)
    wz=torch.as_tensor(pack["model_weight"],dtype=dtype,device=device)
    logw=torch.as_tensor(pack["log_model_weight"],dtype=dtype,device=device)
    target=torch.as_tensor(pack["target_log_mass"],dtype=dtype,device=device)
    swapped=torch.as_tensor(pack["swap_log_mass"],dtype=dtype,device=device)
    wmv=torch.as_tensor(pack["teacher_weight"],dtype=dtype,device=device)
    oldz=torch.as_tensor(pack["old_no_logz"],dtype=dtype,device=device)
    def partition(log_weight,score):
        allowed=torch.isfinite(log_weight)
        return torch_segment_logsumexp(score[allowed]-old[allowed]+log_weight[allowed],
            index[allowed],n)+oldz
    model=partition(logw,no_score)
    truth=partition(logw+target,no_score)
    swap=partition(logw+swapped,no_score)
    wl=torch.as_tensor(pack["label_weight"],dtype=dtype,device=device)
    wswap=torch.as_tensor(pack["swap_record_weight"],dtype=dtype,device=device)
    wteacher=torch.as_tensor(pack["multiview_weight"],dtype=dtype,device=device)
    wbg=torch.as_tensor(pack["uniform_weight"],dtype=dtype,device=device)
    wgen=torch.as_tensor(pack["generative_weight"],dtype=dtype,device=device)
    teacher_average=torch.zeros(n,dtype=dtype,device=device).scatter_add(0,index,wmv*no_score)
    loss=torch.sum(wl*(model-truth))+torch.sum(wswap*torch.nn.functional.softplus(swap-truth))
    loss+=torch.sum(wteacher*(model-teacher_average))
    # The auxiliary pure-BG constraint concerns its undefined FG period only.
    representative=torch.zeros_like(no_score)
    good=torch.isfinite(logw)
    representative[good]=torch.exp(no_score[good]-old[good]+logw[good]-(model-oldz)[index[good]])
    fi=torch.as_tensor(pack["foreground_index"],dtype=torch.long,device=device);p=int(pack["n_period"])
    periodic=fi>=0
    null=torch.zeros(n,dtype=dtype,device=device).scatter_add(0,index[~periodic],representative[~periodic])
    marginal=(null[:,None]/p).expand(-1,p).clone()
    flat_marginal=torch.zeros(n*p,dtype=dtype,device=device).scatter_add(
        0,index[periodic]*p+fi[periodic],representative[periodic])
    marginal=marginal+flat_marginal.reshape(n,p)
    uniform_kl=torch.sum(marginal*torch.log((marginal*p).clamp_min(torch.finfo(dtype).tiny)),dim=1)
    loss+=torch.sum(wbg*uniform_kl)
    no_generation=partition(logw,no_gen_score)
    paired=torch.as_tensor(pack["has_multiview"],dtype=torch.bool,device=device)
    mv_allowed=(wmv>0.)&paired[index]
    oldmv=torch.as_tensor(pack["old_teacher_score"],dtype=dtype,device=device)
    constraint=torch.as_tensor(pack["teacher_constraint"],dtype=dtype,device=device)
    mvbase=torch.as_tensor(pack["old_teacher_logz"],dtype=dtype,device=device)
    mv_generation=torch_segment_logsumexp(mv_gen_score[mv_allowed]+constraint[mv_allowed]-
        oldmv[mv_allowed]+torch.log(wmv[mv_allowed]),index[mv_allowed],n)+mvbase
    df_no=torch.as_tensor(pack["df_no"],dtype=dtype,device=device)
    df_mv=torch.as_tensor(pack["df_multiview"],dtype=dtype,device=device)
    generative=torch.where(paired,-mv_generation/df_mv,-no_generation/df_no)
    loss+=float(pack["generative_alpha"])*torch.sum(wgen*generative)
    reference_weight=torch.exp(logw)
    average_delta=torch.zeros(n,dtype=dtype,device=device).scatter_add(0,index,reference_weight*(no_score-old))
    trust=model-oldz-average_delta
    trust_weight=torch.as_tensor(pack.get("trust_weight",np.zeros(n)),dtype=dtype,device=device)
    loss+=torch.sum(trust_weight*trust)
    return loss,{"label":torch.sum(wl*(model-truth)),"multiview_cross_entropy":torch.sum(wteacher*(model-teacher_average)),
        "generative_per_df":torch.sum(wgen*generative),"BG_uniform_KL":torch.sum(wbg*uniform_kl),
        "posterior_step_KL":torch.sum(trust_weight*trust)}


def joint_layout_key(layout):
    return (layout["observed"].tobytes(),layout["obs_view"].tobytes(),
        tuple(layout["views"]),tuple(layout["tau"]))


def pack_joint_candidates(records,states,parameters,weights):
    """Candidate tensors only; original records and full E support are retained."""
    names=["model_weight","truth_weight","swap_weight","teacher_weight","old_no_score",
           "old_teacher_score","teacher_constraint","log_model_weight","target_log_mass","swap_log_mass"]
    columns={key:[] for key in names}
    scalar_names=["old_no_logz","old_truth_logz","old_swap_logz","old_teacher_logz"]
    scalars={key:[] for key in scalar_names}
    no_groups={};mv_groups={};flat_record=[];flat_state=[];flat_regime=[];flat_gate=[];offset=0
    feature=[];phase=[];gate=[]
    for i,record in enumerate(records):
        candidate=record["candidate"];k=candidate["n_configurations"];ids=np.arange(offset,offset+k)
        si=candidate["state_index"]
        flat_record.append(np.full(k,i,np.int64));flat_state.append(si)
        flat_regime.append(candidate["regime_index"]);flat_gate.append(candidate["gate_index"])
        feature.append(record["selected_features"] if "selected_features" in record else record["features"][si])
        phase.append(record["selected_phase"] if "selected_phase" in record else record["phase"][si])
        gate.append(record["selected_gate"] if "selected_gate" in record else record["gate"][si])
        for key in names:columns[key].append(candidate[key])
        for key in scalar_names:scalars[key].append(candidate[key])
        key=joint_layout_key(record["layout"])
        item=no_groups.setdefault(key,{"layout":record["layout"],"index":[],"values":[],"mean":[],"covariance":[]})
        item["index"].append(ids);item["values"].append(np.broadcast_to(record["values"],(k,len(record["values"]))))
        item["mean"].append(np.broadcast_to(record["parent"]["mean"],(k,8)))
        item["covariance"].append(np.broadcast_to(record["parent"]["covariance"],(k,8,8)))
        if record.get("teacher") is not None:
            teacher=record["teacher"];use=candidate["teacher_weight"]>0.;selected=ids[use];nk=len(selected)
            key=joint_layout_key(teacher["layout"])
            item=mv_groups.setdefault(key,{"layout":teacher["layout"],"index":[],"values":[],"mean":[],"covariance":[]})
            item["index"].append(selected);item["values"].append(np.broadcast_to(teacher["values"],(nk,len(teacher["values"]))))
            item["mean"].append(np.broadcast_to(record["parent"]["mean"],(nk,8)))
            item["covariance"].append(np.broadcast_to(record["parent"]["covariance"],(nk,8,8)))
        offset+=k
    pack={key:np.concatenate(value) for key,value in columns.items()}
    pack.update({key:np.asarray(value,float) for key,value in scalars.items()})
    pack.update(n_record=len(records),record_index=np.concatenate(flat_record),state_index=np.concatenate(flat_state),
        regime_index=np.concatenate(flat_regime),gate_index=np.concatenate(flat_gate),
        features=np.concatenate(feature),phase=np.concatenate(phase),phase_gate=np.concatenate(gate),
        has_multiview=np.asarray([record.get("teacher") is not None for record in records],bool),
        df_no=np.asarray([record["layout"]["n_observed"]-record["layout"]["n_trend"] for record in records],float),
        df_multiview=np.asarray([(record["teacher"]["df"] if record.get("teacher") is not None else
          record["layout"]["n_observed"]-record["layout"]["n_trend"]) for record in records],float),
        n_period=len(parameters["period"]))
    pack.update(weights)
    si=pack["state_index"];fi=states["foreground_index"][si];bi=states["background_index"][si]
    pack.update(foreground_index=fi,background_index=bi,
        period_pair=np.column_stack([parameters["period"][np.maximum(fi,0)],parameters["period"][np.maximum(bi,0)]]),
        modes=np.column_stack([states["foreground_mode"][si],states["background_mode"][si]]),
        initial_gate=INITIAL_GATE[pack["gate_index"]],
        state_log_prior=joint_state_prior(states,parameters["period"],parameters)[si])
    no=[];mv=[]
    for destination,source in [(no,no_groups),(mv,mv_groups)]:
        for item in source.values():
            destination.append({"layout":item["layout"],**{key:np.concatenate(item[key]) for key in
                ["index","values","mean","covariance"]}})
    pack["No_batches"]=no;pack["MV_batches"]=mv
    return pack


def joint_role_vector(parameters):
    return np.r_[parameters["directed_field_coefficient"],parameters["directed_phase_coefficient"].ravel(),
        parameters["directed_phase_gate"].ravel(),np.log(parameters["directed_temperature"])]


def unpack_joint_role(vector,parameters):
    x=np.asarray(vector,float);d=len(parameters["directed_feature_names"]);out=dict(parameters)
    out.update(directed_field_coefficient=x[:d].copy(),directed_phase_coefficient=x[d:d+4].reshape(2,2).copy(),
        directed_phase_gate=x[d+4:d+10].reshape(2,3).copy(),directed_temperature=float(np.exp(x[-1])))
    return out


def torch_candidate_scores(flat,parameters,pack,batch,positions,multiview=False):
    import torch
    import torch.nn.functional as functional
    dtype=torch.float64;ndynamic=joint_dynamic_size(parameters);dynamic=flat[:ndynamic];role=flat[ndynamic:]
    index=batch["index"][positions]
    ll,_,_=torch_joint_loglik(dynamic,parameters,batch["layout"],batch["values"][positions],
        pack["period_pair"][index],pack["modes"][index],pack["regime_index"][index],
        pack["initial_gate"][index],batch["mean"][positions],batch["covariance"][positions])
    regime=torch.as_tensor(pack["regime_index"][index],dtype=torch.long)
    initial=torch.as_tensor(pack["initial_gate"][index],dtype=dtype)
    prior=torch.as_tensor(pack["state_log_prior"][index],dtype=dtype)
    rp,gp=joint_dynamic_locations(parameters)
    component=(functional.log_softmax(dynamic[rp:rp+5],dim=0)[regime]+
        torch.sum(initial*functional.logsigmoid(dynamic[gp:gp+2])[None]+
          (1.-initial)*functional.logsigmoid(-dynamic[gp:gp+2])[None],dim=1))
    generative=ll+prior+component
    if multiview:return generative,generative
    energy,temperature=torch_joint_role_energy(role,pack["features"][index],pack["phase"][index],
        pack["phase_gate"][index],parameters["directed_feature_center"],parameters["directed_feature_scale"])
    conditional=temperature*ll+prior+component+energy
    return conditional,generative



def joint_covariance_plan(period_pair,modes,regime_index):
    """Parameter-independent unique covariance buckets; gates affect only RHS."""
    key=np.column_stack([period_pair,modes,regime_index])
    _,first,inverse=np.unique(key,axis=0,return_index=True,return_inverse=True)
    source_keys=[];source_inverse=[]
    for source in range(2):
        keys,back=np.unique(np.column_stack([np.asarray(period_pair)[first,source],
            np.asarray(modes)[first,source]]),axis=0,return_inverse=True)
        source_keys.append(keys);source_inverse.append(back)
    return {"first":first,"inverse":inverse,"source_keys":source_keys,
        "source_inverse":source_inverse,"regime":np.asarray(regime_index)[first].astype(int)}


def torch_joint_covariance_banks(dynamic,parameters,layout,plan):
    """Current exact unit-gain source kernels; no Cholesky/autograd duplication."""
    import torch
    dtype=dynamic.dtype;device=dynamic.device;span=float(parameters["joint_time_span"])
    cache_key="_joint_torch_constants_"+str(device)
    if cache_key not in layout:
        t=torch.as_tensor(layout["time"][layout["observed"]],dtype=dtype,device=device)
        actual=torch.as_tensor(layout["views"][layout["obs_view"]],dtype=torch.long,device=device)
        tau=torch.as_tensor(layout["tau"][layout["obs_view"]],dtype=dtype,device=device)
        delta=t[:,None]-t[None,:];absolute=abs(delta);same=actual[:,None]==actual[None,:]
        safe=torch.where(tau>0.,tau,torch.ones_like(tau))
        noise=torch.where(tau[:,None]>0.,torch.exp(-absolute/safe[:,None]),
            torch.eye(len(t),dtype=dtype,device=device))*same
        layout[cache_key]={"time":t,"actual":actual,"delta":delta,"absolute":absolute,
            "noise":noise,"basis":torch.as_tensor(joint_quadratic_basis(layout),dtype=dtype,device=device),
            "views":torch.as_tensor(layout["views"],dtype=torch.long,device=device)}
    c=layout[cache_key];t=c["time"];actual=c["actual"]
    gains=torch.exp(dynamic[:10]).reshape(5,2)
    reference=dynamic[20:28].reshape(2,4)
    noise_variance=torch.cat([torch.ones(1,dtype=dtype,device=device),torch.exp(dynamic[28:30])])
    base=noise_variance[actual,None]*c["noise"]
    base=base+torch.exp(-dynamic[37])*(c["basis"]*noise_variance[c["views"]][None])@c["basis"].T
    coherence=torch.exp(dynamic[10:12]);damping=torch.exp(dynamic[12:14])/span
    aperiodic=torch.exp(dynamic[16:18])/span;higher=torch.sin(dynamic[14:16])**2
    scale_root=torch.exp(.5*dynamic[19]);kernels=[];designs=[]
    for ss in range(2):
        keys=plan["source_keys"][ss]
        period=torch.as_tensor(keys[:,0],dtype=dtype,device=device)
        mode=torch.as_tensor(keys[:,1],dtype=torch.long,device=device)
        present=(mode>0).to(dtype);rate=torch.where(mode==2,coherence[ss]/period,aperiodic[ss])
        omega=torch.where(mode==2,2.*np.pi/period,torch.zeros_like(period))
        envelope=present[:,None]*torch.exp(-damping[ss]*t)[None]
        kernel=torch.zeros((len(keys),len(t),len(t)),dtype=dtype,device=device);columns=[]
        for harmonic in range(2):
            q=(1.-higher[ss]) if harmonic==0 else higher[ss]
            root=torch.cos(dynamic[14+ss]) if harmonic==0 else torch.sin(dynamic[14+ss])
            angle=(harmonic+1)*omega[:,None,None]*c["delta"][None]
            kernel=kernel+q*torch.exp(-rate[:,None,None]*c["absolute"][None])*torch.cos(angle)*(
                envelope[:,:,None]*envelope[:,None,:])
            phase=(harmonic+1)*omega[:,None]*t[None]
            initial=torch.exp(-rate[:,None]*t[None])*scale_root*root*envelope
            columns.extend([initial*torch.cos(phase),initial*torch.sin(phase)])
        kernels.append(kernel);designs.append(torch.stack(columns,dim=2))
    return {"base":base,"gains":gains,"kernels":kernels,"designs":designs,
        "reference":reference,"coherence":coherence,"damping":damping,
        "aperiodic":aperiodic,"higher":higher,"time":t,"actual":actual}


def torch_joint_unique_covariance(dynamic,parameters,layout,plan,unique_positions,banks=None):
    """Unique current K and UNGATED design. No gains enter D linearly and K quadratically."""
    import torch
    dtype=dynamic.dtype;device=dynamic.device
    positions=np.asarray(unique_positions,int);first=plan["first"][positions]
    no_only=bool(np.all(layout["views"]==0))
    if no_only:
        bank=torch_joint_covariance_banks(dynamic,parameters,layout,plan) if banks is None else banks
        regime=torch.as_tensor(plan["regime"][positions],dtype=torch.long,device=device)
        amp=bank["gains"][regime];matrix=bank["base"][None].expand(len(positions),-1,-1)
        designs=[]
        for ss in range(2):
            back=torch.as_tensor(plan["source_inverse"][ss][positions],dtype=torch.long,device=device)
            matrix=matrix+amp[:,ss,None,None]**2*bank["kernels"][ss][back]
            designs.append(amp[:,ss,None,None]*bank["designs"][ss][back])
        return matrix,torch.cat(designs,dim=2)
    # The general multi-view constructor remains the same covariance model.
    t=torch.as_tensor(layout["time"][layout["observed"]],dtype=dtype,device=device)
    actual=torch.as_tensor(layout["views"][layout["obs_view"]],dtype=torch.long,device=device)
    tau=torch.as_tensor(layout["tau"][layout["obs_view"]],dtype=dtype,device=device)
    trend=torch.as_tensor(layout["trend"],dtype=dtype,device=device)
    delta=t[:,None]-t[None,:];absolute=abs(delta);same=actual[:,None]==actual[None,:]
    safe=torch.where(tau>0.,tau,torch.ones_like(tau))
    noise=torch.where(tau[:,None]>0.,torch.exp(-absolute/safe[:,None]),
        torch.eye(len(t),dtype=dtype,device=device))*same
    period=torch.as_tensor(plan["period_pair"][first],dtype=dtype,device=device)
    mode=torch.as_tensor(plan["modes"][first],dtype=torch.long,device=device)
    ri=torch.as_tensor(plan["regime"][positions],dtype=torch.long,device=device)
    amplitude=torch.exp(dynamic[:10]).reshape(5,2)[ri]
    reference=dynamic[20:28].reshape(2,4);noise_variance=torch.cat([
        torch.ones(1,dtype=dtype,device=device),torch.exp(dynamic[28:30])])
    basis=torch.as_tensor(joint_quadratic_basis(layout),dtype=dtype,device=device)
    matrix=(noise_variance[actual,None]*noise)[None].expand(len(first),-1,-1)
    views=torch.as_tensor(layout["views"],dtype=torch.long,device=device)
    matrix=matrix+torch.exp(-dynamic[37])*(basis*noise_variance[views][None])@basis.T
    span=float(parameters["joint_time_span"]);damping=torch.exp(dynamic[12:14])/span
    coherence=torch.exp(dynamic[10:12]);aperiodic=torch.exp(dynamic[16:18])/span
    higher=torch.sin(dynamic[14:16])**2;scale_root=torch.exp(.5*dynamic[19]);designs=[]
    for ss in range(2):
        present=(mode[:,ss]>0).to(dtype);periodic=mode[:,ss]==2
        rate=torch.where(periodic,coherence[ss]/period[:,ss],aperiodic[ss])
        omega=torch.where(periodic,2.*np.pi/period[:,ss],torch.zeros(len(first),dtype=dtype,device=device))
        zero=torch.zeros_like(amplitude[:,ss])
        no_weight=torch.stack([amplitude[:,ss],zero,amplitude[:,ss],zero],dim=1)
        weight=torch.where(actual[None,:,None]==0,no_weight[:,None],
            torch.where(actual[None,:,None]==ss+1,reference[ss][None,None],
                torch.zeros((),dtype=dtype,device=device)))
        weight=weight*present[:,None,None]*torch.exp(-damping[ss]*t)[None,:,None]
        initial=torch.exp(-rate[:,None]*t[None])*scale_root;columns=[]
        for harmonic in range(2):
            q=(1.-higher[ss]) if harmonic==0 else higher[ss]
            root=torch.cos(dynamic[14+ss]) if harmonic==0 else torch.sin(dynamic[14+ss])
            angle=(harmonic+1)*omega[:,None,None]*delta[None]
            cosine=weight[:,:,2*harmonic];sine=weight[:,:,2*harmonic+1]
            matrix=matrix+q*torch.exp(-rate[:,None,None]*absolute[None])*(
                torch.cos(angle)*(cosine[:,:,None]*cosine[:,None,:]+sine[:,:,None]*sine[:,None,:])+
                torch.sin(angle)*(cosine[:,:,None]*sine[:,None,:]-sine[:,:,None]*cosine[:,None,:]))
            phase=(harmonic+1)*omega[:,None]*t[None]
            columns.extend([initial*root*(cosine*torch.cos(phase)-sine*torch.sin(phase)),
                initial*root*(cosine*torch.sin(phase)+sine*torch.cos(phase))])
        designs.append(torch.stack(columns,dim=2))
    return matrix,torch.cat(designs,dim=2)


def joint_batch_covariance_plan(batch,pack):
    """Bucket the WHOLE layout before bounded-memory unique-covariance chunks."""
    if "_covariance_plan" not in batch:
        index=batch["index"];plan=joint_covariance_plan(pack["period_pair"][index],
            pack["modes"][index],pack["regime_index"][index])
        plan["period_pair"]=pack["period_pair"][index];plan["modes"]=pack["modes"][index]
        _,ur_first,ur_inverse=np.unique(np.column_stack([
            plan["inverse"],pack["record_index"][index]]),axis=0,return_index=True,return_inverse=True)
        plan["record_first"]=ur_first;plan["record_inverse"]=ur_inverse
        plan["record_covariance"]=plan["inverse"][ur_first]
        plan["order"]=np.argsort(plan["inverse"],kind="stable")
        plan["offset"]=np.r_[0,np.cumsum(np.bincount(plan["inverse"],minlength=len(plan["first"])))]
        batch["_covariance_plan"]=plan
    return batch["_covariance_plan"]


def joint_covariance_chunk(flat,parameters,pack,batch,plan,unique_positions,banks=None):
    """Exact NumPy Schur geometry; grouped RHS never copies a record-sized K stack."""
    dynamic=flat.detach().numpy()[:joint_dynamic_size(parameters)]
    layout=batch["layout"];positions_unique=np.asarray(unique_positions,int)
    first=plan["first"][positions_unique];count=len(first)
    if bool(np.all(layout["views"]==0)):
        # The existing unit-gain kernel bank is shared with the analytic adjoint.
        amp=banks["gains"].numpy()[plan["regime"][positions_unique]]
        base=banks["base"].numpy();matrix=np.broadcast_to(base,(count,)+base.shape).copy()
        designs=[]
        for ss in range(2):
            back=plan["source_inverse"][ss][positions_unique]
            matrix+=amp[:,ss,None,None]**2*banks["kernels"][ss].numpy()[back]
            designs.append(amp[:,ss,None,None]*banks["designs"][ss].numpy()[back])
        design=np.concatenate(designs,axis=2)
    else:
        # Same physical multi-view K and ungated D as torch_joint_unique_covariance.
        t=np.asarray(layout["time"])[layout["observed"]]
        actual=layout["views"][layout["obs_view"]];tau=layout["tau"][layout["obs_view"]]
        delta=t[:,None]-t[None,:];absolute=abs(delta);same=actual[:,None]==actual[None,:]
        safe=np.where(tau>0.,tau,1.)
        noise=np.where(tau[:,None]>0.,np.exp(-absolute/safe[:,None]),np.eye(len(t)))*same
        noise_variance=np.r_[1.,np.exp(dynamic[28:30])]
        basis=joint_quadratic_basis(layout)
        base=noise_variance[actual,None]*noise
        base=base+np.exp(-dynamic[37])*(basis*noise_variance[layout["views"]][None])@basis.T
        matrix=np.broadcast_to(base,(count,)+base.shape).copy()
        period=plan["period_pair"][first];mode=plan["modes"][first]
        amplitude=np.exp(dynamic[:10]).reshape(5,2)[plan["regime"][positions_unique]]
        reference=dynamic[20:28].reshape(2,4);span=float(parameters["joint_time_span"])
        damping=np.exp(dynamic[12:14])/span;coherence=np.exp(dynamic[10:12])
        aperiodic=np.exp(dynamic[16:18])/span;higher=np.sin(dynamic[14:16])**2
        scale_root=np.exp(.5*dynamic[19]);designs=[]
        for ss in range(2):
            present=(mode[:,ss]>0).astype(float)
            rate=np.where(mode[:,ss]==2,coherence[ss]/period[:,ss],aperiodic[ss])
            omega=np.where(mode[:,ss]==2,2.*np.pi/period[:,ss],0.)
            zero=np.zeros(count);no_weight=np.stack([amplitude[:,ss],zero,amplitude[:,ss],zero],axis=1)
            weight=np.where(actual[None,:,None]==0,no_weight[:,None],
                np.where(actual[None,:,None]==ss+1,reference[ss][None,None],0.))
            weight=weight*present[:,None,None]*np.exp(-damping[ss]*t)[None,:,None]
            initial=np.exp(-rate[:,None]*t[None])*scale_root;columns=[]
            for harmonic in range(2):
                q=(1.-higher[ss]) if harmonic==0 else higher[ss]
                root=np.cos(dynamic[14+ss]) if harmonic==0 else np.sin(dynamic[14+ss])
                angle=(harmonic+1)*omega[:,None,None]*delta[None]
                cosine=weight[:,:,2*harmonic];sine=weight[:,:,2*harmonic+1]
                matrix+=q*np.exp(-rate[:,None,None]*absolute[None])*(
                    np.cos(angle)*(cosine[:,:,None]*cosine[:,None,:]+sine[:,:,None]*sine[:,None,:])+
                    np.sin(angle)*(cosine[:,:,None]*sine[:,None,:]-sine[:,:,None]*cosine[:,None,:]))
                phase=(harmonic+1)*omega[:,None]*t[None]
                columns.extend([initial*root*(cosine*np.cos(phase)-sine*np.sin(phase)),
                    initial*root*(cosine*np.sin(phase)+sine*np.cos(phase))])
            designs.append(np.stack(columns,axis=2))
        design=np.concatenate(designs,axis=2)
    trend=np.asarray(layout["trend"]);eye=np.eye(len(trend))
    precision=np.empty_like(matrix);logdet=np.empty(count)
    for uu in range(count):
        factor=cho_factor(matrix[uu],lower=True,check_finite=False)
        inverse=cho_solve(factor,eye,check_finite=False);ix=inverse@trend
        gram=cho_factor(trend.T@ix,lower=True,check_finite=False)
        p=inverse-ix@cho_solve(gram,ix.T,check_finite=False)
        precision[uu]=.5*(p+p.T)
        logdet[uu]=2.*(np.log(np.diag(factor[0])).sum()+np.log(np.diag(gram[0])).sum())
    u0=int(unique_positions[0]);u1=int(unique_positions[-1])+1
    positions=plan["order"][plan["offset"][u0]:plan["offset"][u1]]
    ur=np.flatnonzero((plan["record_covariance"]>=u0)&(plan["record_covariance"]<u1))
    ur_u=plan["record_covariance"][ur]-u0;ur_first=plan["record_first"][ur]
    values=batch["values"][ur_first];py=np.empty_like(values);v=np.empty((len(values),8))
    for uu in range(count):
        rows=ur_u==uu
        py[rows]=values[rows]@precision[uu].T
        v[rows]=py[rows]@design[uu]
    qyy=np.sum(values*py,axis=1)
    pd=precision@design;qdd=design.transpose(0,2,1)@pd
    local_ur=np.searchsorted(ur,plan["record_inverse"][positions]);cu=plan["inverse"][positions]-u0
    gamma=np.repeat(pack["initial_gate"][batch["index"][positions]],4,axis=1)
    m=gamma*batch["mean"][positions]
    second=m[:,:,None]*m[:,None,:]+gamma[:,:,None]*batch["covariance"][positions]*gamma[:,None,:]
    q=qyy[local_ur]-2.*np.sum(m*v[local_ur],axis=1)+np.sum(second*qdd[cu],axis=(1,2))
    return {"positions":positions,"unique_positions":unique_positions,"local_covariance":cu,
        "ur":ur,"ur_u":ur_u,"local_record":local_ur,"mean":m,"second":second,
        "precision":precision,"pd":pd,"py":py,"quadratic":q,"logdet":logdet[cu]}


def joint_partition_value_gradient(array,parameters,pack,*,config_chunk=128,regularization_units=1.):
    """Exact compact-target adjoint. Same likelihood; no reverse Cholesky graph."""
    import torch
    import torch.nn.functional as functional
    nd=joint_dynamic_size(parameters);rp,gp=joint_dynamic_locations(parameters)
    n=len(pack["record_index"]);cache_limit=512*1024**2;cache_used=0;chunks=[]
    q_no=np.zeros(n);ld_no=np.zeros(n);q_mv=np.zeros(n);ld_mv=np.zeros(n);mv_present=np.zeros(n,bool)
    flat=torch.tensor(array,dtype=torch.float64)
    with torch.no_grad():
        for multiview,batches,qdest,lddest in ((False,pack["No_batches"],q_no,ld_no),
                (True,pack["MV_batches"],q_mv,ld_mv)):
            for batch in batches:
                plan=joint_batch_covariance_plan(batch,pack);no_only=bool(np.all(batch["layout"]["views"]==0))
                banks=torch_joint_covariance_banks(flat[:nd],parameters,batch["layout"],plan) if no_only else None
                # Bound N^2 allocation for long MV layouts, without changing candidates.
                n_observed=int(batch["layout"]["n_observed"])
                geometry_chunk=max(1,min(int(config_chunk),
                    int(config_chunk)*145*145//max(1,n_observed*n_observed)))
                for start in range(0,len(plan["first"]),geometry_chunk):
                    upos=np.arange(start,min(start+geometry_chunk,len(plan["first"])))
                    geo=joint_covariance_chunk(flat,parameters,pack,batch,plan,upos,banks)
                    index=batch["index"][geo["positions"]]
                    qdest[index]=geo["quadratic"];lddest[index]=geo["logdet"]
                    if multiview:mv_present[index]=True
                    size=sum(geo[k].nbytes for k in ("precision","pd","py","mean","second"))
                    cached=geo if cache_used+size<=cache_limit else None
                    if cached is not None:cache_used+=size
                    chunks.append((multiview,batch,plan,upos,cached))
    flat=torch.tensor(array,dtype=torch.float64,requires_grad=True)
    qn=torch.tensor(q_no,dtype=torch.float64,requires_grad=True);ln=torch.tensor(ld_no,dtype=torch.float64,requires_grad=True)
    qm=torch.tensor(q_mv,dtype=torch.float64,requires_grad=True);lm=torch.tensor(ld_mv,dtype=torch.float64,requires_grad=True)
    nu=torch.exp(flat[18]);scale=torch.exp(flat[19]);rid=pack["record_index"]
    likelihoods=[]
    for q,ld,df in ((qn,ln,pack["df_no"][rid]),(qm,lm,pack["df_multiview"][rid])):
        dof=torch.as_tensor(df,dtype=torch.float64)
        likelihoods.append(-.5*ld+torch.lgamma(.5*(nu+dof))-torch.lgamma(.5*nu)+
            .5*nu*torch.log(nu*scale)-.5*(nu+dof)*torch.log(nu*scale+q.clamp_min(0.))-.5*dof*np.log(np.pi))
    initial=torch.as_tensor(pack["initial_gate"],dtype=torch.float64)
    component=functional.log_softmax(flat[rp:rp+5],dim=0)[torch.as_tensor(pack["regime_index"])]
    component=component+torch.sum(initial*functional.logsigmoid(flat[gp:gp+2])[None]+
        (1.-initial)*functional.logsigmoid(-flat[gp:gp+2])[None],dim=1)
    prior=torch.as_tensor(pack["state_log_prior"],dtype=torch.float64)
    energy,temperature=torch_joint_role_energy(flat[nd:],pack["features"],pack["phase"],pack["phase_gate"],
        parameters["directed_feature_center"],parameters["directed_feature_scale"])
    loss,parts=candidate_partition_loss(temperature*likelihoods[0]+prior+component+energy,
        likelihoods[0]+prior+component,torch.where(torch.as_tensor(mv_present),
            likelihoods[1]+prior+component,torch.zeros_like(likelihoods[1])),pack)
    role=flat[nd:];regularizer=.5*torch.sum(role*role)/float(regularization_units)
    regularizer=regularizer+.5*torch.sum(flat[rp:gp+2]**2)/float(regularization_units)
    scalar=loss+regularizer;scalar.backward()
    gqn=qn.grad.numpy();gln=ln.grad.numpy();gqm=qm.grad.numpy();glm=lm.grad.numpy()
    for multiview,batches,gq_all,gl_all in ((False,pack["No_batches"],gqn,gln),
            (True,pack["MV_batches"],gqm,glm)):
        for batch in batches:
            plan=joint_batch_covariance_plan(batch,pack);no_only=bool(np.all(batch["layout"]["views"]==0))
            with torch.no_grad():
                banks=torch_joint_covariance_banks(flat[:nd],parameters,batch["layout"],plan) if no_only else None
            if no_only:
                gbase=np.zeros_like(banks["base"].numpy());ggain=np.zeros((5,2))
                gkernel=[np.zeros_like(x.numpy()) for x in banks["kernels"]]
                gdesign=[np.zeros_like(x.numpy()) for x in banks["designs"]]
            for is_mv,which,the_plan,upos,cached in chunks:
                if is_mv!=multiview or which is not batch:continue
                with torch.no_grad():
                    geo=cached if cached is not None else joint_covariance_chunk(flat,parameters,pack,batch,plan,upos,banks)
                ids=batch["index"][geo["positions"]];gq=gq_all[ids];gl=gl_all[ids]
                if not (np.any(gq) or np.any(gl)):continue
                count=len(upos);p=geo["precision"];pd=geo["pd"];py=geo["py"]
                cu=geo["local_covariance"];ur=geo["local_record"];uru=geo["ur_u"]
                w=np.zeros(len(py));m=np.zeros((len(py),8));second=np.zeros((count,8,8));ld=np.zeros(count)
                np.add.at(w,ur,gq);np.add.at(m,ur,gq[:,None]*geo["mean"])
                np.add.at(second,cu,gq[:,None,None]*geo["second"]);np.add.at(ld,cu,gl)
                gk=np.empty_like(p);gd=np.empty_like(pd)
                for uu in range(count):
                    rows=uru==uu;yy=py[rows];weighted=yy.T@(w[rows,None]*yy);z=yy.T@m[rows]
                    bp=pd[uu];middle=bp@second[uu]
                    gk[uu]=ld[uu]*p[uu]-weighted+z@bp.T+bp@z.T-middle@bp.T
                    gd[uu]=2.*(-z+middle)
                if no_only:
                    gbase+=gk.sum(axis=0);ri=plan["regime"][upos];amp=banks["gains"].numpy()[ri]
                    for ss in range(2):
                        back=plan["source_inverse"][ss][upos];ks=banks["kernels"][ss].numpy()[back]
                        ds=banks["designs"][ss].numpy()[back];gs=gd[:,:,4*ss:4*ss+4]
                        np.add.at(ggain[:,ss],ri,2.*amp[:,ss]*np.sum(gk*ks,axis=(1,2))+np.sum(gs*ds,axis=(1,2)))
                        np.add.at(gkernel[ss],back,amp[:,ss,None,None]**2*gk)
                        np.add.at(gdesign[ss],back,amp[:,ss,None,None]*gs)
                else:
                    matrix,design=torch_joint_unique_covariance(flat[:nd],parameters,batch["layout"],plan,upos)
                    torch.autograd.backward((matrix,design),(torch.as_tensor(gk),torch.as_tensor(gd)))
                    del matrix,design
            if no_only:
                differentiable=torch_joint_covariance_banks(flat[:nd],parameters,batch["layout"],plan)
                tensors=[differentiable["base"],differentiable["gains"]]+differentiable["kernels"]+differentiable["designs"]
                gradients=[gbase,ggain]+gkernel+gdesign
                torch.autograd.backward(tensors,[torch.as_tensor(x) for x in gradients])
    trajectory_value=0.
    for batch in pack.get("trajectory_batches",[]):
        for start in range(0,len(batch["weight"]),int(config_chunk)):
            at=np.arange(start,min(start+int(config_chunk),len(batch["weight"])))
            term=torch_continuous_trajectory_loss(flat,parameters,batch,at)
            trajectory_value+=float(term.detach());term.backward()
    return float(scalar.detach())+trajectory_value,flat.grad.numpy().copy(),{
        **{key:float(value.detach()) for key,value in parts.items()},"trajectory_KL":trajectory_value}


def fit_joint_partition_target(pack,parameters,*,maxiter=40,config_chunk=128,
        regularization_units=1.,progress=False,checkpoint_callback=None,train_block="all"):
    """Bounded-memory exact gradients of the SAME compact joint objective.

    Pass one caches scores only. The small partition graph supplies dL/dscore.
    Pass two recomputes one covariance chunk at a time and accumulates its
    chain-rule gradient, so multiview covariance graphs never fill RAM.
    """
    import torch
    ndynamic=joint_dynamic_size(parameters);rp,gp=joint_dynamic_locations(parameters)
    initial=np.r_[joint_dynamic_vector(parameters),joint_role_vector(parameters)]
    n=len(pack["record_index"]);history=[];last={};evaluations=0
    def objective(array):
        nonlocal evaluations
        evaluations+=1;started=time.perf_counter()
        if parameters.get("joint_cycle_coherence",False):
            value,gradient,components=joint_partition_value_gradient(array,parameters,pack,
                config_chunk=config_chunk,regularization_units=regularization_units)
            last.update(x=np.asarray(array).copy(),value=value,gradient_max=float(abs(gradient).max()),
                components=components,evaluation_s=time.perf_counter()-started)
            if progress and (evaluations==1 or evaluations%5==0):
                print("JOINT_PARTITION_TARGET",json.dumps({"evaluation":evaluations,"objective":value,
                    "gradient_max":last["gradient_max"],"elapsed_s":last["evaluation_s"],**components}),flush=True)
            return value,gradient
        flat=torch.tensor(array,dtype=torch.float64)
        conditional=np.empty(n);generation=np.empty(n);mv_generation=np.zeros(n)
        with torch.no_grad():
            for batch in pack["No_batches"]:
                for start in range(0,len(batch["index"]),int(config_chunk)):
                    at=np.arange(start,min(start+int(config_chunk),len(batch["index"])))
                    score,gen=torch_candidate_scores(flat,parameters,pack,batch,at,False)
                    ids=batch["index"][at];conditional[ids]=score.numpy();generation[ids]=gen.numpy()
            for batch in pack["MV_batches"]:
                for start in range(0,len(batch["index"]),int(config_chunk)):
                    at=np.arange(start,min(start+int(config_chunk),len(batch["index"])))
                    _,gen=torch_candidate_scores(flat,parameters,pack,batch,at,True)
                    mv_generation[batch["index"][at]]=gen.numpy()
        a=torch.tensor(conditional,dtype=torch.float64,requires_grad=True)
        b=torch.tensor(generation,dtype=torch.float64,requires_grad=True)
        c=torch.tensor(mv_generation,dtype=torch.float64,requires_grad=True)
        loss,components=candidate_partition_loss(a,b,c,pack);loss.backward()
        ga=a.grad.detach().numpy();gb=b.grad.detach().numpy();gc=c.grad.detach().numpy()
        flat=torch.tensor(array,dtype=torch.float64,requires_grad=True)
        for batch in pack["No_batches"]:
            for start in range(0,len(batch["index"]),int(config_chunk)):
                at=np.arange(start,min(start+int(config_chunk),len(batch["index"])))
                ids=batch["index"][at]
                if not (np.any(ga[ids]) or np.any(gb[ids])):continue
                score,gen=torch_candidate_scores(flat,parameters,pack,batch,at,False)
                surrogate=torch.sum(torch.as_tensor(ga[ids])*score+torch.as_tensor(gb[ids])*gen)
                surrogate.backward()
        for batch in pack["MV_batches"]:
            for start in range(0,len(batch["index"]),int(config_chunk)):
                at=np.arange(start,min(start+int(config_chunk),len(batch["index"])))
                ids=batch["index"][at]
                if not np.any(gc[ids]):continue
                _,gen=torch_candidate_scores(flat,parameters,pack,batch,at,True)
                torch.sum(torch.as_tensor(gc[ids])*gen).backward()
        trajectory_value=0.
        for batch in pack.get("trajectory_batches",[]):
            for start in range(0,len(batch["weight"]),int(config_chunk)):
                at=np.arange(start,min(start+int(config_chunk),len(batch["weight"])))
                trajectory_loss=torch_continuous_trajectory_loss(flat,parameters,batch,at)
                trajectory_value+=float(trajectory_loss.detach());trajectory_loss.backward()
        role=flat[ndynamic:];regularizer=.5*torch.sum(role*role)/float(regularization_units)
        regularizer+=.5*torch.sum(flat[rp:gp+2]**2)/float(regularization_units)
        regularizer.backward()
        value=float(loss.detach())+float(regularizer.detach())+trajectory_value
        gradient=flat.grad.detach().numpy().copy()
        last.update(x=np.asarray(array).copy(),value=value,gradient_max=float(abs(gradient).max()),
            components={**{key:float(v.detach()) for key,v in components.items()},"trajectory_KL":trajectory_value},
            evaluation_s=time.perf_counter()-started)
        if progress and (evaluations==1 or evaluations%5==0):
            print("JOINT_PARTITION_TARGET",json.dumps({"evaluation":evaluations,"objective":value,
                "gradient_max":last["gradient_max"],"elapsed_s":last["evaluation_s"],**last["components"]}),flush=True)
        return value,gradient
    def callback(array):
        history.append({"iteration":len(history)+1,"objective":last["value"],
            "gradient_max":last["gradient_max"],"last_evaluation_s":last["evaluation_s"]})
        if checkpoint_callback is not None:
            updated=unpack_joint_role(array[ndynamic:],unpack_joint_dynamic(array[:ndynamic],parameters))
            checkpoint_callback(updated,len(history),history[-1])
        if progress:print("JOINT_PARTITION_ITERATE",json.dumps(history[-1]),flush=True)
    bounds=joint_dynamic_bounds(parameters)+[(None,None)]*(len(initial)-ndynamic-1)+[(-12.,12.)]
    if train_block=="dynamic":bounds=joint_dynamic_bounds(parameters)+[(float(v),float(v)) for v in initial[ndynamic:]]
    before,gradient=objective(initial);started=time.perf_counter()
    fit=minimize(objective,initial,jac=True,method="L-BFGS-B",bounds=bounds,callback=callback,
        options={"maxiter":int(maxiter),"maxfun":max(200,int(maxiter)*5),"ftol":1e-7,"maxls":20})
    result=unpack_joint_role(fit.x[ndynamic:],unpack_joint_dynamic(fit.x[:ndynamic],parameters))
    report={"initial_objective":before,"final_objective":float(fit.fun),"nit":int(fit.nit),
        "success":bool(fit.success),"message":str(fit.message),"evaluations":evaluations,
        "elapsed_s":time.perf_counter()-started,"initial_gradient_max":float(abs(gradient).max()),
        "No_records":int(pack["n_record"]),"candidate_configurations":n,"dynamic_parameters":ndynamic,
        "role_parameters":len(initial)-ndynamic,"train_block":train_block,"config_chunk":int(config_chunk),
        "objective":"label partition contrast + role swap + paired-trajectory teacher cross entropy + BG-uniform + weak per-df joint evidence",
        "gradient_rule":("unique-covariance Schur/analytic adjoint of the same shared objective" if parameters.get("joint_cycle_coherence",False) else "two-pass dL/dscore chain rule; all parameter blocks share this objective"),
        "generative_alpha":float(pack["generative_alpha"]),"history":history}
    return result,report


def reference_observation_data(data,rows,waves):
    rows=np.asarray(rows,int);values=np.asarray(waves,float);mask=np.isfinite(values)
    return prepare_source_graph_observations({"trace_id":np.asarray(data["trace_id"])[rows],
        "run_index":np.asarray(data["run_index"])[rows],"run_names":data["run_names"],
        "time":data["time"],"period":data["period"],"time_unit":np.asarray(data["time_unit"]),
        "signal":np.where(mask,values,0.),"mask":mask,"tau_selected":np.asarray(data["tau_selected"])[rows]})


def source_wave_period_measurement(data,parameters,rows,waves,source):
    """A wave-only measurement density, never a fabricated scalar period label."""
    from respi_source_graph import directed_snr_messages
    pure=reference_observation_data(data,rows,waves);ss=0 if source=="foreground" else 1
    source_states=directed_period_states(data["period"],background_enabled=False)
    if ss==1:
        source_states={"foreground_index":source_states["background_index"],
            "background_index":source_states["foreground_index"],
            "foreground_mode":source_states["background_mode"],
            "background_mode":source_states["foreground_mode"]}
    p=dict(parameters,regime_probability=np.ones(1),directed_scale_df=float(parameters["directed_reference_df"][ss]),
        directed_scale_variance=float(parameters["directed_reference_scale"][ss]))
    snr=np.zeros((1,2));snr[0,ss]=parameters["directed_reference_snr"][ss];p["directed_regime_snr"]=snr
    ll,_,_,_=directed_snr_messages(pure,p,source_states)
    mode=source_states[("foreground" if ss==0 else "background")+"_mode"]
    prior=-np.log(3.)-(mode==2)*np.log(len(data["period"]))
    probability=_probability(ll[:,:,0]+prior[None])
    result=np.full((len(rows),len(data["period"])),0.)
    result+=probability[:,mode!=2].sum(axis=1)[:,None]/len(data["period"])
    result+=probability[:,mode==2]
    return result


def initialize_joint_trajectory(data,*,training,reference,qualified,bg_reference,bg_qualified,
        source,unit,bg_source,fg_rows,fg_values,bg_rows,bg_values,initial_parameters,
        initial_metadata=None,maxiter=900,progress=False):
    from respi_source_graph import (_directed_initial_parameters,_directed_snr_reference_fit,
        _positive)
    from respi_hb_observation import build_temporal_source_transfer_statistics,fit_temporal_source_transfer
    rows=np.flatnonzero(training);weights=_weights(source[rows],unit[rows])
    p=_directed_initial_parameters(data,training,initial_parameters,reference,qualified,
        bg_reference,bg_qualified,source,unit,bg_source)
    p.update(source_graph_generation=JOINT_TRAJECTORY_GENERATION,period=np.asarray(data["period"]),
        joint_target_revision="positive_common_label_strata_v2",
        joint_time_span=float(np.ptp(data["time"])),joint_initial_gate_probability=np.full(2,.5),
        directed_scale_marginal=True,directed_role_feature_kind="asymmetric_pair_energy_v7",
        noise_tau_policy="original_No_selected_tau",
        directed_reference_snr=np.ones(2),directed_reference_df=np.full(2,2.),
        directed_reference_scale=np.ones(2),directed_aperiodic_reference_snr=np.ones(2),
        directed_aperiodic_reference_df=np.full(2,2.),directed_aperiodic_reference_scale=np.ones(2))
    legacy=initial_parameters.get("regime_variance")
    if legacy is not None:
        legacy=np.asarray(legacy,float);rho=legacy[:,:2]/legacy[:,2,None]
        p["directed_regime_snr"]=rho.copy()
        rho_initialization="original legal source/noise moments; no collapsed v7 scalar-pair SNR inherited"
    else:
        maximum=np.empty(len(data["trace_id"]))
        for layout in data["layouts"]:
            rr=layout["record_index"];design=layout["design"];y=layout["value"]
            gram=np.einsum("pdi,pdj->pij",design,design,optimize=True)
            rhs=np.einsum("nd,pdk->npk",y,design,optimize=True)
            explained=np.einsum("npi,pij,npj->np",rhs,np.linalg.pinv(gram,hermitian=True,rcond=1e-12),rhs,optimize=True)
            energy=np.sum(y*y,axis=1)
            r2=np.clip(np.max(explained/energy[:,None],axis=1),np.finfo(float).eps,1.-np.finfo(float).eps)
            maximum[rr]=r2/(1.-r2)
        logsnr=np.log(maximum[rows]);order=np.argsort(logsnr,kind="stable")
        cdf=np.cumsum(weights[order])-.5*weights[order]
        low,mid,high=np.interp([.1,.5,.9],cdf,logsnr[order]);spread=.5*(high-low)
        p["directed_regime_snr"]=np.exp(np.asarray([[low,low],[mid,mid],
            [mid+spread,mid-spread],[mid-spread,mid+spread],[high,high]]))/2.
        rho_initialization="No-only empirical spectral SNR log-spread, neutral source split"
    p["regime_probability"]=np.full(5,.2)
    median=float(np.median(data["record_energy"][rows]/p["signal_scale"]**2))
    p["directed_scale_df"]=2.
    p["directed_scale_variance"]=median/(1.+p["directed_regime_snr"].mean(axis=0).sum())
    reports=[];used=0;metadata={} if initial_metadata is None else initial_metadata
    previous=metadata.get("continuous_dynamics_calibration",metadata.get("initialization",{}).get("source_calibration",[]))
    same_scale=np.isclose(initial_parameters.get("signal_scale",np.nan),p["signal_scale"],rtol=1e-12,atol=0.)
    for ss,name,rr,waves,point,ids in [
        (0,"foreground",np.asarray(fg_rows,int),fg_values,np.where(qualified,reference,np.nan),source),
        (1,"background",np.asarray(bg_rows,int),bg_values,np.where(bg_qualified,bg_reference,np.nan),bg_source)]:
        raw_extra=bool(np.any(np.isfinite(waves)&~data["mask"][rr])) if len(rr) else False
        reusable=[a for a in previous if a.get("source")==name and a.get("wave_rows",0)==len(rr)
                  and a.get("model") in {"scale_integrated_periodic","scale_integrated_aperiodic"}]
        if same_scale and not raw_extra and len(reusable)==2:
            for record in reusable:
                report=dict(record,reused_source_calibration=True)
                if record["model"]=="scale_integrated_periodic":
                    p["directed_coherence_rate"][ss]=record["coherence_rate"]
                    p["directed_damping_rate"][ss]=record["damping_rate"];p["directed_h2"][ss]=record["h2"]
                    p["directed_reference_snr"][ss]=record["snr"];p["directed_reference_df"][ss]=record["nu"]
                    p["directed_reference_scale"][ss]=record["scale2"]
                else:p["directed_aperiodic_rate"][ss]=record["coherence_rate"]
                reports.append(report)
        elif len(rr):
            pure=reference_observation_data(data,rr,waves);local=np.arange(len(rr))
            rw=_weights(ids[rr],unit[rr])
            for aperiodic,limit in [(False,min(60,maxiter//15)),(True,min(30,maxiter//30))]:
                p,report=_directed_snr_reference_fit(pure,local,waves,point[rr],p,name,rw,limit,aperiodic=aperiodic)
                reports.append(report);used+=report["nit"]
        else:reports.append({"source":name,"wave_rows":0,"nit":0})
    # A common record scale plus distinct physical source-reference sensor gains/noises.
    scale2=float(p["directed_scale_variance"])
    p["joint_reference_gain"]=np.sqrt(p["directed_reference_snr"]*p["directed_reference_scale"]/scale2)
    p["joint_reference_noise"]=p["directed_reference_scale"]/scale2
    population=[]
    for name,point,qual,ids,rr,wave in [
        ("foreground",reference,qualified,source,np.asarray(fg_rows,int),fg_values),
        ("background",bg_reference,bg_qualified,bg_source,np.asarray(bg_rows,int),bg_values)]:
        unknown=~(qual[rr]&np.isfinite(point[rr]));ur=rr[unknown]
        mass=None if not len(ur) else source_wave_period_measurement(data,p,ur,np.asarray(wave)[unknown],name)
        prior,report=population_student_period_prior(data["period"],point,qual&training,ids,unit,
            wave_rows=ur if len(ur) else None,wave_mass=mass)
        p[name+"_period_prior"]=prior;population.append(dict(report,source=name))
    if "directed_transfer_coefficient" in initial_parameters and same_scale:
        p["directed_transfer_coefficient"]=np.asarray(initial_parameters["directed_transfer_coefficient"]).copy()
        operator_report={"reused_original_legal_pair_operator":True,"source_shapes":list(p["directed_transfer_coefficient"].shape)}
    else:
        stat=directed_observation_statistics(data)
        transfer=build_temporal_source_transfer_statistics(stat,p["directed_period_scale"])
        coefficients=[]
        for rr,wave,ids in [(fg_rows,fg_values,source),(bg_rows,bg_values,bg_source)]:
            if len(rr):coefficient=fit_temporal_source_transfer(transfer,wave,rr,ids,unit)["coefficient"]
            else:
                coefficient=np.zeros(transfer["features"].shape[-1]);coefficient[transfer["identity_index"]]=1.
            coefficients.append(coefficient)
        p["directed_transfer_coefficient"]=np.asarray(coefficients)
        operator_report={"reused_original_legal_pair_operator":False}
    report={"source_calibration":reports,"population_priors":population,"source_operator":operator_report,
        "SNR_initialization":rho_initialization,"used_optimizer_iterations":used,
        "reference_query_rows_used":0,"joint_reference_gain":p["joint_reference_gain"].tolist(),
        "joint_reference_noise":p["joint_reference_noise"].tolist(),
        "reused_calibration_iteration_accounting":"old completed calibration reused as initializer; no repeat optimization charged"}
    if progress:print("JOINT_TRAJECTORY_INITIALIZATION",json.dumps(report),flush=True)
    return p,report


def append_background_role_views(data,bg_rows,bg_values):
    """Legal typed BG conditional examples; never extra generative No factors."""
    rows=np.asarray(bg_rows,int);n=len(data["trace_id"]);groups=len(data["run_names"])
    if not len(rows):return data,np.empty(0,int)
    signal=np.concatenate([data["signal"],np.where(np.isfinite(bg_values),bg_values,0.)])
    mask=np.concatenate([data["mask"],np.isfinite(bg_values)])
    bundle={"time":data["time"],"period":data["period"],"time_unit":np.asarray(data["time_unit"]),
        "signal":signal,"mask":mask,"tau_selected":np.r_[data["tau_selected"],data["tau_selected"][rows]],
        "trace_id":np.r_[data["trace_id"],np.char.add("BG-role::",data["trace_id"][rows])],
        "run_names":np.r_[data["run_names"],np.char.add("BG-role::",data["run_names"])],
        "run_index":np.r_[data["run_index"],data["run_index"][rows]+groups]}
    return prepare_source_graph_observations(bundle),np.arange(n,n+len(rows))


def fit_joint_role_target(pack,parameters,*,maxiter=80,config_chunk=128,
        regularization_units=1.,progress=False,checkpoint_callback=None):
    """Fast role coordinate of exactly the same target; cache the fixed physics."""
    import torch
    n=len(pack["record_index"]);dynamic=joint_dynamic_vector(parameters);rp,gp=joint_dynamic_locations(parameters)
    flat=torch.as_tensor(np.r_[dynamic,joint_role_vector(parameters)],dtype=torch.float64)
    no_generation=np.empty(n);mv_generation=np.zeros(n)
    with torch.no_grad():
        for collection,multiview in [(pack["No_batches"],False),(pack["MV_batches"],True)]:
            for batch in collection:
                for start in range(0,len(batch["index"]),int(config_chunk)):
                    at=np.arange(start,min(start+int(config_chunk),len(batch["index"])))
                    _,gen=torch_candidate_scores(flat,parameters,pack,batch,at,multiview)
                    if multiview:mv_generation[batch["index"][at]]=gen.numpy()
                    else:no_generation[batch["index"][at]]=gen.numpy()
    prior=(pack["state_log_prior"]+np.log(parameters["regime_probability"])[pack["regime_index"]]+
        initial_gate_log_prior(parameters)[pack["gate_index"]])
    trajectory_constant=0.
    with torch.no_grad():
        for batch in pack.get("trajectory_batches",[]):
            for start in range(0,len(batch["weight"]),int(config_chunk)):
                at=np.arange(start,min(start+int(config_chunk),len(batch["weight"])))
                trajectory_constant+=float(torch_continuous_trajectory_loss(flat,parameters,batch,at))
    ll=torch.as_tensor(no_generation-prior,dtype=torch.float64)
    pr=torch.as_tensor(prior,dtype=torch.float64)
    bg=torch.as_tensor(no_generation,dtype=torch.float64);mv=torch.as_tensor(mv_generation,dtype=torch.float64)
    initial=joint_role_vector(parameters);last={};history=[];started=time.perf_counter()
    def objective(array):
        role=torch.tensor(array,dtype=torch.float64,requires_grad=True)
        energy,temperature=torch_joint_role_energy(role,pack["features"],pack["phase"],pack["phase_gate"],
            parameters["directed_feature_center"],parameters["directed_feature_scale"])
        score=temperature*ll+pr+energy
        loss,parts=candidate_partition_loss(score,bg,mv,pack)
        loss+=.5*torch.sum(role*role)/float(regularization_units)+trajectory_constant
        loss+=.5*float(np.sum(dynamic[rp:gp+2]**2))/float(regularization_units)
        loss.backward();gradient=role.grad.detach().numpy().copy()
        last.update(value=float(loss.detach()),gradient_max=float(abs(gradient).max()),
            components={**{key:float(v.detach()) for key,v in parts.items()},"trajectory_KL":trajectory_constant})
        return last["value"],gradient
    def callback(array):
        history.append({"iteration":len(history)+1,**last})
        if checkpoint_callback is not None:
            checkpoint_callback(unpack_joint_role(array,parameters),len(history),history[-1])
    before,_=objective(initial)
    fitted=minimize(objective,initial,jac=True,method="L-BFGS-B",
        bounds=[(None,None)]*(len(initial)-1)+[(-12.,12.)],callback=callback,
        options={"maxiter":int(maxiter),"ftol":1e-7,"maxls":20})
    report={"coordinate":"role","initial_objective":before,"final_objective":float(fitted.fun),
        "nit":int(fitted.nit),"success":bool(fitted.success),"message":str(fitted.message),
        "elapsed_s":time.perf_counter()-started,"physics_recomputed_per_role_iteration":False,
        "same_joint_partition_target":True,"last_components":last["components"]}
    if progress:print("JOINT_ROLE_COORDINATE",json.dumps(report),flush=True)
    return unpack_joint_role(fitted.x,parameters),report


def joint_conditional_state_smoother(data,parameters,row,period_pair,modes,regime,initial_gate,parent):
    """Student-scale private moments plus the inferred initial-parent uncertainty."""
    if parameters.get('joint_local_source_coefficients',False):
        from respi_private_moments import private_states
        mm,cc,gg=private_states(data,parameters,np.asarray([row]),np.asarray(period_pair)[None],
            np.asarray(modes)[None],np.asarray([regime]),np.asarray(initial_gate)[None],
            np.zeros((1,8)),np.zeros((1,8,8)))
        return mm[0],cc[0],gg[0]
    t=np.asarray(data["time"],float);observed=np.flatnonzero(data["mask"][row]);u=t[observed]
    tau=float(data["tau_selected"][row]);delta=u[:,None]-u[None,:];n=len(u)
    gain=np.sqrt(np.asarray(parameters["directed_regime_snr"])[regime])
    h=np.asarray(parameters["directed_h2"]);damp=np.asarray(parameters["directed_damping_rate"])
    coherent=np.asarray(parameters["directed_coherence_rate"])
    if parameters.get("joint_cycle_coherence",False):coherent=coherent/np.asarray(period_pair)
    rates=np.where(np.asarray(modes)==2,coherent,parameters["directed_aperiodic_rate"])
    gate=np.asarray(initial_gate,float);group_scale=np.sqrt(parameters["directed_scale_variance"])
    matrix=np.eye(n) if tau<=0. else np.exp(-abs(delta)/tau)
    if parameters.get("joint_cycle_coherence",False):
        layout=source_state_layout(t,[data["mask"][row]],tau)
        basis=joint_quadratic_basis(layout)
        matrix+=basis@basis.T/parameters["joint_quadratic_precision"]
    design=np.zeros((n,8))
    for ss in range(2):
        if modes[ss]==0:continue
        omega=2.*np.pi/period_pair[ss] if modes[ss]==2 else 0.
        envelope=gain[ss]*np.exp(-damp[ss]*u)
        matrix+=np.outer(envelope,envelope)*np.exp(-rates[ss]*abs(delta))*(
            (1-h[ss])*np.cos(omega*delta)+h[ss]*np.cos(2.*omega*delta))
        angle=omega*u;root=np.sqrt([1-h[ss],1-h[ss],h[ss],h[ss]])
        design[:,4*ss:4*ss+4]=(envelope*np.exp(-rates[ss]*u)*group_scale*gate[ss])[:,None]*np.column_stack(
            [np.cos(angle),np.sin(angle),np.cos(2.*angle),np.sin(2.*angle)])*root[None]
    factor=cho_factor(matrix,lower=True,check_finite=False)
    trend=np.column_stack([np.ones(n),(u-.5*(u[0]+u[-1]))/np.ptp(u)])
    inverse=cho_solve(factor,np.eye(n),check_finite=False)
    ix=inverse@trend;beta_covariance=np.linalg.inv(trend.T@ix)
    precision=inverse-ix@beta_covariance@ix.T
    mean_parent=np.asarray(parent["mean"]);cov_parent=np.asarray(parent["covariance"])
    y=data["signal"][row,observed]/parameters["signal_scale"];residual=y-design@mean_parent
    quadratic=float(residual@precision@residual+np.trace(design.T@precision@design@cov_parent))
    sigma=(parameters["directed_scale_df"]*parameters["directed_scale_variance"]+max(quadratic,0.))/(
        parameters["directed_scale_df"]+n-4.)
    output_mean=np.zeros((len(t),2,4));output_cov=np.zeros((len(t),2,4,4));lag=t[:,None]-u[None]
    for ss in range(2):
        if modes[ss]==0:continue
        omega=2.*np.pi/period_pair[ss] if modes[ss]==2 else 0.
        shape=np.asarray([1-h[ss],1-h[ss],h[ss],h[ss]])
        cross=np.stack([shape[0]*np.cos(omega*lag),-shape[1]*np.sin(omega*lag),
            shape[2]*np.cos(2.*omega*lag),-shape[3]*np.sin(2.*omega*lag)],axis=1)
        cross*=np.exp(-rates[ss]*abs(lag))[:,None]*gain[ss]*np.exp(-damp[ss]*u)[None,None]
        a=np.zeros((len(t),4,8))
        for j in range(2):
            angle=(j+1)*omega*t;decay=np.exp(-rates[ss]*t)*group_scale*gate[ss]*np.sqrt(shape[2*j])
            at=4*ss+2*j
            a[:,2*j,at]=decay*np.cos(angle);a[:,2*j,at+1]=decay*np.sin(angle)
            a[:,2*j+1,at]=-decay*np.sin(angle);a[:,2*j+1,at+1]=decay*np.cos(angle)
        projection=np.einsum("tki,ij->tkj",cross,precision,optimize=True)
        output_mean[:,ss]=np.einsum("tki,i->tk",a,mean_parent,optimize=True)+projection@residual
        correction=a-projection@design
        private=np.diag(shape)[None]-np.einsum("tki,tli->tkl",projection,cross,optimize=True)
        output_cov[:,ss]=sigma*private+np.einsum("tki,ij,tlj->tkl",correction,cov_parent,correction,optimize=True)
        output_cov[:,ss]=.5*(output_cov[:,ss]+np.swapaxes(output_cov[:,ss],-1,-2))
    return output_mean,output_cov,gain


def predict_joint_trajectory_runs(data,parameters,*,maxiter=900,tolerance=1e-8,
        progress=False,prediction_mask=None):
    """Exact complete-run inference; retain only the declared low-dimensional outputs."""
    from respi_source_graph import _directed_data_subset
    n=len(data["trace_id"]);g=len(data["run_names"])
    selected=np.ones(n,bool) if prediction_mask is None else np.asarray(prediction_mask,bool)
    runs=np.unique(data["run_index"][selected]);cached=data.get("_joint_trajectory_cached")
    saved_context=cached["context"] if cached is not None and cached["owner"] is parameters else None
    states=directed_period_states(data["period"],bool(parameters.get("directed_background_enabled",True)))
    result={"trace_id":data["trace_id"],"run_names":data["run_names"],"run_index":data["run_index"],
        "context_summary":[],"graph":make_source_graph(data,"paired_individual_sources")}
    identities={"trace_id","run_names","run_index","context_summary","graph"}
    group_fields={"group_mean","foreground_coherence_posterior",
        "foreground_group_initial_mean","background_group_initial_mean",
        "foreground_group_initial_covariance","background_group_initial_covariance"}
    for run in runs:
        rows=np.flatnonzero(data["run_index"]==run)
        current=_directed_data_subset(data,rows)
        if saved_context is not None:
            features,phase,gate=joint_role_features(current,parameters,states)[:3]
            batches=build_joint_no_batches(current,parameters,states)
            scores,_=frozen_parent_full_scores(current,parameters,states,batches,features,phase,gate,saved_context["parent"])
            probability=np.exp(scores-logsumexp(scores,axis=(1,2,3),keepdims=True))
            current["_joint_trajectory_cached"]={"owner":parameters,"context":{
                "posterior":probability,"parent":saved_context["parent"]}}
            del features,phase,gate,batches,scores,probability
        part=predict_joint_trajectory_observations(current,parameters,maxiter=maxiter,tolerance=tolerance,
            progress=progress,prediction_mask=selected[rows],streaming=False)
        result["context_summary"].extend(part["context_summary"])
        for key,value in part.items():
            if key in identities:continue
            value=np.asarray(value)
            if key in group_fields:
                if key not in result:result[key]=np.full((g,)+value.shape[1:],np.nan)
                result[key][run]=value[run]
            else:
                if key not in result:result[key]=np.full((n,)+value.shape[1:],np.nan)
                result[key][rows]=value
        if progress:print("JOINT_COMPLETE_RUN_STREAM",int(run),len(rows),"original_records_retained",True,flush=True)
        del current,part
    return result

def predict_joint_trajectory_observations(data,parameters,*,maxiter=900,tolerance=1e-8,
        progress=False,prediction_mask=None,streaming=None):
    if streaming is None:streaming=bool(parameters.get("joint_streaming",False))
    if streaming:
        return predict_joint_trajectory_runs(data,parameters,maxiter=maxiter,tolerance=tolerance,
            progress=progress,prediction_mask=prediction_mask)
    from respi_source_graph import directed_period_projection,directed_snr_trajectory_quadrature
    n=len(data["trace_id"]);p=len(data["period"]);g=len(data["run_names"])
    selected=np.ones(n,bool) if prediction_mask is None else np.asarray(prediction_mask,bool)
    runs=np.unique(data["run_index"][selected]);rows=np.flatnonzero(np.isin(data["run_index"],runs))
    states=directed_period_states(data["period"],bool(parameters.get("directed_background_enabled",True)))
    cached=data.get("_joint_trajectory_cached")
    if cached is not None and cached["owner"] is parameters:
        context=cached["context"]
    else:
        features,phase,gate=joint_role_features(data,parameters,states)[:3]
        batches=build_joint_no_batches(data,parameters,states,rows)
        context=infer_joint_no_contexts(data,parameters,states,batches,features,phase,gate)
    joint=context["posterior"][rows]
    source_probability=joint.sum(axis=(2,3))
    pf=source_probability@directed_period_projection(states,data["period"],"foreground")
    pb=source_probability@directed_period_projection(states,data["period"],"background")
    fmode=states["foreground_mode"];bmode=states["background_mode"]
    fa=source_probability@(fmode>0);ba=source_probability@(bmode>0)
    fr=source_probability@(fmode==2);br=source_probability@(bmode==2)
    gate_probability=np.einsum("nsc,cj->nj",joint.sum(axis=2),INITIAL_GATE,optimize=True)
    regime=joint.sum(axis=(1,3));activity=np.zeros((len(rows),4))
    bit=(fmode>0).astype(int)+2*(bmode>0).astype(int)
    for mark in range(4):activity[:,mark]=source_probability[:,bit==mark].sum(axis=1)
    foreground=np.full((n,p),np.nan);background=foreground.copy();foreground[rows]=pf;background[rows]=pb
    continuous=bool(parameters.get("joint_cycle_coherence",False))
    estimate=joint_period_quantiles(data["period"],foreground,[.5])[:,0] if continuous else foreground@data["period"]
    mean=np.full(g,np.nan);coherence=np.full((g,2),np.nan);reports=[]
    fgroup=np.full((g,4),np.nan);bgroup=fgroup.copy()
    fgcov=np.full((g,4,4),np.nan);bgcov=fgcov.copy()
    for run in runs:
        mean[run]=np.mean(estimate[data["run_index"]==run]);at=np.flatnonzero(data["run_index"][rows]==run)
        probability=float(np.mean(gate_probability[at,0]));coherence[run]=[1.-probability,probability]
        parent=context["parent"][int(run)]
        if parameters.get('joint_local_source_coefficients',False):
            report={'run':str(data['run_names'][run]),'n_record':len(at),'initial_coefficient_law':'record-local NIG',
                'FG_initial_gate_mean':probability,'BG_initial_gate_mean':float(np.mean(gate_probability[at,1])),
                'shared_run_coefficient':False,'global_coherent_sd':np.exp(parameters['joint_local_source_log_kappa']).tolist()}
        else:
            fgroup[run]=parent['mean'][:4];bgroup[run]=parent['mean'][4:]
            fgcov[run]=parent['covariance'][:4,:4];bgcov[run]=parent['covariance'][4:,4:]
            report={"run":str(data["run_names"][run]),"n_record":len(at),"initial_parent_reference_inputs":0,
                "FG_initial_gate_mean":probability,"BG_initial_gate_mean":float(np.mean(gate_probability[at,1])),
                "initial_parent_mean":parent["mean"].tolist(),"initial_parent_covariance":parent["covariance"].tolist()}
        reports.append(report)
        if progress:print("JOINT_TRAJECTORY_NO_CONTEXT",json.dumps(report),flush=True)
    output={"posterior":foreground,"background_period_posterior":background,"estimate":estimate,"group_mean":mean,
        "deviation":estimate-mean[data["run_index"]],"trace_id":data["trace_id"],
        "run_names":data["run_names"],"run_index":data["run_index"],
        "foreground_coherence_posterior":coherence,"context_summary":reports,
        "graph":make_source_graph(data,"paired_individual_sources"),
        "foreground_group_initial_mean":fgroup,"background_group_initial_mean":bgroup,
        "foreground_group_initial_covariance":fgcov,"background_group_initial_covariance":bgcov}
    for name,value in [("foreground_null_probability",1.-fa),("background_null_probability",1.-ba),
                       ("regime_posterior",regime),("activity_posterior",activity)]:
        array=np.full((n,)+np.asarray(value).shape[1:],np.nan);array[rows]=value;output[name]=array
    def smoother(current,params,row,period_pair,modes,flat_component):
        regime_index=int(flat_component//4);gate_index=int(flat_component%4)
        parent=context["parent"][int(current["run_index"][row])]
        return joint_conditional_state_smoother(current,params,row,period_pair,modes,regime_index,
            INITIAL_GATE[gate_index],parent)
    trajectories=directed_snr_trajectory_quadrature(data,parameters,rows,states,
        joint.reshape(len(rows),len(fmode),-1),k=8,smoother=smoother)
    for key,value in trajectories.items():
        array=np.full((n,)+value.shape[1:],np.nan);array[rows]=value;output[key]=array
    for ss,name,mass,active,rhythmic in [(0,"foreground",pf,fa,fr),(1,"background",pb,ba,br)]:
        if continuous:
            quantiles=joint_period_quantiles(data["period"],mass,[.025,.05,.5,.95,.975])
            edges=np.r_[data["period"][0],.5*(data["period"][:-1]+data["period"][1:]),data["period"][-1]]
            cell_mean=.5*(edges[:-1]+edges[1:])
            cell_second=(edges[:-1]**2+edges[:-1]*edges[1:]+edges[1:]**2)/3.
            variance=mass@cell_second-(mass@cell_mean)**2
            interval90=quantiles[:,[1,3]];interval95=quantiles[:,[0,4]];point=quantiles[:,2]
        else:
            variance=mass@(data["period"]**2)-(mass@data["period"])**2
            cdf=np.cumsum(mass,axis=1);levels=np.asarray([.025,.05,.95,.975])
            at=np.sum(cdf[:,:,None]<levels[None,None],axis=1).clip(0,p-1)
            interval90=data["period"][at[:,[1,2]]];interval95=data["period"][at[:,[0,3]]];point=mass@data["period"]
        values={"active_prob":active,"rhythmicity_prob":rhythmic,
            "period_point_estimate":point,
            "period_sd":np.sqrt(np.maximum(variance,0.)),"period_interval_90":interval90,
            "period_interval_95":interval95,
            "phase_reference_rad":trajectories[name+"_phase_instantaneous_rad"][:,0],
            "initial_phase_gate_prob":gate_probability[:,ss],
            "damping_rate":np.full(len(rows),parameters["directed_damping_rate"][ss]),
            "coherence_rate":np.full(len(rows),parameters["directed_coherence_rate"][ss])/(point if continuous else 1.)}
        if continuous:values["coherence_per_cycle"]=np.full(len(rows),parameters["directed_coherence_rate"][ss])
        for key,value in values.items():
            array=np.full((n,)+np.asarray(value).shape[1:],np.nan);array[rows]=value;output[name+"_"+key]=array
    return output


def _joint_record_index(batches):
    result={}
    for batch in batches:
        for j,row in enumerate(batch["record_index"]):
            result[int(row)]={"layout":batch["layout"],"values":batch["values"][j]}
    return result


def joint_training_records_streamed(data,work,parameters,states,training_rows,aux_rows,bg_rows,
        foreground_map,background_map,reference,qualified,bg_reference,bg_qualified,
        source,unit,bg_source,*,statistics=None,keep_records=True,progress=False):
    """Same full E step, complete runs, global weights, and lossless sparse records."""
    from respi_source_graph import _directed_data_subset
    n=len(data["trace_id"]);nw=len(work["trace_id"]);order=np.r_[training_rows,aux_rows].astype(int)
    lookup=np.full(nw,-1,int);lookup[order]=np.arange(len(order))
    target_reference=np.full(nw,np.nan);target_background=np.full(nw,np.nan)
    fq=np.zeros(nw,bool);bq=np.zeros(nw,bool);kind=np.repeat("mixture",nw)
    target_reference[training_rows]=reference[training_rows];fq[training_rows]=qualified[training_rows]
    target_background[training_rows]=bg_reference[training_rows];bq[training_rows]=bg_qualified[training_rows]
    target_background[aux_rows]=bg_reference[bg_rows];bq[aux_rows]=bg_qualified[bg_rows];kind[aux_rows]="background"
    if statistics is None:statistics=directed_observation_statistics(work)
    modes=np.asarray([list(parameters["directed_feature_names"]).index(name) for name in
        ("FG_aperiodic","FG_periodic","BG_aperiodic","BG_periodic","both_contributing")])
    records={};diagnostics={};parents={};reports=[];labelled=np.zeros(len(order),bool)
    has_teacher=np.zeros(len(order),bool);swap_record=np.zeros(len(order),bool)
    scaled=dict(data,signal_scale=parameters["signal_scale"])
    runs=np.unique(work["run_index"])
    for number,run in enumerate(runs):
        rows=np.flatnonzero(work["run_index"]==run);current=_directed_data_subset(work,rows)
        features,phase,gate,names=joint_role_features(current,parameters,states,
            statistics=joint_observation_statistics_subset(statistics,rows))
        auxiliary=np.flatnonzero(rows>=n)
        features[auxiliary[:,None,None],np.arange(features.shape[1])[None,:,None],modes[None,None,:]]=0.
        batches=build_joint_no_batches(current,parameters,states)
        context=infer_joint_no_contexts(current,parameters,states,batches,features,phase,gate)
        parents.update(context["parent"]);reports.extend(context["reports"])
        wanted=np.flatnonzero(lookup[rows]>=0)
        if not len(wanted):
            del current,features,phase,gate,batches,context
            continue
        target,swapped,swap_flag,uniform=directed_supervision(
            {"period":parameters["period"],"trace_id":work["trace_id"][rows]},states,
            target_reference[rows],fq[rows],target_background[rows],bq[rows],kind[rows])
        teacher_positions=[int(j) for j in wanted if int(rows[j])<n and
            (int(rows[j]) in foreground_map or int(rows[j]) in background_map)]
        requests=[]
        for j in teacher_positions:
            row=int(rows[j]);foreground=foreground_map.get(row);background=background_map.get(row)
            constraint=target[j].copy()
            if foreground is not None:constraint[states["foreground_mode"]==0]=-np.inf
            if background is not None:constraint[states["background_mode"]==0]=-np.inf
            layout,values,_=joint_record_layout(scaled,row,foreground,background)
            requests.append({"layout":layout,"values":values,
                "allowed_index":np.flatnonzero(np.isfinite(constraint))})
        geometry=joint_multiview_statistics(parameters,states,requests);teachers={}
        parent=context["parent"][int(run)]
        for i,j in enumerate(teacher_positions):
            row=int(rows[j])
            teachers[j]=joint_multiview_teacher(data,parameters,states,row,foreground_map.get(row),
                background_map.get(row),target[j],parent,statistics=geometry[i])
        del geometry,requests
        messages=_joint_record_index(batches)
        for j in wanted:
            row=int(rows[j]);record_index=int(lookup[row]);teacher=teachers.get(int(j))
            labelled[record_index]=np.any(~np.isfinite(target[j]))
            has_teacher[record_index]=teacher is not None;swap_record[record_index]=swap_flag[j]
            if teacher is not None:
                positive=teacher["posterior"]>0.;teacher_log=teacher["logits"]-teacher["log_normalizer"]
                no_score=context["logits"][j];no_log=no_score-logsumexp(no_score)
                exact_kl=float(np.sum(teacher["posterior"][positive]*(teacher_log[positive]-no_log[positive])))
                diagnostics[row]={"trace_id":str(work["trace_id"][row]),"KL_mv_to_No":exact_kl,
                    "teacher_evaluated_states":teacher["evaluated_states"],
                    "joint_observed_points":teacher["layout"]["n_observed"]}
            if keep_records:
                candidate=compact_joint_candidates(states,context["logits"][j],target[j],swapped[j],teacher)
                selected=candidate["state_index"];message=messages[int(j)]
                records[row]={"row":row,"candidate":candidate,"teacher":joint_teacher_sparse(teacher),
                    "parent":parent,"target_full":target[j].copy(),"swap_full":swapped[j].copy(),
                    "selected_features":features[j,selected].copy(),"selected_phase":phase[j,selected].copy(),
                    "selected_gate":gate[j,selected].copy(),"layout":message["layout"],
                    "values":np.asarray(message["values"]).copy()}
        if progress and (number==0 or (number+1)%32==0 or number+1==len(runs)):
            print("JOINT_STREAM_COMPLETE_RUN_E",number+1,len(runs),"records",len(records),flush=True)
        del current,features,phase,gate,batches,context,teachers,messages,target,swapped
    ids=np.r_[source[training_rows],bg_source[bg_rows]];units=np.r_[unit[training_rows],unit[bg_rows]]
    wl=np.zeros(len(order));wl[labelled]=_weights(ids[labelled],units[labelled])
    wm=np.zeros(len(order))
    if has_teacher.any():wm[has_teacher]=_weights(ids[has_teacher],units[has_teacher])
    wg=np.zeros(len(order));original=order<n;wg[original]=_weights(ids[original],units[original])
    wb=np.zeros(len(order));is_bg=order>=n
    if is_bg.any():wb[is_bg]=_weights(ids[is_bg],units[is_bg])
    independent_units=max(1,len(np.unique(unit[training_rows])))
    weights={"label_weight":wl,"swap_record_weight":wl*swap_record,"multiview_weight":wm,
        "uniform_weight":wb,"generative_weight":wg,"generative_alpha":1./independent_units}
    if parameters.get("joint_continuous_teacher",False):weights["trust_weight"]=wg.copy()
    ordered=[records[int(row)] for row in order] if keep_records else []
    teacher_diagnostics=[diagnostics[int(row)] for row in order if int(row) in diagnostics]
    counts={"labelled_rows":int(labelled.sum()),"original_No_rows":len(training_rows),
        "typed_BG_rows":len(aux_rows),"paired_teacher_rows":int(has_teacher.sum()),"independent_units":independent_units}
    return ordered,weights,teacher_diagnostics,counts,{"parent":parents,"reports":reports}

def joint_training_records(data,work,parameters,states,training_rows,aux_rows,bg_rows,
        foreground_map,background_map,reference,qualified,bg_reference,bg_qualified,
        source,unit,bg_source,features,phase,gate,context,batches):
    n=len(data["trace_id"]);nw=len(work["trace_id"]);rows=np.r_[training_rows,aux_rows].astype(int)
    target_reference=np.full(nw,np.nan);target_background=np.full(nw,np.nan)
    fq=np.zeros(nw,bool);bq=np.zeros(nw,bool);kind=np.repeat("mixture",nw)
    target_reference[training_rows]=reference[training_rows];fq[training_rows]=qualified[training_rows]
    target_background[training_rows]=bg_reference[training_rows];bq[training_rows]=bg_qualified[training_rows]
    if len(aux_rows):
        target_background[aux_rows]=bg_reference[bg_rows];bq[aux_rows]=bg_qualified[bg_rows];kind[aux_rows]="background"
    target,swapped,swap_flag,uniform=directed_supervision({"period":parameters["period"],"trace_id":work["trace_id"]},
        states,target_reference,fq,target_background,bq,kind)
    row_message=_joint_record_index(batches);records=[];teacher_diagnostics=[]
    teacher_rows=[int(row) for row in training_rows
        if int(row) in foreground_map or int(row) in background_map]
    requests=[];scaled=dict(data,signal_scale=parameters["signal_scale"])
    for row in teacher_rows:
        foreground=foreground_map.get(row);background=background_map.get(row)
        constraint=np.asarray(target[row],float).copy()
        if foreground is not None:constraint[states["foreground_mode"]==0]=-np.inf
        if background is not None:constraint[states["background_mode"]==0]=-np.inf
        layout,values,_=joint_record_layout(scaled,row,foreground,background)
        requests.append({"layout":layout,"values":values,
            "allowed_index":np.flatnonzero(np.isfinite(constraint))})
    statistics=joint_multiview_statistics(parameters,states,requests)
    teachers={}
    for i,row in enumerate(teacher_rows):
        parent=context["parent"][int(work["run_index"][row])]
        teachers[row]=joint_multiview_teacher(data,parameters,states,row,foreground_map.get(row),
            background_map.get(row),target[row],parent,statistics=statistics[i])
    del statistics,requests
    for row in rows:
        parent=context["parent"][int(work["run_index"][row])];teacher=None
        teacher=teachers.get(int(row))
        if teacher is not None:
            positive=teacher["posterior"]>0.;teacher_log=teacher["logits"]-teacher["log_normalizer"]
            no_score=context["logits"][row];no_log=no_score-logsumexp(no_score)
            exact_kl=float(np.sum(teacher["posterior"][positive]*(teacher_log[positive]-no_log[positive])))
            teacher_diagnostics.append({"trace_id":str(work["trace_id"][row]),"KL_mv_to_No":exact_kl,
                "teacher_evaluated_states":teacher["evaluated_states"],
                "joint_observed_points":teacher["layout"]["n_observed"]})
        candidate=compact_joint_candidates(states,context["logits"][row],target[row],swapped[row],teacher)
        record={"row":int(row),"candidate":candidate,"teacher":teacher,"parent":parent,
            "target_full":target[row],"swap_full":swapped[row],"no_logits_full":context["logits"][row],
            "features":features[row],"phase":phase[row],"gate":gate[row],**row_message[int(row)]}
        records.append(record)
    ids=np.r_[source[training_rows],bg_source[bg_rows]];units=np.r_[unit[training_rows],unit[bg_rows]]
    labelled=np.any(~np.isfinite(target[rows]),axis=1);has_teacher=np.asarray([a["teacher"] is not None for a in records])
    wl=np.zeros(len(rows));wl[labelled]=_weights(ids[labelled],units[labelled])
    wm=np.zeros(len(rows))
    if has_teacher.any():wm[has_teacher]=_weights(ids[has_teacher],units[has_teacher])
    wg=np.zeros(len(rows));original=rows<n
    wg[original]=_weights(ids[original],units[original])
    wb=np.zeros(len(rows));is_bg=rows>=n
    if is_bg.any():wb[is_bg]=_weights(ids[is_bg],units[is_bg])
    independent_units=max(1,len(np.unique(unit[training_rows])))
    weights={"label_weight":wl,"swap_record_weight":wl*swap_flag[rows],"multiview_weight":wm,
        "uniform_weight":wb,"generative_weight":wg,"generative_alpha":1./independent_units}
    if parameters.get("joint_continuous_teacher",False):weights["trust_weight"]=wg.copy()
    return records,weights,teacher_diagnostics,{"labelled_rows":int(labelled.sum()),
        "original_No_rows":len(training_rows),"typed_BG_rows":len(aux_rows),
        "paired_teacher_rows":int(has_teacher.sum()),"independent_units":independent_units}


def fit_joint_trajectory(data,*,training,reference,qualified,fg_rows,fg_values,
        bg_reference,bg_qualified,bg_rows,bg_values,initial_parameters,
        initial_reference_metadata=None,maxiter=900,progress=False,checkpoint_path=None,
        source_id=None,unit=None,bg_source_id=None,model_revision=8,streaming=False,stream_rows_per_chunk=512):
    from respi_source_graph import _save_source_state_training,_load_source_state_training
    generation=REFERENCE_TRAJECTORY_GENERATION if int(model_revision)==9 else JOINT_TRAJECTORY_GENERATION
    training=np.asarray(training,bool);rows=np.flatnonzero(training)
    fg_rows=np.asarray(fg_rows,int);bg_rows=np.asarray(bg_rows,int)
    source=np.asarray(data["trace_id"] if source_id is None else source_id).astype(str)
    units=np.asarray(data["run_index"] if unit is None else unit).astype(str)
    bg_source=np.asarray(source if bg_source_id is None else bg_source_id).astype(str)
    assert np.all(training[fg_rows]) and np.all(training[bg_rows])
    identity=(data["trace_id"][rows],data["trace_id"][fg_rows],data["trace_id"][bg_rows])
    checkpoint=None if checkpoint_path is None else Path(checkpoint_path);saved={}
    if checkpoint is not None and checkpoint.is_file():
        parameters,saved,_=_load_source_state_training(checkpoint,*identity,maxiter)
        assert saved["generation"]==generation
        if saved["phase"]=="trained":
            if streaming:parameters["joint_streaming"]=True
            return parameters,saved["summary"]
        init_report=saved["initialization"];history=saved.get("history",[]);used=int(saved["used"])
        first_outer=int(saved.get("next_outer",saved.get("outer",0)))
        if progress:print("JOINT_TRAJECTORY_PARAMETER_CONTINUATION",saved["phase"],"outer",first_outer,
            "used",used,"proposal_and_parent_refresh",True,flush=True)
    else:
        parameters,init_report=initialize_joint_trajectory(data,training=training,reference=reference,
            qualified=qualified,bg_reference=bg_reference,bg_qualified=bg_qualified,
            source=source,unit=units,bg_source=bg_source,fg_rows=fg_rows,fg_values=fg_values,
            bg_rows=bg_rows,bg_values=bg_values,initial_parameters=initial_parameters,
            initial_metadata=initial_reference_metadata,maxiter=maxiter,progress=progress)
        if int(model_revision)==9:parameters=upgrade_reference_trajectory_parameters(parameters)
        history=[];used=int(init_report["used_optimizer_iterations"]);first_outer=0
        if checkpoint is not None:
            _save_source_state_training(checkpoint,parameters,{"generation":generation,
                "phase":"initialized","next_outer":0,"used":used,"initialization":init_report,"history":[]},
                {},*identity,maxiter)
    parameters["joint_dynamic_coordinates"]=("log_positive_gain_and_rates_harmonic_angle" if int(model_revision)==9 else "measurement_amplitude_and_harmonic_angle_v1")
    work,aux=append_background_role_views(data,bg_rows,bg_values)
    states=directed_period_states(data["period"],bool(parameters.get("directed_background_enabled",True)))
    streaming=bool(streaming or parameters.get("joint_streaming",False) or parameters.get('joint_local_source_coefficients',False))
    observation_statistics=directed_observation_statistics(work) if streaming else None
    if streaming:
        assert int(model_revision)==9
        parameters["joint_streaming"]=True
        names=list(parameters["directed_feature_names"]) if "directed_feature_names" in parameters else None
    else:
        features,phase,gate,names=joint_role_features(work,parameters,states)
        mode_columns=np.asarray([names.index(k) for k in ["FG_aperiodic","FG_periodic","BG_aperiodic",
            "BG_periodic","both_contributing"]])
        if len(aux):features[aux[:,None,None],np.arange(features.shape[1])[None,:,None],mode_columns[None,None,:]]=0.
    fg_map={int(j):value for j,value in zip(fg_rows,fg_values)}
    bg_map={int(j):value for j,value in zip(bg_rows,bg_values)}
    training_records=np.r_[rows,aux]
    ids=np.r_[source[rows],bg_source[bg_rows]];uu=np.r_[units[rows],units[bg_rows]]
    participant=np.r_[qualified[rows]|bg_qualified[rows]|np.isin(rows,np.r_[fg_rows,bg_rows]),
        np.ones(len(aux),bool)]
    if "directed_field_coefficient" not in parameters:
        weight=_weights(ids[participant],uu[participant])
        if streaming:
            center,scale,names=joint_role_normalization_streamed(work,parameters,states,
                training_records[participant],weight,aux,chunk_rows=stream_rows_per_chunk,
                statistics=observation_statistics)
        else:
            x=features[training_records[participant]]
            center=np.einsum("n,nsd->d",weight,x,optimize=True)/x.shape[1]
            variance=np.einsum("n,nsd->d",weight,(x-center)**2,optimize=True)/x.shape[1]
            scale=np.sqrt(variance);scale=np.where(scale>np.finfo(float).eps,scale,1.)
        parameters.update(directed_feature_names=np.asarray(names),directed_feature_center=center,
            directed_feature_scale=scale,directed_field_coefficient=np.zeros(len(names)),
            directed_phase_coefficient=np.zeros((2,2)),directed_phase_gate=np.zeros((2,3)),
            directed_temperature=1.)
    assert list(parameters["directed_feature_names"])==names
    from threadpoolctl import threadpool_limits
    last_teachers=[];last_counts={};geometry_cache={}
    with threadpool_limits(limits=1,user_api="blas"):
        for outer in range(first_outer,3 if int(model_revision)==9 else 2):
            started=time.perf_counter()
            if streaming:
                records,weights,teacher_info,counts,context=joint_training_records_streamed(data,work,
                    parameters,states,rows,aux,bg_rows,fg_map,bg_map,reference,qualified,bg_reference,
                    bg_qualified,source,units,bg_source,statistics=observation_statistics,progress=progress)
            else:
                batches=(geometry_cache["batches"] if geometry_cache.get("owner") is parameters
                    else build_joint_no_batches(work,parameters,states))
                context=infer_joint_no_contexts(work,parameters,states,batches,features,phase,gate)
                records,weights,teacher_info,counts=joint_training_records(data,work,parameters,states,rows,aux,bg_rows,
                    fg_map,bg_map,reference,qualified,bg_reference,bg_qualified,source,units,bg_source,
                    features,phase,gate,context,batches)
            pack=pack_joint_candidates(records,states,parameters,weights)
            if int(model_revision)==9:pack=attach_continuous_trajectory_targets(pack,records,states,parameters)
            before_parameters=parameters
            if progress:print("JOINT_FULL_GRID_TEACHER_REFRESH",json.dumps({"outer":outer,**counts,
                "full_source_states":len(states["foreground_index"]),"regimes":5,"initial_gates":4,
                "candidate_configurations":len(pack["record_index"]),
                "mean_teacher_KL":float(np.mean([x["KL_mv_to_No"] for x in teacher_info])) if teacher_info else None,
                "elapsed_s":time.perf_counter()-started}),flush=True)
            base_used=used
            def role_checkpoint(updated,iteration,record):
                if checkpoint is not None:
                    _save_source_state_training(checkpoint,updated,{"generation":generation,
                        "phase":"partial_role_coordinate","outer":outer,"used":base_used+iteration,
                        "initialization":init_report,"history":history,"last_iterate":record,
                        "continuation":"saved parameters and budget; refresh full No/teacher proposals on resume"},
                        {},*identity,maxiter)
            parameters,role_report=fit_joint_role_target(pack,parameters,maxiter=min(80,max(1,maxiter-used)),
                regularization_units=counts["independent_units"],progress=progress,checkpoint_callback=role_checkpoint)
            used+=role_report["nit"];base_used=used
            def dynamic_checkpoint(updated,iteration,record):
                if checkpoint is not None:
                    _save_source_state_training(checkpoint,updated,{"generation":generation,
                        "phase":"partial_dynamic_coordinate","outer":outer,"used":base_used+iteration,
                        "initialization":init_report,"history":history,"last_iterate":record,
                        "continuation":"saved parameters and budget; refresh full No/teacher proposals on resume"},
                        {},*identity,maxiter)
            parameters,dynamic_report=fit_joint_partition_target(pack,parameters,
                maxiter=min(40,max(1,maxiter-used)),regularization_units=counts["independent_units"],
                progress=progress,checkpoint_callback=dynamic_checkpoint,train_block="dynamic")
            used+=dynamic_report["nit"]
            step_report=None
            if int(model_revision)==9:
                if streaming:
                    parameters,step_report=reference_full_grid_step_streamed(work,before_parameters,parameters,states,
                        context,records,pack,counts["independent_units"],aux,statistics=observation_statistics,progress=progress)
                else:
                    parameters,step_report=reference_full_grid_step(work,before_parameters,parameters,states,batches,
                        features,phase,gate,context,records,pack,counts["independent_units"],progress=progress,geometry_cache=geometry_cache)
            report={"outer":outer,"role":role_report,"dynamic":dynamic_report,"full_grid_step":step_report,
                "trajectory_diagnostics":pack.get("trajectory_diagnostics",[]),"counts":counts,
                "teacher_diagnostics":teacher_info,"elapsed_s":time.perf_counter()-started,"used":used}
            history.append(report);last_teachers=teacher_info;last_counts=counts
            if checkpoint is not None:
                _save_source_state_training(checkpoint,parameters,{"generation":generation,
                    "phase":"coordinate_complete","next_outer":outer+1,"used":used,
                    "initialization":init_report,"history":history},{},*identity,maxiter)
            if streaming:del records,pack
            if step_report is not None and step_report["accepted_fraction"]==0.:break
        # Final No-only parent and joint posterior, after the last parameter step.
        if streaming:
            records,weights,teacher_info,counts,context=joint_training_records_streamed(data,work,
                parameters,states,rows,aux,bg_rows,fg_map,bg_map,reference,qualified,bg_reference,
                bg_qualified,source,units,bg_source,statistics=observation_statistics,keep_records=False,progress=progress)
        else:
            batches=(geometry_cache["batches"] if geometry_cache.get("owner") is parameters
                else build_joint_no_batches(work,parameters,states))
            context=infer_joint_no_contexts(work,parameters,states,batches,features,phase,gate)
            records,weights,teacher_info,counts=joint_training_records(data,work,parameters,states,rows,aux,bg_rows,
                fg_map,bg_map,reference,qualified,bg_reference,bg_qualified,source,units,bg_source,
                features,phase,gate,context,batches)
    summary={"source_graph_generation":generation,
        "training_rows":len(rows),"foreground_wave_rows":len(fg_rows),"background_wave_rows":len(bg_rows),
        "reference_query_rows_used":0,"initialization":init_report,"joint_training_history":history,
        "final_teacher_diagnostics":teacher_info,"final_teacher_KL_mean":
            float(np.mean([x["KL_mv_to_No"] for x in teacher_info])) if teacher_info else None,
        "counts":counts,"total_optimizer_iterations":used,"training_optimizer_budget":int(maxiter),
        "No_only_initial_parents":context["reports"][:len(data["run_names"])],
        "objective":"one target: label partitions + swap + joint-trajectory teacher KL + BG uniform + weak joint evidence",
        "partition_quadrature":"one common positive label/swap-stratified measure; label probability <= 1 at every parameter value",
        "No_likelihood_ownership":"one generative factor per physical No; paired legal source channels share its trajectory",
        "typed_BG_examples":"conditional role labels only; no duplicated generative No factor",
        "population_prior":"independent-unit location-scale Student-t; wave-only references retain measurement densities",
        "initial_parent":("record-local gated 8D coherent coefficients analytically integrated by the joint NIG law" if parameters.get('joint_local_source_coefficients',False) else "run-level gated 8D Gaussian initial mean; all later source innovations private"),
        "source_private_correlation":"unit stationary before identifiable record scale and measurement gains",
        "state_trajectory_readout":("K8 joint clock/regime/gate quadrature with the same local NIG m/M/S posterior" if parameters.get('joint_local_source_coefficients',False) else "K8 joint state/regime/initial-gate quadrature with parent covariance and Student scale"),
        "dynamic_gradient":"supervised positive-versus-negative partitions, not only unconditional reconstruction",
        "nu_0":parameters["directed_scale_df"],"s0_squared":parameters["directed_scale_variance"],
        "regime_snr":parameters["directed_regime_snr"].tolist(),
        "reference_projection":joint_reference_projection(parameters).tolist(),
        "continuous_source_teacher":bool(parameters.get("joint_continuous_teacher",False)),
        "step_consistency":("full original grid with frozen teacher target and locally reintegrated coefficients at every trial" if parameters.get('joint_local_source_coefficients',False) else "full original grid with frozen parent/teacher target; backtracked in parameter coordinates" if int(model_revision)==9 else "candidate target"),
        "deterministic_damping_rate":parameters["directed_damping_rate"].tolist(),
        "coherence_parameterization":parameters.get("coherence_parameterization","physical_time_rate"),
        "coherence_per_cycle":parameters["directed_coherence_rate"].tolist() if parameters.get("joint_cycle_coherence",False) else None,
        "stochastic_coherence_rate":None if parameters.get("joint_cycle_coherence",False) else parameters["directed_coherence_rate"].tolist(),
        "physical_coherence_readout":"coherence_per_cycle / source_period_point_estimate" if parameters.get("joint_cycle_coherence",False) else "physical time rate",
        "quadratic_drift_precision":parameters.get("joint_quadratic_precision"),
        "point_readout":"bounded continuous-cell posterior median" if parameters.get("joint_cycle_coherence",False) else "period expectation"}
    assert used<=int(maxiter)
    if checkpoint is not None:
        _save_source_state_training(checkpoint,parameters,{"generation":generation,
            "phase":"trained","summary":summary},{},*identity,maxiter)
    data["_joint_trajectory_cached"]={"owner":parameters,"context":context}
    return parameters,summary


def reference_geometry_numpy(layout,values,parameters,period_pair,modes,regime,initial_gate,parent):
    """Dense reference for the same physical multi-view covariance."""
    t=np.asarray(layout["time"])[layout["observed"]];actual=layout["views"][layout["obs_view"]]
    delta=t[:,None]-t[None];absolute=abs(delta);n=len(t)
    noise=np.r_[1.,parameters["joint_reference_noise"]][actual]
    tau=layout["tau"][layout["obs_view"]]
    correlation=np.zeros((n,n))
    for view in np.unique(actual):
        ix=np.flatnonzero(actual==view);tv=float(tau[ix[0]])
        correlation[np.ix_(ix,ix)]=np.eye(len(ix)) if tv<=0. else np.exp(-absolute[np.ix_(ix,ix)]/tv)
    matrix=noise[:,None]*correlation
    if parameters.get("joint_cycle_coherence",False):
        basis=joint_quadratic_basis(layout)
        noise_by_view=np.r_[1.,parameters["joint_reference_noise"]][layout["views"]]
        matrix+=(basis*noise_by_view[None])@basis.T/parameters["joint_quadratic_precision"]
    weights=np.zeros((n,2,4));design=np.zeros((n,8))
    amplitude=np.sqrt(parameters["directed_regime_snr"][regime])
    reference=joint_reference_projection(parameters)
    coherent=np.asarray(parameters["directed_coherence_rate"])
    if parameters.get("joint_cycle_coherence",False):coherent=coherent/np.asarray(period_pair)
    rates=np.where(np.asarray(modes)==2,coherent,parameters["directed_aperiodic_rate"])
    higher=parameters["directed_h2"];damping=parameters["directed_damping_rate"]
    scale=np.sqrt(parameters["directed_scale_variance"]);gate=np.asarray(initial_gate)
    for ss in range(2):
        if modes[ss]==0:continue
        no=actual==0;ref=actual==ss+1
        weights[no,ss,0]=amplitude[ss];weights[no,ss,2]=amplitude[ss]
        weights[ref,ss]=reference[ss]
        weights[:,ss]*=np.exp(-damping[ss]*t)[:,None]
        omega=2.*np.pi/period_pair[ss] if modes[ss]==2 else 0.
        for harmonic in range(2):
            q=1.-higher[ss] if harmonic==0 else higher[ss]
            angle=(harmonic+1)*omega*delta
            a=weights[:,ss,2*harmonic];b=weights[:,ss,2*harmonic+1]
            matrix+=q*np.exp(-rates[ss]*absolute)*(np.cos(angle)*(np.outer(a,a)+np.outer(b,b))+
                np.sin(angle)*(np.outer(a,b)-np.outer(b,a)))
            phase=(harmonic+1)*omega*t;z=4*ss+2*harmonic
            factor=np.exp(-rates[ss]*t)*scale*gate[ss]*np.sqrt(q)
            design[:,z]=factor*(a*np.cos(phase)-b*np.sin(phase))
            design[:,z+1]=factor*(a*np.sin(phase)+b*np.cos(phase))
    factor=cho_factor(matrix,lower=True,check_finite=False)
    inverse=cho_solve(factor,np.eye(n),check_finite=False)
    x=layout["trend"];ix=inverse@x;ibeta=np.linalg.inv(x.T@ix)
    precision=inverse-ix@ibeta@ix.T
    residual=np.asarray(values)-design@parent["mean"]
    quadratic=float(residual@precision@residual+np.trace(design.T@precision@design@parent["covariance"]))
    sigma=(parameters["directed_scale_df"]*parameters["directed_scale_variance"]+max(quadratic,0.))/(
        parameters["directed_scale_df"]+layout["n_observed"]-layout["n_trend"]-2.)
    return {"time":t,"weights":weights,"precision":precision,"design":design,"residual":residual,
        "sigma":sigma,"rates":rates,"reference":reference,"quadratic":quadratic}


def reference_source_moments_numpy(layout,values,parameters,period_pair,modes,regime,initial_gate,parent,time_grid):
    geometry=reference_geometry_numpy(layout,values,parameters,period_pair,modes,regime,initial_gate,parent)
    t=np.asarray(time_grid,float);u=geometry["time"];lag=t[:,None]-u[None]
    nt=len(t);mean=np.zeros((2,nt));variance=np.zeros((2,nt))
    higher=parameters["directed_h2"];damping=parameters["directed_damping_rate"]
    group_scale=np.sqrt(parameters["directed_scale_variance"]);reference=geometry["reference"]
    for ss in range(2):
        if modes[ss]==0:continue
        rate=geometry["rates"][ss];omega=2.*np.pi/period_pair[ss] if modes[ss]==2 else 0.
        cross=np.zeros((nt,len(u)));a=np.zeros((nt,8));prior=np.zeros(nt)
        for harmonic in range(2):
            q=1.-higher[ss] if harmonic==0 else higher[ss]
            angle=(harmonic+1)*omega*lag
            lc=reference[ss,2*harmonic]*np.exp(-damping[ss]*t)
            ls=reference[ss,2*harmonic+1]*np.exp(-damping[ss]*t)
            rc=geometry["weights"][:,ss,2*harmonic];rs=geometry["weights"][:,ss,2*harmonic+1]
            cross+=q*np.exp(-rate*abs(lag))*(np.cos(angle)*(lc[:,None]*rc[None]+ls[:,None]*rs[None])+
                np.sin(angle)*(lc[:,None]*rs[None]-ls[:,None]*rc[None]))
            phase=(harmonic+1)*omega*t;z=4*ss+2*harmonic
            scale=np.exp(-rate*t)*group_scale*initial_gate[ss]*np.sqrt(q)
            a[:,z]=scale*(lc*np.cos(phase)-ls*np.sin(phase))
            a[:,z+1]=scale*(lc*np.sin(phase)+ls*np.cos(phase))
            prior+=q*(lc*lc+ls*ls)
        projection=cross@geometry["precision"];correction=a-projection@geometry["design"]
        mean[ss]=a@parent["mean"]+projection@geometry["residual"]
        variance[ss]=geometry["sigma"]*(prior-np.sum(projection*cross,axis=1))+np.einsum(
            "ti,ij,tj->t",correction,parent["covariance"],correction,optimize=True)
    return mean,np.maximum(variance,0.)


def torch_reference_source_moments(dynamic,parameters,layout,values,period_pair,modes,regime_index,
        initial_gate,group_mean,group_covariance,time_grid):
    """Same reference-coordinate moments with unique-covariance cross solves."""
    import torch
    geometry=torch_joint_loglik(dynamic,parameters,layout,values,period_pair,modes,regime_index,
        initial_gate,group_mean,group_covariance,return_geometry=True)
    dtype=dynamic.dtype;device=dynamic.device
    t=torch.as_tensor(time_grid,dtype=dtype,device=device);u=geometry["time"]
    unique=geometry["unique_rows"];inverse=geometry["inverse_rows"]
    actual=geometry["actual_view"];lag=t[:,None]-u[None];absolute=abs(lag)
    period=torch.as_tensor(period_pair,dtype=dtype,device=device)[unique]
    mode=torch.as_tensor(modes,dtype=torch.long,device=device)[unique];count=len(unique)
    gate=torch.as_tensor(initial_gate,dtype=dtype,device=device)
    mu=geometry["mean"];vc=geometry["covariance"];xx=geometry["trend"]
    ref=geometry["reference_projection"];means=[];variances=[]
    nu=torch.exp(dynamic[18]);s0=geometry["scale"]
    sigma=(nu*s0+geometry["quadratic"])/(nu+geometry["df"]-2.)
    for ss in range(2):
        present=(mode[:,ss]>0).to(dtype)
        coherent=geometry["coherence"][ss]/period[:,ss] if parameters.get("joint_cycle_coherence",False) else geometry["coherence"][ss]
        rate=torch.where(mode[:,ss]==2,coherent,geometry["aperiodic"][ss])
        omega=torch.where(mode[:,ss]==2,2.*np.pi/period[:,ss],torch.zeros(count,dtype=dtype,device=device))
        zero=torch.zeros(count,dtype=dtype,device=device)
        amp=geometry["amplitude"][unique,ss]
        mix=torch.stack([amp,zero,amp,zero],dim=1)
        right=torch.where(actual[None,:,None]==0,mix[:,None],
            torch.where(actual[None,:,None]==ss+1,ref[ss][None,None],torch.zeros((),dtype=dtype,device=device)))
        right=right*present[:,None,None]*torch.exp(-geometry["damping"][ss]*u)[None,:,None]
        cross=torch.zeros((count,len(t),len(u)),dtype=dtype,device=device)
        initial_columns=[];prior=torch.zeros((count,len(t)),dtype=dtype,device=device)
        for harmonic in range(2):
            q=(1.-geometry["higher"][ss]) if harmonic==0 else geometry["higher"][ss]
            root=torch.cos(dynamic[14+ss]) if harmonic==0 else torch.sin(dynamic[14+ss])
            phase=(harmonic+1)*omega[:,None]*t[None]
            angle=(harmonic+1)*omega[:,None,None]*lag[None]
            envelope=present[:,None]*torch.exp(-geometry["damping"][ss]*t)[None]
            lc=envelope*ref[ss,2*harmonic];ls=envelope*ref[ss,2*harmonic+1]
            rc=right[:,:,2*harmonic];rs=right[:,:,2*harmonic+1]
            cross=cross+q*torch.exp(-rate[:,None,None]*absolute[None])*(
                torch.cos(angle)*(lc[:,:,None]*rc[:,None]+ls[:,:,None]*rs[:,None])+
                torch.sin(angle)*(lc[:,:,None]*rs[:,None]-ls[:,:,None]*rc[:,None]))
            initial=torch.exp(-rate[:,None]*t[None])*torch.sqrt(s0)*root
            initial_columns.extend([initial*(lc*torch.cos(phase)-ls*torch.sin(phase)),
                initial*(lc*torch.sin(phase)+ls*torch.cos(phase))])
            prior=prior+q*(lc*lc+ls*ls)
        a_source=torch.stack(initial_columns,dim=2)[inverse]*gate[:,ss,None,None]
        empty=torch.zeros_like(a_source)
        a=torch.cat([a_source,empty],dim=2) if ss==0 else torch.cat([empty,a_source],dim=2)
        invk=torch.cholesky_solve(cross.transpose(1,2),geometry["unique_chol"])
        xtk=torch.einsum("ti,btj->bij",xx,invk)
        correction_beta=torch.cholesky_solve(xtk,geometry["unique_chol_gram"])
        projection=(invk-geometry["unique_inverse_x"]@correction_beta).transpose(1,2)
        base_variance=prior-torch.sum(projection*cross,dim=2)
        projection=projection[inverse]
        correction=a-projection@geometry["design"]
        mean=torch.einsum("btd,bd->bt",a,mu)+(projection@geometry["residual"][:,:,None])[:,:,0]
        variance=sigma[:,None]*base_variance[inverse]
        variance=variance+torch.einsum("bti,bij,btj->bt",correction,vc,correction)
        epsilon=torch.finfo(dtype).eps
        variance=.5*(variance+torch.sqrt(variance*variance+epsilon*epsilon))
        means.append(mean);variances.append(variance)
    return torch.stack(means,dim=1),torch.stack(variances,dim=1)



def attach_continuous_trajectory_targets(pack,records,states,parameters,strata=8):
    """Legal paired source paths supervise No-only source means AND variances."""
    groups={};diagnostics=[];period=parameters["period"];nr=len(parameters["regime_probability"])
    for row,record in enumerate(records):
        teacher=joint_teacher_dense(record.get("teacher"))
        if teacher is None:continue
        quadrature=_joint_mass_quadrature(teacher["posterior"].ravel(),np.empty(0,np.int64),strata)
        ids=np.asarray(sorted(quadrature),np.int64);mass=np.asarray([quadrature[int(j)] for j in ids])
        si=ids//(nr*4);ri=(ids//4)%nr;ci=ids%4;k=len(ids)
        modes=np.column_stack([states["foreground_mode"][si],states["background_mode"][si]])
        periods=np.column_stack([period[np.maximum(states["foreground_index"][si],0)],
            period[np.maximum(states["background_index"][si],0)]])
        means=[];variances=[]
        for j in range(k):
            mean,var=reference_source_moments_numpy(teacher["layout"],teacher["values"],parameters,
                periods[j],modes[j],int(ri[j]),INITIAL_GATE[ci[j]],record["parent"],teacher["layout"]["time"])
            means.append(mean);variances.append(var)
        mask=np.zeros((2,len(teacher["layout"]["time"])),bool)
        for v,actual in enumerate(teacher["layout"]["views"]):
            if actual>0:mask[actual-1]=teacher["layout"]["masks"][v]
        key=joint_layout_key(record["layout"])
        entry=groups.setdefault(key,{"layout":record["layout"],"values":[],"period_pair":[],"modes":[],
            "regime_index":[],"initial_gate":[],"mean":[],"covariance":[],"target_mean":[],
            "target_variance":[],"mask":[],"weight":[],"record_index":[]})
        entry["values"].append(np.broadcast_to(record["values"],(k,len(record["values"]))))
        entry["period_pair"].append(periods);entry["modes"].append(modes);entry["regime_index"].append(ri)
        entry["initial_gate"].append(INITIAL_GATE[ci]);entry["mean"].append(np.broadcast_to(record["parent"]["mean"],(k,8)))
        entry["covariance"].append(np.broadcast_to(record["parent"]["covariance"],(k,8,8)))
        entry["target_mean"].append(np.asarray(means));entry["target_variance"].append(np.asarray(variances))
        entry["mask"].append(np.broadcast_to(mask,(k,)+mask.shape))
        entry["weight"].append(mass*float(pack["multiview_weight"][row]))
        entry["record_index"].append(np.full(k,row,int))
        diagnostics.append({"record":row,"source_reference_points":mask.sum(axis=1).tolist(),
            "teacher_trajectory_configurations":k,"teacher_quadrature_mass":float(mass.sum())})
    batches=[]
    for entry in groups.values():
        batches.append({"layout":entry["layout"],**{key:np.concatenate(value) for key,value in entry.items() if key!="layout"}})
    pack["trajectory_batches"]=batches;pack["trajectory_diagnostics"]=diagnostics
    return pack


def torch_continuous_trajectory_loss(flat,parameters,batch,positions):
    import torch
    nd=joint_dynamic_size(parameters);dynamic=flat[:nd]
    mean,variance=torch_reference_source_moments(dynamic,parameters,batch["layout"],batch["values"][positions],
        batch["period_pair"][positions],batch["modes"][positions],batch["regime_index"][positions],
        batch["initial_gate"][positions],batch["mean"][positions],batch["covariance"][positions],
        batch["layout"]["time"])
    mask=torch.as_tensor(batch["mask"][positions],dtype=torch.bool)
    target_mean=torch.as_tensor(batch["target_mean"][positions],dtype=torch.float64)
    target_variance=torch.as_tensor(np.maximum(batch["target_variance"][positions],np.finfo(float).eps),dtype=torch.float64)
    variance=torch.where(mask,variance,torch.ones_like(variance))
    target_variance=torch.where(mask,target_variance,torch.ones_like(target_variance))
    mean=torch.where(mask,mean,torch.zeros_like(mean));target_mean=torch.where(mask,target_mean,torch.zeros_like(target_mean))
    kl=.5*(torch.log(variance/target_variance)+(target_variance+(target_mean-mean)**2)/variance-1.)
    per_config=torch.sum(kl*mask,dim=(1,2))/torch.sum(mask,dim=(1,2)).to(torch.float64)
    return torch.sum(torch.as_tensor(batch["weight"][positions],dtype=torch.float64)*per_config)


def frozen_parent_full_scores(work,parameters,states,batches,features,phase,gate,parents):
    n=len(work["trace_id"]);s=len(states["foreground_index"]);r=len(parameters["regime_probability"])
    logits=np.full((n,s,r,4),np.nan);generation=np.full_like(logits,np.nan)
    roles=joint_role_energy(features,phase,gate,parameters)
    prior=(joint_state_prior(states,parameters["period"],parameters)[:,None,None]+
        np.log(parameters["regime_probability"])[None,:,None]+initial_gate_log_prior(parameters)[None,None])
    for batch in batches:
        for run in np.unique(work["run_index"][batch["record_index"]]):
            at=np.flatnonzero(work["run_index"][batch["record_index"]]==run);rows=batch["record_index"][at]
            q,ld,b,g=batch["statistics"];parent=parents[int(run)]
            ll,_=joint_component_loglik((q[at],ld,b[at],g),parent["mean"],parent["covariance"],
                parameters,batch["df"])
            generation[rows]=ll+prior[None]
            logits[rows]=parameters["directed_temperature"]*ll+prior[None]+roles[rows,:,None,None]
    return logits,generation


def frozen_full_target_value_streamed(work,parameters,old_parameters,states,parents,records,pack,
        regularization_units,aux_rows,*,statistics=None,reuse_teacher_normalizers=False):
    """The identical full support target; only one complete run of scores is resident."""
    import torch
    from respi_source_graph import _directed_data_subset
    if statistics is None:statistics=directed_observation_statistics(work)
    record_rows=np.asarray([record["row"] for record in records],int)
    record_runs=work["run_index"][record_rows]
    mode=np.asarray([list(parameters["directed_feature_names"]).index(name) for name in
        ("FG_aperiodic","FG_periodic","BG_aperiodic","BG_periodic","both_contributing")])
    label=0.;swap=0.;teacher_ce=0.;uniform=0.;anchor=0.;trust=0.
    trust_weight=pack.get("trust_weight",np.zeros(len(records)))
    for run in np.unique(record_runs):
        rows=np.flatnonzero(work["run_index"]==run);current=_directed_data_subset(work,rows)
        features,phase,gate,_=joint_role_features(current,parameters,states,
            statistics=joint_observation_statistics_subset(statistics,rows))
        aux=np.flatnonzero(np.isin(rows,aux_rows))
        features[aux[:,None,None],np.arange(features.shape[1])[None,:,None],mode[None,None,:]]=0.
        batches=build_joint_no_batches(current,parameters,states)
        logits,generation=frozen_parent_full_scores(current,parameters,states,batches,features,phase,gate,parents)
        indices=np.flatnonzero(record_runs==run)
        old_logits=None
        if np.any(trust_weight[indices]):
            if parameters is old_parameters:old_logits=logits
            else:
                same_covariance=np.array_equal(joint_dynamic_vector(parameters),joint_dynamic_vector(old_parameters))
                old_batches=batches if same_covariance else build_joint_no_batches(current,old_parameters,states)
                old_logits,_=frozen_parent_full_scores(current,old_parameters,states,old_batches,
                    features,phase,gate,parents)
                del old_batches
        teacher_indices=[int(i) for i in indices if records[i].get("teacher") is not None]
        normalizers={}
        if not reuse_teacher_normalizers:
            geometry=joint_multiview_statistics(parameters,states,[records[i]["teacher"] for i in teacher_indices])
            for j,i in enumerate(teacher_indices):
                record=records[i];teacher=record["teacher"];allowed=teacher["allowed_index"]
                subset={key:np.asarray(value)[allowed] for key,value in states.items()}
                ll,_=joint_component_loglik(geometry[j],record["parent"]["mean"],
                    record["parent"]["covariance"],parameters,teacher["df"])
                prior=(joint_state_prior(subset,parameters["period"],parameters)[:,None,None]+
                    np.log(parameters["regime_probability"])[None,:,None]+initial_gate_log_prior(parameters)[None,None])
                normalizers[i]=float(logsumexp(ll[0]+prior+teacher["constraint"][allowed,None,None]))
            del geometry
        for i in indices:
            record=records[int(i)];at=int(np.searchsorted(rows,record["row"]))
            score=logits[at];logz=float(logsumexp(score));logp=score-logz
            truth=float(logsumexp(score+record["target_full"][:,None,None]))
            exchanged=float(logsumexp(score+record["swap_full"][:,None,None]))
            label+=float(pack["label_weight"][i])*(logz-truth)
            swap+=float(pack["swap_record_weight"][i])*float(np.logaddexp(0.,exchanged-truth))
            if trust_weight[i]>0.:
                old_score=old_logits[at];oldlog=old_score-logsumexp(old_score);oldq=np.exp(oldlog)
                trust+=float(trust_weight[i])*float(np.sum(oldq*(oldlog-logp)))
            teacher=record.get("teacher")
            if teacher is not None:
                allowed=teacher["allowed_index"]
                q=teacher["posterior_allowed"] if "posterior_allowed" in teacher else teacher["posterior"][allowed]
                valid=q>0.;teacher_ce-=float(pack["multiview_weight"][i])*float(np.sum(q[valid]*logp[allowed][valid]))
                gz=teacher["log_normalizer"] if reuse_teacher_normalizers else normalizers[int(i)]
                anchor-=float(pack["generative_weight"][i])*gz/teacher["df"]
            else:
                anchor-=float(pack["generative_weight"][i])*float(logsumexp(generation[at]))/pack["df_no"][i]
            if pack["uniform_weight"][i]>0.:
                source=np.exp(logp).sum(axis=(1,2));index=states["foreground_index"];p=len(parameters["period"])
                marginal=np.full(p,source[index<0].sum()/p)
                np.add.at(marginal,index[index>=0],source[index>=0])
                uniform+=float(pack["uniform_weight"][i])*float(np.sum(
                    marginal*np.log(np.maximum(marginal*p,np.finfo(float).tiny))))
        del current,features,phase,gate,batches,logits,generation,old_logits
    flat=torch.as_tensor(np.r_[joint_dynamic_vector(parameters),joint_role_vector(parameters)],dtype=torch.float64)
    trajectory=0.
    with torch.no_grad():
        for batch in pack.get("trajectory_batches",[]):
            for start in range(0,len(batch["weight"]),128):
                at=np.arange(start,min(start+128,len(batch["weight"])))
                trajectory+=float(torch_continuous_trajectory_loss(flat,parameters,batch,at))
    rp,gp=joint_dynamic_locations(parameters);dynamic=joint_dynamic_vector(parameters);role=joint_role_vector(parameters)
    regularizer=.5*(np.sum(role*role)+np.sum(dynamic[rp:gp+2]**2))/float(regularization_units)
    total=label+swap+teacher_ce+uniform+trajectory+trust+float(pack["generative_alpha"])*anchor+regularizer
    return float(total),{"label":label,"swap":swap,"multiview_cross_entropy":teacher_ce,
        "BG_uniform_KL":uniform,"trajectory_KL":trajectory,"posterior_step_KL":trust,
        "generative_per_df":anchor,"regularizer":float(regularizer)}


def reference_full_grid_step_streamed(work,old_parameters,proposed,states,context,records,pack,units,
        aux_rows,*,statistics=None,progress=False):
    """Original seven backtracks and target, with bounded-memory run score blocks."""
    before,before_parts=frozen_full_target_value_streamed(work,old_parameters,old_parameters,states,
        context["parent"],records,pack,units,aux_rows,statistics=statistics,reuse_teacher_normalizers=True)
    old_vector=np.r_[joint_dynamic_vector(old_parameters),joint_role_vector(old_parameters)]
    new_vector=np.r_[joint_dynamic_vector(proposed),joint_role_vector(proposed)]
    nd=joint_dynamic_size(proposed);trials=[]
    for backtrack in range(7):
        fraction=2.**(-backtrack);vector=old_vector+fraction*(new_vector-old_vector)
        candidate=unpack_joint_role(vector[nd:],unpack_joint_dynamic(vector[:nd],old_parameters))
        after,parts=frozen_full_target_value_streamed(work,candidate,old_parameters,states,
            context["parent"],records,pack,units,aux_rows,statistics=statistics)
        trials.append({"fraction":fraction,"full_frozen_target":after,"components":parts})
        if progress:print("REFERENCE_FULL_GRID_STEP",json.dumps({"before":before,**trials[-1],"streaming":True}),flush=True)
        if after<=before+1e-8*max(1.,abs(before)):
            return candidate,{"accepted_fraction":fraction,"before":before,"after":after,
                "before_components":before_parts,"trials":trials,"teachers_and_parents_frozen":True}
    return old_parameters,{"accepted_fraction":0.,"before":before,"after":before,
        "before_components":before_parts,"trials":trials,"teachers_and_parents_frozen":True,
        "reason":"compact direction did not decrease the same full-grid target; valid old parameters retained"}

def frozen_full_target_value(work,parameters,states,batches,features,phase,gate,parents,records,pack,regularization_units,*,reuse_teacher_normalizers=False):
    """Full original support, with the SAME frozen teachers/parents for a step check."""
    import torch
    logits,generation=frozen_parent_full_scores(work,parameters,states,batches,features,phase,gate,parents)
    label=0.;swap=0.;teacher_ce=0.;uniform=0.;anchor=0.;trust=0.
    teacher_rows=[i for i,record in enumerate(records) if record.get("teacher") is not None]
    normalizers={}
    if not reuse_teacher_normalizers:
        statistics=joint_multiview_statistics(parameters,states,
            [records[i]["teacher"] for i in teacher_rows])
        for position,i in enumerate(teacher_rows):
            record=records[i];teacher=record["teacher"];allowed=teacher["allowed_index"]
            subset={key:np.asarray(value)[allowed] for key,value in states.items()}
            ll,_=joint_component_loglik(statistics[position],record["parent"]["mean"],
                record["parent"]["covariance"],parameters,teacher["df"])
            prior=(joint_state_prior(subset,parameters["period"],parameters)[:,None,None]+
                np.log(parameters["regime_probability"])[None,:,None]+initial_gate_log_prior(parameters)[None,None])
            normalizers[i]=float(logsumexp(ll[0]+prior+teacher["constraint"][allowed,None,None]))
        del statistics
    for i,record in enumerate(records):
        row=record["row"];score=logits[row];logz=float(logsumexp(score));logp=score-logz
        truth=float(logsumexp(score+record["target_full"][:,None,None]))
        exchanged=float(logsumexp(score+record["swap_full"][:,None,None]))
        label+=float(pack["label_weight"][i])*(logz-truth)
        swap+=float(pack["swap_record_weight"][i])*float(np.logaddexp(0.,exchanged-truth))
        old_score=record["no_logits_full"];oldlog=old_score-logsumexp(old_score)
        oldq=np.exp(oldlog)
        trust+=float(pack.get("trust_weight",np.zeros(len(records)))[i])*float(np.sum(oldq*(oldlog-logp)))
        teacher=joint_teacher_dense(record.get("teacher"))
        if teacher is not None:
            q=teacher["posterior"];valid=q>0.
            teacher_ce-=float(pack["multiview_weight"][i])*float(np.sum(q[valid]*logp[valid]))
            gz=teacher["log_normalizer"] if reuse_teacher_normalizers else normalizers[i]
            anchor-=float(pack["generative_weight"][i])*gz/teacher["df"]
        else:
            anchor-=float(pack["generative_weight"][i])*float(logsumexp(generation[row]))/pack["df_no"][i]
        if pack["uniform_weight"][i]>0.:
            source=np.exp(logp).sum(axis=(1,2));index=states["foreground_index"];p=len(parameters["period"])
            marginal=np.full(p,source[index<0].sum()/p)
            np.add.at(marginal,index[index>=0],source[index>=0])
            uniform+=float(pack["uniform_weight"][i])*float(np.sum(marginal*np.log(np.maximum(marginal*p,np.finfo(float).tiny))))
    flat=torch.as_tensor(np.r_[joint_dynamic_vector(parameters),joint_role_vector(parameters)],dtype=torch.float64)
    trajectory=0.
    with torch.no_grad():
        for batch in pack.get("trajectory_batches",[]):
            for start in range(0,len(batch["weight"]),128):
                at=np.arange(start,min(start+128,len(batch["weight"])))
                trajectory+=float(torch_continuous_trajectory_loss(flat,parameters,batch,at))
    rp,gp=joint_dynamic_locations(parameters);dynamic=joint_dynamic_vector(parameters);role=joint_role_vector(parameters)
    regularizer=.5*(np.sum(role*role)+np.sum(dynamic[rp:gp+2]**2))/float(regularization_units)
    total=label+swap+teacher_ce+uniform+trajectory+trust+float(pack["generative_alpha"])*anchor+regularizer
    return float(total),{"label":label,"swap":swap,"multiview_cross_entropy":teacher_ce,
        "BG_uniform_KL":uniform,"trajectory_KL":trajectory,"posterior_step_KL":trust,
        "generative_per_df":anchor,"regularizer":float(regularizer)}


def reference_full_grid_step(work,old_parameters,proposed,states,old_batches,features,phase,gate,context,records,pack,units,progress=False,*,geometry_cache=None):
    before,before_parts=frozen_full_target_value(work,old_parameters,states,old_batches,features,phase,gate,
        context["parent"],records,pack,units,reuse_teacher_normalizers=True)
    old_vector=np.r_[joint_dynamic_vector(old_parameters),joint_role_vector(old_parameters)]
    new_vector=np.r_[joint_dynamic_vector(proposed),joint_role_vector(proposed)]
    nd=joint_dynamic_size(proposed);trials=[]
    for backtrack in range(7):
        fraction=2.**(-backtrack)
        vector=old_vector+fraction*(new_vector-old_vector)
        candidate=unpack_joint_role(vector[nd:],unpack_joint_dynamic(vector[:nd],old_parameters))
        batches=build_joint_no_batches(work,candidate,states)
        after,parts=frozen_full_target_value(work,candidate,states,batches,features,phase,gate,
            context["parent"],records,pack,units)
        trials.append({"fraction":fraction,"full_frozen_target":after,"components":parts})
        if progress:print("REFERENCE_FULL_GRID_STEP",json.dumps({"before":before,**trials[-1]}),flush=True)
        if after<=before+1e-8*max(1.,abs(before)):
            if geometry_cache is not None:geometry_cache.update(owner=candidate,batches=batches)
            return candidate,{"accepted_fraction":fraction,"before":before,"after":after,
                "before_components":before_parts,"trials":trials,"teachers_and_parents_frozen":True}
    if geometry_cache is not None:geometry_cache.update(owner=old_parameters,batches=old_batches)
    return old_parameters,{"accepted_fraction":0.,"before":before,"after":before,
        "before_components":before_parts,"trials":trials,"teachers_and_parents_frozen":True,
        "reason":"compact direction did not decrease the same full-grid target; valid old parameters retained"}


def upgrade_reference_trajectory_parameters(parameters):
    out=dict(parameters);span=float(out["joint_time_span"])
    out.update(source_graph_generation=REFERENCE_TRAJECTORY_GENERATION,
        joint_reference_projection=joint_reference_projection(out).copy(),
        joint_positive_dynamics=True,joint_continuous_teacher=True,
        joint_cycle_coherence=True,joint_quadratic_precision=1.,
        joint_local_source_coefficients=True,joint_local_source_log_kappa=np.zeros(2),joint_streaming=True,
        joint_model_specification="record_local_coherent_NIG_proper_P2_per_cycle_continuous_CDF",
        joint_dynamic_coordinates="positive_gains_per_cycle_coherence_proper_P2_precision",
        joint_target_revision="common_positive_partition_continuous_source_proper_P2")
    for key in ["directed_coherence_rate","directed_damping_rate","directed_aperiodic_rate"]:
        value=np.asarray(out[key],float)
        # A neutral positive initial value for an old exact-zero initializer;
        # subsequent log coordinates have no heuristic scientific rate floor.
        out[key]=np.where(value>0.,value,1./span)
    period=np.asarray(out["period"])
    characteristic=np.asarray([np.sum(period*out["foreground_period_prior"])/np.sum(out["foreground_period_prior"]),
        np.sum(period*out["background_period_prior"])/np.sum(out["background_period_prior"])])
    out["directed_coherence_rate"]=out["directed_coherence_rate"]*characteristic
    out["coherence_parameterization"]="dimensionless_per_cycle"
    return out


def fit_reference_trajectory(data,**kwargs):
    return fit_joint_trajectory(data,model_revision=9,**kwargs)
