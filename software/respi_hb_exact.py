"""Exact collapsed two-source cohort inference with optional cell-scale responsibilities.

Local period pairs are eliminated into one A x B factor per observed row.
The all-positive BLAS path has an explicit float64 dynamic-range condition;
small/rare zero-support or extreme-range inputs use actual log-domain sums.
Only numerical inference is defined here; reference preparation and optimization are separate.
"""
import math
from functools import partial
import torch
from torch.utils.checkpoint import checkpoint


def _logsumexp_supported(value,dim,keepdim=False):
    supported=torch.isfinite(value).any(dim=dim,keepdim=True)
    safe=torch.where(supported,value,torch.zeros_like(value))
    result=torch.logsumexp(safe,dim=dim,keepdim=True)
    result=torch.where(supported,result,torch.full_like(result,-torch.inf))
    if keepdim:
        return result
    if isinstance(dim,tuple):
        for axis in sorted((d%value.ndim for d in dim),reverse=True):
            result=result.squeeze(axis)
        return result
    return result.squeeze(dim)


def _positive_log(value):
    supported=value>0.
    return torch.where(supported,torch.log(torch.where(supported,value,torch.ones_like(value))),torch.full_like(value,-torch.inf))


def _fast_recover(log_kernel,other_contraction,t,component_log_mass=None):
    # t: N x A x B; other_contraction: N x P x B.
    shift=t.amax(dim=2)
    safe_shift=torch.where(torch.isfinite(shift),shift,torch.zeros_like(shift))
    weight=torch.exp(t-safe_shift[:,:,None])
    summed=weight@other_contraction.transpose(1,2)
    log_factor=_positive_log(summed)+safe_shift[:,:,None]
    log_period=_logsumexp_supported(log_kernel[None,:,:]+log_factor,dim=1)
    log_norm=_logsumexp_supported(log_period,dim=1,keepdim=True)
    log_scale=log_period.new_empty((len(log_period),0))
    if component_log_mass is not None:
        log_scale=_logsumexp_supported(log_factor[:,:,None,:]+component_log_mass[None,:,:,:],dim=(1,3))-log_norm
        log_scale=log_scale-_logsumexp_supported(log_scale,dim=1,keepdim=True)
    return log_period-log_norm,log_scale


def _log_pair_recover(one,logKF,logKB,cavity,hyper_chunk):
    """Recover a P x Q marginal without inventing mass on absent support."""
    pieces=[]
    for start in range(0,len(logKF),hyper_chunk):
        end=min(start+hyper_chunk,len(logKF))
        right=_logsumexp_supported(cavity[start:end,:,None]+logKB[None,:,:],dim=1)
        pieces.append(_logsumexp_supported(logKF[start:end,:,None]+right[:,None,:],dim=0))
    pair=one+_logsumexp_supported(torch.stack(pieces),dim=0)
    return pair-_logsumexp_supported(pair,dim=(0,1))


def _group_fast(logL,logKF,priorF,logKB,priorB,componentF,componentB,record_chunk,return_period_joint=False):
    n,p,q=logL.shape
    offset=logL.amax(dim=(1,2))
    kf=logKF.exp();kb=logKB.exp()
    logE_parts=[];rf_parts=[];rb_parts=[]
    for start in range(0,n,record_chunk):
        centred=torch.exp(logL[start:start+record_chunk]-offset[start:start+record_chunk,None,None])
        rf=centred@kb.T
        rb=centred.transpose(1,2)@kf.T
        E=kf[None,:,:]@rf
        if not bool(torch.isfinite(E).all()) or not bool((E>0.).all()):
            raise FloatingPointError("positive BLAS evidence lost representable support; request backend='log'")
        logE_parts.append(E.log());rf_parts.append(rf);rb_parts.append(rb)
    logE=torch.cat(logE_parts);rf=torch.cat(rf_parts);rb=torch.cat(rb_parts)
    hyper_unnormalized=priorF[:,None]+priorB[None,:]+logE.sum(0)
    logZ=_logsumexp_supported(hyper_unnormalized,dim=(0,1))
    loghyper=hyper_unnormalized-logZ
    fg=[];bg=[];local_z=[];scaleF=[];scaleB=[];pairs=[]
    for start in range(0,n,record_chunk):
        end=min(start+record_chunk,n)
        t=loghyper[None,:,:]-logE[start:end]
        f,sf=_fast_recover(logKF,rf[start:end],t,componentF)
        b,sb=_fast_recover(logKB,rb[start:end],t.transpose(1,2),componentB)
        fg.append(f);bg.append(b);scaleF.append(sf);scaleB.append(sb)
        local_z.append(-_logsumexp_supported(t,dim=(1,2))+offset[start:end])
        if return_period_joint:
            shift=t.amax(dim=(1,2))
            weight=torch.exp(t-shift[:,None,None])
            factor=kf.T[None,:,:]@weight@kb[None,:,:]
            if bool((factor>0.).all()):
                pair=(logL[start:end]-offset[start:end,None,None]
                      +factor.log()+shift[:,None,None])
                pair=pair-_logsumexp_supported(pair,dim=(1,2),keepdim=True)
            else:
                pair=torch.stack([_log_pair_recover(logL[start+j]-offset[start+j],logKF,logKB,t[j],32)
                                  for j in range(end-start)])
            pairs.append(pair)
    return (torch.cat(fg),torch.cat(bg),_logsumexp_supported(loghyper,dim=1),
            _logsumexp_supported(loghyper,dim=0),logZ+offset.sum(),loghyper,torch.cat(local_z),torch.cat(scaleF),torch.cat(scaleB),
            torch.cat(pairs) if return_period_joint else logL.new_empty((n,0,0)))


def _log_contractions(one,logKF,logKB,hyper_chunk):
    # B x Q x P intermediate is bounded per observed row; no probability floor.
    rf=_logsumexp_supported(one[:,None,:]+logKB[None,:,:],dim=2)  # P x B
    rb=_logsumexp_supported(one.T[:,None,:]+logKF[None,:,:],dim=2) # Q x A
    evidence=[]
    for start in range(0,len(logKF),hyper_chunk):
        evidence.append(_logsumexp_supported(logKF[start:start+hyper_chunk,:,None]+rf[None,:,:],dim=1))
    return torch.cat(evidence),rf,rb


def _log_recover(log_kernel,other_contraction,t,hyper_chunk,component_log_mass=None):
    # For this row: t A x B, contraction P x B. Sum exact log support.
    pieces=[];scale_pieces=[]
    for start in range(0,len(log_kernel),hyper_chunk):
        inside=_logsumexp_supported(t[start:start+hyper_chunk,None,:]+other_contraction[None,:,:],dim=2)
        pieces.append(_logsumexp_supported(log_kernel[start:start+hyper_chunk]+inside,dim=0))
        if component_log_mass is not None:
            scale_pieces.append(_logsumexp_supported(inside[:,None,:]+component_log_mass[start:start+hyper_chunk],dim=(0,2)))
    result=_logsumexp_supported(torch.stack(pieces),dim=0)
    norm=_logsumexp_supported(result,dim=0)
    scale=result.new_empty((0,))
    if component_log_mass is not None:
        scale=_logsumexp_supported(torch.stack(scale_pieces),dim=0)-norm
        scale=scale-_logsumexp_supported(scale,dim=0)
    return result-norm,scale


def _group_log(logL,logKF,priorF,logKB,priorB,componentF,componentB,record_chunk,hyper_chunk,return_period_joint=False):
    n=len(logL);offset=logL.amax(dim=(1,2));centred=logL-offset[:,None,None]
    logE=[];rf=[];rb=[]
    for one in centred:
        E,F,B=_log_contractions(one,logKF,logKB,hyper_chunk)
        logE.append(E);rf.append(F);rb.append(B)
    logE=torch.stack(logE)
    unnormalized=priorF[:,None]+priorB[None,:]+logE.sum(0)
    logZ=_logsumexp_supported(unnormalized,dim=(0,1))
    if not bool(torch.isfinite(logZ)):
        raise FloatingPointError("the group has exactly zero joint support under the supplied factors")
    loghyper=unnormalized-logZ
    zero=torch.zeros_like(logE[:1])
    left=torch.cat([zero,torch.cumsum(logE,dim=0)[:-1]],dim=0)
    right=torch.cat([torch.flip(torch.cumsum(torch.flip(logE,dims=[0]),dim=0),dims=[0])[1:],zero],dim=0)
    fg=[];bg=[];local_z=[];scaleF=[];scaleB=[];pairs=[]
    for row in range(n):
        # Exclusive sums avoid the undefined -inf - (-inf) cavity operation.
        cavity=priorF[:,None]+priorB[None,:]+left[row]+right[row]
        t=cavity-logZ
        f,sf=_log_recover(logKF,rf[row],t,hyper_chunk,componentF)
        b,sb=_log_recover(logKB,rb[row],t.T,hyper_chunk,componentB)
        fg.append(f);bg.append(b);scaleF.append(sf);scaleB.append(sb)
        local_z.append(logZ-_logsumexp_supported(cavity,dim=(0,1))+offset[row])
        if return_period_joint:
            pairs.append(_log_pair_recover(centred[row],logKF,logKB,t,hyper_chunk))
    return (torch.stack(fg),torch.stack(bg),_logsumexp_supported(loghyper,dim=1),
            _logsumexp_supported(loghyper,dim=0),logZ+offset.sum(),loghyper,torch.stack(local_z),torch.stack(scaleF),torch.stack(scaleB),
            torch.stack(pairs) if return_period_joint else logL.new_empty((n,0,0)))


def _batch_groups_fast(logL,run,logKF,priorF,logKB,priorB,componentF,componentB,*,groups,record_chunk):
    """Same positive sum-product, batching independent cohorts before recovery."""
    n,p,q=logL.shape;offset=logL.amax(dim=(1,2));kf=logKF.exp();kb=logKB.exp()
    logE_parts=[];rf_parts=[];rb_parts=[]
    for start in range(0,n,record_chunk):
        centred=torch.exp(logL[start:start+record_chunk]-offset[start:start+record_chunk,None,None])
        rf=centred@kb.T;rb=centred.transpose(1,2)@kf.T;E=kf[None,:,:]@rf
        if not bool(torch.isfinite(E).all()) or not bool((E>0.).all()):
            raise FloatingPointError("positive batched evidence lost representable support")
        logE_parts.append(E.log());rf_parts.append(rf);rb_parts.append(rb)
    logE=torch.cat(logE_parts);rf=torch.cat(rf_parts);rb=torch.cat(rb_parts)
    summed=logE.new_zeros((groups,len(logKF),len(logKB))).index_add(0,run,logE)
    unnormalized=priorF[None,:,None]+priorB[None,None,:]+summed
    logZ=_logsumexp_supported(unnormalized,dim=(1,2));loghyper=unnormalized-logZ[:,None,None]
    fg=[];bg=[];local_z=[];scaleF=[];scaleB=[]
    for start in range(0,n,record_chunk):
        end=min(start+record_chunk,n);t=loghyper.index_select(0,run[start:end])-logE[start:end]
        f,sf=_fast_recover(logKF,rf[start:end],t,componentF)
        b,sb=_fast_recover(logKB,rb[start:end],t.transpose(1,2),componentB)
        fg.append(f);bg.append(b);scaleF.append(sf);scaleB.append(sb)
        local_z.append(-_logsumexp_supported(t,dim=(1,2))+offset[start:end])
    offset_sum=offset.new_zeros(groups).index_add(0,run,offset)
    return (torch.cat(fg),torch.cat(bg),_logsumexp_supported(loghyper,dim=2),
        _logsumexp_supported(loghyper,dim=1),logZ+offset_sum,loghyper,
        torch.cat(local_z),torch.cat(scaleF),torch.cat(scaleB))


def _all_positive_groups_batched(logL,run,logKF,priorF,logKB,priorB,componentF,componentB,
                                 record_chunk,checkpoint_groups,return_hyper_joint,fast_limit):
    """Partition only the computation, keeping every complete cohort intact.

    A batch uses at most1024 records unless a single original cohort is larger.
    This is a working-memory budget, not data subsampling or a model threshold.
    Sparse/extreme support and requested local joint marginals retain the
    existing log-domain or per-cohort implementation.
    """
    groups=int(run.max())+1;sizes=torch.bincount(run,minlength=groups).detach().cpu().tolist()
    batches=[];current=[];count=0
    for group,size in enumerate(sizes):
        if not size:continue
        if current and count+size>1024:
            batches.append(current);current=[];count=0
        current.append(group);count+=size
    if current:batches.append(current)
    hf=[priorF]*groups;hb=[priorB]*groups;hj=[priorF[:,None]+priorB[None,:]]*groups
    evidence=[priorF.new_zeros(())]*groups;used=['prior_empty_group']*groups
    cells=[];fg=[];bg=[];local=[];sf=[];sb=[]
    for batch in batches:
        ids=torch.as_tensor(batch,dtype=torch.long,device=run.device)
        lookup=torch.full((groups,),-1,dtype=torch.long,device=run.device)
        lookup[ids]=torch.arange(len(ids),device=run.device)
        rows=torch.nonzero(lookup[run]>=0,as_tuple=False).flatten();local_run=lookup[run[rows]]
        current=logL.index_select(0,rows)
        inputs=(current,local_run,logKF,priorF,logKB,priorB,componentF,componentB)
        solve=partial(_batch_groups_fast,groups=len(batch),record_chunk=int(record_chunk))
        active=bool(checkpoint_groups and torch.is_grad_enabled() and any(x is not None and x.requires_grad for x in inputs))
        result=checkpoint(solve,*inputs,use_reentrant=False) if active else solve(*inputs)
        f,b,hff,hbb,z,hjj,lz,sff,sbb=result
        cells.append(rows);fg.append(f);bg.append(b);local.append(lz);sf.append(sff);sb.append(sbb)
        for row,group in enumerate(batch):
            hf[group]=hff[row];hb[group]=hbb[row];hj[group]=hjj[row];evidence[group]=z[row];used[group]='fast'
    order=torch.argsort(torch.cat(cells));logfg=torch.cat(fg).index_select(0,order);logbg=torch.cat(bg).index_select(0,order)
    result={'fg_marginal':logfg.exp(),'bg_marginal':logbg.exp(),'fg_log_marginal':logfg,'bg_log_marginal':logbg,
        'fg_cohort_posterior':torch.stack(hf).exp(),'bg_cohort_posterior':torch.stack(hb).exp(),
        'fg_cohort_log_posterior':torch.stack(hf),'bg_cohort_log_posterior':torch.stack(hb),
        'group_log_evidence':torch.stack(evidence),'log_normalizer':torch.cat(local).index_select(0,order),
        'backend_by_group':tuple(used),'fast_log_dynamic_range_limit':fast_limit}
    if componentF is not None:
        value=torch.cat(sf).index_select(0,order);result.update(fg_cell_scale_log_responsibility=value,fg_cell_scale_responsibility=value.exp())
    if componentB is not None:
        value=torch.cat(sb).index_select(0,order);result.update(bg_cell_scale_log_responsibility=value,bg_cell_scale_responsibility=value.exp())
    if return_hyper_joint:result['cohort_joint_log_posterior']=torch.stack(hj)
    return result


def exact_collapsed_dual_cohort_sum_product(joint_loglik,run_index,log_kernel_F,log_prior_F,log_kernel_B,log_prior_B,
                                            *,record_chunk=64,checkpoint_groups=True,backend="auto",log_hyper_chunk=32,
                                            return_hyper_joint=False,component_log_kernel_F=None,component_log_weight_F=None,
                                            component_log_kernel_B=None,component_log_weight_B=None,return_period_joint=False):
    """Eliminate local P/Q exactly and jointly integrate the two hyperparents.

    Inputs match the public dual-cohort routine; kernel rows are log probability
    distributions. ``checkpoint_groups`` bounds saved intermediates to one
    group during backward. Returned log marginals retain values below exp's
    range; probability outputs may correctly round those tails to zero.
    ``auto`` uses BLAS only with a finite positive local matrix and a float64
    tail/underflow margin. Other supports take the actual log-domain path.
    ``return_period_joint`` also recovers each local P x Q posterior, needed
    for structured variational updates of additional shared trajectory factors.
    Its default is off and leaves existing outputs unchanged.
    """
    tensors=(joint_loglik,log_kernel_F,log_prior_F,log_kernel_B,log_prior_B)
    if any(x.dtype!=torch.float64 for x in tensors):
        raise TypeError("exact collapsed inference requires float64 tensors")
    if any(x.device!=joint_loglik.device for x in tensors):
        raise ValueError("all factors must share a device")
    if any(bool(torch.isnan(x).any()|torch.isposinf(x).any()) for x in tensors):
        raise ValueError("NaN and positive infinity are not valid log factors")
    if joint_loglik.ndim!=3 or not len(joint_loglik):
        raise ValueError("joint_loglik must be nonempty N x P x Q")
    n,p,q=joint_loglik.shape
    if log_kernel_F.ndim!=2 or log_kernel_F.shape[1]!=p or log_kernel_B.ndim!=2 or log_kernel_B.shape[1]!=q:
        raise ValueError("kernel period axes differ from the local likelihood")
    if log_prior_F.shape!=(len(log_kernel_F),) or log_prior_B.shape!=(len(log_kernel_B),):
        raise ValueError("hyperprior axes differ from kernels")
    if not bool(torch.isfinite(log_kernel_F).any(1).all()&torch.isfinite(log_kernel_B).any(1).all()):
        raise ValueError("a kernel row has exactly zero support")
    if not bool(torch.isfinite(log_prior_F).any()&torch.isfinite(log_prior_B).any()):
        raise ValueError("a hyperprior has exactly zero support")
    if not bool(torch.isfinite(joint_loglik).flatten(1).any(1).all()):
        raise ValueError("a local likelihood has exactly zero support")
    if backend not in {"auto","fast","log"} or record_chunk<1 or log_hyper_chunk<1:
        raise ValueError("invalid backend or chunk size")
    run=torch.as_tensor(run_index,device=joint_loglik.device)
    if run.ndim!=1 or len(run)!=n or run.is_floating_point() or bool((run<0).any()):
        raise ValueError("run_index must contain one nonnegative integer per row")
    run=run.long();groups=int(run.max())+1
    logKF=log_kernel_F-_logsumexp_supported(log_kernel_F,dim=1,keepdim=True)
    logKB=log_kernel_B-_logsumexp_supported(log_kernel_B,dim=1,keepdim=True)
    component_mass=[]
    for mixed,kernel,weight in ((log_kernel_F,component_log_kernel_F,component_log_weight_F),
                                (log_kernel_B,component_log_kernel_B,component_log_weight_B)):
        if kernel is None and weight is None:
            component_mass.append(None)
            continue
        if kernel is None or weight is None or kernel.shape[0]!=mixed.shape[0] or kernel.shape[2]!=mixed.shape[1] or weight.shape!=kernel.shape[:2]:
            raise ValueError("cell-scale components must be hyper x scale x period with matching conditional weights")
        mass=kernel+weight[:,:,None]
        check=_logsumexp_supported(mass,dim=1)
        finite=torch.isfinite(check)|torch.isfinite(mixed)
        if not torch.allclose(check[finite],mixed[finite],rtol=0.,atol=1e-10):
            raise ValueError("cell-scale components do not reproduce the supplied mixture kernel")
        component_mass.append(mass-_logsumexp_supported(mixed,dim=1,keepdim=True)[:,:,None])
    componentF,componentB=component_mass
    priorF=log_prior_F-_logsumexp_supported(log_prior_F,dim=0)
    priorB=log_prior_B-_logsumexp_supported(log_prior_B,dim=0)
    # This is numerical representability, not a scientific cutoff or support floor.
    fi=torch.finfo(torch.float64)
    fast_limit=-math.log(fi.tiny)+math.log(fi.eps)-math.log(8.*max(p*q,len(logKF),len(logKB)))
    # One representability check replaces a GPU synchronization per cohort.
    # The original per-cohort and log paths remain for every other support.
    if backend!='log' and not return_period_joint and bool(torch.isfinite(joint_loglik).all()):
        span=float((joint_loglik.amax(dim=(1,2))-joint_loglik.amin(dim=(1,2))).max().detach())
        if span<=fast_limit:
            return _all_positive_groups_batched(joint_loglik,run,logKF,priorF,logKB,priorB,componentF,componentB,
                record_chunk,checkpoint_groups,return_hyper_joint,fast_limit)
    cells=[];fg_parts=[];bg_parts=[];local_parts=[];hyperF=[];hyperB=[];hyperjoint=[];evidence=[];used=[];scaleF=[];scaleB=[];periodjoint=[]
    for group in range(groups):
        rows=torch.nonzero(run==group,as_tuple=False).flatten()
        if not len(rows):
            hyperF.append(priorF);hyperB.append(priorB);hyperjoint.append(priorF[:,None]+priorB[None,:]);evidence.append(priorF.new_zeros(()));used.append("prior_empty_group")
            continue
        local=joint_loglik.index_select(0,rows)
        positive=bool(torch.isfinite(local).all())
        span=float((local.amax(dim=(1,2))-local.amin(dim=(1,2))).max().detach()) if positive else math.inf
        selected="fast" if positive and span<=fast_limit else "log"
        if backend=="fast" and selected!="fast":
            raise FloatingPointError("BLAS support/range condition failed: span="+str(span)+", safe_limit="+str(fast_limit))
        selected=selected if backend=="auto" else backend
        solve=(partial(_group_fast,record_chunk=int(record_chunk),return_period_joint=return_period_joint) if selected=="fast" else
               partial(_group_log,record_chunk=int(record_chunk),hyper_chunk=int(log_hyper_chunk),return_period_joint=return_period_joint))
        inputs=(local,logKF,priorF,logKB,priorB,componentF,componentB)
        active=bool(checkpoint_groups and torch.is_grad_enabled() and any(x is not None and x.requires_grad for x in inputs))
        result=checkpoint(solve,*inputs,use_reentrant=False) if active else solve(*inputs)
        f,b,hf,hb,z,hj,lz,sf,sb,pair=result
        cells.append(rows);fg_parts.append(f);bg_parts.append(b);local_parts.append(lz);scaleF.append(sf);scaleB.append(sb)
        hyperF.append(hf);hyperB.append(hb);hyperjoint.append(hj);evidence.append(z);used.append(selected)
        if return_period_joint:
            periodjoint.append(pair)
    order=torch.argsort(torch.cat(cells))
    logfg=torch.cat(fg_parts).index_select(0,order);logbg=torch.cat(bg_parts).index_select(0,order)
    result={"fg_marginal":logfg.exp(),"bg_marginal":logbg.exp(),"fg_log_marginal":logfg,"bg_log_marginal":logbg,
            "fg_cohort_posterior":torch.stack(hyperF).exp(),"bg_cohort_posterior":torch.stack(hyperB).exp(),
            "fg_cohort_log_posterior":torch.stack(hyperF),"bg_cohort_log_posterior":torch.stack(hyperB),
            "group_log_evidence":torch.stack(evidence),"log_normalizer":torch.cat(local_parts).index_select(0,order),
            "backend_by_group":tuple(used),"fast_log_dynamic_range_limit":fast_limit}
    if componentF is not None:
        logscale=torch.cat(scaleF).index_select(0,order)
        result.update(fg_cell_scale_log_responsibility=logscale,fg_cell_scale_responsibility=logscale.exp())
    if componentB is not None:
        logscale=torch.cat(scaleB).index_select(0,order)
        result.update(bg_cell_scale_log_responsibility=logscale,bg_cell_scale_responsibility=logscale.exp())
    if return_hyper_joint:
        result["cohort_joint_log_posterior"]=torch.stack(hyperjoint)
    if return_period_joint:
        logpair=torch.cat(periodjoint).index_select(0,order)
        result.update(period_joint_log_marginal=logpair,period_joint_marginal=logpair.exp())
    return result
def _record_kernel_fast_recover(log_kernel,other_contraction,t,component_log_mass=None):
    shift=t.amax(dim=2);safe=torch.where(torch.isfinite(shift),shift,torch.zeros_like(shift))
    summed=torch.exp(t-safe[:,:,None])@other_contraction.transpose(1,2)
    factor=_positive_log(summed)+safe[:,:,None]
    period=_logsumexp_supported(log_kernel+factor,dim=1);norm=_logsumexp_supported(period,dim=1,keepdim=True)
    scale=period.new_empty((len(period),0))
    if component_log_mass is not None:
        scale=_logsumexp_supported(factor[:,:,None,:]+component_log_mass,dim=(1,3))-norm
        scale=scale-_logsumexp_supported(scale,dim=1,keepdim=True)
    return period-norm,scale


def _record_kernel_group_fast(logL,logKF,priorF,logKB,priorB,componentF,componentB,record_chunk,return_period_joint=False):
    n=len(logL);offset=logL.amax(dim=(1,2));kf=logKF.exp();kb=logKB.exp()
    logE_parts=[];rf_parts=[];rb_parts=[]
    for start in range(0,n,record_chunk):
        end=min(start+record_chunk,n);centred=(logL[start:end]-offset[start:end,None,None]).exp()
        rf=centred@kb.T;rb=centred.transpose(1,2)@kf[start:end].transpose(1,2)
        evidence=kf[start:end]@rf
        if not bool(torch.isfinite(evidence).all()&(evidence>0.).all()):
            raise FloatingPointError('record-kernel positive contraction lost representable support')
        logE_parts.append(evidence.log());rf_parts.append(rf);rb_parts.append(rb)
    logE=torch.cat(logE_parts);rf=torch.cat(rf_parts);rb=torch.cat(rb_parts)
    joint=priorF[:,None]+priorB[None,:]+logE.sum(0);z=_logsumexp_supported(joint,dim=(0,1));hyper=joint-z
    fg=[];bg=[];normalizer=[];scaleF=[];scaleB=[];pairs=[]
    for start in range(0,n,record_chunk):
        end=min(start+record_chunk,n);cavity=hyper[None]-logE[start:end]
        f,sf=_record_kernel_fast_recover(logKF[start:end],rf[start:end],cavity,None if componentF is None else componentF[start:end])
        b,sb=_fast_recover(logKB,rb[start:end],cavity.transpose(1,2),componentB)
        fg.append(f);bg.append(b);scaleF.append(sf);scaleB.append(sb)
        normalizer.append(-_logsumexp_supported(cavity,dim=(1,2))+offset[start:end])
        if return_period_joint:
            pairs.append(torch.stack([_log_pair_recover(logL[j]-offset[j],logKF[j],logKB,cavity[j-start],32) for j in range(start,end)]))
    return (torch.cat(fg),torch.cat(bg),_logsumexp_supported(hyper,dim=1),_logsumexp_supported(hyper,dim=0),
        z+offset.sum(),hyper,torch.cat(normalizer),torch.cat(scaleF),torch.cat(scaleB),
        torch.cat(pairs) if return_period_joint else logL.new_empty((n,0,0)))


def _record_kernel_group_log(logL,logKF,priorF,logKB,priorB,componentF,componentB,record_chunk,hyper_chunk=32,return_period_joint=False):
    n=len(logL);offset=logL.amax(dim=(1,2));centred=logL-offset[:,None,None]
    evidence=[];rf=[];rb=[]
    for row in range(n):
        e,f,b=_log_contractions(centred[row],logKF[row],logKB,hyper_chunk)
        evidence.append(e);rf.append(f);rb.append(b)
    logE=torch.stack(evidence);joint=priorF[:,None]+priorB[None,:]+logE.sum(0);z=_logsumexp_supported(joint,dim=(0,1))
    if not bool(torch.isfinite(z)):raise FloatingPointError('record-kernel source graph has no joint support')
    hyper=joint-z;zero=torch.zeros_like(logE[:1]);left=torch.cat([zero,torch.cumsum(logE,0)[:-1]],0)
    right=torch.cat([torch.flip(torch.cumsum(torch.flip(logE,[0]),0),[0])[1:],zero],0)
    fg=[];bg=[];normalizer=[];scaleF=[];scaleB=[];pairs=[]
    for row in range(n):
        cavity=priorF[:,None]+priorB[None,:]+left[row]+right[row]
        f,sf=_log_recover(logKF[row],rf[row],cavity-z,hyper_chunk,None if componentF is None else componentF[row])
        b,sb=_log_recover(logKB,rb[row],(cavity-z).T,hyper_chunk,componentB)
        fg.append(f);bg.append(b);scaleF.append(sf);scaleB.append(sb)
        normalizer.append(z-_logsumexp_supported(cavity,dim=(0,1))+offset[row])
        if return_period_joint:pairs.append(_log_pair_recover(centred[row],logKF[row],logKB,cavity-z,hyper_chunk))
    return (torch.stack(fg),torch.stack(bg),_logsumexp_supported(hyper,dim=1),_logsumexp_supported(hyper,dim=0),
        z+offset.sum(),hyper,torch.stack(normalizer),torch.stack(scaleF),torch.stack(scaleB),
        torch.stack(pairs) if return_period_joint else logL.new_empty((n,0,0)))


def exact_record_kernel_dual_cohort_sum_product(joint_loglik,run_index,record_log_kernel_F,group_log_prior_F,
        log_kernel_B,log_prior_B,*,record_component_log_mass_F=None,component_log_mass_B=None,
        record_chunk=64,checkpoint_groups=True,backend='auto',return_period_joint=False,return_hyper_joint=False):
    """Exact source graph with a distinct normalized FG transport for every record.

    The factorization still integrates both source-cohort parents jointly. Only
    the formerly shared foreground conditional kernel is allowed to depend on
    the record's No-derived source contrast; group priors can carry one shared
    source message. Fast and log solvers retain the actual supplied supports.
    """
    tensors=(joint_loglik,record_log_kernel_F,group_log_prior_F,log_kernel_B,log_prior_B)
    if any(x.dtype!=torch.float64 or x.device!=joint_loglik.device for x in tensors):raise TypeError('record-source factors require matching float64 device tensors')
    if any(bool(torch.isnan(x).any()|torch.isposinf(x).any()) for x in tensors):raise ValueError('invalid record-source log factor')
    n,p,q=joint_loglik.shape;run=torch.as_tensor(run_index,dtype=torch.long,device=joint_loglik.device);G=int(run.max())+1
    if record_log_kernel_F.ndim!=3 or record_log_kernel_F.shape[0]!=n or record_log_kernel_F.shape[2]!=p:raise ValueError('record FG kernels require N x hyper x period')
    M=record_log_kernel_F.shape[1]
    if group_log_prior_F.ndim!=2 or group_log_prior_F.shape[0]<G or group_log_prior_F.shape[1]!=M or log_kernel_B.shape[1]!=q or log_prior_B.shape!=(log_kernel_B.shape[0],):raise ValueError('record-source cohort axes differ')
    if backend not in {'auto','fast','log'}:raise ValueError('unknown record-source backend')
    normalization=_logsumexp_supported(record_log_kernel_F,dim=2,keepdim=True)
    kf=record_log_kernel_F-normalization;kb=log_kernel_B-_logsumexp_supported(log_kernel_B,dim=1,keepdim=True)
    pf=group_log_prior_F[:G]-_logsumexp_supported(group_log_prior_F[:G],dim=1,keepdim=True);pb=log_prior_B-_logsumexp_supported(log_prior_B,dim=0)
    cf=None if record_component_log_mass_F is None else record_component_log_mass_F-normalization[:,:,None,:]
    cb=component_log_mass_B
    if cf is not None and (cf.shape[0]!=n or cf.shape[1]!=M or cf.shape[3]!=p):raise ValueError('record FG component axes differ')
    if cf is not None and not torch.allclose(_logsumexp_supported(cf,dim=2),kf,rtol=0.,atol=1e-10):raise ValueError('FG cell scales do not reproduce the record kernel')
    if cb is not None and not torch.allclose(_logsumexp_supported(cb,dim=1),kb,rtol=0.,atol=1e-10):raise ValueError('BG cell scales do not reproduce the shared kernel')
    fi=torch.finfo(torch.float64);limit=-math.log(fi.tiny)+math.log(fi.eps)-math.log(8.*max(p*q,M,len(kb)))
    all_positive=bool(torch.isfinite(joint_loglik).all());span=float((joint_loglik.amax((1,2))-joint_loglik.amin((1,2))).max().detach()) if all_positive else math.inf
    selected='fast' if all_positive and span<=limit else 'log'
    if backend=='fast' and selected!='fast':raise FloatingPointError('record-source BLAS dynamic range is not representable')
    selected=selected if backend=='auto' else backend
    cells=[];fg=[];bg=[];hf=[];hb=[];hj=[];evidence=[];lz=[];sf=[];sb=[];pairs=[]
    for group in range(G):
        rows=torch.nonzero(run==group,as_tuple=False).flatten()
        if not len(rows):
            hf.append(pf[group]);hb.append(pb);hj.append(pf[group,:,None]+pb[None,:]);evidence.append(pb.new_zeros(()));continue
        solve=partial(_record_kernel_group_fast if selected=='fast' else _record_kernel_group_log,
            record_chunk=int(record_chunk),return_period_joint=return_period_joint)
        inputs=(joint_loglik.index_select(0,rows),kf.index_select(0,rows),pf[group],kb,pb,None if cf is None else cf.index_select(0,rows),cb)
        active=bool(checkpoint_groups and torch.is_grad_enabled() and any(x is not None and x.requires_grad for x in inputs))
        result=checkpoint(solve,*inputs,use_reentrant=False) if active else solve(*inputs)
        f,b,hf_one,hb_one,z,j,local,scale_f,scale_b,pair=result
        cells.append(rows);fg.append(f);bg.append(b);hf.append(hf_one);hb.append(hb_one);hj.append(j);evidence.append(z);lz.append(local)
        sf.append(scale_f);sb.append(scale_b)
        if return_period_joint:pairs.append(pair)
    order=torch.argsort(torch.cat(cells));logfg=torch.cat(fg).index_select(0,order);logbg=torch.cat(bg).index_select(0,order)
    result={'fg_marginal':logfg.exp(),'bg_marginal':logbg.exp(),'fg_log_marginal':logfg,'bg_log_marginal':logbg,
        'fg_cohort_posterior':torch.stack(hf).exp(),'bg_cohort_posterior':torch.stack(hb).exp(),
        'fg_cohort_log_posterior':torch.stack(hf),'bg_cohort_log_posterior':torch.stack(hb),
        'group_log_evidence':torch.stack(evidence),'log_normalizer':torch.cat(lz).index_select(0,order),
        'backend_by_group':tuple([selected]*G),'fast_log_dynamic_range_limit':limit}
    if cf is not None:
        value=torch.cat(sf).index_select(0,order);result.update(fg_cell_scale_log_responsibility=value,fg_cell_scale_responsibility=value.exp())
    if cb is not None:
        value=torch.cat(sb).index_select(0,order);result.update(bg_cell_scale_log_responsibility=value,bg_cell_scale_responsibility=value.exp())
    if return_hyper_joint:result['cohort_joint_log_posterior']=torch.stack(hj)
    if return_period_joint:
        value=torch.cat(pairs).index_select(0,order);result.update(period_joint_log_marginal=value,period_joint_marginal=value.exp())
    return result
