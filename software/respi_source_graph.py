"""Reference-constrained source graphs with collapsed Gaussian messages.

Physical observations occur once. Private foregrounds have independent source
nodes; a shared background waveform sends low-rank messages across observations.
Private background processes retain the complete learned period-spectrum
covariance. Mixture regimes have a generative prior; No covariance features only
initialize their variational posterior. Gaussian private coefficients are
integrated analytically. Discrete periods/regimes use standard CAVI.
"""
from pathlib import Path
import json
import time as _time
import numpy as np
import pandas as pd
from scipy.special import logsumexp, expit
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from respi_hb_observation import _layout_geometry, ou_whiten

GRAPH_SCHEMA = "respi_unified_source_graph_v1"
DEFAULT_REGIMES = 5


def _probability(logvalue, axis=-1):
    return np.exp(logvalue - logsumexp(logvalue, axis=axis, keepdims=True))


def _positive(value, scale=1.):
    return np.maximum(value, np.finfo(float).eps * max(float(scale), 1.))


def _weights(source, unit):
    keys, inverse = np.unique(np.column_stack([unit, source]), axis=0,
                              return_inverse=True)
    units, src_unit = np.unique(keys[:, 0], return_inverse=True)
    return 1. / (len(units) * np.bincount(src_unit)[src_unit[inverse]]
                 * np.bincount(inverse)[inverse])


def _period_mass(period, value):
    period = np.asarray(period, float)
    value = np.asarray(value, float)
    hi = np.searchsorted(period, value, side="left").clip(1, len(period)-1)
    lo = hi-1
    fraction = ((value-period[lo])/(period[hi]-period[lo])).clip(0., 1.)
    mass = np.zeros((len(value), len(period)))
    mass[np.arange(len(value)), lo] = 1.-fraction
    mass[np.arange(len(value)), hi] += fraction
    return mass


def _harmonic_scale(higher_fraction):
    h = float(higher_fraction)
    return np.sqrt([1.-h, 1.-h, h, h])


def make_source_graph(observations, topology="private_foregrounds"):
    """Source-node ownership, never one duplicated peer observation per target."""
    run = np.asarray(observations["run_index"], int)
    n = len(run)
    g = len(observations["run_names"])
    if topology == "shared_event_source":
        return {"schema":"source_observation_bipartite_event_graph_v2","topology":topology,
            "observation_index":np.arange(n),"source_kind":np.repeat("shared_event_foreground",g),
            "observation_source_index":run[:,None],"foreground_source_index":run.copy(),
            "run_index":run.copy(),"n_physical_observation":n,"n_source":g,
            "period_owner":"one physical source shared by its synchronous sensors"}
    if topology == "paired_individual_sources":
        foreground=np.arange(n);background=n+np.arange(n)
        edges=np.column_stack([foreground,background])
        return {"schema":"source_observation_bipartite_graph_v2",
            "topology":topology,"observation_index":np.arange(n),
            "source_kind":np.r_[np.repeat("foreground",n),np.repeat("background",n)],
            "observation_source_index":edges,"foreground_source_index":foreground,
            "background_source_index":background,"run_index":run.copy(),
            "foreground_coherence_parent_index":run.copy(),
            "background_coherence_parent_index":run.copy(),
            "n_physical_observation":n,"n_source":2*n,
            "period_owner":"each physical source; phase parents do not merge periods"}
    if topology == "private_foregrounds":
        foreground = np.arange(n)
        background = n+run
        private_background = n+g+np.arange(n)
        kinds = np.r_[np.repeat("foreground", n), np.repeat("shared_background", g),
                      np.repeat("private_background", n)]
    elif topology == "shared_source":
        foreground = run.copy()
        background = g+run
        private_background = 2*g+np.arange(n)
        kinds = np.r_[np.repeat("shared_foreground", g),
                      np.repeat("shared_background", g),
                      np.repeat("private_background", n)]
    else:
        raise ValueError("unknown physical source topology")
    edges = np.column_stack([foreground, background, private_background])
    assert len(np.unique(observations["trace_id"])) == n
    return {"schema": "source_observation_bipartite_graph_v1",
            "topology": topology, "observation_index": np.arange(n),
            "source_kind": kinds, "observation_source_index": edges,
            "foreground_source_index": foreground, "run_index": run.copy(),
            "n_physical_observation": n,
            "n_source": len(kinds), "period_owner": "source_node"}


def _one_layout(time, mask, tau, period):
    harmonic = np.column_stack([period, period/2.]).reshape(-1)
    observed, trend, _, residual = _layout_geometry(time, mask, tau, harmonic)
    q = np.linalg.qr(trend, mode="complete")[0][:, trend.shape[1]:]
    design = (q.T @ residual.reshape(len(observed),-1)).reshape(q.shape[1],len(period),4).transpose(1,0,2)
    return {"mask": np.asarray(mask, bool), "observed": observed, "tau": float(tau),
            "projection": q, "design": design, "dof": q.shape[1]}


def prepare_source_graph_observations(bundle):
    """Actual masks, linear OU/trend projection, no query RMS normalization."""
    period = np.asarray(bundle["period"], float)
    time = np.asarray(bundle["time"], float)
    signal = np.asarray(bundle["signal"], float)
    mask = np.asarray(bundle["mask"], bool)
    tau = np.asarray(bundle.get("tau_selected", np.zeros(len(signal))), float)
    layouts = []
    layout_index = np.empty(len(signal), int)
    coordinates = {}
    for row in range(len(signal)):
        key = (mask[row].tobytes(), float(tau[row]))
        if key not in coordinates:
            coordinates[key] = len(layouts)
            layouts.append(_one_layout(time, mask[row], tau[row], period))
        layout_index[row] = coordinates[key]
    white = ou_whiten(signal, time, mask, tau)
    energy = np.empty(len(signal))
    for group, layout in enumerate(layouts):
        rows = np.flatnonzero(layout_index == group)
        y = white[rows][:, layout["observed"]] @ layout["projection"]
        layout["record_index"] = rows
        layout["value"] = y
        energy[rows] = np.sum(y*y, axis=1)/layout["dof"]
    return {"schema": GRAPH_SCHEMA, "period": period, "time": time, "mask": mask,
            "signal": signal, "tau_selected": tau, "layouts": layouts,
            "layout_index": layout_index, "record_energy": energy,
            "trace_id": np.asarray(bundle["trace_id"]).astype(str),
            "run_index": np.asarray(bundle["run_index"], int),
            "run_names": np.asarray(bundle["run_names"]).astype(str),
            "time_unit": str(np.asarray(bundle.get("time_unit", "h")).item())}


def _project_wave(data, row, wave):
    mask = data["mask"][row] & np.isfinite(wave)
    key=(mask.tobytes(),float(data["tau_selected"][row]))
    cache=data.setdefault("reference_layout_cache",{})
    if np.array_equal(mask,data["mask"][row]):
        layout=data["layouts"][data["layout_index"][row]]
    else:
        if key not in cache:
            cache[key]=_one_layout(data["time"],mask,data["tau_selected"][row],data["period"])
        layout=cache[key]
    value = ou_whiten(np.where(mask, wave, 0.)[None], data["time"], mask[None],
                      np.asarray([layout["tau"]]))[0, layout["observed"]]
    return layout, layout["projection"].T @ value


def build_graph_layout(layout, parameters):
    """Regime-specific local Schur messages; full spectral support is retained."""
    raw = np.asarray(layout["design"], float)
    hf = raw * _harmonic_scale(parameters["foreground_h2"])
    hb = raw * _harmonic_scale(parameters["background_h2"])
    p, d, k = hf.shape
    bg_mass = np.asarray(parameters["background_period_prior"], float)
    private_kernel = np.einsum("p,pdk,pek->de", bg_mass, hb, hb,
                               optimize=True)
    regimes = np.asarray(parameters["regime_variance"], float)
    shared = float(parameters["background_shared_fraction"])
    output = []
    for vf, vb, vn in regimes:
        covariance = vn*np.eye(d) + (1.-shared)*vb*private_kernel
        factor = cho_factor(covariance, lower=True, check_finite=False)
        inverse = cho_solve(factor, np.eye(d), check_finite=False)
        logdet = 2.*np.log(np.diag(factor[0])).sum()
        fi = np.einsum("de,pek->pdk", inverse, hf, optimize=True)
        bi = np.einsum("de,qek->qdk", inverse, hb, optimize=True)
        ff = np.einsum("pdi,pdj->pij", hf, fi, optimize=True)
        bb = np.einsum("qdi,qdj->qij", hb, bi, optimize=True)
        cross = np.einsum("pdi,qdj->pqij", hf, bi, optimize=True)
        m = np.linalg.inv(np.eye(k)[None]+vf*ff)
        determinant = np.linalg.slogdet(np.eye(k)[None]+vf*ff)[1]
        a = np.sqrt(shared*vb)
        psi_on = a*a*(bb[None]-vf*np.einsum(
            "pqai,pab,pqbj->pqij", cross, m, cross, optimize=True))
        psi = np.concatenate([np.broadcast_to(a*a*bb, (1,p,k,k)), psi_on], axis=0)
        psi = np.pad(psi, ((0,0),(1,0),(0,0),(0,0)))
        psi = .5*(psi+psi.swapaxes(-1,-2))
        output.append({"inverse":inverse, "logdet":logdet, "foreground":hf,
            "background":hb, "private_variance":vf, "shared_loading":a,
            "inverse_update":m, "det_update":determinant,
            "cross":cross, "psi":psi, "dof":d})
    return {"regimes":output, "foreground_design":hf,
            "background_design":hb, "private_background_kernel":private_kernel,
            "dof":d}


def graph_observation_messages(values, geometry):
    """Conditional local logp = c + h^T b - b^T Psi b/2 after private elimination."""
    values = np.asarray(values, float)
    constants, messages = [], []
    for item in geometry["regimes"]:
        inv = item["inverse"]; vf = item["private_variance"]
        hf = item["foreground"]; hb = item["background"]
        rhs_f = np.einsum("pdk,nd->npk", np.einsum("de,pek->pdk", inv, hf),
                          values, optimize=True)
        rhs_b = np.einsum("qdk,nd->nqk", np.einsum("de,qek->qdk", inv, hb),
                          values, optimize=True)
        energy = np.einsum("nd,de,ne->n", values, inv, values, optimize=True)
        corrected = energy[:,None]-vf*np.einsum(
            "npi,pij,npj->np", rhs_f, item["inverse_update"], rhs_f, optimize=True)
        logdet = item["logdet"]+item["det_update"]
        con_on = -.5*(item["dof"]*np.log(2.*np.pi)+logdet[None]+corrected)
        con_off = -.5*(item["dof"]*np.log(2.*np.pi)+item["logdet"]+energy)
        h_on = item["shared_loading"]*(rhs_b[:,None]-vf*np.einsum(
            "pqai,pab,npb->npqi", item["cross"], item["inverse_update"], rhs_f,
            optimize=True))
        h_off = item["shared_loading"]*rhs_b[:,None]
        h = np.concatenate([h_off, h_on], axis=1)
        h = np.pad(h, ((0,0),(0,0),(1,0),(0,0)))
        constants.append(np.concatenate([con_off[:,None], con_on], axis=1))
        messages.append(h)
    return {"constant":np.stack(constants,axis=1),
            "linear":np.stack(messages,axis=1),
            "quadratic":np.stack([x["psi"] for x in geometry["regimes"]],axis=0)}


def _source_priors(parameters, period):
    fg = np.asarray(parameters["foreground_period_prior"],float)
    bg = np.asarray(parameters["background_period_prior"],float)
    pf = float(parameters["foreground_null"])
    pb = float(parameters["shared_background_null"])
    sigma = float(parameters["foreground_within_sigma"])
    kernel = -.5*((period[:,None]-period[None,:])/sigma)**2
    kernel -= logsumexp(kernel,axis=0,keepdims=True)
    if not parameters.get("foreground_cohort",True):
        kernel=np.broadcast_to(np.log(fg)[:,None],(len(period),len(period))).copy()
    return {"foreground_mu":np.log(fg), "kernel":kernel,
            "null_f":np.log(pf), "present_f":np.log1p(-pf),
            "background":(np.asarray([0.]) if parameters.get("shared_background_absent",False) else np.r_[np.log(pb),np.log1p(-pb)+np.log(bg)]),
            "regime":np.log(np.asarray(parameters["regime_probability"],float))}


def source_graph_covariance_state(data):
    """Reusable No summaries are an inference initialization, never a prior."""
    if "covariance_state_cache" in data:return data["covariance_state_cache"]
    from respi_hb_observation import build_source_filter_ou_statistics
    from respi_adaptive_source import source_covariance_state
    n=len(data["trace_id"]);run=data["run_index"]
    member=(np.arange(len(data["run_names"]))[:,None]==run[None]).astype(float)
    if np.max(member.sum(axis=1))>1:
        bundle={k:data[k] for k in ["time","signal","mask","period","run_index",
                                  "run_names","trace_id","tau_selected"]}
        bundle.update(membership=member,peer_coherence_weight=np.ones(n))
        moments=build_source_filter_ou_statistics(bundle)
        state=source_covariance_state({"source_statistics":moments})
    else:
        state=np.zeros((n,5))
    data["covariance_state_cache"]=np.column_stack([state,np.log(_positive(data["record_energy"]))])
    return data["covariance_state_cache"]


def predict_source_graph_observations(data, parameters, *, maxiter=900,
                                     tolerance=1e-8, progress=False):
    """A complete context is inferred once, with each No row owned once."""
    if parameters.get("source_graph_generation","")=="projective_source_clock":
        from respi_quotient import predict_joint_trajectory_observations
        return predict_joint_trajectory_observations(data,parameters,progress=progress)
    if parameters.get("source_graph_generation","") in {"joint_multiview_partition_initial_parent_v8","reference_operator_continuous_teacher_v9","reference_source_graph_quadratic_cycle"}:
        from respi_joint_trajectory import predict_joint_trajectory_observations
        return predict_joint_trajectory_observations(data,parameters,maxiter=maxiter,tolerance=tolerance,progress=progress)
    if parameters.get("source_graph_generation","") in {DIRECTED_SOURCE_GENERATION,"directed_snr_scale_marginal_EM_v6","directed_unit_stationary_source_state_v5"}:
        return predict_directed_source_graph_observations(data,parameters,maxiter=maxiter,tolerance=tolerance,progress=progress)
    if parameters.get("source_graph_generation","")==SPATIAL_GRAPH_GENERATION:
        return predict_spatial_source_graph_observations(data,parameters,maxiter=maxiter,tolerance=tolerance,progress=progress)
    if parameters.get("source_graph_generation","")=="continuous_time_source_state_v3":
        return predict_source_state_graph_observations(data,parameters,maxiter=maxiter,tolerance=tolerance,progress=progress)
    if parameters.get("source_graph_generation","")=="coherent_dual_period_v2":
        return predict_paired_source_graph_observations(data,parameters,maxiter=maxiter,tolerance=tolerance,progress=progress)
    if "foreground_coherence" in parameters:
        return predict_coherent_source_graph_observations(data,parameters,maxiter=maxiter,tolerance=tolerance,progress=progress)
    graph=make_source_graph(data,parameters.get("topology","private_foregrounds"))
    if graph["topology"]!="private_foregrounds":
        raise ValueError("shared-source observations require their typed emission adapter")
    n=len(data["trace_id"]);p=len(data["period"]);g=len(data["run_names"])
    posterior=np.empty((n,p));null=np.empty(n);regime=np.empty((n,len(parameters["regime_probability"])))
    states=source_graph_covariance_state(data)
    standardized=(states-np.asarray(parameters.get("state_center",np.zeros(6))))/np.asarray(parameters.get("state_scale",np.ones(6)))
    coefficients=np.asarray(parameters.get("state_coefficient",np.zeros((7,len(regime[0])))))
    initial=_probability(np.column_stack([np.ones(n),standardized])@coefficients
                         +np.log(parameters["regime_probability"])[None])
    geometries=[build_graph_layout(layout,parameters) for layout in data["layouts"]]
    offsets={int(row):(group,local) for group,layout in enumerate(data["layouts"])
             for local,row in enumerate(layout["record_index"])}
    reports=[]
    for group in range(g):
        rows=np.flatnonzero(data["run_index"]==group)
        by_layout=np.unique(data["layout_index"][rows])
        chunks=[]
        for layout_id in by_layout:
            selected=rows[data["layout_index"][rows]==layout_id]
            positions=np.asarray([offsets[int(row)][1] for row in selected])
            layout=data["layouts"][int(layout_id)]
            value=layout["value"][positions]/float(parameters["signal_scale"])
            messages=graph_observation_messages(value,geometries[int(layout_id)])
            chunks.append((selected,messages))
        constants=np.concatenate([item[1]["constant"] for item in chunks],axis=0)
        linear=np.concatenate([item[1]["linear"] for item in chunks],axis=0)
        order=np.concatenate([item[0] for item in chunks])
        # Different masks have different quadratic messages, retained per row.
        quadratic=(chunks[0][1]["quadratic"] if len(chunks)==1 else
            np.stack([chunks[j][1]["quadratic"]
                      for j in range(len(chunks)) for _ in chunks[j][0]],axis=0))
        result=infer_source_graph_group(
            {"constant":constants,"linear":linear,"quadratic":quadratic},
            parameters,data["period"],initial_regime=initial[order],
            maxiter=maxiter,tolerance=tolerance)
        posterior[order]=result["posterior"];null[order]=result["foreground_null_probability"]
        regime[order]=result["regime_posterior"]
        reports.append({k:v for k,v in result.items()
                        if k in ["iterations","elapsed_s"]})
        reports[-1].update(run=str(data["run_names"][group]),
                          initial_elbo=float(result["elbo_history"][0]),
                          final_elbo=float(result["elbo_history"][-1]),
                          n_record=len(rows))
        if progress:print("SOURCE_GRAPH_CONTEXT",json.dumps(reports[-1]),flush=True)
    member=(np.arange(g)[:,None]==data["run_index"][None]).astype(float)
    average=member/member.sum(axis=1,keepdims=True)
    estimate=posterior@data["period"];mean=average@estimate
    return {"posterior":posterior,"estimate":estimate,"group_mean":mean,
            "deviation":estimate-mean[data["run_index"]],
            "foreground_null_probability":null,"regime_posterior":regime,
            "trace_id":data["trace_id"],"run_names":data["run_names"],
            "run_index":data["run_index"],"graph":graph,"context_summary":reports}



def _shared_graph_gaussian(local,linear_messages,quadratic_messages):
    k=linear_messages.shape[-1]
    if quadratic_messages.ndim==5:
        precision=np.eye(k)[None]+np.einsum(
            "rf,rfqij->qij",local.sum(axis=0),quadratic_messages,optimize=True)
    else:
        precision=np.eye(k)[None]+np.einsum(
            "nrf,nrfqij->qij",local,quadratic_messages,optimize=True)
    linear=np.einsum("nrf,nrfqi->qi",local,linear_messages,optimize=True)
    covariance=np.linalg.inv(precision)
    mean=np.einsum("qij,qj->qi",covariance,linear)
    gain=.5*(np.einsum("qi,qi->q",linear,mean)-np.linalg.slogdet(precision)[1])
    return covariance,mean,gain

def infer_source_graph_group(messages, parameters, period, initial_regime=None,
                           maxiter=900,tolerance=1e-8):
    c=messages["constant"];h=messages["linear"];psi=messages["quadratic"]
    n,r,f=c.shape;k=h.shape[-1]
    prior=_source_priors(parameters,period)
    eta=np.exp(prior["foreground_mu"]);fp=np.r_[prior["null_f"],prior["present_f"]+prior["kernel"]@eta]
    init=np.broadcast_to(np.exp(prior["regime"]),(n,r)) if initial_regime is None else initial_regime
    local=_probability(c+np.log(init)[:,:,None]+fp[None,None,:],axis=(1,2))
    history=[];start=_time.perf_counter()
    for iteration in range(int(maxiter)):
        covariance,mean,gain=_shared_graph_gaussian(local,h,psi)
        background=_probability(prior["background"]+gain)
        eta=_probability(prior["foreground_mu"]+local[:,:,1:].sum(axis=(0,1))@prior["kernel"])
        fp=np.r_[prior["null_f"],prior["present_f"]+prior["kernel"]@eta]
        second=covariance+mean[:,:,None]*mean[:,None,:]
        linear_score=np.einsum("nrfqi,qi->nrf",h,background[:,None]*mean,optimize=True)
        weighted_second=background[:,None,None]*second
        if psi.ndim==5:
            quadratic_score=np.einsum("rfqij,qji->rf",psi,weighted_second,optimize=True)[None]
        else:
            quadratic_score=np.einsum("nrfqij,qji->nrf",psi,weighted_second,optimize=True)
        local=_probability(c+linear_score-.5*quadratic_score
                           +prior["regime"][None,:,None]+fp[None,None,:],axis=(1,2))
        covariance,mean,gain=_shared_graph_gaussian(local,h,psi)
        background=_probability(prior["background"]+gain)
        eta=_probability(prior["foreground_mu"]+local[:,:,1:].sum(axis=(0,1))@prior["kernel"])
        fp=np.r_[prior["null_f"],prior["present_f"]+prior["kernel"]@eta]
        value=float(np.sum(local*(c+prior["regime"][None,:,None]+fp[None,None,:]
                    -np.log(np.maximum(local,np.finfo(float).tiny)))))
        value+=float(background@(prior["background"]+gain-np.log(np.maximum(background,np.finfo(float).tiny))))
        value+=float(eta@(prior["foreground_mu"]-np.log(np.maximum(eta,np.finfo(float).tiny))))
        history.append(value)
        if len(history)>1:
            difference=history[-1]-history[-2]
            if difference < -1e-7*(1.+abs(history[-2])):
                raise ArithmeticError("record-mask CAVI ELBO decreased")
            if difference <= tolerance*(1.+abs(history[-2])):break
    source=local.sum(axis=1);base=np.exp(prior["kernel"])@eta
    posterior=source[:,1:]+source[:,:1]*base[None];posterior/=posterior.sum(axis=1,keepdims=True)
    return {"posterior":posterior,"estimate":posterior@period,
            "foreground_null_probability":source[:,0],
            "regime_posterior":local.sum(axis=2),
            "shared_background_period_posterior":background,
            "shared_coefficient_mean":mean,"shared_coefficient_covariance":covariance,
            "foreground_cohort_posterior":eta,"local_state_posterior":local,
            "elbo_history":np.asarray(history),"iterations":len(history),
            "elapsed_s":_time.perf_counter()-start}


def _reference_spectrum(data, rows, waves, reference, qualified, source_id, unit,
                        scale, maxiter=900):
    """Learn a source kernel from legal references; scale-marginal angular fit."""
    rows=np.asarray(rows,int);known=np.asarray(qualified,bool)[rows]&np.isfinite(reference[rows])
    marks=_period_mass(data["period"],np.where(known,reference[rows],data["period"][0]))
    logperiod=np.where(known[:,None],np.log(np.maximum(marks,np.finfo(float).tiny)),
                       -np.log(len(data["period"])))
    weight=_weights(np.asarray(source_id)[rows],np.asarray(unit)[rows])
    groups={};records=[]
    for j,row in enumerate(rows):
        layout,value=_project_wave(data,int(row),np.asarray(waves[j],float)/scale)
        key=(layout["mask"].tobytes(),layout["tau"])
        if key not in groups:
            groups[key]={"layout":layout,"indices":[],"rhs":[],"energy":[]}
        entry=groups[key];entry["indices"].append(j)
        entry["rhs"].append(np.einsum("pdk,d->pk",layout["design"],value))
        entry["energy"].append(float(value@value))
        records.append((layout,value))
    for entry in groups.values():
        raw=entry["layout"]["design"]
        entry["gram"]=np.einsum("pdi,pdj->pij",raw,raw)
        entry["rhs"]=np.stack(entry["rhs"])
        entry["energy"]=_positive(np.asarray(entry["energy"]))
        entry["indices"]=np.asarray(entry["indices"],int)

    def evaluate(theta, details=False):
        noise,higher,null=expit(theta)
        scaling=_harmonic_scale(higher);total=0.;output={}
        for key,entry in groups.items():
            d=entry["layout"]["dof"];index=entry["indices"]
            gram=entry["gram"]*scaling[None,:,None]*scaling[None,None,:]
            rhs=entry["rhs"]*scaling[None,None,:]
            matrix=np.eye(4)[None]+(1.-noise)/noise*gram
            inverse=np.linalg.inv(matrix)
            quadratic=entry["energy"][:,None]/noise-(1.-noise)/noise**2*np.einsum(
                "npi,pij,npj->np",rhs,inverse,rhs,optimize=True)
            quadratic=_positive(quadratic,float(np.max(entry["energy"])))
            logdet=d*np.log(noise)+np.linalg.slogdet(matrix)[1]
            lclock=-.5*logdet[None]-.5*d*np.log(quadratic)
            lnull=-.5*d*np.log(entry["energy"])
            joint=logperiod[index]+np.log1p(-null)+lclock
            off=logperiod[index]+np.log(null)+lnull[:,None]
            normal=logsumexp(np.concatenate([joint,off],axis=1),axis=1)
            total-=float(weight[index]@normal)
            if details:
                output[key]={"clock_mass":np.exp(joint-normal[:,None]),
                    "period_mass":np.exp(np.logaddexp(joint,off)-normal[:,None]),
                    "inverse":inverse,"rhs":rhs,"quadratic":quadratic}
        return (total,output) if details else total

    fit=minimize(evaluate,np.asarray([0.,-2.2,-3.]),method="L-BFGS-B",
                 bounds=[(-12.,12.)]*3,options={"maxiter":int(maxiter),"ftol":1e-10})
    noise,higher,null=expit(fit.x);_,detail=evaluate(fit.x,True)
    p=len(data["period"]);period_mass=np.zeros((len(rows),p))
    means={};second_energy={};physical_power={};raw_means={}
    raw_angle=2*np.pi*data["time"][None,:,None]/np.column_stack(
        [data["period"],data["period"]/2.])[:,None,:]
    raw_design=np.stack([np.cos(raw_angle),np.sin(raw_angle)],axis=-1).reshape(p,len(data["time"]),4)
    raw_design*= _harmonic_scale(higher)[None,None]
    for key,entry in groups.items():
        d=entry["layout"]["dof"];index=entry["indices"];items=detail[key]
        mean=(1.-noise)/noise*np.einsum("pij,npj->npi",items["inverse"],items["rhs"])
        covariance=(1.-noise)*(items["quadratic"]/d)[:,:,None,None]*items["inverse"][None]
        mass=items["clock_mass"];period_mass[index]=items["period_mass"]
        for local,j in enumerate(index):
            row=int(rows[j]);own=data["layouts"][data["layout_index"][row]]
            basis=own["design"]*_harmonic_scale(higher)[None,None,:]
            expected=mean[local,:,:,None]*mean[local,:,None,:]+covariance[local]
            gram=np.einsum("pdi,pdj->pij",basis,basis)
            mean_white=np.einsum("p,pdk,pk->d",mass[local],basis,mean[local])
            means[row]=mean_white
            second_energy[row]=float(np.einsum("p,pij,pji->",mass[local],gram,expected))
            diagonal=np.diagonal(expected,axis1=-2,axis2=-1)
            physical_power[row]=float(mass[local]@(
                .5*(1.-higher)*diagonal[:,:2].sum(1)+.5*higher*diagonal[:,2:].sum(1)))
            raw_means[row]=np.einsum("p,ptk,pk->t",mass[local],raw_design,mean[local])
    return {"rows":rows,"mean":means,"second_energy":second_energy,
            "physical_power":physical_power,"raw_mean":raw_means,
            "period_mass":period_mass,"weights":weight,
            "higher":float(higher),"noise_fraction":float(noise),
            "null":float(null),"success":bool(fit.success),"nit":int(fit.nit),
            "objective":float(fit.fun),"source_reference_rows":len(rows)}


def _learn_period_prior(data, training, reference, qualified, source_id, unit,
                        spectral=None):
    known=np.asarray(training,bool)&np.asarray(qualified,bool)&np.isfinite(reference)
    rows=np.flatnonzero(known);p=len(data["period"])
    pieces=[];sources=[];units=[]
    if len(rows):
        pieces.append(_period_mass(data["period"],reference[rows]))
        sources.append(np.asarray(source_id)[rows]);units.append(np.asarray(unit)[rows])
    if spectral is not None:
        keep=~known[spectral["rows"]]
        if keep.any():
            pieces.append(spectral["period_mass"][keep])
            sources.append(np.asarray(source_id)[spectral["rows"]][keep])
            units.append(np.asarray(unit)[spectral["rows"]][keep])
    if not pieces:return np.full(p,1./p)
    values=np.concatenate(pieces);source=np.concatenate(sources);units=np.concatenate(units)
    weights=_weights(source,units)
    count=len(np.unique(np.column_stack([source,units]),axis=0))
    return (count*(weights@values)+1./p)/(count+1.)


def _point_source_moments(data, rows, foreground_period, background_period,scale):
    """Posterior coefficient moments from existing two point marks, not waves."""
    records={};higher_f=[];higher_b=[]
    for row in np.asarray(rows,int):
        layout=data["layouts"][data["layout_index"][row]]
        position=np.flatnonzero(layout["record_index"]==row)[0]
        y=layout["value"][position]/scale
        periods=np.asarray([foreground_period[row],background_period[row]])
        local=_one_layout(data["time"],data["mask"][row],data["tau_selected"][row],periods)
        x=np.column_stack([local["design"][0],local["design"][1]])
        gram=x.T@x;ridge=1./max(layout["dof"],1)
        inverse=np.linalg.inv(gram+ridge*np.eye(8));mean=inverse@(x.T@y)
        variance=float(y@y)/max(layout["dof"],1)
        covariance=ridge*variance*inverse
        ef=mean[:4]@mean[:4]+np.trace(covariance[:4,:4])
        eb=mean[4:]@mean[4:]+np.trace(covariance[4:,4:])
        higher_f.append((mean[2:4]@mean[2:4]+np.trace(covariance[2:4,2:4]))/max(ef,np.finfo(float).eps))
        higher_b.append((mean[6:8]@mean[6:8]+np.trace(covariance[6:8,6:8]))/max(eb,np.finfo(float).eps))
        error=y-x@mean
        noise=(error@error+np.sum(gram*covariance.T))/layout["dof"]
        raw_angle=2*np.pi*data["time"][:,None]/np.asarray(
            [foreground_period[row],foreground_period[row]/2.,
             background_period[row],background_period[row]/2.])[None]
        raw=np.stack([np.cos(raw_angle),np.sin(raw_angle)],axis=-1).reshape(len(data["time"]),8)
        records[int(row)]={"variance":[.5*ef,.5*eb,float(noise)],
                           "background_mean":raw[:,4:]@mean[4:]}
    return records,float(np.mean(higher_f)),float(np.mean(higher_b))


def _shared_fraction(data, raw_background):
    correlations=[];counts=[]
    for group in range(len(data["run_names"])):
        rows=np.asarray([i for i in raw_background if data["run_index"][i]==group],int)
        if len(rows)<2:continue
        value=np.stack([raw_background[int(i)] for i in rows])
        value=value-value.mean(axis=1,keepdims=True)
        norm=np.linalg.norm(value,axis=1)
        valid=norm>np.finfo(float).eps
        value=value[valid]/norm[valid,None]
        n=len(value)
        if n>1:
            correlations.append((np.sum(value.sum(axis=0)**2)-n)/(n*(n-1)))
            counts.append(n)
    return float(np.clip(np.average(correlations,weights=counts),0.,1.)) if counts else 0.


def calibrate_source_graph(data, *, training, reference, qualified, source_id,unit,
                           fg_rows,fg_values,bg_reference,bg_qualified,bg_source_id,
                           bg_rows,bg_values,maxiter=900,n_regimes=DEFAULT_REGIMES):
    """Learn graph parameters using exactly the permitted reference rows."""
    training=np.asarray(training,bool);fg_rows=np.asarray(fg_rows,int);bg_rows=np.asarray(bg_rows,int)
    assert not np.any(~training[fg_rows]) and not np.any(~training[bg_rows])
    train_rows=np.flatnonzero(training)
    weights=_weights(np.asarray(source_id)[train_rows],np.asarray(unit)[train_rows])
    scale=float(np.sqrt(weights@data["record_energy"][train_rows]))
    fg=None if not len(fg_rows) else _reference_spectrum(
        data,fg_rows,fg_values,reference,qualified,source_id,unit,scale,maxiter)
    bg=None if not len(bg_rows) else _reference_spectrum(
        data,bg_rows,bg_values,bg_reference,bg_qualified,bg_source_id,unit,scale,maxiter)
    # Source-reference masks may differ. Missing BG measurements are latent
    # training remainders, while measured BG rows keep their own provenance.
    remainder_rows=np.setdiff1d(fg_rows,bg_rows)
    remainder_model=None
    if len(remainder_rows):
        residual_waves=[]
        for row in remainder_rows:
            row=int(row);layout=data["layouts"][data["layout_index"][row]]
            position=np.flatnonzero(layout["record_index"]==row)[0]
            value=layout["value"][position]/scale
            gain=float(fg["mean"][row]@value/max(fg["second_energy"][row],np.finfo(float).eps))
            residual_waves.append(data["signal"][row]-scale*gain*fg["raw_mean"][row])
        remainder_model=_reference_spectrum(data,remainder_rows,np.stack(residual_waves),
            np.full(len(training),np.nan),np.zeros(len(training),bool),source_id,unit,scale,maxiter)
    background_model=bg if bg is not None else remainder_model
    point_rows=np.flatnonzero(training & np.asarray(qualified,bool)&np.isfinite(reference)
        &np.asarray(bg_qualified,bool)&np.isfinite(bg_reference))
    point={};point_hf=point_hb=.1
    point_calibration_rows=(point_rows if fg is None else
        np.setdiff1d(point_rows,np.union1d(fg_rows,bg_rows)))
    if len(point_calibration_rows):
        point,point_hf,point_hb=_point_source_moments(
            data,point_calibration_rows,reference,bg_reference,scale)
    records={};raw_background={}
    supported=np.unique(np.r_[fg_rows,bg_rows,point_rows])
    fg_all=[];bg_all=[];noise_all=[]
    for row in supported:
        row=int(row);layout=data["layouts"][data["layout_index"][row]]
        pos=np.flatnonzero(layout["record_index"]==row)[0]
        y=layout["value"][pos]/scale;d=layout["dof"]
        if row in point:
            records[row]=point[row]["variance"];raw_background[row]=point[row]["background_mean"]
            continue
        hasf=fg is not None and row in fg["mean"]
        hasb=bg is not None and row in bg["mean"]
        if hasf and hasb:
            mf=fg["mean"][row];mb=bg["mean"][row]
            gram=np.asarray([[fg["second_energy"][row],mf@mb],
                             [mf@mb,bg["second_energy"][row]]])
            rhs=np.asarray([mf@y,mb@y])
            gain=np.linalg.solve(gram+np.finfo(float).eps*max(np.trace(gram),1.)*np.eye(2),rhs)
            residual=(y@y-2*gain@rhs+gain@gram@gain)/d
            vf=gain[0]**2*fg["physical_power"][row]
            vb=gain[1]**2*bg["physical_power"][row]
            raw_background[row]=gain[1]*bg["raw_mean"][row]
        elif hasf:
            mf=fg["mean"][row];gain=float(mf@y/max(fg["second_energy"][row],np.finfo(float).eps))
            vf=gain**2*fg["physical_power"][row]
            remainder=y-gain*mf
            residual=(y@y-2.*gain*(mf@y)+gain**2*fg["second_energy"][row])/d
            # A learned latent remainder kernel, never a measured BG label.
            vb=remainder_model["physical_power"][row]
            residual=max(residual-remainder_model["second_energy"][row]/d,np.finfo(float).eps)
            raw_background[row]=remainder_model["raw_mean"][row]
        else:
            mb=bg["mean"][row];gain=float(mb@y/max(bg["second_energy"][row],np.finfo(float).eps))
            vb=gain**2*bg["physical_power"][row]
            residual=float((y-gain*mb)@(y-gain*mb))/d
            vf=np.nan
            raw_background[row]=gain*bg["raw_mean"][row]
        records[row]=[float(vf),float(vb),float(residual)]
    rows=np.asarray(sorted(records),int);variance=np.asarray([records[int(i)] for i in rows])
    good=np.isfinite(variance[:,0])
    if not good.any():raise ValueError("source graph needs foreground wave or point-reference calibration")
    center_fg=float(np.mean(variance[good,0]));variance[~good,0]=center_fg
    variance=_positive(variance)
    share=_shared_fraction(data,raw_background)
    fg_prior=_learn_period_prior(data,training,reference,qualified,source_id,unit,fg)
    bg_prior=_learn_period_prior(data,training,bg_reference,bg_qualified,(bg_source_id if bg is not None else source_id),unit,background_model)
    calweight=_weights(np.asarray(source_id)[rows],np.asarray(unit)[rows])
    score=np.log(variance[:,0])-np.log(variance[:,1]+variance[:,2])
    # Deterministic quantile initialization of a learned physical-regime prior.
    order=np.argsort(score,kind="stable");cumulative=np.cumsum(calweight[order])-.5*calweight[order]
    assignment=np.empty(len(rows),int);assignment[order]=np.minimum(
        (cumulative*n_regimes).astype(int),n_regimes-1)
    prototypes=np.empty((n_regimes,3));probability=np.empty(n_regimes)
    for j in range(n_regimes):
        keep=assignment==j;weight=calweight[keep]
        probability[j]=weight.sum()
        prototypes[j]=(weight@variance[keep])/weight.sum()
    probability=(probability+1./len(rows)/n_regimes)/(1.+1./len(rows))
    states=source_graph_covariance_state(data);state_center=calweight@states[rows]
    state_scale=np.sqrt(calweight@((states[rows]-state_center)**2))
    state_scale=_positive(state_scale)
    x=np.column_stack([np.ones(len(rows)),(states[rows]-state_center)/state_scale])
    target=np.eye(n_regimes)[assignment]
    def initial_loss(flat):
        coef=flat.reshape(x.shape[1],n_regimes)
        logits=x@coef+np.log(probability)[None];mass=_probability(logits)
        value=-float(np.sum(calweight[:,None]*target*np.log(np.maximum(mass,np.finfo(float).tiny))))
        value+=.5*np.sum(coef[1:]**2)/len(rows)
        gradient=x.T@(calweight[:,None]*(mass-target))
        gradient[1:]+=coef[1:]/len(rows)
        return value,gradient.reshape(-1)
    hot=minimize(initial_loss,np.zeros(x.shape[1]*n_regimes),jac=True,method="L-BFGS-B",
                 options={"maxiter":int(maxiter),"ftol":1e-10})
    marked=np.flatnonzero(training&np.asarray(qualified,bool)&np.isfinite(reference))
    if len(marked):
        groups=data["run_index"][marked];mw=_weights(np.asarray(source_id)[marked],np.asarray(unit)[marked])
        num=np.bincount(groups,weights=mw*reference[marked],minlength=len(data["run_names"]))
        den=np.bincount(groups,weights=mw,minlength=len(data["run_names"]))
        means=np.divide(num,den,out=np.zeros_like(num),where=den>0)
        within=float(np.sqrt(mw@((reference[marked]-means[groups])**2)))
    else:
        mean=fg_prior@data["period"];within=float(np.sqrt(fg_prior@((data["period"]-mean)**2)))
    within=max(within,float(np.median(np.diff(data["period"]))))
    parameters={"schema":GRAPH_SCHEMA,"topology":"private_foregrounds",
        "signal_scale":scale,"foreground_h2":fg["higher"] if fg is not None else point_hf,
        "background_h2":background_model["higher"] if background_model is not None else point_hb,
        "foreground_period_prior":fg_prior,"background_period_prior":bg_prior,
        "foreground_null":float(np.clip(fg["null"] if fg is not None else 1./(len(rows)+1),1e-6,1-1e-6)),
        "shared_background_null":float(np.clip(background_model["null"] if background_model is not None else 1./(len(rows)+1),1e-6,1-1e-6)),
        "foreground_within_sigma":within,"background_shared_fraction":share,
        "regime_variance":prototypes,"regime_probability":probability,
        "state_center":state_center,"state_scale":state_scale,
        "state_coefficient":hot.x.reshape(x.shape[1],n_regimes)}
    summary={"training_rows":int(training.sum()),"foreground_wave_rows":len(fg_rows),
        "background_wave_rows":len(bg_rows),"point_pair_rows":len(point_rows),
        "unlabelled_remainder_rows":len(remainder_rows),
        "reference_query_rows_used":0,"foreground_source_fit":None if fg is None else
        {k:fg[k] for k in ["higher","noise_fraction","null","success","nit","objective"]},
        "background_source_fit":None if background_model is None else
        {k:background_model[k] for k in ["higher","noise_fraction","null","success","nit","objective"]},
        "calibration_kind":"reference_wave_conditional_moments_or_joint_point_Fourier_moments",
        "background_reference_kind":"measured_wave" if bg is not None else
        "existing_point_marks" if len(point_rows) else "unlabelled_training_remainder",
        "shared_fraction":share,"state_initialization_fit_success":bool(hot.success),
        "signal_scale_training_only":scale,"foreground_within_sigma":within,
        "regime_variance":prototypes.tolist(),"regime_probability":probability.tolist()}
    return parameters,summary


def source_graph_observations_from_frame(frame, period, time_unit="h",input_time_unit=None):
    units={"s":1.,"min":60.,"h":3600.,"d":86400.}
    value=frame[["trace_id","run","condition","x","signal_y"]].copy()
    value["trace_id"]=value.trace_id.astype(str);value["run"]=value.run.astype(str)
    value["x"]=value.x*units[input_time_unit or time_unit]/units[time_unit]
    meta=value[["trace_id","run","condition"]].drop_duplicates().set_index("trace_id")
    pivot=value.pivot(index="trace_id",columns="x",values="signal_y")
    ids=pivot.index.to_numpy(dtype=str);meta=meta.reindex(ids)
    names=np.sort(meta.run.unique());run=pd.Index(names).get_indexer(meta.run)
    signal=pivot.to_numpy(float);mask=np.isfinite(signal)
    return {"trace_id":ids,"run_names":names.astype(str),"run_index":run,
            "time":pivot.columns.to_numpy(float),"signal":np.where(mask,signal,0.),
            "mask":mask,"period":np.asarray(period,float),
            "tau_selected":np.zeros(len(ids)),"time_unit":np.asarray(time_unit)}


def source_graph_parameter_model(model,cases=None):
    ids=np.asarray(model["case_index"],int)
    selected=ids if cases is None else np.asarray(cases,int)
    rows=pd.Index(ids).get_indexer(selected)
    if (rows<0).any():raise ValueError("requested graph case is absent")
    keys=["schema","period","time_unit","source_transfer_operator",
          "source_encoder_training","source_observation_grouping",
          "source_graph_formula_version","readout_kind","model_directory","algorithm","observation_family","frozen_source_id"]
    output={key:np.array(model[key],copy=True) for key in keys if key in model}
    output.update({key:np.asarray(model[key])[rows].copy() for key in model
                   if key.startswith("graph_parameter__")})
    output.update(case_index=selected.copy(),
        model_artifact_role=np.asarray("source_graph_prediction_parameters_only; no labels, batch arrays or saved predictions"))
    return output


def graph_case_parameters(model,case):
    row=pd.Index(np.asarray(model["case_index"],int)).get_indexer([int(case)])[0]
    if row<0:raise ValueError("missing source graph case")
    output={}
    for key in model:
        if key.startswith("graph_parameter__"):
            value=np.asarray(model[key])[row]
            output[key[len("graph_parameter__"):]]=value.item() if value.ndim==0 else value.copy()
    return output


def predict_source_graph(source,model,cases=None,device="cpu",input_time_unit=None,
                         streaming=False,stream_rows_per_chunk=1024,event_observation=None):
    if device!="cpu":raise ValueError("current graph solver uses its declared float64 CPU backend")
    params=source_graph_parameter_model(model,cases)
    unit=str(params["time_unit"])
    obs=source_graph_observations_from_frame(source,params["period"],unit,input_time_unit) if isinstance(source,pd.DataFrame) else dict(source)
    obs["time_unit"]=np.asarray(unit)
    values=[];prepared={}
    for case in params["case_index"]:
        parameter=graph_case_parameters(params,int(case))
        if "model_directory" in params:parameter["_model_directory"]=str(params["model_directory"])
        if parameter.get("observation_factor_kind","") in {"finite_window_peak_renewal",
                "finite_window_marked_gamma_renewal_poisson_clutter","finite_window_gamma_renewal_poisson_clutter"}:
            values.append(predict_peak_renewal_source_graph(obs,parameter,int(case),event_observation=event_observation))
            continue
        if parameter.get("observation_factor_kind","")=="reference_renewal":
            values.append(predict_renewal_source_graph(obs,parameter,int(case)))
            continue
        tau=float(parameter["noise_tau"])
        preserve_tau=parameter.get("noise_tau_policy","")=="original_No_selected_tau"
        key="original_No_tau" if preserve_tau else tau
        if key not in prepared:
            current=dict(obs) if preserve_tau else dict(obs,tau_selected=np.full(len(obs["trace_id"]),tau))
            if preserve_tau and isinstance(source,pd.DataFrame):
                from respi_hb_observation import build_hb_observation_bundle
                frame=source.copy();unit_factor={"s":1.,"min":60.,"h":3600.,"d":86400.}
                frame["x"]=frame["x"]*unit_factor[input_time_unit or unit]/unit_factor[unit]
                measured=build_hb_observation_bundle(frame,params["period"],device="cpu")
                order=pd.Index(measured["trace_id"]).get_indexer(current["trace_id"])
                current["tau_selected"]=np.asarray(measured["tau_selected"])[order]
            prepared[key]=prepare_source_graph_observations(current)
        if streaming:parameter["joint_streaming"]=True
        result=predict_source_graph_observations(prepared[key],parameter)
        values.append(result)
    output={"case_index":params["case_index"],
        "posterior":np.stack([v["posterior"] for v in values]),
        "estimate":np.stack([v["estimate"] for v in values]),
        "group_mean":np.stack([v["group_mean"] for v in values]),
        "deviation":np.stack([v["deviation"] for v in values]),
        "foreground_null_probability":np.stack([v["foreground_null_probability"] for v in values]),
        "regime_posterior":np.stack([v["regime_posterior"] for v in values]),
        "trace_id":values[0]["trace_id"],"run_names":values[0]["run_names"],
        "run_index":values[0]["run_index"],"period":params["period"],
        "time_unit":params["time_unit"],
        "source_observation_grouping":params["source_observation_grouping"],
        "posterior_contract":np.asarray("same_graph; every physical observation once; source-node periods; continuous_CDF_median"
            if str(params.get("source_encoder_training",""))=="unified_source_graph_reference_trajectory"
            else "same_graph; every physical observation once; source-node periods; official posterior mean")}

    for key in ["informative_probability","posterior_standard_deviation","event_peak_count",
                "source_event_count","source_informative_probability","source_posterior",
                "background_period_posterior","background_null_probability","activity_posterior",
                "foreground_coherence_posterior"]:
        if key in values[0]:output[key]=np.stack([value[key] for value in values])
    for key in values[0]:
        if (key.startswith("foreground_") or key.startswith("background_")) and key not in output:
            output[key]=np.stack([value[key] for value in values])
    return output


def infer_source_graph_period_factors(source_log_likelihood,parameters,period):
    """A typed source factor is the zero-Gaussian special case of graph CAVI."""
    likelihood=np.asarray(source_log_likelihood,float)
    s,p=likelihood.shape
    prior=np.asarray(parameters["foreground_period_prior"],float)
    uninformative=logsumexp(likelihood+np.log(prior)[None],axis=1)
    constants=np.concatenate([uninformative[:,None],likelihood],axis=1)[:,None,:]
    messages={"constant":constants,
        "linear":np.zeros((s,1,p+1,1,0)),
        "quadratic":np.zeros((s,1,p+1,1,0,0))}
    return infer_source_graph_group(messages,parameters,np.asarray(period,float))


def predict_renewal_source_graph(observations,parameters,actual_case,event_observation=None):
    """A pooled multichannel event observation belongs to one physical source."""
    from respi_event_observation import qrs_source_observations
    event_parameters={k[len("renewal__"):]:np.asarray(v) for k,v in parameters.items()
                      if k.startswith("renewal__")}
    if event_observation is None:
        detector=Path(str(event_parameters["detector_joblib_path"]))
        if not detector.is_absolute():
            if "_model_directory" not in parameters:
                raise ValueError("relative measurement parameters require the model directory")
            event_parameters["detector_joblib_path"]=np.asarray(str(Path(parameters["_model_directory"])/detector))
        measured=qrs_source_observations(observations,event_parameters,cases=[int(actual_case)])
    else:
        measured=event_observation
    assert np.array_equal(measured["source_id"],observations["run_names"])
    owner=np.asarray(measured["source_index"],int)
    assert np.array_equal(owner,observations["run_index"])
    result=infer_source_graph_period_factors(measured["source_log_likelihood"][0],
                                            parameters,observations["period"])
    source_posterior=result["posterior"];posterior=source_posterior[owner]
    source_mean=source_posterior@observations["period"]
    estimate=source_mean[owner]
    graph=make_source_graph(observations,"shared_source")
    graph["observation_factor_owner"]=owner
    graph["factor_kind"]="pooled_No_reference_renewal"
    return {"posterior":posterior,"estimate":estimate,"group_mean":source_mean,
            "deviation":np.zeros_like(estimate),
            "foreground_null_probability":result["foreground_null_probability"][owner],
            "regime_posterior":np.ones((len(owner),1)),
            "source_posterior":source_posterior,
            "source_event_count":measured["source_event_count"][0],
            "trace_id":np.asarray(observations["trace_id"]).astype(str),
            "run_names":np.asarray(observations["run_names"]).astype(str),
            "run_index":owner,"graph":graph,
            "context_summary":[{"iterations":result["iterations"],
                "elapsed_s":result["elapsed_s"],"n_source":len(source_mean),
                "n_physical_observation":len(owner),
                "event_factor_scope":"all synchronous sensor values once",
                "initial_elbo":float(result["elbo_history"][0]),
                "final_elbo":float(result["elbo_history"][-1])}]}


def _centered_source_design(layout, period, midpoint, cholesky):
    """A common run midpoint, with each source retaining its own frequency."""
    angle=2.*np.pi*float(midpoint)/np.column_stack([period,period/2.])
    rotation=np.zeros((len(period),4,4))
    rotation[:,[0,1,2,3],[0,1,2,3]]=np.repeat(np.cos(angle),2,axis=1)
    rotation[:,[0,2],[1,3]]=-np.sin(angle)
    rotation[:,[1,3],[0,2]]=np.sin(angle)
    return np.einsum("pdk,pkj,jl->pdl",layout["design"],rotation,cholesky,optimize=True)


def build_coherent_graph_layout(layout,parameters,period,midpoint=0.):
    """Exact private Schur elimination for shared [foreground,background]."""
    lf=np.asarray(parameters.get("foreground_coefficient_cholesky",
        np.diag(_harmonic_scale(parameters["foreground_h2"]))),float)
    lb=np.asarray(parameters.get("background_coefficient_cholesky",
        np.diag(_harmonic_scale(parameters["background_h2"]))),float)
    hf=_centered_source_design(layout,period,midpoint,lf)
    hb=_centered_source_design(layout,period,midpoint,lb)
    p,d,k=hf.shape;gamma=float(parameters["background_shared_fraction"])
    kernel=np.einsum("p,pdk,pek->de",parameters["background_period_prior"],hb,hb,optimize=True)
    kappas=np.asarray(parameters["foreground_coherence"],float)
    regimes=np.asarray(parameters["regime_variance"],float)
    output=[]
    for vf,vb,vn in regimes:
        base=vn*np.eye(d)+(1.-gamma)*vb*kernel
        factor=cho_factor(base,lower=True,check_finite=False)
        inverse=cho_solve(factor,np.eye(d),check_finite=False)
        logdet=2.*np.log(np.diag(factor[0])).sum()
        fi=np.einsum("de,pek->pdk",inverse,hf,optimize=True)
        bi=np.einsum("de,qek->qdk",inverse,hb,optimize=True)
        ff=np.einsum("pdi,pdj->pij",hf,fi,optimize=True)
        bb=np.einsum("qdi,qdj->qij",hb,bi,optimize=True)
        fb=np.einsum("pdi,qdj->pqij",hf,bi,optimize=True)
        states=[]
        for kappa in kappas:
            private=(1.-kappa)*vf
            af=np.sqrt(kappa*vf);ab=np.sqrt(gamma*vb)
            update=np.linalg.inv(np.eye(k)[None]+private*ff)
            det=np.linalg.slogdet(np.eye(k)[None]+private*ff)[1]
            transformed_ff=ff-private*np.einsum("pij,pjk,pkl->pil",ff,update,ff,optimize=True)
            transformed_fb=fb-private*np.einsum("pij,pjk,pqkl->pqil",ff,update,fb,optimize=True)
            transformed_bb=bb[None]-private*np.einsum("pqai,pab,pqbj->pqij",fb,update,fb,optimize=True)
            psi=np.zeros((p+1,p+1,2*k,2*k))
            psi[1:,:, :k,:k]=(af*af*transformed_ff)[:,None]
            psi[1:,1:,:k,k:]=af*ab*transformed_fb
            psi[1:,1:,k:,:k]=(af*ab*transformed_fb).swapaxes(-1,-2)
            psi[1:,1:,k:,k:]=ab*ab*transformed_bb
            psi[0,1:,k:,k:]=ab*ab*bb
            psi=.5*(psi+psi.swapaxes(-1,-2))
            states.append({"private_variance":private,"foreground_loading":af,
                "background_loading":ab,"inverse_update":update,"det_update":det,
                "psi":psi})
        output.append({"inverse":inverse,"logdet":logdet,"fi":fi,"bi":bi,
                       "ff":ff,"fb":fb,"states":states})
    return {"regimes":output,"foreground_design":hf,"background_design":hb,
            "private_background_kernel":kernel,"dof":d,
            "n_coherence":len(kappas),"n_background":p+1,"midpoint":float(midpoint)}


def coherent_graph_observation_messages(values,geometry):
    """Messages retain coherence-dependent local constants in q(TB,c)."""
    y=np.asarray(values,float);n=len(y);p=geometry["n_background"]-1
    constants=[];linear=[];quadratic=[]
    for item in geometry["regimes"]:
        rhs_f=np.einsum("pdk,nd->npk",item["fi"],y,optimize=True)
        rhs_b=np.einsum("qdk,nd->nqk",item["bi"],y,optimize=True)
        energy=np.einsum("nd,de,ne->n",y,item["inverse"],y,optimize=True)
        all_c=[];all_h=[];all_psi=[]
        for state in item["states"]:
            v=state["private_variance"];m=state["inverse_update"]
            af=state["foreground_loading"];ab=state["background_loading"]
            corrected=energy[:,None]-v*np.einsum("npi,pij,npj->np",rhs_f,m,rhs_f,optimize=True)
            c_on=-.5*(geometry["dof"]*np.log(2.*np.pi)+item["logdet"]
                +state["det_update"][None]+corrected)
            c_off=-.5*(geometry["dof"]*np.log(2.*np.pi)+item["logdet"]+energy)
            c=np.concatenate([c_off[:,None],c_on],axis=1)
            h=np.zeros((n,p+1,p+1,8))
            hf=af*(rhs_f-v*np.einsum("pij,pjk,npk->npi",item["ff"],m,rhs_f,optimize=True))
            hb=ab*(rhs_b[:,None]-v*np.einsum("pqai,pab,npb->npqi",item["fb"],m,rhs_f,optimize=True))
            h[:,1:,:,:4]=hf[:,:,None]
            h[:,1:,1:,4:]=hb
            h[:,0,1:,4:]=ab*rhs_b
            all_c.append(np.broadcast_to(c[:,:,None],(n,p+1,p+1)))
            all_h.append(h);all_psi.append(state["psi"])
        constants.append(np.concatenate(all_c,axis=2))
        linear.append(np.concatenate(all_h,axis=2))
        quadratic.append(np.concatenate(all_psi,axis=1))
    return {"constant":np.stack(constants,axis=1),
        "linear":np.stack(linear,axis=1),"quadratic":np.stack(quadratic,axis=0),
        "n_background":p+1,"n_coherence":geometry["n_coherence"]}


def infer_coherent_source_graph_group(messages,parameters,period,initial_regime=None,
                                      maxiter=900,tolerance=1e-8):
    """Standard collapsed CAVI; all coherence-dependent constants are retained."""
    c=messages["constant"];h=messages["linear"];psi=messages["quadratic"]
    n,r,f,q=c.shape
    prior=_source_priors(parameters,period)
    cp=np.asarray(parameters["foreground_coherence_probability"],float)
    logshared=(np.log(cp)[:,None]+prior["background"][None]).reshape(-1)
    assert len(logshared)==q
    eta=np.exp(prior["foreground_mu"])
    fp=np.r_[prior["null_f"],prior["present_f"]+prior["kernel"]@eta]
    init=np.broadcast_to(np.exp(prior["regime"]),(n,r)) if initial_regime is None else initial_regime
    local=_probability(np.einsum("nrfq,q->nrf",c,np.exp(logshared),optimize=True)
        +np.log(init)[:,:,None]+fp[None,None,:],axis=(1,2))
    history=[];start=_time.perf_counter()
    for iteration in range(int(maxiter)):
        covariance,mean,gain=_shared_graph_gaussian(local,h,psi)
        expected_c=np.einsum("nrf,nrfq->q",local,c,optimize=True)
        shared=_probability(logshared+expected_c+gain)
        eta=_probability(prior["foreground_mu"]+local[:,:,1:].sum(axis=(0,1))@prior["kernel"])
        fp=np.r_[prior["null_f"],prior["present_f"]+prior["kernel"]@eta]
        second=covariance+mean[:,:,None]*mean[:,None,:]
        score=np.einsum("nrfq,q->nrf",c,shared,optimize=True)
        score+=np.einsum("nrfqi,qi->nrf",h,shared[:,None]*mean,optimize=True)
        weighted=shared[:,None,None]*second
        if psi.ndim==5:
            score-=.5*np.einsum("rfqij,qji->rf",psi,weighted,optimize=True)[None]
        else:
            score-=.5*np.einsum("nrfqij,qji->nrf",psi,weighted,optimize=True)
        local=_probability(score+prior["regime"][None,:,None]+fp[None,None,:],axis=(1,2))
        covariance,mean,gain=_shared_graph_gaussian(local,h,psi)
        expected_c=np.einsum("nrf,nrfq->q",local,c,optimize=True)
        shared=_probability(logshared+expected_c+gain)
        eta=_probability(prior["foreground_mu"]+local[:,:,1:].sum(axis=(0,1))@prior["kernel"])
        fp=np.r_[prior["null_f"],prior["present_f"]+prior["kernel"]@eta]
        value=float(np.sum(local*(prior["regime"][None,:,None]+fp[None,None,:]
                                  -np.log(np.maximum(local,np.finfo(float).tiny)))))
        value+=float(shared@(logshared+expected_c+gain-np.log(np.maximum(shared,np.finfo(float).tiny))))
        value+=float(eta@(prior["foreground_mu"]-np.log(np.maximum(eta,np.finfo(float).tiny))))
        history.append(value)
        if len(history)>1 and abs(history[-1]-history[-2])<=tolerance*(1.+abs(history[-2])):break
    foreground=local.sum(axis=1)
    posterior=foreground[:,1:]+foreground[:,:1]*(np.exp(prior["kernel"])@eta)[None,:]
    return {"posterior":posterior,"foreground_null_probability":foreground[:,0],
        "regime_posterior":local.sum(axis=2),"local_posterior":local,
        "shared_state_probability":shared,"shared_mean":mean,"shared_covariance":covariance,
        "foreground_mu_posterior":eta,
        "coherence_posterior":shared.reshape(len(cp),-1).sum(axis=1),
        "background_posterior":shared.reshape(len(cp),-1).sum(axis=0),
        "elbo_history":np.asarray(history),"iterations":iteration+1,
        "elapsed_s":_time.perf_counter()-start}


def predict_coherent_source_graph_observations(data,parameters,*,maxiter=900,
                                              tolerance=1e-8,progress=False):
    """Same physical ownership; a phase parent does not merge individual periods."""
    graph=make_source_graph(data,parameters.get("topology","private_foregrounds"))
    assert graph["topology"]=="private_foregrounds"
    n=len(data["trace_id"]);p=len(data["period"]);g=len(data["run_names"])
    posterior=np.empty((n,p));null=np.empty(n)
    regimes=np.empty((n,len(parameters["regime_probability"])))
    states=source_graph_covariance_state(data)
    z=(states-parameters["state_center"])/parameters["state_scale"]
    initial=_probability(np.column_stack([np.ones(n),z])@parameters["state_coefficient"]
                         +np.log(parameters["regime_probability"])[None])
    geometries={};reports=[]
    offsets={int(row):(j,k) for j,layout in enumerate(data["layouts"])
             for k,row in enumerate(layout["record_index"])}
    coherence=[]
    for group in range(g):
        rows=np.flatnonzero(data["run_index"]==group)
        support=np.any(data["mask"][rows],axis=0)
        midpoint=float(.5*(data["time"][support][0]+data["time"][support][-1]))
        chunks=[]
        for layout_id in np.unique(data["layout_index"][rows]):
            key=(int(layout_id),midpoint)
            if key not in geometries:
                geometries[key]=build_coherent_graph_layout(
                    data["layouts"][int(layout_id)],parameters,data["period"],midpoint)
            chosen=rows[data["layout_index"][rows]==layout_id]
            pos=np.asarray([offsets[int(row)][1] for row in chosen])
            value=data["layouts"][int(layout_id)]["value"][pos]/parameters["signal_scale"]
            chunks.append((chosen,coherent_graph_observation_messages(value,geometries[key])))
        order=np.concatenate([x[0] for x in chunks])
        quadratic=(chunks[0][1]["quadratic"] if len(chunks)==1 else
            np.stack([chunks[j][1]["quadratic"] for j in range(len(chunks)) for _ in chunks[j][0]]))
        messages={"constant":np.concatenate([x[1]["constant"] for x in chunks]),
                  "linear":np.concatenate([x[1]["linear"] for x in chunks]),
                  "quadratic":quadratic}
        result=infer_coherent_source_graph_group(messages,parameters,data["period"],
             initial_regime=initial[order],maxiter=maxiter,tolerance=tolerance)
        posterior[order]=result["posterior"];null[order]=result["foreground_null_probability"]
        regimes[order]=result["regime_posterior"];coherence.append(result["coherence_posterior"])
        report={"run":str(data["run_names"][group]),"n_record":len(rows),
                "iterations":result["iterations"],"elapsed_s":result["elapsed_s"],
                "initial_elbo":float(result["elbo_history"][0]),
                "final_elbo":float(result["elbo_history"][-1]),
                "foreground_coherence_posterior":result["coherence_posterior"].tolist()}
        reports.append(report)
        if progress:print("COHERENT_SOURCE_GRAPH_CONTEXT",json.dumps(report),flush=True)
    member=(np.arange(g)[:,None]==data["run_index"][None]).astype(float)
    estimate=posterior@data["period"];mean=(member/member.sum(1,keepdims=True))@estimate
    graph["foreground_coherence_parent_index"]=data["run_index"].copy()
    return {"posterior":posterior,"estimate":estimate,"group_mean":mean,
        "deviation":estimate-mean[data["run_index"]],
        "foreground_null_probability":null,"regime_posterior":regimes,
        "foreground_coherence_posterior":np.asarray(coherence),
        "trace_id":data["trace_id"],"run_names":data["run_names"],"run_index":data["run_index"],
        "graph":graph,"context_summary":reports}


def source_graph_raw_operator(time,layout):
    """Map an entire raw view into its own observed OU/trend coordinates."""
    t=len(time)
    white=ou_whiten(np.eye(t),np.asarray(time),np.broadcast_to(layout["mask"],(t,t)),
                    np.full(t,layout["tau"]))
    return white[:,layout["observed"]]@layout["projection"]


def _raw_source_design(time,period,midpoint,cholesky):
    angle=2.*np.pi*(np.asarray(time)[None,:,None]-float(midpoint))/np.column_stack(
        [period,period/2.])[:,None,:]
    raw=np.stack([np.cos(angle),np.sin(angle)],axis=-1).reshape(len(period),len(time),4)
    return np.einsum("ptk,kj->ptj",raw,cholesky,optimize=True)


def build_joint_source_graph_statistics(operators,parameters,period,time,midpoint=0.):
    """Exact full-P private BG shared across No and BGref, with optional FGref.

    operators = [W_No, W_Fref or None, W_Bref or None]; each W is T x d_view.
    A fold-level reference scale/noise is learned by the joint training objective.
    The private kernel retains all raw-grid eigenmodes; no low-rank tail surrogate.
    """
    wn,wf,wb=operators
    lf=np.asarray(parameters.get("foreground_coefficient_cholesky",
        np.diag(_harmonic_scale(parameters["foreground_h2"]))),float)
    lb=np.asarray(parameters.get("background_coefficient_cholesky",
        np.diag(_harmonic_scale(parameters["background_h2"]))),float)
    rawf=_raw_source_design(time,period,midpoint,lf)
    rawb=_raw_source_design(time,period,midpoint,lb)
    kernel=np.einsum("p,ptk,puk->tu",parameters["background_period_prior"],rawb,rawb,optimize=True)
    eigenvalue,eigenvector=np.linalg.eigh(.5*(kernel+kernel.T))
    private=eigenvector*np.sqrt(np.maximum(eigenvalue,0.))[None,:]
    dn=wn.shape[1];df=0 if wf is None else wf.shape[1];db=0 if wb is None else wb.shape[1]
    d=dn+df+db;p=len(period);gamma=float(parameters["background_shared_fraction"])
    af=float(parameters.get("reference_foreground_scale",1.))
    ab=float(parameters.get("reference_background_scale",1.))
    nf=float(parameters.get("reference_foreground_noise_variance",1.))
    nb=float(parameters.get("reference_background_noise_variance",1.))
    fn=np.einsum("td,ptk->pdk",wn,rawf,optimize=True)
    bn=np.einsum("td,ptk->pdk",wn,rawb,optimize=True)
    ffref=None if wf is None else np.einsum("td,ptk->pdk",wf,rawf,optimize=True)
    bbref=None if wb is None else np.einsum("td,ptk->pdk",wb,rawb,optimize=True)
    en=wn.T@private;eb=None if wb is None else wb.T@private
    output=[]
    for vf,vb,vn in np.asarray(parameters["regime_variance"],float):
        diagonal=np.r_[np.full(dn,vn),np.full(df,nf),np.full(db,nb)]
        precision=1./diagonal
        u=np.zeros((d,len(time)));u[:dn]=np.sqrt((1.-gamma)*vb)*en
        if db:u[dn+df:]=ab*np.sqrt(1.-gamma)*eb
        weighted=precision[:,None]*u
        invprivate=np.linalg.inv(np.eye(len(time))+u.T@weighted)
        logdet=float(np.log(diagonal).sum()+np.linalg.slogdet(np.eye(len(time))+u.T@weighted)[1])
        foreground=np.zeros((p,d,4));foreground[:,:dn]=np.sqrt(vf)*fn
        background=np.zeros((p,d,4));background[:,:dn]=np.sqrt(gamma*vb)*bn
        if df:foreground[:,dn:dn+df]=af*ffref
        if db:background[:,dn+df:]=ab*np.sqrt(gamma)*bbref
        # Explicit contraction indices keep the raw-private and harmonic axes distinct.
        wi=weighted@invprivate
        fg_inverse=precision[None,:,None]*foreground-np.einsum(
            "dt,et,pek->pdk",wi,u,precision[None,:,None]*foreground,optimize=True)
        bg_inverse=precision[None,:,None]*background-np.einsum(
            "dt,et,pek->pdk",wi,u,precision[None,:,None]*background,optimize=True)
        sff=np.einsum("pdi,pdj->pij",foreground,fg_inverse,optimize=True)
        sbb=np.einsum("qdi,qdj->qij",background,bg_inverse,optimize=True)
        sfb=np.einsum("pdi,qdj->pqij",foreground,bg_inverse,optimize=True)
        output.append({"precision_diagonal":precision,"private_weighted_loading":weighted,
            "private_inverse":invprivate,"logdet":logdet,"foreground":foreground,
            "background":background,"inverse_foreground":fg_inverse,"inverse_background":bg_inverse,
            "ff":sff,"bb":sbb,"fb":sfb})
    return {"regimes":output,"dof":d,"view_dof":np.asarray([dn,df,db]),
            "n_period":p,"n_coherence":len(parameters["foreground_coherence"]),
            "foreground_coherence":np.asarray(parameters["foreground_coherence"],float),
            "private_raw_kernel":kernel,"private_raw_factor":private,
            "private_kernel_approximation":"none; all raw-grid modes retained"}


def joint_source_graph_observation_messages(values,statistics):
    """One joint factor owns each No and each legal distinct reference view."""
    y=np.asarray(values,float);n=len(y);p=statistics["n_period"];k=4
    constants=[];linear=[];quadratic=[]
    for item in statistics["regimes"]:
        weighted_y=y*item["precision_diagonal"][None]
        # y^T D^-1 U, using the stored weighted loading exactly once.
        projection=y@item["private_weighted_loading"]
        energy=np.sum(y*weighted_y,axis=1)-np.einsum(
            "nt,tu,nu->n",projection,item["private_inverse"],projection,optimize=True)
        rhsf=np.einsum("pdk,nd->npk",item["inverse_foreground"],y,optimize=True)
        rhsb=np.einsum("qdk,nd->nqk",item["inverse_background"],y,optimize=True)
        all_c=[];all_h=[];all_psi=[]
        for kappa in statistics["foreground_coherence"]:
            v=1.-kappa;s=np.sqrt(kappa)
            m=np.linalg.inv(np.eye(k)[None]+v*item["ff"])
            logdet=np.linalg.slogdet(np.eye(k)[None]+v*item["ff"])[1]
            corrected=energy[:,None]-v*np.einsum("npi,pij,npj->np",rhsf,m,rhsf,optimize=True)
            con_on=-.5*(statistics["dof"]*np.log(2.*np.pi)+item["logdet"]+logdet[None]+corrected)
            con_off=-.5*(statistics["dof"]*np.log(2.*np.pi)+item["logdet"]+energy)
            c=np.concatenate([con_off[:,None],con_on],axis=1)
            h=np.zeros((n,p+1,p+1,8))
            h[:,1:,:,:4]=(s*(rhsf-v*np.einsum("pij,pjk,npk->npi",
                item["ff"],m,rhsf,optimize=True)))[:,:,None]
            h[:,1:,1:,4:]=rhsb[:,None]-v*np.einsum("pqai,pab,npb->npqi",
                item["fb"],m,rhsf,optimize=True)
            h[:,0,1:,4:]=rhsb
            psi=np.zeros((p+1,p+1,8,8))
            psi[1:,:,:4,:4]=(kappa*(item["ff"]-v*np.einsum(
                "pij,pjk,pkl->pil",item["ff"],m,item["ff"],optimize=True)))[:,None]
            cross=s*(item["fb"]-v*np.einsum("pij,pjk,pqkl->pqil",
                item["ff"],m,item["fb"],optimize=True))
            psi[1:,1:,:4,4:]=cross;psi[1:,1:,4:,:4]=cross.swapaxes(-1,-2)
            psi[1:,1:,4:,4:]=item["bb"][None]-v*np.einsum(
                "pqai,pab,pqbj->pqij",item["fb"],m,item["fb"],optimize=True)
            psi[0,1:,4:,4:]=item["bb"]
            psi=.5*(psi+psi.swapaxes(-1,-2))
            all_c.append(np.broadcast_to(c[:,:,None],(n,p+1,p+1)))
            all_h.append(h);all_psi.append(psi)
        constants.append(np.concatenate(all_c,axis=2))
        linear.append(np.concatenate(all_h,axis=2));quadratic.append(np.concatenate(all_psi,axis=1))
    return {"constant":np.stack(constants,axis=1),"linear":np.stack(linear,axis=1),
            "quadratic":np.stack(quadratic,axis=0)}


def paired_source_period_states(period,*,foreground_reference=False,background_reference=False,
                                foreground_period=None,background_period=None):
    """Ragged exact state support; legal points constrain each physical source."""
    p=len(period)
    fm=None if foreground_period is None else _period_mass(period,np.asarray([foreground_period]))[0]
    bm=None if background_period is None else _period_mass(period,np.asarray([background_period]))[0]
    parts=[]
    for activity in range(4):
        onf=bool(activity&1);onb=bool(activity&2)
        seenf=onf or foreground_reference or fm is not None
        seenb=onb or background_reference or bm is not None
        f=(np.flatnonzero(fm>0.) if fm is not None else np.arange(p)) if seenf else np.asarray([-1])
        b=(np.flatnonzero(bm>0.) if bm is not None else np.arange(p)) if seenb else np.asarray([-1])
        ff,bb=np.meshgrid(f,b,indexing="ij");ff=ff.reshape(-1);bb=bb.reshape(-1)
        mark=np.zeros(len(ff))
        if fm is not None:mark+=np.log(fm[ff])
        if bm is not None:mark+=np.log(bm[bb])
        parts.append((ff,bb,np.full(len(ff),activity,int),mark))
    return {"foreground_index":np.concatenate([x[0] for x in parts]),
        "background_index":np.concatenate([x[1] for x in parts]),
        "activity":np.concatenate([x[2] for x in parts]),
        "point_log_likelihood":np.concatenate([x[3] for x in parts]),
        "foreground_reference":bool(foreground_reference),
        "background_reference":bool(background_reference),
        "period_owner":"two independent physical source nodes per optical record"}


def build_paired_source_statistics(operators,time,period,midpoint=0.):
    """Parameter-free No and reference moments for the final dual-period graph."""
    wn,wf,wb=operators
    raw=_raw_source_design(time,period,midpoint,np.eye(4))
    no=np.einsum("td,ptk->pdk",wn,raw,optimize=True)
    fg=None if wf is None else np.einsum("td,ptk->pdk",wf,raw,optimize=True)
    bg=None if wb is None else np.einsum("td,ptk->pdk",wb,raw,optimize=True)
    cross=np.einsum("pdi,qdj->pqij",no,no,optimize=True)
    index=np.arange(len(period))
    return {"period":np.asarray(period),"midpoint":float(midpoint),
        "view_dof":np.asarray([wn.shape[1],0 if wf is None else wf.shape[1],0 if wb is None else wb.shape[1]]),
        "no_design":no,"foreground_reference_design":fg,"background_reference_design":bg,
        "no_cross":cross,"no_gram":cross[index,index],
        "foreground_reference_gram":None if fg is None else np.einsum("pdi,pdj->pij",fg,fg,optimize=True),
        "background_reference_gram":None if bg is None else np.einsum("pdi,pdj->pij",bg,bg,optimize=True)}


def build_paired_source_graph_geometry(statistics,parameters,states):
    """Final v2 B: each physical F/B period is local; private/shared ranks are 8."""
    lf=np.asarray(parameters.get("foreground_coefficient_cholesky",
        np.diag(_harmonic_scale(parameters["foreground_h2"]))),float)
    lb=np.asarray(parameters.get("background_coefficient_cholesky",
        np.diag(_harmonic_scale(parameters["background_h2"]))),float)
    fi=np.maximum(states["foreground_index"],0);bi=np.maximum(states["background_index"],0)
    activity=states["activity"];onf=((activity&1)>0).astype(float);onb=((activity&2)>0).astype(float)
    dn,df,db=statistics["view_dof"]
    alpha_f=float(parameters.get("reference_foreground_scale",1.))
    alpha_b=float(parameters.get("reference_background_scale",1.))
    noise_f=float(parameters.get("reference_foreground_noise_variance",1.))
    noise_b=float(parameters.get("reference_background_noise_variance",1.))
    kappa=np.asarray(parameters["foreground_coherence"],float)
    share_b=float(parameters["background_shared_fraction"])
    private=np.column_stack([np.repeat(np.sqrt(1.-kappa)[:,None],4,axis=1),
                             np.full((len(kappa),4),np.sqrt(1.-share_b))])
    shared=np.column_stack([np.repeat(np.sqrt(kappa)[:,None],4,axis=1),
                            np.full((len(kappa),4),np.sqrt(share_b))])
    regimes=[]
    for vf,vb,vn in np.asarray(parameters["regime_variance"],float):
        ff=(onf*vf/vn)[:,None,None]*statistics["no_gram"][fi]
        bb=(onb*vb/vn)[:,None,None]*statistics["no_gram"][bi]
        if df:ff=ff+alpha_f**2/noise_f*statistics["foreground_reference_gram"][fi]
        if db:bb=bb+alpha_b**2/noise_b*statistics["background_reference_gram"][bi]
        fb=(onf*onb*np.sqrt(vf*vb)/vn)[:,None,None]*statistics["no_cross"][fi,bi]
        ff=np.einsum("ai,sab,bj->sij",lf,ff,lf,optimize=True)
        bb=np.einsum("ai,sab,bj->sij",lb,bb,lb,optimize=True)
        fb=np.einsum("ai,sab,bj->sij",lf,fb,lb,optimize=True)
        total=np.zeros((len(fi),8,8))
        total[:,:4,:4]=ff;total[:,4:,4:]=bb
        total[:,:4,4:]=fb;total[:,4:,:4]=fb.swapaxes(-1,-2)
        invs=[];crosses=[];psis=[];determinants=[]
        for dp,ds in zip(private,shared):
            local=np.eye(8)[None]+dp[None,:,None]*total*dp[None,None,:]
            inverse=np.linalg.inv(local)
            cross=dp[None,:,None]*total*ds[None,None,:]
            psi=ds[None,:,None]*total*ds[None,None,:]-np.einsum(
                "sai,sab,sbj->sij",cross,inverse,cross,optimize=True)
            invs.append(inverse);crosses.append(cross)
            psis.append(.5*(psi+psi.swapaxes(-1,-2)))
            determinants.append(np.linalg.slogdet(local)[1])
        regimes.append({"inverse_local":np.stack(invs,axis=1),
            "private_shared_cross":np.stack(crosses,axis=1),
            "quadratic":np.stack(psis,axis=1),
            "logdet_local":np.stack(determinants,axis=1),
            "no_foreground_loading":onf*np.sqrt(vf)/vn,
            "no_background_loading":onb*np.sqrt(vb)/vn,
            "foreground_reference_loading":alpha_f/noise_f,
            "background_reference_loading":alpha_b/noise_b,
            "noise_variance":np.asarray([vn,noise_f,noise_b]),
            "logdet_noise":float(dn*np.log(vn)+df*np.log(noise_f)+db*np.log(noise_b))})
    return {"regimes":regimes,"states":states,"private_loading":private,
            "shared_loading":shared,"foreground_cholesky":lf,"background_cholesky":lb,
            "view_dof":statistics["view_dof"],"source_graph_generation":"coherent_dual_period_v2"}


def paired_source_graph_observation_messages(values,statistics,geometry):
    """Joint view likelihood with reference roles independent of No activity."""
    y=np.asarray(values,float);dn,df,db=statistics["view_dof"]
    yn=y[:,:dn];yf=y[:,dn:dn+df];yb=y[:,dn+df:]
    nf=np.einsum("pdk,nd->npk",statistics["no_design"],yn,optimize=True)
    nb=nf
    rf=None if not df else np.einsum("pdk,nd->npk",statistics["foreground_reference_design"],yf,optimize=True)
    rb=None if not db else np.einsum("pdk,nd->npk",statistics["background_reference_design"],yb,optimize=True)
    energy=np.column_stack([np.sum(yn*yn,axis=1),np.sum(yf*yf,axis=1),np.sum(yb*yb,axis=1)])
    states=geometry["states"];fi=np.maximum(states["foreground_index"],0);bi=np.maximum(states["background_index"],0)
    constants=[];linear=[];private_linear=[]
    for item in geometry["regimes"]:
        tf=nf[:,fi]*item["no_foreground_loading"][None,:,None]
        tb=nb[:,bi]*item["no_background_loading"][None,:,None]
        if df:tf=tf+item["foreground_reference_loading"]*rf[:,fi]
        if db:tb=tb+item["background_reference_loading"]*rb[:,bi]
        tf=np.einsum("nsi,ij->nsj",tf,geometry["foreground_cholesky"],optimize=True)
        tb=np.einsum("nsi,ij->nsj",tb,geometry["background_cholesky"],optimize=True)
        t=np.concatenate([tf,tb],axis=-1)
        local_rhs=t[:,:,None,:]*geometry["private_loading"][None,None]
        local_mean=np.einsum("scij,nscj->nsci",item["inverse_local"],local_rhs,optimize=True)
        h=t[:,:,None,:]*geometry["shared_loading"][None,None]-np.einsum(
            "scai,nsca->nsci",item["private_shared_cross"],local_mean,optimize=True)
        correction=np.einsum("nsci,nsci->nsc",local_rhs,local_mean,optimize=True)
        e=energy@(1./item["noise_variance"])
        con=-.5*(float(np.sum(statistics["view_dof"]))*np.log(2.*np.pi)
            +item["logdet_noise"]+e[:,None,None]+item["logdet_local"][None]-correction)
        constants.append(con);linear.append(h);private_linear.append(local_rhs)
    return {"constant":np.stack(constants,axis=1),"linear":np.stack(linear,axis=1),
        "quadratic":np.stack([x["quadratic"] for x in geometry["regimes"]]),
        "private_linear":np.stack(private_linear,axis=1)}


def _paired_period_priors(parameters,period):
    fg=np.asarray(parameters["foreground_period_prior"],float)
    bg=np.asarray(parameters["background_period_prior"],float)
    sf=float(parameters["foreground_within_sigma"])
    sb=float(parameters.get("background_within_sigma",
        max(float(np.sqrt(bg@((period-bg@period)**2))),float(np.median(np.diff(period))))))
    kf=-.5*((period[:,None]-period[None])/sf)**2
    kb=-.5*((period[:,None]-period[None])/sb)**2
    kf-=logsumexp(kf,axis=0,keepdims=True);kb-=logsumexp(kb,axis=0,keepdims=True)
    if not parameters.get("foreground_cohort",True):kf=np.broadcast_to(np.log(fg)[:,None],kf.shape).copy()
    if not parameters.get("background_cohort",True):kb=np.broadcast_to(np.log(bg)[:,None],kb.shape).copy()
    if "source_activity_probability" in parameters:
        activity=np.asarray(parameters["source_activity_probability"],float)
    else:
        pf=float(parameters["foreground_null"]);pb=float(parameters["shared_background_null"])
        activity=np.asarray([pf*pb,(1.-pf)*pb,pf*(1.-pb),(1.-pf)*(1.-pb)])
    return {"log_mu_f":np.log(fg),"log_mu_b":np.log(bg),"kernel_f":kf,"kernel_b":kb,
        "log_activity":np.log(activity),"log_regime":np.log(parameters["regime_probability"]),
        "log_coherence":np.log(parameters["foreground_coherence_probability"])}


def _paired_state_prior(states,prior,eta_f,eta_b):
    f=states["foreground_index"];b=states["background_index"]
    vf=(prior["kernel_f"]@eta_f)[np.maximum(f,0)]
    vb=(prior["kernel_b"]@eta_b)[np.maximum(b,0)]
    return (prior["log_activity"][states["activity"]]+states["point_log_likelihood"]
            +np.where(f>=0,vf,0.)+np.where(b>=0,vb,0.))


def _paired_shared_gaussian(items,locals_,n_coherence):
    precision=np.broadcast_to(np.eye(8),(n_coherence,8,8)).copy()
    linear=np.zeros((n_coherence,8));constant=np.zeros(n_coherence)
    for item,local in zip(items,locals_):
        m=item["messages"];psi=m["quadratic"]
        if psi.ndim==5:
            precision+=np.einsum("rs,rscij->cij",local.sum(axis=0),psi,optimize=True)
        else:
            precision+=np.einsum("nrs,nrscij->cij",local,psi,optimize=True)
        linear+=np.einsum("nrs,nrsci->ci",local,m["linear"],optimize=True)
        constant+=np.einsum("nrs,nrsc->c",local,m["constant"],optimize=True)
    covariance=np.linalg.inv(precision)
    mean=np.einsum("cij,cj->ci",covariance,linear)
    gain=.5*(np.einsum("ci,ci->c",linear,mean)-np.linalg.slogdet(precision)[1])
    return covariance,mean,gain,constant


def _paired_mu_update(items,locals_,prior,p):
    count_f=np.zeros(p);count_b=np.zeros(p)
    for item,local in zip(items,locals_):
        weight=local.sum(axis=(0,1));s=item["states"]
        f=s["foreground_index"];b=s["background_index"]
        count_f+=np.bincount(f[f>=0],weights=weight[f>=0],minlength=p)
        count_b+=np.bincount(b[b>=0],weights=weight[b>=0],minlength=p)
    return (_probability(prior["log_mu_f"]+count_f@prior["kernel_f"]),
            _probability(prior["log_mu_b"]+count_b@prior["kernel_b"]))


def infer_paired_source_graph_group(items,parameters,period,*,maxiter=900,
                                   tolerance=1e-8,initial_state=None):
    """Ragged q(TFi,TBi,r,e), two phase parents, exact conditional private Gauss."""
    prior=_paired_period_priors(parameters,period);nc=len(prior["log_coherence"]);p=len(period)
    if initial_state is None:
        ef=np.exp(prior["log_mu_f"]);eb=np.exp(prior["log_mu_b"])
        coherence=np.exp(prior["log_coherence"]);locals_=[]
        for item in items:
            m=item["messages"];psi=m["quadratic"]
            trace=np.trace(psi,axis1=-2,axis2=-1)
            if psi.ndim==5:trace=trace[None]
            score=np.einsum("nrsc,c->nrs",m["constant"]-.5*trace,coherence,optimize=True)
            init=item.get("initial_regime",np.broadcast_to(np.exp(prior["log_regime"]),score.shape[:2]))
            local=_probability(score+np.log(init)[:,:,None]
                +_paired_state_prior(item["states"],prior,ef,eb)[None,None],axis=(1,2))
            locals_.append(local)
    else:
        ef=np.asarray(initial_state["foreground_mu_posterior"]).copy()
        eb=np.asarray(initial_state["background_mu_posterior"]).copy()
        coherence=np.asarray(initial_state["coherence_posterior"]).copy()
        locals_=[np.array(x,copy=True) for x in initial_state["local_posterior"]]
    history=[];start=_time.perf_counter()
    for iteration in range(int(maxiter)):
        covariance,mean,gain,constant=_paired_shared_gaussian(items,locals_,nc)
        coherence=_probability(prior["log_coherence"]+constant+gain)
        ef,eb=_paired_mu_update(items,locals_,prior,p)
        second=covariance+mean[:,:,None]*mean[:,None,:]
        weighted=coherence[:,None,None]*second
        updated=[]
        for item in items:
            m=item["messages"];psi=m["quadratic"]
            score=np.einsum("nrsc,c->nrs",m["constant"],coherence,optimize=True)
            score+=np.einsum("nrsci,ci->nrs",m["linear"],coherence[:,None]*mean,optimize=True)
            if psi.ndim==5:
                score-=.5*np.einsum("rscij,cji->rs",psi,weighted,optimize=True)[None]
            else:
                score-=.5*np.einsum("nrscij,cji->nrs",psi,weighted,optimize=True)
            updated.append(_probability(score+prior["log_regime"][None,:,None]
                +_paired_state_prior(item["states"],prior,ef,eb)[None,None],axis=(1,2)))
        locals_=updated
        covariance,mean,gain,constant=_paired_shared_gaussian(items,locals_,nc)
        coherence=_probability(prior["log_coherence"]+constant+gain)
        ef,eb=_paired_mu_update(items,locals_,prior,p)
        value=0.
        for item,local in zip(items,locals_):
            value+=float(np.sum(local*(prior["log_regime"][None,:,None]
                +_paired_state_prior(item["states"],prior,ef,eb)[None,None]
                -np.log(np.maximum(local,np.finfo(float).tiny)))))
        value+=float(coherence@(prior["log_coherence"]+constant+gain-np.log(np.maximum(coherence,np.finfo(float).tiny))))
        value+=float(ef@(prior["log_mu_f"]-np.log(np.maximum(ef,np.finfo(float).tiny))))
        value+=float(eb@(prior["log_mu_b"]-np.log(np.maximum(eb,np.finfo(float).tiny))))
        history.append(value)
        if len(history)>1 and abs(history[-1]-history[-2])<=tolerance*(1.+abs(history[-2])):break
    fgprior=np.exp(prior["kernel_f"])@ef;bgprior=np.exp(prior["kernel_b"])@eb
    predictions=[]
    for item,local in zip(items,locals_):
        weight=local.sum(axis=1);s=item["states"];f=s["foreground_index"];b=s["background_index"]
        fp=weight[:,f>=0]@np.eye(p)[f[f>=0]]
        bp=weight[:,b>=0]@np.eye(p)[b[b>=0]]
        fp+=weight[:,f<0].sum(axis=1)[:,None]*fgprior[None]
        bp+=weight[:,b<0].sum(axis=1)[:,None]*bgprior[None]
        activity=weight@np.eye(4)[s["activity"]]
        predictions.append({"posterior":fp,"background_period_posterior":bp,
            "foreground_null_probability":activity[:,0]+activity[:,2],
            "background_null_probability":activity[:,0]+activity[:,1],
            "regime_posterior":local.sum(axis=2),"activity_posterior":activity})
    return {"predictions":predictions,"local_posterior":locals_,
        "coherence_posterior":coherence,"shared_mean":mean,"shared_covariance":covariance,
        "foreground_mu_posterior":ef,"background_mu_posterior":eb,
        "elbo_history":np.asarray(history),"iterations":iteration+1,
        "elapsed_s":_time.perf_counter()-start}


def recover_paired_private_gaussian(geometry,messages,result,record,regime,state,coherence):
    """Vectorized 16D shared/private moments, for EM sufficient-statistic reduction."""
    item=geometry["regimes"][int(regime)]
    inverse=item["inverse_local"][state,int(coherence)]
    cross=item["private_shared_cross"][state,int(coherence)]
    rhs=messages["private_linear"][int(record),int(regime),state,int(coherence)]
    mu=result["shared_mean"][int(coherence)];cov=result["shared_covariance"][int(coherence)]
    a=np.einsum("sij,sjk->sik",inverse,cross,optimize=True)
    local=np.einsum("sij,sj->si",inverse,rhs)-np.einsum("sij,j->si",a,mu)
    cvlocal=inverse+np.einsum("sij,jk,slk->sil",a,cov,a,optimize=True)
    cv_cross=-np.einsum("sij,jk->sik",a,cov,optimize=True)
    mean=np.concatenate([np.broadcast_to(mu,local.shape),local],axis=-1)
    total=np.zeros((len(local),16,16))
    total[:,:8,:8]=cov;total[:,8:,8:]=cvlocal
    total[:,8:,:8]=cv_cross;total[:,:8,8:]=cv_cross.swapaxes(-1,-2)
    return mean,total


def paired_source_em_statistics(items,result,parameters):
    """Batch records with identical source/view support before moment reduction.

    Conditional covariance is common within support. Weighted shared/private
    second moments are summed across records first, then projected to the eight
    signal components; no physical observation or period state is dropped.
    """
    r=len(parameters["regime_probability"]);c=len(parameters["foreground_coherence"])
    aggregate={"count":np.zeros((r,c,4,3)),"energy":np.zeros((r,c,4,3)),
        "cross":np.zeros((r,c,4,3,8)),"gram":np.zeros((r,c,4,3,8,8)),
        "regime_count":np.zeros(r),"activity_count":np.zeros(4),
        "coherence_count":np.asarray(result["coherence_posterior"]).copy(),
        "n_run":1,"n_observation":0}
    latent=np.asarray([[0,1],[2,3],[8,9],[10,11],[4,5],[6,7],[12,13],[14,15]])
    basis=np.asarray([[0,1],[2,3],[0,1],[2,3],[4,5],[6,7],[4,5],[6,7]])
    supports={}
    for item,local in zip(items,result["local_posterior"]):
        state=item["states"]
        key=(id(item["statistics"]),state["foreground_index"].tobytes(),
             state["background_index"].tobytes(),state["activity"].tobytes())
        records=supports.setdefault(key,[])
        for record in range(len(item["values"])):records.append((item,local,record))
    for records in supports.values():
        first=records[0][0];st=first["statistics"];geo=first["geometry"];state=first["states"]
        dn,df,db=st["view_dof"];fi=np.maximum(state["foreground_index"],0)
        bi=np.maximum(state["background_index"],0);s=len(fi);activity=state["activity"]
        indicator=np.eye(4)[activity]
        y=np.concatenate([item["values"][record:record+1] for item,_,record in records])
        local=np.stack([q[record] for _,q,record in records])
        pieces=[y[:,:dn],y[:,dn:dn+df],y[:,dn+df:]]
        no=np.einsum("pdk,nd->npk",st["no_design"],pieces[0],optimize=True)
        rf=None if not df else np.einsum("pdk,nd->npk",st["foreground_reference_design"],pieces[1],optimize=True)
        rb=None if not db else np.einsum("pdk,nd->npk",st["background_reference_design"],pieces[2],optimize=True)
        rhs=[np.concatenate([no[:,fi],no[:,bi]],axis=-1),
             np.zeros((len(y),s,8)) if not df else np.concatenate([rf[:,fi],np.zeros((len(y),s,4))],axis=-1),
             np.zeros((len(y),s,8)) if not db else np.concatenate([np.zeros((len(y),s,4)),rb[:,bi]],axis=-1)]
        energies=np.column_stack([np.sum(x*x,axis=1) for x in pieces]);spatials=[]
        for view in range(3):
            spatial=np.zeros((s,8,8))
            if view==0:
                spatial[:,:4,:4]=st["no_gram"][fi];spatial[:,4:,4:]=st["no_gram"][bi]
                spatial[:,:4,4:]=st["no_cross"][fi,bi]
                spatial[:,4:,:4]=st["no_cross"][fi,bi].swapaxes(-1,-2)
            elif view==1 and df:spatial[:,:4,:4]=st["foreground_reference_gram"][fi]
            elif view==2 and db:spatial[:,4:,4:]=st["background_reference_gram"][bi]
            spatials.append(spatial[:,basis[:,None,:,None],basis[None,:,None,:]])
        aggregate["regime_count"]+=local.sum(axis=(0,2))
        aggregate["activity_count"]+=local.sum(axis=(0,1))@indicator
        aggregate["n_observation"]+=len(y)
        for regime in range(r):
            for coherence in range(c):
                weight=local[:,regime]*result["coherence_posterior"][coherence]
                total=weight.sum(axis=0)
                inverse=geo["regimes"][regime]["inverse_local"][:,coherence]
                cross=geo["regimes"][regime]["private_shared_cross"][:,coherence]
                a=np.einsum("sij,sjk->sik",inverse,cross,optimize=True)
                mu=result["shared_mean"][coherence];cov=result["shared_covariance"][coherence]
                conditional=inverse+np.einsum("sij,jk,slk->sil",a,cov,a,optimize=True)
                conditional_cross=-np.einsum("sij,jk->sik",a,cov,optimize=True)
                local_rhs=np.stack([item["messages"]["private_linear"][record,regime,:,coherence]
                                    for item,_,record in records])
                local_mean=np.einsum("sij,nsj->nsi",inverse,local_rhs,optimize=True)-np.einsum("sij,j->si",a,mu)[None]
                weighted_mean=np.einsum("ns,nsi->si",weight,local_mean,optimize=True)
                second=np.zeros((s,16,16))
                second[:,:8,:8]=total[:,None,None]*(cov+mu[:,None]*mu[None,:])[None]
                second[:,8:,8:]=total[:,None,None]*conditional+np.einsum(
                    "ns,nsi,nsj->sij",weight,local_mean,local_mean,optimize=True)
                second[:,8:,:8]=total[:,None,None]*conditional_cross+weighted_mean[:,:,None]*mu[None,None,:]
                second[:,:8,8:]=second[:,8:,:8].swapaxes(-1,-2)
                moment=second[:,latent[:,None,:,None],latent[None,:,None,:]]
                mean=np.concatenate([np.broadcast_to(mu,local_mean.shape),local_mean],axis=-1)
                mass=weight@indicator
                for view,degree in enumerate(st["view_dof"]):
                    if not degree:continue
                    signal_gram=np.einsum("sijab,sijab->sij",spatials[view],moment,optimize=True)
                    signal_cross=np.einsum("ns,nsja,nsja->sj",
                        weight,rhs[view][:,:,basis],mean[:,:,latent],optimize=True)
                    aggregate["count"][regime,coherence,:,view]+=mass.sum(axis=0)*degree
                    aggregate["energy"][regime,coherence,:,view]+=mass.T@energies[:,view]
                    aggregate["cross"][regime,coherence,:,view]+=indicator.T@signal_cross
                    aggregate["gram"][regime,coherence,:,view]+=np.einsum(
                        "se,sij->eij",indicator,signal_gram,optimize=True)
    return aggregate


def paired_source_em_mstep(statistics,parameters,*,maxiter=50):
    """One complete-data Gaussian M step, with analytic autograd on small blocks.

    All time/period-dependent contractions were completed in the E step.
    Harmonic ratios, phase sharing, source/noise variances and reference scales
    optimize this same expected joint log likelihood, rather than quantized moments.
    """
    import torch
    torch.set_num_threads(int(__import__("os").cpu_count()))
    r=len(parameters["regime_probability"]);dtype=torch.float64
    eps=np.finfo(float).eps
    def logit(x):
        x=float(np.clip(x,eps,1.-eps));return np.log(x)-np.log1p(-x)
    initial=np.r_[np.log(np.asarray(parameters["regime_variance"])).reshape(-1),
        np.log([parameters.get("reference_foreground_scale",1.),parameters.get("reference_background_scale",1.)]),
        np.log([parameters.get("reference_foreground_noise_variance",1.),parameters.get("reference_background_noise_variance",1.)]),
        logit(parameters["foreground_h2"]),logit(parameters["background_h2"]),
        logit(parameters["foreground_coherence"][1]),logit(parameters["background_shared_fraction"])]
    count=torch.as_tensor(statistics["count"],dtype=dtype)
    energy=torch.as_tensor(statistics["energy"],dtype=dtype)
    cross=torch.as_tensor(statistics["cross"],dtype=dtype)
    gram=torch.as_tensor(statistics["gram"],dtype=dtype)
    active=torch.as_tensor([[0.,0.],[1.,0.],[0.,1.],[1.,1.]],dtype=dtype)
    def objective(array):
        theta=torch.tensor(array,dtype=dtype,requires_grad=True)
        variance=torch.exp(theta[:3*r]).reshape(r,3)
        alpha=torch.exp(theta[3*r:3*r+2]);refnoise=torch.exp(theta[3*r+2:3*r+4])
        hf,hb,kappa,gamma=torch.sigmoid(theta[3*r+4:3*r+8]).unbind()
        sf=torch.stack([torch.sqrt(1.-hf),torch.sqrt(hf)])
        sb=torch.stack([torch.sqrt(1.-hb),torch.sqrt(hb)])
        coh=torch.stack([torch.zeros((),dtype=dtype),kappa])
        zeros=torch.zeros((2,4),dtype=dtype)
        fg=torch.cat([torch.sqrt(coh)[:,None]*sf[None],
                      torch.sqrt(1.-coh)[:,None]*sf[None],zeros],dim=1)
        bg=torch.cat([zeros,torch.sqrt(gamma)*sb[None].expand(2,2),
                      torch.sqrt(1.-gamma)*sb[None].expand(2,2)],dim=1)
        no=(torch.sqrt(variance[:,0])[:,None,None,None]*active[None,None,:,0,None]*fg[None,:,None]
            +torch.sqrt(variance[:,1])[:,None,None,None]*active[None,None,:,1,None]*bg[None,:,None])
        reference_f=(alpha[0]*fg[None,:,None]).expand(r,2,4,8)
        reference_b=(alpha[1]*bg[None,:,None]).expand(r,2,4,8)
        weight=torch.stack([no,reference_f,reference_b],dim=3)
        noise=torch.stack([variance[:,2],refnoise[0].expand(r),refnoise[1].expand(r)],dim=-1)[:,None,None]
        residual=energy-2.*torch.sum(weight*cross,dim=-1)+torch.einsum(
            "rcevj,rcevjk,rcevk->rcev",weight,gram,weight)
        loss=.5*torch.sum(count*(np.log(2.*np.pi)+torch.log(noise))+residual/noise)
        loss.backward()
        return float(loss.detach()),theta.grad.detach().numpy().copy()
    before=objective(initial)[0]
    fit=minimize(objective,initial,jac=True,method="L-BFGS-B",bounds=[(-40.,40.)]*(3*r+4)+[(-16.,16.)]*4,
                 options={"maxiter":int(maxiter),"ftol":1e-10})
    x=fit.x;shape=expit(x[3*r+4:3*r+8])
    output=dict(parameters)
    output.update(regime_variance=np.exp(x[:3*r]).reshape(r,3),
        reference_foreground_scale=float(np.exp(x[3*r])),
        reference_background_scale=float(np.exp(x[3*r+1])),
        reference_foreground_noise_variance=float(np.exp(x[3*r+2])),
        reference_background_noise_variance=float(np.exp(x[3*r+3])),
        foreground_h2=float(shape[0]),background_h2=float(shape[1]),
        foreground_coherence=np.asarray([0.,shape[2]]),background_shared_fraction=float(shape[3]))
    for key in ["foreground_coefficient_cholesky","background_coefficient_cholesky"]:
        output.pop(key,None)
    rc=np.asarray(statistics["regime_count"])+eps;output["regime_probability"]=rc/rc.sum()
    ac=np.asarray(statistics["activity_count"])+eps;output["source_activity_probability"]=ac/ac.sum()
    cc=np.asarray(statistics["coherence_count"])+eps;output["foreground_coherence_probability"]=cc/cc.sum()
    output["foreground_null"]=float(output["source_activity_probability"][[0,2]].sum())
    output["shared_background_null"]=float(output["source_activity_probability"][[0,1]].sum())
    return output,{"initial_expected_negative_log_likelihood":before,
        "final_expected_negative_log_likelihood":float(fit.fun),"nit":int(fit.nit),
        "nfev":int(fit.nfev),"success":bool(fit.success),"message":str(fit.message),
        "n_continuous_parameters":len(initial),"time_or_period_data_used_in_M_step":False,
        "objective":"same joint Gaussian expected log likelihood; raw-view sufficient statistics"}


def _paired_subset_geometry(geometry,states,full_states,p):
    """Restrict exact point support without re-inverting common-layout matrices."""
    activity=states["activity"];hasf=states["foreground_reference"];hasb=states["background_reference"]
    sizes=[];offsets=[];offset=0
    for e in range(4):
        nf=p if (e&1 or hasf) else 1;nb=p if (e&2 or hasb) else 1
        offsets.append(offset);sizes.append(nb);offset+=nf*nb
    f=states["foreground_index"];b=states["background_index"]
    fp=np.where(((activity&1)>0)|hasf,np.maximum(f,0),0)
    bp=np.where(((activity&2)>0)|hasb,np.maximum(b,0),0)
    indices=np.asarray(offsets)[activity]+fp*np.asarray(sizes)[activity]+bp
    if np.array_equal(indices,np.arange(len(full_states["activity"]))) and np.array_equal(
            states["point_log_likelihood"],full_states["point_log_likelihood"]):return geometry
    aligned={"inverse_local","private_shared_cross","quadratic","logdet_local",
             "no_foreground_loading","no_background_loading"}
    result=dict(geometry);result["states"]=states
    result["regimes"]=[{k:(v[indices] if k in aligned else v) for k,v in item.items()}
                        for item in geometry["regimes"]]
    return result


def fit_paired_source_graph(data,*,training,reference,qualified,fg_rows,fg_values,
        bg_reference,bg_qualified,bg_rows,bg_values,initial_parameters,
        initial_reference_metadata=None,maxiter=900,progress=False):
    """Eight true joint-EM rounds on the original permitted training graph."""
    training=np.asarray(training,bool);rows=np.flatnonzero(training)
    parameters={k:np.array(v,copy=True) if isinstance(v,np.ndarray) else v
                for k,v in initial_parameters.items()}
    parameters.update(source_graph_generation="coherent_dual_period_v2",
                      topology="paired_individual_sources")
    parameters.setdefault("foreground_coherence",np.asarray([0.,.5]))
    parameters.setdefault("foreground_coherence_probability",np.asarray([.5,.5]))
    if "source_activity_probability" not in parameters:
        pf=float(parameters["foreground_null"]);pb=float(parameters["shared_background_null"])
        parameters["source_activity_probability"]=np.asarray([pf*pb,(1.-pf)*pb,pf*(1.-pb),(1.-pf)*(1.-pb)])
        parameters["background_shared_fraction"]=.5*(float(parameters["background_shared_fraction"])+.5)
    fg_map={int(i):v for i,v in zip(fg_rows,fg_values)};bg_map={int(i):v for i,v in zip(bg_rows,bg_values)}
    assert set(fg_map).issubset(set(rows)) and set(bg_map).issubset(set(rows))
    p=len(data["period"]);time=data["time"];scale=float(parameters["signal_scale"])
    offsets={int(row):(j,k) for j,layout in enumerate(data["layouts"])
             for k,row in enumerate(layout["record_index"])}
    operator_cache={};static_cache={};groups=[];reference_energy={"foreground":[],"background":[]}
    marked_b=training&np.asarray(bg_qualified,bool)&np.isfinite(bg_reference)
    if marked_b.any():
        rg=data["run_index"][marked_b]
        count=np.bincount(rg,minlength=len(data["run_names"]))
        mean=np.divide(np.bincount(rg,weights=bg_reference[marked_b],minlength=len(count)),count,
                       out=np.zeros(len(count)),where=count>0)
        within=float(np.sqrt(np.mean((bg_reference[marked_b]-mean[rg])**2)))
    else:
        mass=np.asarray(parameters["background_period_prior"])
        within=float(np.sqrt(mass@((data["period"]-mass@data["period"])**2)))
    parameters["background_within_sigma"]=max(within,float(np.median(np.diff(data["period"]))))
    for group in np.unique(data["run_index"][rows]):
        members=rows[data["run_index"][rows]==group]
        support=np.any(data["mask"][members],axis=0)
        midpoint=float(.5*(time[support][0]+time[support][-1]));records=[]
        for row in members:
            j,pos=offsets[int(row)];layout=data["layouts"][j]
            no_key=(layout["mask"].tobytes(),float(layout["tau"]))
            if no_key not in operator_cache:operator_cache[no_key]=source_graph_raw_operator(time,layout)
            operators=[operator_cache[no_key]];values=[layout["value"][pos]/scale];view_keys=[no_key]
            for name,mapping in [("foreground",fg_map),("background",bg_map)]:
                wave=mapping.get(int(row))
                if wave is None:operators.append(None);view_keys.append(None);continue
                mask=np.isfinite(wave);key=(mask.tobytes(),float(data["tau_selected"][row]))
                if key not in operator_cache:
                    ref_layout=_one_layout(time,mask,data["tau_selected"][row],data["period"])
                    operator_cache[key]=source_graph_raw_operator(time,ref_layout)
                operator=operator_cache[key];operators.append(operator);view_keys.append(key)
                value=np.where(mask,wave,0.)@operator/scale;values.append(value)
                reference_energy[name].append(float(value@value)/len(value))
            key=(tuple(view_keys),midpoint)
            if key not in static_cache:
                static_cache[key]=build_paired_source_statistics(operators,time,data["period"],midpoint)
            fpoint=float(reference[row]) if qualified[row] and np.isfinite(reference[row]) else None
            bpoint=float(bg_reference[row]) if bg_qualified[row] and np.isfinite(bg_reference[row]) else None
            states=paired_source_period_states(data["period"],foreground_reference=int(row) in fg_map,
                background_reference=int(row) in bg_map,foreground_period=fpoint,background_period=bpoint)
            records.append({"record_index":np.asarray([row]),"values":np.concatenate(values)[None],
                            "statistics":static_cache[key],"states":states,"cache_key":key})
        groups.append((int(group),records))
    initial_reference_metadata=initial_reference_metadata or {}
    for name in ["foreground","background"]:
        if reference_energy[name]:
            power=float(np.mean(reference_energy[name]))
            fitted=initial_reference_metadata.get(name+"_source_fit") or {}
            noise=float(fitted.get("noise_fraction",.5))
            parameters.setdefault("reference_"+name+"_scale",float(np.sqrt(_positive(power*(1.-noise)))))
            parameters.setdefault("reference_"+name+"_noise_variance",float(_positive(power*noise)))
        else:
            parameters.setdefault("reference_"+name+"_scale",1.)
            parameters.setdefault("reference_"+name+"_noise_variance",1.)
    def make_items(records,cache):
        result=[]
        for record in records:
            key=record["cache_key"];st=record["statistics"];state=record["states"]
            if key not in cache:
                full=paired_source_period_states(data["period"],
                    foreground_reference=state["foreground_reference"],background_reference=state["background_reference"])
                cache[key]=(full,build_paired_source_graph_geometry(st,parameters,full))
            full,geo=cache[key];selected=_paired_subset_geometry(geo,state,full,p)
            item=dict(record,geometry=selected)
            item["messages"]=paired_source_graph_observation_messages(record["values"],st,selected)
            result.append(item)
        return result
    warm={};history=[];reports=[];regime_target=np.full((len(data["trace_id"]),len(parameters["regime_probability"])),np.nan)
    mlimit=min(50,int(maxiter)//8);assert mlimit>=1
    from concurrent.futures import ThreadPoolExecutor
    from threadpoolctl import threadpool_limits
    workers=min(int(__import__("os").cpu_count()),len(groups))
    for outer in range(9):
        cache={};total=None;elbo=0.;latest={}
        unique={}
        for _,records in groups:
            for record in records:unique.setdefault(record["cache_key"],record)
        def prepare_layout(record):
            state=record["states"]
            full=paired_source_period_states(data["period"],
                foreground_reference=state["foreground_reference"],background_reference=state["background_reference"])
            return record["cache_key"],(full,build_paired_source_graph_geometry(
                record["statistics"],parameters,full))
        def infer_component(entry):
            group,records=entry;group_started=_time.perf_counter()
            items=make_items(records,cache);built=_time.perf_counter()
            fit=infer_paired_source_graph_group(items,parameters,data["period"],maxiter=4,
                tolerance=1e-8,initial_state=warm.get(group))
            inferred=_time.perf_counter()
            stat=paired_source_em_statistics(items,fit,parameters) if outer<8 else None
            profile={"outer":outer,"run":str(data["run_names"][group]),"n":len(records),
                "message_s":built-group_started,"CAVI_s":inferred-built,"moment_s":_time.perf_counter()-inferred}
            targets=([(item["record_index"],pred["regime_posterior"]) for item,pred in
                zip(items,fit["predictions"])] if outer==8 else None)
            return group,fit,stat,profile,targets
        geometry_started=_time.perf_counter()
        # Graph components are independent at fixed parameters. One BLAS thread
        # per component keeps total CPU parallelism within the available cores.
        with threadpool_limits(limits=1,user_api="blas"):
            with ThreadPoolExecutor(max_workers=workers) as executor:
                cache=dict(executor.map(prepare_layout,unique.values()))
                geometry_seconds=_time.perf_counter()-geometry_started
                components=list(executor.map(infer_component,groups))
        if progress:print("PAIRED_EM_LAYOUTS",json.dumps({"outer":outer,"layouts":len(cache),
            "workers":workers,"elapsed_s":geometry_seconds}),flush=True)
        # Ordered aggregation preserves the original per-component summation order.
        for group,fit,stat,profile,targets in components:
            elbo+=float(fit["elbo_history"][-1]);latest[group]=fit
            if outer<8:
                if total is None:total=stat
                else:
                    for key in total:total[key]+=stat[key]
            else:
                for record_index,target in targets:regime_target[record_index]=target
            if progress:print("PAIRED_EM_GROUP_TIME",json.dumps(profile),flush=True)
        history.append(elbo);warm=latest
        if progress:print("PAIRED_SOURCE_JOINT_EM_E",outer,"joint_elbo",elbo,flush=True)
        if outer<8:
            parameters,mreport=paired_source_em_mstep(total,parameters,maxiter=mlimit)
            reports.append(mreport)
            if progress:print("PAIRED_SOURCE_JOINT_EM_M",outer+1,json.dumps(mreport),flush=True)
    features=source_graph_covariance_state(data)
    center=features[rows].mean(axis=0);spread=np.sqrt(np.mean((features[rows]-center)**2,axis=0));spread=_positive(spread)
    x=np.column_stack([np.ones(len(rows)),(features[rows]-center)/spread]);target=regime_target[rows]
    probability=np.asarray(parameters["regime_probability"])
    def hot_objective(flat):
        coef=flat.reshape(x.shape[1],len(probability))
        mass=_probability(x@coef+np.log(probability)[None])
        value=-float(np.sum(target*np.log(np.maximum(mass,np.finfo(float).tiny)))/len(rows))
        value+=.5*np.sum(coef[1:]**2)/len(rows)
        grad=x.T@(mass-target)/len(rows);grad[1:]+=coef[1:]/len(rows)
        return value,grad.reshape(-1)
    used=sum(x["nit"] for x in reports)
    hot=minimize(hot_objective,np.zeros(x.shape[1]*len(probability)),jac=True,method="L-BFGS-B",
                 options={"maxiter":max(1,int(maxiter)-used),"ftol":1e-10})
    parameters.update(state_center=center,state_scale=spread,
                      state_coefficient=hot.x.reshape(x.shape[1],len(probability)))
    summary={"training_rows":int(training.sum()),"foreground_wave_rows":len(fg_rows),
        "background_wave_rows":len(bg_rows),"point_foreground_rows":int(np.sum(training&qualified&np.isfinite(reference))),
        "point_background_rows":int(marked_b.sum()),"reference_query_rows_used":0,
        "source_period_ownership":"independent TFi and TBi; shared coefficient directions only",
        "joint_EM_rounds":8,"E_CAVI_limit":4,"joint_training_elbo":history,"M_reports":reports,
        "total_M_iterations":used,"hot_initializer_iterations":int(hot.nit),
        "training_optimizer_budget":int(maxiter),"joint_reference_views":True,
        "source_graph_generation":"coherent_dual_period_v2"}
    return parameters,summary


def predict_paired_source_graph_observations(data,parameters,*,maxiter=900,tolerance=1e-8,
                                           progress=False,prediction_mask=None):
    """Pure No prediction from the final paired-source graph; no reference views."""
    graph=make_source_graph(data,"paired_individual_sources")
    n=len(data["trace_id"]);p=len(data["period"]);g=len(data["run_names"])
    selected=np.ones(n,bool) if prediction_mask is None else np.asarray(prediction_mask,bool)
    posterior=np.full((n,p),np.nan);background=np.full((n,p),np.nan)
    null=np.full(n,np.nan);bnull=np.full(n,np.nan)
    regimes=np.full((n,len(parameters["regime_probability"])),np.nan);activity=np.full((n,4),np.nan)
    coherence=np.full((g,len(parameters["foreground_coherence"])),np.nan)
    states=paired_source_period_states(data["period"])
    features=source_graph_covariance_state(data)
    z=(features-parameters["state_center"])/parameters["state_scale"]
    initial=_probability(np.column_stack([np.ones(n),z])@parameters["state_coefficient"]
                         +np.log(parameters["regime_probability"])[None])
    operators={};cache={};reports=[]
    offsets={int(row):(j,k) for j,layout in enumerate(data["layouts"])
             for k,row in enumerate(layout["record_index"])}
    for group in range(g):
        rows=np.flatnonzero(data["run_index"]==group)
        if not np.any(selected[rows]):continue
        support=np.any(data["mask"][rows],axis=0)
        midpoint=float(.5*(data["time"][support][0]+data["time"][support][-1]))
        items=[]
        for layout_id in np.unique(data["layout_index"][rows]):
            j=int(layout_id);layout=data["layouts"][j];key=(j,midpoint)
            if j not in operators:operators[j]=source_graph_raw_operator(data["time"],layout)
            if key not in cache:
                st=build_paired_source_statistics([operators[j],None,None],data["time"],data["period"],midpoint)
                cache[key]=(st,build_paired_source_graph_geometry(st,parameters,states))
            st,geo=cache[key];chosen=rows[data["layout_index"][rows]==j]
            positions=np.asarray([offsets[int(i)][1] for i in chosen])
            values=layout["value"][positions]/parameters["signal_scale"]
            messages=paired_source_graph_observation_messages(values,st,geo)
            items.append({"record_index":chosen,"states":states,"messages":messages,
                          "initial_regime":initial[chosen]})
        result=infer_paired_source_graph_group(items,parameters,data["period"],maxiter=maxiter,tolerance=tolerance)
        for item,prediction in zip(items,result["predictions"]):
            row=item["record_index"];posterior[row]=prediction["posterior"]
            background[row]=prediction["background_period_posterior"]
            null[row]=prediction["foreground_null_probability"];bnull[row]=prediction["background_null_probability"]
            regimes[row]=prediction["regime_posterior"];activity[row]=prediction["activity_posterior"]
        coherence[group]=result["coherence_posterior"]
        report={"run":str(data["run_names"][group]),"n_record":len(rows),
            "iterations":result["iterations"],"elapsed_s":result["elapsed_s"],
            "initial_elbo":float(result["elbo_history"][0]),"final_elbo":float(result["elbo_history"][-1]),
            "foreground_coherence_posterior":result["coherence_posterior"].tolist(),
            "foreground_hyper_mean":float(result["foreground_mu_posterior"]@data["period"]),
            "background_hyper_mean":float(result["background_mu_posterior"]@data["period"])}
        reports.append(report)
        if progress:print("PAIRED_SOURCE_GRAPH_CONTEXT",json.dumps(report),flush=True)
    estimate=posterior@data["period"];mean=np.full(g,np.nan)
    for group in range(g):
        rows=np.flatnonzero(data["run_index"]==group)
        if np.any(selected[rows]):mean[group]=float(np.mean(estimate[rows]))
    return {"posterior":posterior,"background_period_posterior":background,
        "estimate":estimate,"group_mean":mean,"deviation":estimate-mean[data["run_index"]],
        "foreground_null_probability":null,"background_null_probability":bnull,
        "regime_posterior":regimes,"activity_posterior":activity,
        "foreground_coherence_posterior":coherence,
        "trace_id":data["trace_id"],"run_names":data["run_names"],"run_index":data["run_index"],
        "graph":graph,"context_summary":reports}


def source_event_window_geometry(observations):
    """Physical finite windows from each source's observed synchronous sensors."""
    time=np.asarray(observations["time"],float);owner=np.asarray(observations["run_index"],int)
    g=len(observations["run_names"]);origin=np.empty(g);duration=np.empty(g)
    for source in range(g):
        mask=np.any(np.asarray(observations["mask"],bool)[owner==source],axis=0)
        observed=time[mask]
        step=float(np.median(np.diff(observed)))
        origin[source]=observed[0];duration[source]=observed[-1]-observed[0]+step
    return origin,duration


def predict_peak_renewal_source_graph(observations,parameters,actual_case,event_observation=None):
    """One exact finite-window renewal/clutter factor per pooled physical source."""
    from concurrent.futures import ThreadPoolExecutor
    from threadpoolctl import threadpool_limits
    from respi_event_observation import (qrs_source_observations,prepare_peak_renewal_basis,
        peak_renewal_components,peak_renewal_source_posterior,prepare_peak_mark_observations,
        peak_logistic_mark_density,qrs_source_peak_marks)
    import os
    event_parameters={k[len("renewal__"):]:np.asarray(v) for k,v in parameters.items()
                      if k.startswith("renewal__")}
    if event_observation is None:
        detector=Path(str(event_parameters["detector_joblib_path"]))
        if not detector.is_absolute():
            event_parameters["detector_joblib_path"]=np.asarray(str(Path(parameters["_model_directory"])/detector))
        measured=qrs_source_observations(observations,event_parameters,cases=[int(actual_case)],
                                         include_interval_likelihood=False)
    else:measured=event_observation
    assert np.array_equal(measured["source_id"],observations["run_names"])
    owner=np.asarray(measured["source_index"],int)
    assert np.array_equal(owner,observations["run_index"])
    marked="event_mark_model" in parameters
    if marked and "source_event_probability" not in measured:
        measured=dict(measured,source_event_probability=qrs_source_peak_marks(
            observations,event_parameters,measured,int(actual_case)))

    origin,duration=source_event_window_geometry(observations)
    period=np.asarray(observations["period"],float);count=measured["source_event_count"][0]
    variance=float(parameters["event_effective_interval_variance"])*np.asarray(parameters["event_variance_multiplier"])
    started=_time.perf_counter()
    def one_source(source):
        basis=prepare_peak_renewal_basis(measured["source_event_time"][0,source:source+1],
            count[source:source+1],period,variance,duration[source],origin[source])
        mark_ratio=None;mark_clutter=None
        if marked:
            mark=prepare_peak_mark_observations(
                measured["source_event_probability"][0,source:source+1,:basis["n_event_capacity"]],
                count[source:source+1])
            mark_ratio,mark_clutter=peak_logistic_mark_density(mark,
                parameters["event_mark_mu_clutter"],parameters["event_mark_mean_separation"],parameters["event_mark_scale"])
        component=peak_renewal_components(basis,parameters["event_clutter_rate"],
            parameters["event_recall"],parameters["event_uninformative_rate"],mark_ratio,mark_clutter)
        result=peak_renewal_source_posterior(component,parameters["foreground_period_prior"],
            parameters["event_quality_probability"],parameters["event_uninformative_probability"],period)
        result["tail_order"]=basis["tail_order"]
        return result
    with threadpool_limits(limits=1,user_api="blas"):
        with ThreadPoolExecutor(max_workers=min(int(os.cpu_count()),len(count))) as executor:
            outputs=list(executor.map(one_source,range(len(count))))
    posterior=np.concatenate([x["posterior"] for x in outputs])
    estimate=posterior@period
    informative=np.concatenate([x["informative_probability"] for x in outputs])
    null=np.concatenate([x["foreground_null_probability"] for x in outputs])
    regimes=np.concatenate([x["regime_posterior"] for x in outputs])
    deviation=np.concatenate([x["posterior_standard_deviation"] for x in outputs])
    continuous=parameters.get("source_period_readout","")=="continuous_CDF_source_period_median"
    if continuous:
        from respi_joint_trajectory import joint_period_quantiles
        quantiles=joint_period_quantiles(period,posterior,[.025,.05,.5,.95,.975])
        edges=np.r_[period[0],.5*(period[:-1]+period[1:]),period[-1]]
        cell_mean=.5*(edges[:-1]+edges[1:])
        cell_second=(edges[:-1]**2+edges[:-1]*edges[1:]+edges[1:]**2)/3.
        estimate=quantiles[:,2]
        deviation=np.sqrt(np.maximum(posterior@cell_second-(posterior@cell_mean)**2,0.))
    graph=make_source_graph(observations,"shared_event_source")
    graph["observation_factor_owner"]=owner
    graph["factor_kind"]=("finite_window_marked_gamma_renewal_poisson_clutter" if marked else "finite_window_stationary_gamma_renewal_poisson_clutter")
    output={"posterior":posterior[owner],"estimate":estimate[owner],
        "group_mean":estimate,"deviation":np.zeros(len(owner)),
        "foreground_null_probability":null[owner],"regime_posterior":regimes[owner],
        "source_posterior":posterior,"source_informative_probability":informative,
        "informative_probability":informative[owner],"posterior_standard_deviation":deviation[owner],
        "event_peak_count":count[owner],"source_event_count":count,
        "trace_id":np.asarray(observations["trace_id"]).astype(str),
        "run_names":np.asarray(observations["run_names"]).astype(str),"run_index":owner,"graph":graph,
        "context_summary":[{"iterations":1,"elapsed_s":_time.perf_counter()-started,
            "n_source":len(count),"n_physical_observation":len(owner),"n_event_factor":len(count),
            "mean_informative_probability":float(informative.mean()),
            "n_zero_one_peak_source":int(np.sum(count<=1)),
            "maximum_analytic_tail_order":max(x["tail_order"] for x in outputs),
            "event_factor_scope":"pooled No peaks once; all hidden peak assignments; physical finite-window boundaries"}]}
    if continuous:
        output.update(source_period_point_estimate=estimate,source_period_sd=deviation,
            source_period_interval_90=quantiles[:,[1,3]],source_period_interval_95=quantiles[:,[0,4]],
            foreground_period_point_estimate=estimate[owner],foreground_period_sd=deviation[owner],
            foreground_period_interval_90=quantiles[:,[1,3]][owner],
            foreground_period_interval_95=quantiles[:,[0,4]][owner])
    return output


# Continuous-time source-state graph. Static v2 remains available for its
# completed comparison; this generation changes the private source trajectory.
from numba import njit, prange, get_num_threads, get_thread_id


@njit(cache=True)
def _ssm_transition(delta, periods, damping, stationary_variance):
    f=np.zeros((8,8));q=np.zeros(8)
    for block in range(4):
        angle=2.*np.pi*(1+block%2)*delta/periods[block//2]
        decay=np.exp(-damping[block]*delta)
        co=decay*np.cos(angle);si=decay*np.sin(angle);j=2*block
        f[j,j]=co;f[j,j+1]=si;f[j+1,j]=-si;f[j+1,j+1]=co
        q[j:j+2]=stationary_variance[block]*(-np.expm1(-2.*damping[block]*delta))
    return f,q


@njit(cache=True)
def _ssm_shared_path(times,periods,damping,shared_scale):
    out=np.zeros((len(times),8,8))
    for k in range(len(times)):
        f,_=_ssm_transition(times[k],periods,damping,np.zeros(4))
        for a in range(8):
            for b in range(8):out[k,a,b]=f[a,b]*shared_scale[b]
    return out


@njit(cache=True)
def _ssm_single_path(times,values,trend,tau,periods,damping,stationary,
                     initial,shared_scale,loading,noise):
    """Eight-state correlated-noise OU innovations, with all RHS together."""
    n=len(values);m=len(times);width=n+10
    f0,q0=_ssm_transition(times[0],periods,damping,stationary)
    p=f0@np.diag(initial)@f0.T+np.diag(q0)
    x=np.zeros((8,width));h=np.zeros(8)
    h[0]=loading[0];h[2]=loading[0];h[4]=loading[1];h[6]=loading[1]
    basis=_ssm_shared_path(times,periods,damping,shared_scale)
    shared=np.empty((m,8))
    for k in range(m):shared[k]=h@basis[k]
    gram=np.zeros((10,10));cross=np.zeros((n,10));energy=np.zeros(n);logdet=0.
    previous=np.zeros(width)
    for k in range(m):
        raw=np.empty(width);raw[:n]=values[:,k];raw[n:n+2]=trend[k];raw[n+2:]=shared[k]
        if k==0:
            a=h;v=h@p@h+noise;gain=p@h/v
            innovation=raw-h@x
            p=p-v*np.outer(gain,gain)
            x=x+np.outer(gain,innovation)
        else:
            delta=times[k]-times[k-1];f,q=_ssm_transition(delta,periods,damping,stationary)
            alpha=0. if tau<=0. else np.exp(-delta/tau)
            rho=1. if tau<=0. else np.sqrt(-np.expm1(-2.*delta/tau))
            a=(f.T@h-alpha*h)/rho
            v=a@p@a+noise+np.sum(h*h*q)/(rho*rho)
            gain=(f@p@a+q*h/rho)/v
            innovation=(raw-alpha*previous)/rho-a@x
            p=f@p@f.T+np.diag(q)-v*np.outer(gain,gain)
            p=.5*(p+p.T)
            x=f@x+np.outer(gain,innovation)
        logdet+=np.log(v)
        zd=innovation[n:]/np.sqrt(v);zy=innovation[:n]/np.sqrt(v)
        gram+=np.outer(zd,zd);cross+=np.outer(zy,zd);energy+=zy*zy
        previous=raw
    return gram,cross,energy,logdet


@njit(cache=True)
def _ssm_raw_path(times,obs_time,obs_view,values,trend,tau,periods,damping,
                   stationary,initial,shared_scale,loading,noise,history):
    """Union-grid private 8 + one OU state per actual view; no QR on y."""
    n=len(values);nv=len(noise);d=8+nv;nt=len(times);nd=2*nv;nc=n+nd+8
    p=np.zeros((d,d));p[:8,:8]=np.diag(initial)
    # Auxiliary OU states have unit variance; sqrt(noise) is in H.
    for v in range(nv):p[8+v,8+v]=1.
    x=np.zeros((d,nc));gram=np.zeros((nd+8,nd+8))
    cross=np.zeros((n,nd+8));energy=np.zeros(n);logdet=0.
    nh=nt if history else 1
    pf=np.zeros((nh,d,d));pp=np.zeros((nh,d,d));xf=np.zeros((nh,d,nc))
    transition=np.zeros((nh,d,d));basis=_ssm_shared_path(times,periods,damping,shared_scale)
    pos=0
    for k in range(nt):
        f=np.eye(d);q=np.zeros(d)
        if k>0:
            delta=times[k]-times[k-1];fs,qs=_ssm_transition(delta,periods,damping,stationary)
            f[:8,:8]=fs;q[:8]=qs
            for v in range(nv):
                alpha=0. if tau[v]<=0. else np.exp(-delta/tau[v])
                f[8+v,8+v]=alpha;q[8+v]=1.-alpha*alpha
            p=f@p@f.T+np.diag(q);p=.5*(p+p.T);x=f@x
        if history:pp[k]=p;transition[k]=f
        while pos<len(obs_time) and obs_time[pos]==k:
            v=obs_view[pos];h=np.zeros(d)
            h[0]=loading[v,0];h[2]=loading[v,0]
            h[4]=loading[v,1];h[6]=loading[v,1];h[8+v]=np.sqrt(noise[v])
            raw=np.empty(nc);raw[:n]=values[:,pos];raw[n:n+nd]=trend[pos]
            raw[n+nd:]=h[:8]@basis[k]
            ph=p@h;variance=h@ph
            innovation=raw-h@x;gain=ph/variance
            x+=np.outer(gain,innovation);p-=np.outer(ph,ph)/variance;p=.5*(p+p.T)
            logdet+=np.log(variance)
            zd=innovation[n:]/np.sqrt(variance);zy=innovation[:n]/np.sqrt(variance)
            gram+=np.outer(zd,zd);cross+=np.outer(zy,zd);energy+=zy*zy
            pos+=1
        if history:pf[k]=p;xf[k]=x
    return gram,cross,energy,logdet,pf,pp,xf,transition,basis


def source_state_layout(time,masks,tau):
    """Actual view masks on the original time grid, with the anchor at t=0."""
    time=np.asarray(time,float);masks=[np.asarray(x,bool) for x in masks]
    views=np.asarray([v for v,x in enumerate(masks) if x.any()],int)
    assert len(views) and views[0]==0 and np.min(time)>=0.
    masks=[masks[v] for v in views]
    observed=np.concatenate([np.flatnonzero(mask) for mask in masks])
    which=np.concatenate([np.full(mask.sum(),v,int) for v,mask in enumerate(masks)])
    order=np.lexsort((which,time[observed]));observed=observed[order];which=which[order]
    union=np.unique(np.r_[0.,time[observed]])
    trend=np.zeros((len(observed),2*len(masks)));tau=np.broadcast_to(np.asarray(tau,float),len(masks)).copy()
    logdet_ou=0.;white_gram=np.zeros((2*len(masks),2*len(masks)))
    for v,mask in enumerate(masks):
        loc=np.flatnonzero(which==v);t=time[observed[loc]]
        span=max(float(t[-1]-t[0]),np.finfo(float).eps)
        design=np.column_stack([np.ones(len(t)),(t-.5*(t[0]+t[-1]))/span])
        trend[loc,2*v:2*v+2]=design
        white=design.copy()
        if tau[v]>0.:
            alpha=np.exp(-np.diff(t)/tau[v]);rho=np.sqrt(-np.expm1(-2.*np.diff(t)/tau[v]))
            white[1:]=(design[1:]-alpha[:,None]*design[:-1])/rho[:,None]
            logdet_ou+=2.*np.sum(np.log(rho))
        white_gram[2*v:2*v+2,2*v:2*v+2]=white.T@white
    return {"time":time,"masks":masks,"views":views,"observed":observed,
        "obs_view":which,"union_time":union,"obs_time":np.searchsorted(union,time[observed]),
        "trend":trend,"tau":tau,"ou_logdet":float(logdet_ou),
        "white_trend_logdet":float(np.linalg.slogdet(white_gram)[1]),
        "n_observed":len(observed),"n_trend":trend.shape[1]}


def _source_state_components(parameters,regime,activity,coherence,views):
    hf=float(parameters["foreground_h2"]);hb=float(parameters["background_h2"])
    weight=np.asarray([1.-hf,1.-hf,hf,hf,1.-hb,1.-hb,hb,hb])
    sharing=np.r_[np.full(4,float(parameters["foreground_coherence"][coherence])),
                  np.full(4,float(parameters["background_shared_fraction"]))]
    initial=weight*(1.-sharing);shared=np.sqrt(weight*sharing)
    vf,vb,vn=np.asarray(parameters["regime_variance"])[regime]
    loading=np.asarray([[bool(activity&1)*np.sqrt(vf),bool(activity&2)*np.sqrt(vb)],
        [parameters.get("reference_foreground_scale",1.),0.],
        [0.,parameters.get("reference_background_scale",1.)]])[views].astype(float)
    noise=np.asarray([vn,parameters.get("reference_foreground_noise_variance",1.),
        parameters.get("reference_background_noise_variance",1.)])[views].astype(float)
    damping=np.r_[parameters["foreground_damping"],parameters["background_damping"]].astype(float)
    stationary=np.r_[parameters["foreground_process_variance"],parameters["background_process_variance"]].astype(float)
    return damping,stationary,initial,shared,loading,noise


def _source_state_schur(gram,cross,energy,logdet,layout):
    nd=layout["n_trend"];g=gram[:nd,:nd];inverse=np.linalg.inv(g)
    cross_ds=gram[:nd,nd:];beta=cross[:,:nd]@inverse
    psi=gram[nd:,nd:]-cross_ds.T@inverse@cross_ds
    linear=cross[:,nd:]-beta@cross_ds
    residual=energy-np.einsum("ni,ni->n",beta,cross[:,:nd])
    normal=(layout["n_observed"]-nd)*np.log(2.*np.pi)
    determinant=logdet+np.linalg.slogdet(g)[1]-layout["white_trend_logdet"]
    return -.5*(normal+determinant+residual),linear,.5*(psi+psi.T)


@njit(cache=True,parallel=True)
def _source_state_message_batch(single,times,obs_time,obs_view,values,trend,tau,
        periods,fi,bi,activity,damp,stationary,initial,shared,loading,noise):
    nr=loading.shape[0];nc=initial.shape[0];ns=len(fi);n=len(values)
    constant=np.empty((n,nr,ns,nc));linear=np.empty((n,nr,ns,nc,8))
    quadratic=np.empty((nr,ns,nc,8,8))
    nd=trend.shape[1];logdet=np.empty((nr,ns,nc))
    trend_logdet=np.empty((nr,ns,nc))
    for path in prange(nr*ns*nc):
        c=path%nc;s=(path//nc)%ns;r=path//(nc*ns);e=activity[s]
        per=np.asarray([periods[max(0,fi[s])],periods[max(0,bi[s])]])
        if single:
            g,b,y,ld=_ssm_single_path(times,values,trend,tau[0],per,damp,stationary,
                initial[c],shared[c],loading[r,e,0],noise[r,0])
        else:
            g,b,y,ld,_,_,_,_,_=_ssm_raw_path(times,obs_time,obs_view,values,trend,tau,per,
                damp,stationary,initial[c],shared[c],loading[r,e],noise[r],False)
        vbeta=np.linalg.inv(g[:nd,:nd]);cc=g[:nd,nd:]
        quadratic[r,s,c]=g[nd:,nd:]-cc.T@vbeta@cc
        for i in range(n):
            bet=b[i,:nd]@vbeta
            constant[i,r,s,c]=y[i]-bet@b[i,:nd]
            linear[i,r,s,c]=b[i,nd:]-bet@cc
        logdet[r,s,c]=ld
        trend_logdet[r,s,c]=np.linalg.slogdet(g[:nd,:nd])[1]
    return constant,linear,quadratic,logdet,trend_logdet


def _source_state_innovation_messages(layout,values,parameters,states,*,single=True,process_only=False):
    """Messages have the original paired CAVI contract; no period crop."""
    nr=len(parameters["regime_probability"]);nc=len(parameters["foreground_coherence"])
    initial=[];shared=[];loading=[];noise=[]
    for c in range(nc):
        d,q,iv,sv,_,_=_source_state_components(parameters,0,0,c,layout["views"])
        initial.append(iv);shared.append(sv)
    for r in range(nr):
        ls=[]
        for e in range(4):ls.append(_source_state_components(parameters,r,e,0,layout["views"])[4])
        loading.append(ls);noise.append(_source_state_components(parameters,r,0,0,layout["views"])[5])
    if process_only:
        weight=np.r_[1.-parameters["foreground_h2"],1.-parameters["foreground_h2"],
            parameters["foreground_h2"],parameters["foreground_h2"],
            1.-parameters["background_h2"],1.-parameters["background_h2"],
            parameters["background_h2"],parameters["background_h2"]]
        initial=[np.zeros(8)];shared=[np.sqrt(weight)]
    use_single=single and len(layout["views"])==1
    times=(layout["time"][layout["observed"]] if use_single else layout["union_time"])
    residual,linear,psi,ld,td=_source_state_message_batch(use_single,np.ascontiguousarray(times),
        np.ascontiguousarray(layout["obs_time"]),np.ascontiguousarray(layout["obs_view"]),
        np.ascontiguousarray(values),np.ascontiguousarray(layout["trend"]),layout["tau"],
        np.asarray(parameters["period"]),states["foreground_index"],states["background_index"],
        states["activity"],d,q,np.asarray(initial),np.asarray(shared),np.asarray(loading),np.asarray(noise))
    # Input is measured in the same OU/projected coordinates as static v2.
    # Raw-union innovations need the OU Jacobian; the 8D path already used W_OU.
    determinant=ld+td-layout["white_trend_logdet"]-(0. if use_single else layout["ou_logdet"])
    constant=-.5*(residual+(layout["n_observed"]-layout["n_trend"])*np.log(2.*np.pi)+determinant[None])
    return {"constant":constant,"linear":linear,
        "quadratic":.5*(psi+psi.swapaxes(-1,-2))}


@njit(cache=True,parallel=True)
def _source_state_reference_nll(time,signal,mask,tau,reference,damping,stationary,
                                 harmonic,amplitude,noise):
    """Continuous legal T_ref, independent 4D source, exact 2D diffuse trend."""
    n=len(signal);out=np.empty(n)
    for i in prange(n):
        selected=np.flatnonzero(mask[i]);t=time[selected];m=len(t)
        trend=np.empty((m,2));trend[:,0]=1.
        trend[:,1]=(t-.5*(t[0]+t[-1]))/(t[-1]-t[0])
        white=trend.copy();lt=0.
        if tau>0.:
            for k in range(1,m):
                dt=t[k]-t[k-1];alpha=np.exp(-dt/tau);rho=np.sqrt(-np.expm1(-2.*dt/tau))
                white[k]=(trend[k]-alpha*trend[k-1])/rho
        normal=np.linalg.slogdet(white.T@white)[1]
        weight=np.asarray([1.-harmonic,1.-harmonic,harmonic,harmonic])
        per=np.asarray([reference[i],reference[i]])
        ds=np.concatenate((damping,np.zeros(2)));st=np.concatenate((stationary,np.zeros(2)))
        f,q=_ssm_transition(t[0],per,ds,st)
        p=f[:4,:4]@np.diag(weight)@f[:4,:4].T+np.diag(q[:4])
        x=np.zeros((4,3));gram=np.zeros((3,3));previous=np.zeros(3)
        h=np.asarray([amplitude,0.,amplitude,0.])
        for k in range(m):
            raw=np.asarray([signal[i,selected[k]],trend[k,0],trend[k,1]])
            if k==0:
                var=h@p@h+noise;gain=p@h/var;innovation=raw-h@x
                p-=var*np.outer(gain,gain);x+=np.outer(gain,innovation)
            else:
                dt=t[k]-t[k-1];ff,qq=_ssm_transition(dt,per,ds,st);f=ff[:4,:4];q=qq[:4]
                alpha=0. if tau<=0. else np.exp(-dt/tau)
                rho=1. if tau<=0. else np.sqrt(-np.expm1(-2.*dt/tau))
                a=(f.T@h-alpha*h)/rho
                var=a@p@a+noise+np.sum(h*h*q)/(rho*rho)
                gain=(f@p@a+q*h/rho)/var
                innovation=(raw-alpha*previous)/rho-a@x
                p=f@p@f.T+np.diag(q)-var*np.outer(gain,gain);p=.5*(p+p.T)
                x=f@x+np.outer(gain,innovation)
            gram+=np.outer(innovation,innovation)/var;lt+=np.log(var);previous=raw
        gd=gram[1:,1:];b=gram[0,1:]
        out[i]=.5*((m-2)*np.log(2.*np.pi)+lt+np.linalg.slogdet(gd)[1]-normal+
                        gram[0,0]-b@np.linalg.solve(gd,b))
    return out


def fit_source_state_reference_dynamics(data,parameters,fg_rows,fg_values,reference,
                                        bg_rows,bg_values,bg_reference,*,maxiter=100,source_id=None,unit=None,bg_source_id=None,shape_tied=False):
    """Stage A only: original legal reference waveforms and continuous periods."""
    output=dict(parameters);reports=[]
    if shape_tied:
        output["source_dynamics_kind"]="common_envelope"
        for source in ["foreground","background"]:
            h=float(output[source+"_h2"])
            rate=float(np.exp(np.mean(np.log(output[source+"_damping"]))))
            power=float(np.sum(output[source+"_process_variance"]))
            output[source+"_damping"]=np.full(2,rate)
            output[source+"_process_variance"]=power*np.asarray([1.-h,h])
    for name,rows,values,point in [("foreground",fg_rows,fg_values,reference),
                                  ("background",bg_rows,bg_values,bg_reference)]:
        rows=np.asarray(rows,int);available_wave_rows=len(rows);good=np.isfinite(np.asarray(point)[rows])
        rows=rows[good];values=np.asarray(values,float)[good]
        if not len(rows):
            reports.append({"source":name,"wave_rows":available_wave_rows,"continuous_period_rows":0,
                "skipped":"no legal continuous reference period; waves retained in joint Stage B" if available_wave_rows else "point-only/no waveform"})
            continue
        groups=np.asarray(data["run_index"]).astype(str) if unit is None else np.asarray(unit).astype(str)
        supplied=source_id if name=="foreground" else bg_source_id
        physical=np.asarray(data["trace_id"]).astype(str) if supplied is None else np.asarray(supplied).astype(str)
        weight=_weights(physical[rows],groups[rows])
        y=np.ascontiguousarray(values/float(output["signal_scale"]));mask=np.isfinite(y)
        y=np.where(mask,y,0.);rr=np.asarray(point,float)[rows]
        tau=float(np.asarray(data["tau_selected"])[rows[0]])
        h=float(output[name+"_h2"]);eps=np.finfo(float).eps
        if shape_tied:
            initial=np.r_[np.log(output[name+"_damping"][0]),np.log(np.sum(output[name+"_process_variance"])),
              np.log([output.get("reference_"+name+"_scale",1.),
                      output.get("reference_"+name+"_noise_variance",1.)]),np.log(h)-np.log1p(-h)]
            log_eps=float(np.log(np.finfo(float).eps))
            bounds=[(-30.,20.),(-30.,20.),(log_eps,-log_eps),(log_eps,-log_eps),(-16.,16.)]
        else:
            initial=np.r_[np.log(output[name+"_damping"]),np.log(output[name+"_process_variance"]),
              np.log([output.get("reference_"+name+"_scale",1.),
                      output.get("reference_"+name+"_noise_variance",1.)]),np.log(h)-np.log1p(-h)]
            bounds=[(-30.,20.)]*6+[(-16.,16.)]
        def decode(theta):
            if shape_tied:
                fraction=float(expit(theta[4]))
                return (np.full(2,np.exp(theta[0])),np.exp(theta[1])*np.asarray([1.-fraction,fraction]),
                        fraction,float(np.exp(theta[2])),float(np.exp(theta[3])))
            return (np.exp(theta[:2]),np.exp(theta[2:4]),float(expit(theta[6])),
                    float(np.exp(theta[4])),float(np.exp(theta[5])))
        def objective(theta):
            rate,power,fraction,alpha,noise=decode(theta)
            nll=_source_state_reference_nll(np.asarray(data["time"]),y,mask,tau,rr,
                rate,power,fraction,alpha,noise)
            return float(nll@weight)
        before=objective(initial);started=_time.perf_counter()
        fit=minimize(objective,initial,method="L-BFGS-B",bounds=bounds,
                     options={"maxiter":int(maxiter),"ftol":1e-8})
        rate,power,fraction,alpha,noise=decode(fit.x)
        output[name+"_damping"]=rate;output[name+"_process_variance"]=power
        output["reference_"+name+"_scale"]=alpha
        output["reference_"+name+"_noise_variance"]=noise
        output[name+"_h2"]=fraction
        reports.append({"source":name,"wave_rows":len(rows),"continuous_reference_period":True,
          "initial_nll":before,"final_nll":float(fit.fun),"nit":int(fit.nit),"nfev":int(fit.nfev),
          "damping":output[name+"_damping"].tolist(),"process_variance":output[name+"_process_variance"].tolist(),
          "dynamics_kind":"common_envelope" if shape_tied else "independent_harmonic_dynamics",
          "n_optimizer_parameters":len(initial),
          "h2":float(output[name+"_h2"]),"reference_scale":float(output["reference_"+name+"_scale"]),
          "reference_noise_variance":float(output["reference_"+name+"_noise_variance"]),
          "elapsed_s":_time.perf_counter()-started,"message":str(fit.message)})
    return output,reports


@njit(cache=True,parallel=True)
def _source_state_rts_moments(times,obs_time,obs_view,views,values,trend,tau,periods,
        fi,bi,activity,damping,stationary,initial,shared,loading,noise,
        local,coherence_probability,shared_mean,shared_covariance,record_group,dt_index,n_dt):
    """Exact conditional RTS moments, then integrate beta and the shared Gaussian.

    Thread-private reductions retain every positive floating-point q weight.
    Transition traces are sufficient for each isotropic 2D damped rotation.
    """
    nr=loading.shape[0];nc=initial.shape[0];ns=len(fi);n=len(values)
    nv=len(views);nd=2*nv;nt=len(times);nthreads=get_num_threads();npd=len(periods);ng=len(coherence_probability)
    trans=np.zeros((nthreads,4,npd,n_dt,5))
    init=np.zeros((nthreads,nc,4,4))
    obs=np.zeros((nthreads,nr,4,3,7))
    hh=np.zeros((2,8));hh[0,0]=1.;hh[0,2]=1.;hh[1,4]=1.;hh[1,6]=1.
    for path in prange(nr*ns*nc):
        c=path%nc;s=(path//nc)%ns;r=path//(nc*ns);e=activity[s]
        weights=local[:,r,s]*coherence_probability[record_group,c]
        if np.sum(weights)==0.:continue
        thread=get_thread_id()
        per=np.asarray([periods[max(0,fi[s])],periods[max(0,bi[s])]])
        g,b,yy,ld,pf,pp,xf,ff,basis=_ssm_raw_path(times,obs_time,obs_view,values,
            trend,tau,per,damping,stationary,initial[c],shared[c],loading[r,e],noise[r],True)
        d=pf.shape[-1];js=np.zeros((max(nt-1,1),d,d));ps=pf.copy();xs=xf.copy()
        for k in range(nt-2,-1,-1):
            j=pf[k]@ff[k+1].T@np.linalg.inv(pp[k+1]);js[k]=j
            ps[k]=pf[k]+j@(ps[k+1]-pp[k+1])@j.T;ps[k]=.5*(ps[k]+ps[k].T)
            xs[k]=xf[k]+j@(xs[k+1]-ff[k+1]@xf[k])
        vb=np.linalg.inv(g[:nd,:nd]);cc=vb@g[:nd,nd:];beta0=b[:,:nd]@vb
        smd=xs[:,:,n:n+nd].copy()
        bs=np.empty((nt,d,8));basecov=np.empty((nt,d,d));baselag=np.zeros((nt,d,d))
        mean=np.empty((n,nt,d))
        for k in range(nt):
            bs[k]=-xs[k,:,n+nd:]+smd[k]@cc
            bs[k,:8]+=basis[k]
            basecov[k]=ps[k]+smd[k]@vb@smd[k].T
            if k>0:
                rawlag=ps[k]@js[k-1].T
                baselag[k]=rawlag+smd[k]@vb@smd[k-1].T
        for group in range(ng):
            weights=local[:,r,s]*coherence_probability[group,c]*(record_group==group)
            if np.sum(weights)==0.:continue
            mu=shared_mean[group,c];vu=shared_covariance[group,c]
            
            cov=np.empty((nt,d,d));lag=np.zeros((nt,d,d))
            for k in range(nt):
                cov[k]=basecov[k]+bs[k]@vu@bs[k].T
                if k>0:lag[k]=baselag[k]+bs[k]@vu@bs[k-1].T
                for i in range(n):
                    if weights[i]>0.:mean[i,k]=xs[k,:,i]-smd[k]@beta0[i]+bs[k]@mu
            for src in range(2):
                # An absent source with no actual view is analytically collapsed,
                # rather than adding uninformative invented state trajectories.
                if np.sum(loading[r,e,:,src]**2)==0.:continue
                pi=fi[s] if src==0 else bi[s]
                for h in range(2):
                    block=2*src+h;a=2*block
                    ix=cov[0,a,a]+cov[0,a+1,a+1];xcross=bs[0]@vu
                    xu=xcross[a,a]+xcross[a+1,a+1]
                    uu=vu[a,a]+vu[a+1,a+1]+mu[a]*mu[a]+mu[a+1]*mu[a+1]
                    for i in range(n):
                        w=weights[i]
                        if w==0.:continue
                        init[thread,c,block,0]+=w
                        init[thread,c,block,1]+=w*(ix+mean[i,0,a]**2+mean[i,0,a+1]**2)
                        init[thread,c,block,2]+=w*(xu+mean[i,0,a]*mu[a]+mean[i,0,a+1]*mu[a+1])
                        init[thread,c,block,3]+=w*uu
                    for k in range(1,nt):
                        crs=lag[k]
                        v1=cov[k,a,a]+cov[k,a+1,a+1];v0=cov[k-1,a,a]+cov[k-1,a+1,a+1]
                        co=crs[a,a]+crs[a+1,a+1];si=crs[a,a+1]-crs[a+1,a]
                        dt=dt_index[k-1]
                        for i in range(n):
                            w=weights[i]
                            if w==0.:continue
                            v=trans[thread,block,pi,dt]
                            v[0]+=w
                            v[1]+=w*(v1+mean[i,k,a]**2+mean[i,k,a+1]**2)
                            v[2]+=w*(v0+mean[i,k-1,a]**2+mean[i,k-1,a+1]**2)
                            v[3]+=w*(co+mean[i,k,a]*mean[i,k-1,a]+mean[i,k,a+1]*mean[i,k-1,a+1])
                            v[4]+=w*(si+mean[i,k,a]*mean[i,k-1,a+1]-mean[i,k,a+1]*mean[i,k-1,a])
            previous=np.full(nv,-1,np.int64)
            for pos in range(len(obs_time)):
                v=obs_view[pos];k=obs_time[pos];prev=previous[v]
                alpha=0.;rho=1.;old=k
                if prev>=0:
                    old=obs_time[prev];delta=times[k]-times[old]
                    if tau[v]>0.:alpha=np.exp(-delta/tau[v]);rho=np.sqrt(-np.expm1(-2.*delta/tau[v]))
                if alpha>0.:
                    if old==k-1:
                        crosscov=lag[k]
                    else:
                        prod=np.eye(d)
                        for l in range(old,k):prod=prod@js[l]
                        rawcross=ps[k]@prod.T
                        crosscov=rawcross+smd[k]@vb@smd[old].T+bs[k]@vu@bs[old].T
                    dcov=(cov[k]+alpha*alpha*cov[old]-alpha*(crosscov+crosscov.T))/(rho*rho)
                else:dcov=cov[k]
                zcov=hh@dcov[:8,:8]@hh.T
                sigma=noise[r,v];root_sigma=np.sqrt(sigma)
                evar=sigma*dcov[8+v,8+v]
                ezcov=root_sigma*(hh@dcov[:8,8+v])
                for i in range(n):
                    w=weights[i]
                    if w==0.:continue
                    delta_mean=mean[i,k].copy()
                    if prev>=0:delta_mean=(delta_mean-alpha*mean[i,old])/rho
                    zm=hh@delta_mean[:8]
                    # The old-parameter residual is exactly sqrt(sigma)*z_OU.
                    # Center here, before averaging, rather than subtracting
                    # three O(signal^2) moments to recover an O(eps) noise RSS.
                    ew=root_sigma*delta_mean[8+v]
                    zmean=np.outer(zm,zm)+zcov
                    e_z=ew*zm+ezcov
                    target=obs[thread,r,e,views[v]]
                    target[0]+=w;target[1]+=w*(ew*ew+evar)
                    target[2]+=w*e_z[0];target[3]+=w*e_z[1]
                    target[4]+=w*zmean[0,0];target[5]+=w*zmean[0,1];target[6]+=w*zmean[1,1]
                previous[v]=pos
    return trans.sum(axis=0),init.sum(axis=0),obs.sum(axis=0)


def source_state_graph_em_mstep(statistics,parameters,*,maxiter=50):
    """One complete-data RTS EM M step; no time-series filter in this objective."""
    import torch
    dtype=torch.float64;r=len(parameters["regime_probability"]);eps=np.finfo(float).eps
    def logit(value):
        value=float(np.clip(value,eps,1.-eps));return np.log(value)-np.log1p(-value)
    initial=np.r_[np.log(np.asarray(parameters["regime_variance"])).reshape(-1),
        np.log([parameters["reference_foreground_scale"],parameters["reference_background_scale"]]),
        np.log([parameters["reference_foreground_noise_variance"],parameters["reference_background_noise_variance"]]),
        logit(parameters["foreground_h2"]),logit(parameters["background_h2"]),
        logit(parameters["foreground_coherence"][1]),logit(parameters["background_shared_fraction"]),
        np.log(np.r_[parameters["foreground_damping"],parameters["background_damping"]]),
        np.log(np.r_[parameters["foreground_process_variance"],parameters["background_process_variance"]])]
    obs=torch.as_tensor(statistics["observation"],dtype=dtype)
    base_loading=torch.as_tensor(statistics["observation_base_loading"],dtype=dtype)
    ini=torch.as_tensor(statistics["initial"],dtype=dtype)
    trans=np.asarray(statistics["transition"]);block,pi,ti=np.nonzero(trans[...,0]>0.)
    tr=torch.as_tensor(trans[block,pi,ti],dtype=dtype)
    block=torch.as_tensor(block,dtype=torch.long)
    dt=torch.as_tensor(np.asarray(statistics["delta_time"])[ti],dtype=dtype)
    omega=torch.as_tensor(2.*np.pi*(1+np.asarray(block)%2)/np.asarray(parameters["period"])[pi],dtype=dtype)
    active=torch.as_tensor([[0.,0.],[1.,0.],[0.,1.],[1.,1.]],dtype=dtype)
    def objective(array):
        theta=torch.tensor(array,dtype=dtype,requires_grad=True)
        variance=torch.exp(theta[:3*r]).reshape(r,3);alpha=torch.exp(theta[3*r:3*r+2])
        rn=torch.exp(theta[3*r+2:3*r+4]);hf,hb,kappa,eta=torch.sigmoid(theta[3*r+4:3*r+8]).unbind()
        damping=torch.exp(theta[3*r+8:3*r+12]);stationary=torch.exp(theta[3*r+12:3*r+16])
        no=torch.sqrt(variance[:,:2])[:,None]*active[None]
        f=torch.stack([alpha[0],torch.zeros((),dtype=dtype)])
        b=torch.stack([torch.zeros((),dtype=dtype),alpha[1]])
        loading=torch.stack([no,f[None,None].expand(r,4,2),b[None,None].expand(r,4,2)],dim=2)
        noise=torch.stack([variance[:,2],rn[0].expand(r),rn[1].expand(r)],dim=-1)[:,None]
        change=loading-base_loading;af=change[...,0];ab=change[...,1]
        residual=obs[...,1]-2.*(af*obs[...,2]+ab*obs[...,3])+af*af*obs[...,4]+2.*af*ab*obs[...,5]+ab*ab*obs[...,6]
        loss=.5*torch.sum(obs[...,0]*(np.log(2.*np.pi)+torch.log(noise))+residual/noise)
        w=torch.stack([1.-hf,hf,1.-hb,hb])
        k=torch.stack([torch.stack([torch.zeros((),dtype=dtype),torch.zeros((),dtype=dtype),eta,eta]),
                       torch.stack([kappa,kappa,eta,eta])])
        initialvar=(1.-k)*w[None]
        zero=torch.zeros((),dtype=dtype)
        rootk=torch.stack([torch.stack([zero,zero,torch.sqrt(eta),torch.sqrt(eta)]),
                          torch.stack([torch.sqrt(kappa),torch.sqrt(kappa),torch.sqrt(eta),torch.sqrt(eta)])])
        a=rootk*torch.sqrt(w)[None]
        res=ini[...,1]-2.*a*ini[...,2]+a*a*ini[...,3]
        loss+=.5*torch.sum(2.*ini[...,0]*(np.log(2.*np.pi)+torch.log(initialvar))+res/initialvar)
        decay=torch.exp(-damping[block]*dt)
        q=stationary[block]*(-torch.expm1(-2.*damping[block]*dt))
        angle=omega*dt
        res=tr[:,1]+decay*decay*tr[:,2]-2.*decay*(torch.cos(angle)*tr[:,3]+torch.sin(angle)*tr[:,4])
        loss+=.5*torch.sum(2.*tr[:,0]*(np.log(2.*np.pi)+torch.log(q))+res/q)
        loss.backward()
        return float(loss.detach()),theta.grad.detach().numpy().copy()
    before,initial_gradient=objective(initial);start=_time.perf_counter()
    log_roundoff=float(np.log(np.finfo(float).eps))
    bounds=[(log_roundoff,-log_roundoff)]*(3*r+4)+[(-16.,16.)]*4+[(-30.,20.)]*8
    fitted=minimize(objective,initial,jac=True,method="L-BFGS-B",bounds=bounds,
                    options={"maxiter":int(maxiter),"ftol":1e-9,"maxls":30})
    x=fitted.x;shape=expit(x[3*r+4:3*r+8]);out=dict(parameters)
    out.update(regime_variance=np.exp(x[:3*r]).reshape(r,3),
        reference_foreground_scale=float(np.exp(x[3*r])),
        reference_background_scale=float(np.exp(x[3*r+1])),
        reference_foreground_noise_variance=float(np.exp(x[3*r+2])),
        reference_background_noise_variance=float(np.exp(x[3*r+3])),
        foreground_h2=float(shape[0]),background_h2=float(shape[1]),
        foreground_coherence=np.asarray([0.,shape[2]]),background_shared_fraction=float(shape[3]),
        foreground_damping=np.exp(x[3*r+8:3*r+10]),background_damping=np.exp(x[3*r+10:3*r+12]),
        foreground_process_variance=np.exp(x[3*r+12:3*r+14]),
        background_process_variance=np.exp(x[3*r+14:3*r+16]))
    for name,count in [("regime_probability","regime_count"),("source_activity_probability","activity_count"),
                       ("foreground_coherence_probability","coherence_count")]:
        mass=np.asarray(statistics[count])+eps;out[name]=mass/mass.sum()
    out["foreground_null"]=float(out["source_activity_probability"][[0,2]].sum())
    out["shared_background_null"]=float(out["source_activity_probability"][[0,1]].sum())
    return out,{"initial_expected_nll":before,"final_expected_nll":float(fitted.fun),
        "nit":int(fitted.nit),"nfev":int(fitted.nfev),"success":bool(fitted.success),
        "message":str(fitted.message),"elapsed_s":_time.perf_counter()-start,
        "n_parameters":len(initial),"initial_gradient_max_abs":float(np.max(abs(initial_gradient))),"Kalman_calls_in_M_step":0}


def source_state_graph_em_statistics(items,component_results,parameters,delta_time):
    """One common-layout RTS pass across independent graph components."""
    nr=len(parameters["regime_probability"]);nc=len(parameters["foreground_coherence"])
    total={"transition":np.zeros((4,len(parameters["period"]),len(delta_time),5)),
        "initial":np.zeros((nc,4,4)),"observation":np.zeros((nr,4,3,7)),
        "regime_count":np.zeros(nr),"activity_count":np.zeros(4),
        "observation_base_loading":np.asarray([[_source_state_components(parameters,r,e,0,np.asarray([0,1,2]))[4]
            for e in range(4)] for r in range(nr)]),
        "coherence_count":np.sum([result["coherence_posterior"] for result in component_results.values()],axis=0),
        "delta_time":np.asarray(delta_time)}
    buckets={}
    for run,result in component_results.items():
        group=[item for item in items if item["run"]==run]
        for item,local in zip(group,result["local_posterior"]):
            buckets.setdefault(item["geometry_key"],[]).append((item,local,int(run)))
    for entries in buckets.values():
        item=entries[0][0];layout=item["layout"];states=item["states"]
        values=np.concatenate([x[0]["values"] for x in entries])
        local=np.concatenate([x[1] for x in entries])
        runs=np.asarray([run for item,_,run in entries for _ in item["record_index"]],int)
        unique,record_group=np.unique(runs,return_inverse=True)
        cp=np.stack([component_results[int(run)]["coherence_posterior"] for run in unique])
        um=np.stack([component_results[int(run)]["shared_mean"] for run in unique])
        uv=np.stack([component_results[int(run)]["shared_covariance"] for run in unique])
        initial=[];shared=[];loading=[];noise=[]
        for c in range(nc):
            d,q,iv,sv,_,_=_source_state_components(parameters,0,0,c,layout["views"])
            initial.append(iv);shared.append(sv)
        for r in range(nr):
            loading.append([_source_state_components(parameters,r,e,0,layout["views"])[4] for e in range(4)])
            noise.append(_source_state_components(parameters,r,0,0,layout["views"])[5])
        dt=np.diff(layout["union_time"]);di=np.searchsorted(delta_time,dt)
        assert np.allclose(delta_time[di],dt,rtol=0.,atol=1e-12)
        tr,ini,obs=_source_state_rts_moments(layout["union_time"],layout["obs_time"],layout["obs_view"],
            layout["views"],np.ascontiguousarray(values),layout["trend"],layout["tau"],
            np.asarray(parameters["period"]),states["foreground_index"],states["background_index"],
            states["activity"],d,q,np.asarray(initial),np.asarray(shared),np.asarray(loading),np.asarray(noise),
            local,cp,um,uv,np.asarray(record_group,dtype=np.int64),di,len(delta_time))
        total["transition"]+=tr;total["initial"]+=ini;total["observation"]+=obs
        total["regime_count"]+=local.sum(axis=(0,2))
        total["activity_count"]+=local.sum(axis=(0,1))@np.eye(4)[states["activity"]]
    return total

def _source_state_message_items(records,parameters):
    buckets={}
    for record in records:buckets.setdefault(record["geometry_key"],[]).append(record)
    output=[]
    for group in buckets.values():
        first=group[0];values=np.concatenate([r["values"] for r in group])
        m=source_state_graph_messages(first["layout"],values,parameters,first["states"])
        for i,record in enumerate(group):
            output.append(dict(record,messages={"constant":m["constant"][i:i+1],
                "linear":m["linear"][i:i+1],"quadratic":m["quadratic"]}))
    return output


def _source_state_hot_initializer(data,rows,target,parameters,maxiter):
    features=source_graph_covariance_state(data);x0=features[rows]
    center=x0.mean(axis=0);spread=_positive(np.sqrt(np.mean((x0-center)**2,axis=0)))
    x=np.column_stack([np.ones(len(rows)),(x0-center)/spread])
    probability=np.asarray(parameters["regime_probability"])
    def objective(flat):
        coef=flat.reshape(x.shape[1],len(probability))
        mass=_probability(x@coef+np.log(probability)[None])
        value=-float(np.sum(target*np.log(np.maximum(mass,np.finfo(float).tiny)))/len(rows))
        value+=.5*np.sum(coef[1:]**2)/len(rows)
        gradient=x.T@(mass-target)/len(rows);gradient[1:]+=coef[1:]/len(rows)
        return value,gradient.reshape(-1)
    fit=minimize(objective,np.zeros(x.shape[1]*len(probability)),jac=True,method="L-BFGS-B",
                 options={"maxiter":max(1,int(maxiter)),"ftol":1e-10})
    return dict(parameters,state_center=center,state_scale=spread,
                state_coefficient=fit.x.reshape(x.shape[1],len(probability))),int(fit.nit)


def fit_source_state_graph(data,*,training,reference,qualified,fg_rows,fg_values,
        bg_reference,bg_qualified,bg_rows,bg_values,initial_parameters,
        initial_reference_metadata=None,maxiter=900,progress=False,checkpoint_path=None,
        source_id=None,unit=None,bg_source_id=None,initialization_only=False):
    """USG-SSM: legal wave dynamics, six joint Rao-Blackwell/RTS EM rounds."""
    training=np.asarray(training,bool);rows=np.flatnonzero(training);p=len(data["period"])
    parameters={k:np.array(v,copy=True) if isinstance(v,np.ndarray) else v for k,v in initial_parameters.items()}
    parameters.update(period=np.asarray(data["period"]),source_graph_generation="continuous_time_source_state_v3",
        topology="paired_individual_sources",source_state_anchor=0.)
    # No sensor gain/noise/presence parameters are inherited from old null models.
    parameters.pop("regime_variance",None)
    parameters.update(regime_probability=np.full(5,.2),source_activity_probability=np.full(4,.25),
                      foreground_null=.5,shared_background_null=.5)
    parameters.setdefault("foreground_coherence",np.asarray([0.,.5]))
    parameters.setdefault("foreground_coherence_probability",np.asarray([.5,.5]))
    for key in ["foreground_coefficient_cholesky","background_coefficient_cholesky"]:parameters.pop(key,None)
    span=float(np.ptp(data["time"]));stage_limit=min(100,int(maxiter)//9)
    for name in ["foreground","background"]:
        h=float(parameters[name+"_h2"])
        parameters[name+"_damping"]=np.full(2,1./span)
        parameters[name+"_process_variance"]=np.asarray([1.-h,h])
        parameters.setdefault("reference_"+name+"_scale",1.)
        parameters.setdefault("reference_"+name+"_noise_variance",1.)
    checkpoint=None if checkpoint_path is None else Path(checkpoint_path)
    identity=(data["trace_id"][rows],data["trace_id"][np.asarray(fg_rows,int)],data["trace_id"][np.asarray(bg_rows,int)])
    resumed=checkpoint is not None and checkpoint.is_file()
    if resumed:
        parameters,saved,warm=_load_source_state_training(checkpoint,*identity,maxiter)
        assert saved.get("initialization_version")==SOURCE_STATE_LOADING_INIT_VERSION
        if saved["phase"]=="trained":
            if progress:print("SOURCE_STATE_TRAINED_CHECKPOINT_REUSED",str(checkpoint),flush=True)
            return parameters,saved["summary"]
        stage_a=saved["stage_A"];stage_state=saved["stage_A_state"]
        initial_report=saved["reference_first_initialization"]
        if progress:print("SOURCE_STATE_EM_CHECKPOINT_RESUMED",str(checkpoint),"next_E",saved["next_outer"],flush=True)
    else:
        parameters,stage_a=fit_source_state_reference_dynamics(data,parameters,fg_rows,fg_values,
            reference,bg_rows,bg_values,bg_reference,maxiter=stage_limit,
            source_id=source_id,unit=unit,bg_source_id=bg_source_id)
        stage_keys=[key for name in ["foreground","background"] for key in
            [name+"_damping",name+"_process_variance",name+"_h2",
             "reference_"+name+"_scale","reference_"+name+"_noise_variance"]]
        stage_state={key:np.asarray(parameters[key]).tolist() for key in stage_keys}
        if progress:print("SOURCE_STATE_STAGE_A",json.dumps(stage_a),flush=True)
        parameters,initial_report=initialize_source_state_loadings(data,parameters,training=training,
            reference=reference,qualified=qualified,fg_rows=fg_rows,fg_values=fg_values,
            bg_reference=bg_reference,bg_qualified=bg_qualified,bg_rows=bg_rows,bg_values=bg_values,
            stage_a=stage_a,source_id=source_id,unit=unit,bg_source_id=bg_source_id)
        if progress:print("SOURCE_STATE_REFERENCE_FIRST_INIT",json.dumps(initial_report),flush=True)
        if checkpoint is not None:
            _save_source_state_training(checkpoint,parameters,{"phase":"em","next_outer":0,
                "initialization_version":SOURCE_STATE_LOADING_INIT_VERSION,"stage_A":stage_a,
                "stage_A_state":stage_state,"reference_first_initialization":initial_report,
                "history":[],"M_reports":[],"used":sum(z.get("nit",0) for z in stage_a)}, {},*identity,maxiter)
    if initialization_only:
        return parameters,{"stage_A":stage_a,"stage_A_state":stage_state,
                           "reference_first_initialization":initial_report,"initialized_only":True}
    fg_map={int(i):v for i,v in zip(fg_rows,fg_values)};bg_map={int(i):v for i,v in zip(bg_rows,bg_values)}
    assert set(fg_map).issubset(set(rows)) and set(bg_map).issubset(set(rows))
    scale=float(parameters["signal_scale"]);layout_cache={};records=[]
    for row in rows:
        raw=[data["signal"][row],fg_map.get(int(row)),bg_map.get(int(row))]
        masks=[np.asarray(data["mask"][row],bool)]+[np.zeros(len(data["time"]),bool) if wave is None else np.isfinite(wave) for wave in raw[1:]]
        key=(tuple(mask.tobytes() for mask in masks),float(data["tau_selected"][row]))
        if key not in layout_cache:layout_cache[key]=source_state_layout(data["time"],masks,key[-1])
        layout=layout_cache[key]
        y=np.asarray([[raw[layout["views"][v]][i]/scale for i,v in zip(layout["observed"],layout["obs_view"])]])
        fp=float(reference[row]) if qualified[row] and np.isfinite(reference[row]) else None
        bp=float(bg_reference[row]) if bg_qualified[row] and np.isfinite(bg_reference[row]) else None
        states=paired_source_period_states(data["period"],foreground_reference=int(row) in fg_map,
            background_reference=int(row) in bg_map,foreground_period=fp,background_period=bp)
        gkey=(key,states["foreground_index"].tobytes(),states["background_index"].tobytes(),states["activity"].tobytes())
        records.append({"record_index":np.asarray([row]),"run":int(data["run_index"][row]),
                        "layout":layout,"values":y,"states":states,"geometry_key":gkey})
    delta=np.unique(np.concatenate([np.diff(layout["union_time"]) for layout in layout_cache.values()]))
    warm=warm if resumed else {}
    history=saved["history"] if resumed else [];reports=saved["M_reports"] if resumed else []
    used=int(saved["used"]) if resumed else sum(z.get("nit",0) for z in stage_a)
    start_outer=int(saved["next_outer"]) if resumed else 0
    regime_target=np.full((len(data["trace_id"]),len(parameters["regime_probability"])),np.nan)
    mlimit=min(50,max(1,(int(maxiter)-sum(z.get("nit",0) for z in stage_a))//7))
    from threadpoolctl import threadpool_limits
    for outer in range(start_outer,7):
        start=_time.perf_counter()
        with threadpool_limits(limits=1,user_api="blas"):
            items=_source_state_message_items(records,parameters);message_seconds=_time.perf_counter()-start
            total=None;elbo=0.;latest={}
            for run in np.unique(data["run_index"][rows]):
                group=[item for item in items if item["run"]==run]
                fitted=infer_paired_source_graph_group(group,parameters,data["period"],maxiter=4,
                    tolerance=1e-8,initial_state=warm.get(int(run)))
                latest[int(run)]=fitted;elbo+=float(fitted["elbo_history"][-1])
                if outer==6:
                    for item,pred in zip(group,fitted["predictions"]):regime_target[item["record_index"]]=pred["regime_posterior"]
            if outer<6:total=source_state_graph_em_statistics(items,latest,parameters,delta)
        history.append(elbo);warm=latest
        if progress:print("SOURCE_STATE_JOINT_EM_E",json.dumps({"outer":outer,"elbo":elbo,
            "message_s":message_seconds,"total_s":_time.perf_counter()-start}),flush=True)
        if outer<6:
            parameters,report=source_state_graph_em_mstep(total,parameters,maxiter=mlimit)
            used+=report["nit"];reports.append(report)
            if progress:print("SOURCE_STATE_JOINT_EM_M",outer+1,json.dumps(report),flush=True)
            if checkpoint is not None:
                _save_source_state_training(checkpoint,parameters,{"phase":"em","next_outer":outer+1,
                    "initialization_version":SOURCE_STATE_LOADING_INIT_VERSION,"stage_A":stage_a,
                    "stage_A_state":stage_state,"reference_first_initialization":initial_report,
                    "history":history,"M_reports":reports,"used":used},warm,*identity,maxiter)
                if progress:print("SOURCE_STATE_EM_CHECKPOINT",str(checkpoint),"next_E",outer+1,flush=True)
    parameters,hot_used=_source_state_hot_initializer(data,rows,regime_target[rows],parameters,int(maxiter)-used)
    summary={"source_graph_generation":"continuous_time_source_state_v3","stage_A":stage_a,
        "stage_A_state":stage_state,"reference_first_initialization":initial_report,
        "joint_EM_rounds":6,"E_CAVI_limit":4,"joint_training_elbo":history,"M_reports":reports,
        "total_optimizer_iterations":used+hot_used,"training_optimizer_budget":int(maxiter),
        "training_rows":len(rows),"foreground_wave_rows":len(fg_rows),"background_wave_rows":len(bg_rows),
        "reference_query_rows_used":0,"source_activity_initialization":"neutral [.25,.25,.25,.25]; no legacy shared-null mapping",
        "source_state_anchor":0.,"source_period_ownership":"independent TF_i/TB_i; shared initial phase only",
        "observation_likelihood":"8D correlated OU innovations for No-only; 8+v union-grid OU states for multiview; diffuse trends",
        "M_step":"RTS sufficient moments only; no Kalman/filter/finite difference on the period grid"}
    if checkpoint is not None:
        _save_source_state_training(checkpoint,parameters,{"phase":"trained",
            "initialization_version":SOURCE_STATE_LOADING_INIT_VERSION,"summary":summary},{},*identity,maxiter)
    return parameters,summary


def predict_source_state_graph_observations(data,parameters,*,maxiter=900,tolerance=1e-8,
                                             progress=False,prediction_mask=None):
    n=len(data["trace_id"]);p=len(data["period"]);g=len(data["run_names"])
    selected=np.ones(n,bool) if prediction_mask is None else np.asarray(prediction_mask,bool)
    runs=np.unique(data["run_index"][selected]);rows=np.flatnonzero(np.isin(data["run_index"],runs))
    states=paired_source_period_states(data["period"]);cache={};records=[]
    features=source_graph_covariance_state(data)
    z=(features-parameters["state_center"])/parameters["state_scale"]
    initial=_probability(np.column_stack([np.ones(n),z])@parameters["state_coefficient"]+
                         np.log(parameters["regime_probability"])[None])
    for row in rows:
        mask=np.asarray(data["mask"][row],bool);tau=float(data["tau_selected"][row]);key=(mask.tobytes(),tau)
        if key not in cache:cache[key]=source_state_layout(data["time"],[mask],tau)
        layout=cache[key];values=data["signal"][row,layout["observed"]][None]/parameters["signal_scale"]
        records.append({"record_index":np.asarray([row]),"run":int(data["run_index"][row]),"layout":layout,
            "values":values,"states":states,"geometry_key":key,"initial_regime":initial[row:row+1]})
    posterior=np.full((n,p),np.nan);background=posterior.copy();null=np.full(n,np.nan);bn=null.copy()
    regime=np.full((n,len(parameters["regime_probability"])),np.nan);activity=np.full((n,4),np.nan)
    coherence=np.full((g,len(parameters["foreground_coherence"])),np.nan);reports=[]
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1,user_api="blas"):
        items=_source_state_message_items(records,parameters)
        for run in runs:
            group=[item for item in items if item["run"]==run]
            result=infer_paired_source_graph_group(group,parameters,data["period"],maxiter=maxiter,tolerance=tolerance)
            for item,pred in zip(group,result["predictions"]):
                row=item["record_index"];posterior[row]=pred["posterior"];background[row]=pred["background_period_posterior"]
                null[row]=pred["foreground_null_probability"];bn[row]=pred["background_null_probability"]
                regime[row]=pred["regime_posterior"];activity[row]=pred["activity_posterior"]
            coherence[run]=result["coherence_posterior"]
            report={"run":str(data["run_names"][run]),"n_record":sum(len(x["record_index"]) for x in group),
                "iterations":result["iterations"],"elapsed_s":result["elapsed_s"],
                "initial_elbo":float(result["elbo_history"][0]),"final_elbo":float(result["elbo_history"][-1])}
            reports.append(report)
            if progress:print("SOURCE_STATE_GRAPH_CONTEXT",json.dumps(report),flush=True)
    estimate=posterior@data["period"];mean=np.full(g,np.nan)
    for run in runs:mean[run]=np.mean(estimate[data["run_index"]==run])
    return {"posterior":posterior,"background_period_posterior":background,"estimate":estimate,
        "group_mean":mean,"deviation":estimate-mean[data["run_index"]],
        "foreground_null_probability":null,"background_null_probability":bn,"regime_posterior":regime,
        "activity_posterior":activity,"foreground_coherence_posterior":coherence,
        "trace_id":data["trace_id"],"run_names":data["run_names"],"run_index":data["run_index"],
        "graph":make_source_graph(data,"paired_individual_sources"),"context_summary":reports}


def source_state_graph_messages(layout,values,parameters,states,*,single=True):
    """One process-only filter per (layout,r,TF,TB,e); initial states use RB.

    Initial sharing affects only an 8D Gaussian Schur complement, so both
    coherence classes reuse the same Markov innovations. The model is unchanged.
    """
    variance=np.asarray(parameters["regime_variance"],float)
    power=[float(np.max(variance[:,:2].sum(axis=1)))];noise=[float(np.min(variance[:,2]))]
    for view,source in [(1,"foreground"),(2,"background")]:
        if view in layout["views"]:
            power.append(float(parameters["reference_"+source+"_scale"])**2)
            noise.append(float(parameters["reference_"+source+"_noise_variance"]))
    ou_gain=1.
    for mask,tau in zip(layout["masks"],layout["tau"]):
        observed=layout["time"][mask]
        if tau>0. and len(observed)>1:
            step=float(np.min(np.diff(observed)));alpha=np.exp(-step/tau)
            ou_gain=max(ou_gain,float((1.+alpha)/(-np.expm1(-step/tau))))
    eps=np.finfo(float).eps
    gram_rounding_bound=eps*layout["n_observed"]*max(power)*ou_gain/min(noise)
    # Equivalent conditional filtering avoids a subtraction of O(1/eps)
    # initial-state Gram terms. No model noise or source power is changed.
    if gram_rounding_bound>np.sqrt(eps):
        return _source_state_innovation_messages(layout,values,parameters,states,single=single,process_only=False)
    baseline=_source_state_innovation_messages(layout,values,parameters,states,
                                               single=single,process_only=True)
    gram=baseline["quadratic"][:,:,0];rhs=baseline["linear"][:,:,:,0]
    constants=[];linears=[];quadratics=[]
    for kappa in np.asarray(parameters["foreground_coherence"]):
        sharing=np.r_[np.full(4,kappa),np.full(4,parameters["background_shared_fraction"])]
        dp=np.sqrt(1.-sharing);ds=np.sqrt(sharing)
        precision=np.eye(8)+gram*dp[None,None,:,None]*dp[None,None,None,:]
        inverse=np.linalg.inv(precision)
        cross=gram*dp[None,None,:,None]*ds[None,None,None,:]
        private_rhs=rhs*dp[None,None,None]
        private_mean=np.einsum("rsij,nrsj->nrsi",inverse,private_rhs,optimize=True)
        con=baseline["constant"][:,:,:,0]-.5*np.linalg.slogdet(precision)[1][None]
        con+=.5*np.einsum("nrsi,nrsi->nrs",private_rhs,private_mean,optimize=True)
        linear=rhs*ds[None,None,None]-np.einsum("rsai,nrsa->nrsi",cross,private_mean,optimize=True)
        psi=gram*ds[None,None,:,None]*ds[None,None,None,:]-np.einsum(
            "rsai,rsab,rsbj->rsij",cross,inverse,cross,optimize=True)
        constants.append(con);linears.append(linear);quadratics.append(.5*(psi+psi.swapaxes(-1,-2)))
    return {"constant":np.stack(constants,axis=3),"linear":np.stack(linears,axis=3),
            "quadratic":np.stack(quadratics,axis=2)}


def _save_source_state_training(path,parameters,metadata,warm,trace_id,fg_id,bg_id,maxiter):
    """Atomic resumable state inside the existing per-case model directory."""
    path=Path(path)
    meta=dict(metadata,warm_groups={str(run):len(state["local_posterior"]) for run,state in warm.items()})
    payload={"schema":np.asarray("respi_source_state_training_checkpoint_v1"),
        "training_trace_id":np.asarray(trace_id),"foreground_wave_trace_id":np.asarray(fg_id),
        "background_wave_trace_id":np.asarray(bg_id),"optimizer_budget":np.asarray(maxiter),
        "metadata_json":np.asarray(json.dumps(meta))}
    payload.update({"graph_parameter__"+key:np.asarray(value) for key,value in parameters.items()})
    for run,state in warm.items():
        for key in ["foreground_mu_posterior","background_mu_posterior","coherence_posterior"]:
            payload["warm__%d__%s"%(run,key)]=np.asarray(state[key])
        for j,local in enumerate(state["local_posterior"]):
            payload["warm__%d__local__%d"%(run,j)]=np.asarray(local)
    pending=path.with_suffix(".pending.npz")
    np.savez_compressed(pending,**payload);pending.replace(path)


def _load_source_state_training(path,trace_id,fg_id,bg_id,maxiter):
    with np.load(path,allow_pickle=False) as z:
        assert str(z["schema"])=="respi_source_state_training_checkpoint_v1"
        assert np.array_equal(z["training_trace_id"],trace_id)
        assert np.array_equal(z["foreground_wave_trace_id"],fg_id)
        assert np.array_equal(z["background_wave_trace_id"],bg_id)
        assert int(z["optimizer_budget"])==int(maxiter)
        parameters={}
        for key in z.files:
            if key.startswith("graph_parameter__"):
                value=z[key]
                parameters[key[len("graph_parameter__"):]]=value.item() if value.ndim==0 else value.copy()
        metadata=json.loads(str(z["metadata_json"]));warm={}
        for run,count in metadata["warm_groups"].items():
            run=int(run)
            state={key:z["warm__%d__%s"%(run,key)].copy() for key in
                ["foreground_mu_posterior","background_mu_posterior","coherence_posterior"]}
            state["local_posterior"]=[z["warm__%d__local__%d"%(run,j)].copy() for j in range(count)]
            warm[run]=state
    return parameters,metadata,warm


SOURCE_STATE_LOADING_INIT_VERSION="reference_first_psd_cone_v1"


def _source_state_nonnegative_moments(gram,linear):
    """Exact active-set quadratic NNLS (at most three physical powers).

    Rank-deficient optima use the minimum-norm feasible solution. Ties and
    feasibility use floating-point rounding bounds, not signal-strength floors.
    """
    g=np.asarray(gram,float);b=np.asarray(linear,float);m=len(b);solutions=[];losses=[]
    eps=np.finfo(float).eps
    for bits in range(1<<m):
        selected=np.flatnonzero((bits>>np.arange(m))&1);value=np.zeros(m)
        if len(selected):
            value[selected]=np.linalg.lstsq(g[np.ix_(selected,selected)],b[selected],rcond=None)[0]
        tolerance=eps*max(1.,float(np.max(abs(value))))*max(m,1)
        if np.any(value < -tolerance):continue
        value=np.maximum(value,0.)
        solutions.append(value);losses.append(.5*value@g@value-b@value)
    values=np.stack(solutions);losses=np.asarray(losses);best=float(np.min(losses))
    norms=np.einsum("ij,ij->i",values,values)
    rounding=eps*max(1.,abs(best),float(np.linalg.norm(g,np.inf)*np.max(norms)),
                     float(np.linalg.norm(b,np.inf)*np.sqrt(np.max(norms))))*max(m,1)
    tied=np.flatnonzero(losses<=best+rounding)
    return values[tied[np.argmin(norms[tied])]]


def source_state_unit_covariance(time,parameters,source,period_value=None):
    """Unconditional unit source path, at its actual SSM amplitude convention.

    At t=0 c'P0c=1. No trace/dof renormalization after OU/trend projection.
    Unknown T uses the entire existing source hierarchy's marginal prior.
    """
    t=np.asarray(time,float);delta=t[:,None]-t[None];total=t[:,None]+t[None]
    h2=float(parameters[source+"_h2"]);weight=np.asarray([1.-h2,h2])
    damping=np.asarray(parameters[source+"_damping"],float)
    stationary=np.asarray(parameters[source+"_process_variance"],float)
    p=np.asarray(parameters["period"],float)
    if period_value is None:
        prior=_paired_period_priors(parameters,p)
        suffix="f" if source=="foreground" else "b"
        mass=np.exp(prior["kernel_"+suffix])@np.exp(prior["log_mu_"+suffix])
        mass=mass/mass.sum()
    output=np.zeros_like(delta)
    for harmonic in range(2):
        initial=weight[harmonic]*np.exp(-damping[harmonic]*total)
        innovation=stationary[harmonic]*(np.exp(-damping[harmonic]*abs(delta))-
                                       np.exp(-damping[harmonic]*total))
        if period_value is None:
            oscillation=np.einsum("p,pij->ij",mass,
                np.cos(2.*np.pi*(harmonic+1)*delta[None]/p[:,None,None]),optimize=True)
        else:oscillation=np.cos(2.*np.pi*(harmonic+1)*delta/float(period_value))
        output+=(initial+innovation)*oscillation
    return .5*(output+output.T)


def initialize_source_state_loadings(data,parameters,*,training,reference,qualified,
        fg_rows,fg_values,bg_reference,bg_qualified,bg_rows,bg_values,stage_a,
        source_id=None,unit=None,bg_source_id=None):
    """Reference-first physical gains, or a nonnegative source/noise covariance cone.

    Only the original legal training views/point periods enter this initializer.
    Every original observation remains in the subsequent same-graph EM fit.
    """
    out=dict(parameters);rows=np.flatnonzero(np.asarray(training,bool))
    physical=np.asarray(data["trace_id"]).astype(str)
    units=np.asarray(data["run_index"]).astype(str) if unit is None else np.asarray(unit).astype(str)
    ids={"foreground":physical if source_id is None else np.asarray(source_id).astype(str),
         "background":physical if bg_source_id is None else np.asarray(bg_source_id).astype(str)}
    maps={"foreground":{int(i):np.asarray(v,float) for i,v in zip(fg_rows,fg_values)},
          "background":{int(i):np.asarray(v,float) for i,v in zip(bg_rows,bg_values)}}
    assert set(maps["foreground"]).issubset(set(rows)) and set(maps["background"]).issubset(set(rows))
    periods={"foreground":np.where(np.asarray(qualified,bool),reference,np.nan),
             "background":np.where(np.asarray(bg_qualified,bool),bg_reference,np.nan)}
    scale=float(out["signal_scale"]);time=np.asarray(data["time"])
    operators={};raw_kernel={};projected_kernel={}
    def operator(mask,tau):
        key=(np.asarray(mask,bool).tobytes(),float(tau))
        if key not in operators:
            observed=np.flatnonzero(mask)
            rank=np.linalg.matrix_rank(np.column_stack([np.ones(len(observed)),time[observed]])) if len(observed) else 0
            dof=len(observed)-rank
            operators[key]=None if dof<=0 else source_graph_raw_operator(time,_one_layout(time,mask,tau,data["period"]))
        return key,operators[key]
    def kernel(source,row,key,op):
        point=periods[source][row];point=float(point) if np.isfinite(point) else None
        rawkey=(source,point);projectkey=(rawkey,key)
        if rawkey not in raw_kernel:raw_kernel[rawkey]=source_state_unit_covariance(time,out,source,point)
        if projectkey not in projected_kernel:
            value=op.T@raw_kernel[rawkey]@op
            projected_kernel[projectkey]=.5*(value+value.T)
        return projected_kernel[projectkey]
    reference_reports=[]
    fitted={entry["source"] for entry in stage_a if "damping" in entry}
    for source in ["foreground","background"]:
        if source in fitted or not maps[source]:continue
        contexts=[]
        for row,wave in maps[source].items():
            key,op=operator(np.isfinite(wave),data["tau_selected"][row])
            if op is not None:contexts.append((row,key,op,np.where(np.isfinite(wave),wave,0.)@op/scale))
        if not contexts:continue
        rr=np.asarray([entry[0] for entry in contexts])
        weights=_weights(ids[source][rr],units[rr]);g=np.zeros((2,2));b=np.zeros(2);energy=0.;dof=0.
        for weight,(row,key,op,value) in zip(weights,contexts):
            k=kernel(source,row,key,op);d=len(value)
            g+=weight*np.asarray([[np.sum(k*k),np.trace(k)],[np.trace(k),d]])
            b+=weight*np.asarray([value@k@value,value@value])
            energy+=weight*(value@value);dof+=weight*d
        power=_source_state_nonnegative_moments(g,b)
        out["reference_"+source+"_scale"]=float(np.sqrt(_positive(power[0],energy/dof)))
        out["reference_"+source+"_noise_variance"]=float(_positive(power[1],energy/dof))
        reference_reports.append({"source":source,"wave_rows":len(contexts),"continuous_period_rows":
            int(np.sum(np.isfinite(periods[source][rr]))),"source_power":float(power[0]),
            "noise_power":float(power[1]),"method":"unit-SSM PSD covariance cone; full legal T prior when no gold"})
    def overlap(sources):
        contexts=[]
        for row in rows:
            if any(int(row) not in maps[source] for source in sources):continue
            mask=np.asarray(data["mask"][row],bool).copy()
            for source in sources:mask&=np.isfinite(maps[source][int(row)])
            key,op=operator(mask,data["tau_selected"][row])
            if op is None:continue
            y=np.where(mask,data["signal"][row],0.)@op/scale
            x=np.column_stack([np.where(mask,maps[source][int(row)],0.)@op/scale for source in sources])
            contexts.append((int(row),key,op,y,x))
        return contexts
    def gains(contexts,sources):
        rr=np.asarray([entry[0] for entry in contexts]);weights=_weights(physical[rr],units[rr])
        g=np.zeros((len(sources),len(sources)));b=np.zeros(len(sources))
        for weight,(_,_,_,y,x) in zip(weights,contexts):g+=weight*(x.T@x);b+=weight*(x.T@y)
        return _source_state_nonnegative_moments(g,b),weights
    both=overlap(["foreground","background"]);known={};centers={};gain_reports={}
    if both:
        beta,weights=gains(both,["foreground","background"]);energy=0.;dof=0.
        for source,value in zip(["foreground","background"],beta):
            known[source]=float(value);centers[source]=float((value*out["reference_"+source+"_scale"])**2)
        for weight,(_,_,_,y,x) in zip(weights,both):
            residual=y-x@beta;energy+=weight*(residual@residual);dof+=weight*len(y)
        noise=energy/dof;information="joint paired measured source views"
        gain_reports={"n_paired_sources":len(both),"paired_projected_dof":float(dof),
                      "No_to_reference_gain":known}
    else:
        one={source:overlap([source]) for source in ["foreground","background"]}
        for source,contexts in one.items():
            if contexts:
                beta,_=gains(contexts,[source]);known[source]=float(beta[0])
                centers[source]=float((beta[0]*out["reference_"+source+"_scale"])**2)
        unknown=[source for source in ["foreground","background"] if source not in known]
        contexts=[]
        if known:
            for source in known:
                for row,key,op,y,x in one[source]:
                    contexts.append((row,key,op,y-known[source]*x[:,0],[source]))
        else:
            for row in rows:
                key,op=operator(data["mask"][row],data["tau_selected"][row])
                if op is not None:contexts.append((int(row),key,op,
                    np.where(data["mask"][row],data["signal"][row],0.)@op/scale,[]))
        rr=np.asarray([entry[0] for entry in contexts]);weights=_weights(physical[rr],units[rr])
        m=len(unknown)+1;g=np.zeros((m,m));b=np.zeros(m)
        reference_noise=0.;dof=0.
        for weight,(row,key,op,residual,subtracted) in zip(weights,contexts):
            d=len(residual);eye=np.eye(d);parts=[kernel(source,row,key,op) for source in unknown]+[eye]
            fixed=np.zeros((d,d))
            for source in known:
                if source not in subtracted:fixed+=centers[source]*kernel(source,row,key,op)
            for a,ka in enumerate(parts):
                b[a]+=weight*(residual@ka@residual-np.sum(ka*fixed))
                for j,kb in enumerate(parts):g[a,j]+=weight*np.sum(ka*kb)
            reference_noise+=weight*d*sum(known[source]**2*out["reference_"+source+"_noise_variance"] for source in subtracted)
            dof+=weight*d
        power=_source_state_nonnegative_moments(g,b)
        centers.update({source:float(power[j]) for j,source in enumerate(unknown)})
        noise=float(power[-1]-reference_noise/dof)
        information="single measured source plus residual covariance cone" if known else "unit-source covariance cone; legal points/full-support priors"
        gain_reports={"No_to_reference_gain":known,"covariance_rows":len(contexts),
            "known_reference_noise_removed":float(reference_noise/dof),
            "unknown_source_components":unknown,"cone_rank":int(np.linalg.matrix_rank(g))}
    no_weights=_weights(physical[rows],units[rows]);no_energy=0.;no_dof=0.
    for weight,row in zip(no_weights,rows):
        _,op=operator(data["mask"][row],data["tau_selected"][row])
        if op is None:continue
        value=np.where(data["mask"][row],data["signal"][row],0.)@op/scale
        no_energy+=weight*(value@value);no_dof+=weight*len(value)
    energy=no_energy/no_dof
    center=np.asarray([centers["foreground"],centers["background"],noise])
    positive=_positive(center,energy)
    multipliers=np.asarray([[1.,1.,1.],[2.,.5,1.],[.5,2.,1.],[2.,2.,.5],[.5,.5,2.]])
    out.update(regime_variance=multipliers*positive[None],regime_probability=np.full(5,.2),
        source_activity_probability=np.full(4,.25),foreground_null=.5,shared_background_null=.5,
        source_loading_initialization=SOURCE_STATE_LOADING_INIT_VERSION)
    report={"version":SOURCE_STATE_LOADING_INIT_VERSION,"information":information,
        "training_rows":len(rows),"reference_queries_used":0,"foreground_wave_rows":len(fg_rows),
        "background_wave_rows":len(bg_rows),"source_center_variance":center.tolist(),
        "positive_center_variance":positive.tolist(),"No_residual_energy":float(energy),
        "five_regime_multipliers":multipliers.tolist(),"regime_probability":[.2]*5,
        "source_activity_probability":[.25]*4,"reference_covariance_initialization":reference_reports,
        "only_machine_epsilon_log_guard":True,"kernel_trace_renormalized":False,**gain_reports}
    return out,report


@njit(cache=True)
def _spatial_state_vector_step(value,delta,periods,damping,tau,transpose):
    """Block rotations for the private source states; unit OU sensor errors."""
    out=np.empty_like(value)
    for block in range(4):
        angle=2.*np.pi*(1+block%2)*delta/periods[block//2]
        decay=np.exp(-damping[block]*delta);co=decay*np.cos(angle);si=decay*np.sin(angle)
        if transpose:si=-si
        j=2*block
        out[j]=co*value[j]+si*value[j+1]
        out[j+1]=-si*value[j]+co*value[j+1]
    for view in range(len(tau)):
        alpha=0. if tau[view]<=0. else np.exp(-delta/tau[view])
        out[8+view]=alpha*value[8+view]
    return out


@njit(cache=True)
def _spatial_observation_row(load,noise,view,d):
    h=np.zeros(d)
    h[0]=load[view,0];h[2]=load[view,0]
    h[4]=load[view,1];h[6]=load[view,1]
    h[8+view]=np.sqrt(noise[view])
    return h


@njit(cache=True,parallel=True)
def _spatial_build_private_gains(times,obs_time,obs_view,period_pair,activity,
                                damping,stationary,initial,loading,noise,tau):
    nr=loading.shape[0];ns=len(activity);nv=len(tau);d=8+nv;nobs=len(obs_time)
    gain=np.empty((nr*ns,nobs,d));innovation_variance=np.empty((nr*ns,nobs))
    logdet=np.empty(nr*ns)
    for path in prange(nr*ns):
        r=path//ns;s=path%ns;e=activity[s];per=period_pair[s]
        p=np.zeros((d,d));p[:8,:8]=np.diag(initial)
        for v in range(nv):p[8+v,8+v]=1.
        pos=0;ld=0.
        for k in range(len(times)):
            if k>0:
                delta=times[k]-times[k-1];f=np.eye(d);q=np.zeros(d)
                ff,qq=_ssm_transition(delta,per,damping,stationary);f[:8,:8]=ff;q[:8]=qq
                for v in range(nv):
                    alpha=0. if tau[v]<=0. else np.exp(-delta/tau[v])
                    f[8+v,8+v]=alpha;q[8+v]=1.-alpha*alpha
                p=f@p@f.T+np.diag(q);p=.5*(p+p.T)
            while pos<nobs and obs_time[pos]==k:
                view=obs_view[pos];h=_spatial_observation_row(loading[r,e],noise[r],view,d)
                ph=p@h;variance=h@ph;kg=ph/variance
                gain[path,pos]=kg;innovation_variance[path,pos]=variance
                # The full Joseph projection preserves an O(eps) sensor-error
                # direction without subtracting nearly equal source variances.
                projection=np.eye(d)-np.outer(kg,h)
                p=projection@p@projection.T;p=.5*(p+p.T)
                ld+=np.log(variance);pos+=1
        logdet[path]=ld
    return gain,innovation_variance,logdet


@njit(cache=True,parallel=True)
def _spatial_private_precision_scan(times,obs_time,obs_view,period_pair,activity,
        damping,loading,noise,tau,gain,innovation_variance,rhs):
    """C_private^-1 rhs by a forward innovations pass and its exact adjoint."""
    paths=gain.shape[0];ns=len(activity);nv=len(tau);d=8+nv;nrhs=rhs.shape[1]
    output=np.empty_like(rhs)
    for path in prange(paths):
        r=path//ns;s=path%ns;e=activity[s];per=period_pair[s]
        state=np.zeros((d,nrhs));innovation=np.empty((nrhs,len(obs_time)));pos=0
        for k in range(len(times)):
            if k>0:state=_spatial_state_vector_step(state,times[k]-times[k-1],per,damping,tau,False)
            while pos<len(obs_time) and obs_time[pos]==k:
                view=obs_view[pos];h=_spatial_observation_row(loading[r,e],noise[r],view,d)
                residual=rhs[path,:,pos]-h@state
                innovation[:,pos]=residual
                state+=np.outer(gain[path,pos],residual);pos+=1
        adjoint=np.zeros((d,nrhs));pos=len(obs_time)-1
        for k in range(len(times)-1,-1,-1):
            while pos>=0 and obs_time[pos]==k:
                view=obs_view[pos];h=_spatial_observation_row(loading[r,e],noise[r],view,d)
                alpha=innovation[:,pos]/innovation_variance[path,pos]+gain[path,pos]@adjoint
                output[path,:,pos]=alpha
                adjoint-=np.outer(h,alpha);pos-=1
            if k>0:adjoint=_spatial_state_vector_step(adjoint,times[k]-times[k-1],per,damping,tau,True)
    return output


@njit(cache=True)
def _spatial_private_prior_response(times,obs_time,obs_view,alpha,periods,damping,
                                     stationary,initial,loading,noise,tau):
    """K_state,observation alpha without an RTS inverse or filtered-mean history."""
    nv=len(tau);d=8+nv;nrhs=alpha.shape[0];nt=len(times)
    impulse=np.zeros((nt,d,nrhs))
    for pos in range(len(obs_time)):
        h=_spatial_observation_row(loading,noise,obs_view[pos],d)
        impulse[obs_time[pos]]+=np.outer(h,alpha[:,pos])
    for k in range(nt-2,-1,-1):
        impulse[k]+=_spatial_state_vector_step(impulse[k+1],times[k+1]-times[k],periods,damping,tau,True)
    result=np.empty((nt,d,nrhs));p0=np.concatenate((initial,np.ones(nv)))
    result[0]=p0[:,None]*impulse[0]
    for k in range(1,nt):
        delta=times[k]-times[k-1];_,q=_ssm_transition(delta,periods,damping,stationary)
        qq=np.empty(d);qq[:8]=q
        for v in range(nv):
            a=0. if tau[v]<=0. else np.exp(-delta/tau[v])
            qq[8+v]=1.-a*a
        result[k]=_spatial_state_vector_step(result[k-1],delta,periods,damping,tau,False)+qq[:,None]*impulse[k]
    return result


def build_spatial_private_cache(layout,parameters,states,coherence):
    """Private source + sensor-error covariance cache, independent of Y/U/b."""
    nr=len(parameters["regime_probability"]);ns=len(states["activity"])
    p=np.asarray(parameters["period"],float)
    pairs=np.column_stack([p[np.maximum(states["foreground_index"],0)],
                           p[np.maximum(states["background_index"],0)]])
    hf=float(parameters["foreground_h2"]);hb=float(parameters["background_h2"])
    initial=np.asarray([1.-hf,1.-hf,hf,hf,1.-hb,1.-hb,hb,hb])
    kappa=np.asarray([parameters["foreground_coherence"][coherence],parameters["background_shared_fraction"]],float)
    loading=[];noise=[];base=[]
    for r in range(nr):
        row=[];original=[]
        for activity in range(4):
            damping,stationary,_,_,a,n=_source_state_components(parameters,r,activity,coherence,layout["views"])
            row.append(a*np.sqrt(1.-kappa)[None]);original.append(a)
        loading.append(row);base.append(original);noise.append(n)
    loading=np.ascontiguousarray(loading);noise=np.ascontiguousarray(noise)
    gain,variance,logdet=_spatial_build_private_gains(layout["union_time"],layout["obs_time"],layout["obs_view"],
        np.ascontiguousarray(pairs),states["activity"],damping,stationary,initial,loading,noise,layout["tau"])
    cache={"layout":layout,"states":states,"n_regime":nr,"n_state":ns,"coherence":int(coherence),
        "period":p.copy(),"period_pair":pairs,"damping":damping,"stationary":stationary,"initial":initial,
        "loading":loading,"base_loading":np.asarray(base),"noise":noise,"kappa":kappa,
        "gain":gain,"innovation_variance":variance,"raw_logdet":logdet}
    trend=np.broadcast_to(np.ascontiguousarray(layout["trend"].T)[None],
                          (nr*ns,layout["n_trend"],layout["n_observed"]))
    precision_trend=spatial_private_precision(cache,trend).transpose(0,2,1)
    gram=np.einsum("oi,poj->pij",layout["trend"],precision_trend,optimize=True)
    inverse=np.linalg.inv(gram)
    cache.update(precision_trend=precision_trend,trend_gram=gram,inverse_trend_gram=inverse,
        density_normalizer=(layout["n_observed"]-layout["n_trend"])*np.log(2.*np.pi)+logdet+
          np.linalg.slogdet(gram)[1]-layout["white_trend_logdet"]-layout["ou_logdet"])
    return cache


def spatial_private_precision(cache,rhs):
    rhs=np.asarray(rhs,float);paths=len(cache["gain"])
    value=np.broadcast_to(rhs[None],(paths,*rhs.shape)) if rhs.ndim==2 else rhs
    assert value.shape[0]==paths and value.shape[-1]==cache["layout"]["n_observed"]
    l=cache["layout"]
    return _spatial_private_precision_scan(l["union_time"],l["obs_time"],l["obs_view"],
        cache["period_pair"],cache["states"]["activity"],cache["damping"],cache["loading"],cache["noise"],
        l["tau"],cache["gain"],cache["innovation_variance"],value)


def evaluate_spatial_private(cache,rhs):
    """Diffuse-REML evidence and residual precision, for arbitrary RHS columns."""
    rhs=np.asarray(rhs,float);paths=len(cache["gain"])
    value=np.broadcast_to(rhs[None],(paths,*rhs.shape)) if rhs.ndim==2 else rhs
    precision=spatial_private_precision(cache,value)
    trend_rhs=np.einsum("pno,poi->pni",value,cache["precision_trend"],optimize=True)
    beta=np.einsum("pij,pnj->pni",cache["inverse_trend_gram"],trend_rhs,optimize=True)
    precision-=np.einsum("poi,pni->pno",cache["precision_trend"],beta,optimize=True)
    energy=np.einsum("pno,pno->pn",value,precision,optimize=True)
    return {"log_likelihood":-.5*(energy+cache["density_normalizer"][:,None]),
            "residual_precision":precision,"trend_mean":beta,"residual_energy":energy}


def spatial_private_mean(cache,residual_precision,path):
    """Private-source, unit sensor-error, and trend posterior mean for one path."""
    path=int(path);r=path//cache["n_state"];s=path%cache["n_state"]
    e=int(cache["states"]["activity"][s]);l=cache["layout"]
    return _spatial_private_prior_response(l["union_time"],l["obs_time"],l["obs_view"],
        np.asarray(residual_precision,float),cache["period_pair"][s],cache["damping"],cache["stationary"],
        cache["initial"],cache["loading"][r,e],cache["noise"][r],l["tau"])


def spatial_envelope_prior_factors(times,parameters):
    """Square-root prior precision for the two four-dimensional OU envelopes."""
    times=np.asarray(times,float);nt=len(times);root=np.zeros((8*nt,8*nt))
    shape=[];rate=[];power=[]
    for source in ["foreground","background"]:
        h=float(parameters[source+"_h2"])
        shape.extend([1.-h,1.-h,h,h])
        rate.extend([float(parameters[source+"_damping"][0])]*4)
        power.extend([float(np.sum(parameters[source+"_process_variance"]))]*4)
    shape=np.asarray(shape);rate=np.asarray(rate);power=np.asarray(power)
    initial=shape*(np.exp(-2.*rate*times[0])+power*(-np.expm1(-2.*rate*times[0])))
    root[np.arange(8),np.arange(8)]=1./np.sqrt(initial)
    for k in range(1,nt):
        delta=times[k]-times[k-1];a=np.exp(-rate*delta)
        q=power*shape*(-np.expm1(-2.*rate*delta));inverse=1./np.sqrt(q)
        ix=8*k+np.arange(8);prev=8*(k-1)+np.arange(8)
        root[ix,ix]=inverse;root[ix,prev]=-a*inverse
    return root


def _spatial_psd_information_factor(precision,linear):
    """Factor an expected outer-product information block, retaining its range."""
    precision=np.asarray(precision,float);linear=np.asarray(linear,float)
    scale=float(np.max(abs(precision)))
    if scale==0.:return np.empty((0,len(linear))),np.empty(0)
    value,vector=np.linalg.eigh(.5*(precision+precision.T)/scale)
    # The block is an expected outer product by construction. Negative
    # roundoff eigenvalues belong to the zero PSD boundary, not a power floor.
    value=np.maximum(value,0.);active=value>0.
    factor=np.sqrt(scale*value[active])[:,None]*vector[:,active].T
    target=np.linalg.lstsq(factor.T,linear,rcond=None)[0]
    return factor,target


def _spatial_gaussian_factor_solve(prior_factor,prior_target,data_factors,data_targets):
    """Square-root Gaussian update; no precision jitter or inflated noise.

    Column equilibration and QR of [A, y] retain small prior directions even
    when the actual observation noise is at the floating-point boundary.
    """
    from scipy.linalg import solve_triangular
    from scipy.sparse import csr_matrix
    prior_factor=np.asarray(prior_factor,float);prior_target=np.asarray(prior_target,float)
    n=prior_factor.shape[1]
    a=np.vstack([prior_factor,*data_factors]);target=np.concatenate([prior_target,*data_targets])
    column_scale=1./np.linalg.norm(a,axis=0)
    augmented=np.column_stack([a*column_scale[None],target])
    upper=np.linalg.qr(augmented,mode="r")
    r=upper[:n,:n];rhs=upper[:n,n]
    mean=column_scale*solve_triangular(r,rhs,lower=False)
    covariance_root=column_scale[:,None]*solve_triangular(r,np.eye(n),lower=False)
    covariance=covariance_root@covariance_root.T
    logdet_precision=2.*np.sum(np.log(abs(np.diag(r))))-2.*np.sum(np.log(column_scale))
    logdet_prior=2.*np.sum(np.log(abs(np.diag(prior_factor))))
    prior_residual=prior_factor@mean-prior_target
    prior_mapped_root=csr_matrix(prior_factor)@covariance_root
    kl=.5*(prior_residual@prior_residual+np.sum(prior_mapped_root*prior_mapped_root)-n+
             logdet_precision-logdet_prior)
    return {"mean":mean,"covariance":.5*(covariance+covariance.T),"covariance_root":covariance_root,
        "logdet_precision":float(logdet_precision),"entropy":float(.5*(n*(1.+np.log(2.*np.pi))-logdet_precision)),
        "kl_to_prior":float(kl)}


def spatial_shared_features(layout,shared_time,period_pair,shared_loading):
    """Packed exact OU-whitened shared features, with actual observation gaps.

    feature[o, part, source, harmonic] maps b_source * U at current/previous
    actual view coordinates. No per-target copied peer observation is created.
    """
    shared_time=np.asarray(shared_time,float);nt=len(layout["observed"])
    node=np.full((nt,2),-1,int);feature=np.zeros((nt,2,2,4));previous={}
    for pos,(raw,view) in enumerate(zip(layout["observed"],layout["obs_view"])):
        t=float(layout["time"][raw]);old=previous.get(int(view))
        alpha=0.;rho=1.
        if old is not None:
            dt=t-float(layout["time"][layout["observed"][old]])
            tau=float(layout["tau"][view])
            if tau>0.:alpha=np.exp(-dt/tau);rho=np.sqrt(-np.expm1(-2.*dt/tau))
        node[pos,0]=int(np.searchsorted(shared_time,t))
        for source in range(2):
            angle=2.*np.pi*t/float(period_pair[source])
            phi=np.asarray([np.cos(angle),np.sin(angle),np.cos(2.*angle),np.sin(2.*angle)])
            feature[pos,0,source]=shared_loading[view,source]*phi/rho
        if old is not None:
            t0=float(layout["time"][layout["observed"][old]])
            node[pos,1]=int(np.searchsorted(shared_time,t0))
            for source in range(2):
                angle=2.*np.pi*t0/float(period_pair[source])
                phi=np.asarray([np.cos(angle),np.sin(angle),np.cos(2.*angle),np.sin(2.*angle)])
                feature[pos,1,source]=-alpha*shared_loading[view,source]*phi/rho
        previous[int(view)]=pos
    assert np.array_equal(shared_time[node[:,0]],layout["time"][layout["observed"]])
    return {"node":node,"feature":feature,"shared_time":shared_time}


def spatial_shared_feature_moments(packed,shared,loading_mean,loading_covariance):
    """Mean and variance of the bilinear source contribution, not extra noise."""
    node=packed["node"];feature=packed["feature"];nobs=len(node)
    mean_u=np.asarray(shared["mean"]).reshape(-1,8);root=np.asarray(shared["covariance_root"])
    means=np.zeros((nobs,2));mapped_root=np.zeros((nobs,2,root.shape[1]))
    for part in range(2):
        valid=np.flatnonzero(node[:,part]>=0);nodes=node[valid,part]
        for source in range(2):
            index=nodes[:,None]*8+source*4+np.arange(4)[None]
            rows=feature[valid,part,source]
            means[valid,source]+=np.einsum("oi,oi->o",rows,mean_u.reshape(-1)[index],optimize=True)
            mapped_root[valid,source]+=np.einsum("oi,oij->oj",rows,root[index],optimize=True)
    covariance=np.einsum("osj,otj->ost",mapped_root,mapped_root,optimize=True)
    mb=np.asarray(loading_mean,float);vb=np.asarray(loading_covariance,float);second_b=vb+np.outer(mb,mb)
    signal_mean=means@mb
    variance=np.einsum("st,ost->o",second_b,covariance,optimize=True)+np.einsum("os,st,ot->o",means,vb,means,optimize=True)
    return {"channel_mean":means,"channel_covariance":covariance,"channel_second":covariance+means[:,:,None]*means[:,None,:],
        "mean":signal_mean,"variance":variance}


def accumulate_spatial_shared_information(blocks,packed,noise,residual_mean,
                                           loading_mean,loading_covariance,weight=1.):
    """Exact gap-safe precision/natural blocks for fixed local (T,r,e,c)."""
    node=packed["node"];feature=packed["feature"]
    mb=np.asarray(loading_mean,float);second=np.asarray(loading_covariance,float)+np.outer(mb,mb)
    noise=np.broadcast_to(np.asarray(noise,float),len(node));residual=np.asarray(residual_mean,float)
    for pos in range(len(node)):
        active=np.flatnonzero(node[pos]>=0);nodes=tuple(int(x) for x in node[pos,active])
        z=np.zeros((2,8*len(active)))
        for j,part in enumerate(active):
            for source in range(2):z[source,j*8+source*4:j*8+source*4+4]=feature[pos,part,source]
        precision=weight/noise[pos]*(z.T@second@z)
        linear=weight/noise[pos]*(z.T@mb)*residual[pos]
        if nodes not in blocks:blocks[nodes]=[np.zeros_like(precision),np.zeros_like(linear)]
        blocks[nodes][0]+=precision;blocks[nodes][1]+=linear
    return blocks


def solve_spatial_shared_envelope(times,parameters,blocks):
    prior=spatial_envelope_prior_factors(times,parameters);n=prior.shape[1]
    factors=[];targets=[]
    for nodes,(precision,linear) in blocks.items():
        small,target=_spatial_psd_information_factor(precision,linear)
        if not len(small):continue
        index=np.concatenate([8*int(node)+np.arange(8) for node in nodes])
        full=np.zeros((len(small),n));full[:,index]=small
        factors.append(full);targets.append(target)
    result=_spatial_gaussian_factor_solve(prior,np.zeros(n),factors,targets)
    result["time"]=np.asarray(times);result["mean"]=result["mean"].reshape(-1,8)
    return result


def update_spatial_loading(prior_mean,feature_moments,noise,residual_mean,weight=1.):
    """Conjugate two-dimensional spatial loading update with E_prior[b_s²]=1."""
    m=np.asarray(prior_mean,float);variance=1.-m*m
    prior=np.diag(1./np.sqrt(variance));target=prior@m
    inv=np.broadcast_to(weight/np.asarray(noise,float),len(feature_moments["channel_mean"]))
    precision=np.einsum("o,ost->st",inv,feature_moments["channel_second"],optimize=True)
    linear=np.einsum("o,os,o->s",inv,feature_moments["channel_mean"],residual_mean,optimize=True)
    factor,obs_target=_spatial_psd_information_factor(precision,linear)
    result=_spatial_gaussian_factor_solve(prior,target,[factor],[obs_target])
    result["second"]=result["covariance"]+np.outer(result["mean"],result["mean"])
    return result


def spatial_ou_whiten_observations(layout,values):
    value=np.asarray(values,float);output=value.copy()
    for view,tau in enumerate(layout["tau"]):
        pos=np.flatnonzero(layout["obs_view"]==view)
        if tau<=0. or len(pos)<2:continue
        times=layout["time"][layout["observed"][pos]]
        alpha=np.exp(-np.diff(times)/tau);rho=np.sqrt(-np.expm1(-2.*np.diff(times)/tau))
        output[...,pos[1:]]=(value[...,pos[1:]]-alpha*value[...,pos[:-1]])/rho
    return output


def spatial_ou_inverse_transpose(layout,values):
    """W_OU^-T alpha, using true successive observed coordinates in each view."""
    value=np.asarray(values,float);output=value.copy()
    for view,tau in enumerate(layout["tau"]):
        pos=np.flatnonzero(layout["obs_view"]==view)
        if tau<=0. or len(pos)<2:continue
        times=layout["time"][layout["observed"][pos]]
        alpha=np.exp(-np.diff(times)/tau)
        rho=np.r_[1.,np.sqrt(-np.expm1(-2.*np.diff(times)/tau))]
        output[...,pos[-1]]=rho[-1]*value[...,pos[-1]]
        for j in range(len(pos)-2,-1,-1):
            output[...,pos[j]]=rho[j]*(value[...,pos[j]]+alpha[j]/rho[j+1]*output[...,pos[j+1]])
    return output


def spatial_private_residual_whitened(layout,residual_precision,old_shared_mean,noise):
    """W(y-E[private+trend]) = W shared_mean + sigma W^-T alpha.

    This exact Gaussian identity supplies shared/loading CAVI natural vectors
    without a private RTS mean sweep over every candidate period pair.
    """
    noise=np.asarray(noise,float)[layout["obs_view"]]
    return spatial_ou_whiten_observations(layout,old_shared_mean)+noise*spatial_ou_inverse_transpose(layout,residual_precision)


def spatial_shared_carrier_bank(parameters,shared):
    """All own-period carriers, retaining the exact shared coefficient root."""
    time=np.asarray(shared["time"],float);period=np.asarray(parameters["period"],float)
    phi=_raw_source_design(time,period,0.,np.eye(4))
    mean=np.asarray(shared["mean"]).reshape(len(time),8)
    root=np.asarray(shared["covariance_root"]).reshape(len(time),8,-1)
    carrier_mean=np.asarray([np.einsum("pth,th->pt",phi,mean[:,4*s:4*s+4],optimize=True)
                             for s in range(2)])
    return {"time":time,"phi":phi,"mean":carrier_mean,"state_root":root}


def spatial_shared_grid_statistics(cache,carriers):
    output=[]
    for view in _spatial_shared_view_moments(cache["layout"],carriers):
        means=view["mean"];root=view["root"];p=root.shape[1]
        output.append({"position":view["position"],"mean":means,
            "covariance_FF":np.einsum("ptd,ptd->p",root[0],root[0],optimize=True),
            "covariance_BB":np.einsum("ptd,ptd->p",root[1],root[1],optimize=True),
            "covariance_FB":root[0].reshape(p,-1)@root[1].reshape(p,-1).T,
            "mean_square_FF":np.einsum("pt,pt->p",means[0],means[0],optimize=True),
            "mean_square_BB":np.einsum("pt,pt->p",means[1],means[1],optimize=True),
            "mean_cross_FB":means[0]@means[1].T})
    return output


def evaluate_spatial_local_given_shared(cache,values,loading_mean,loading_covariance,
                                         carriers,base_evaluation=None,grid_statistics=None):
    """Family-A local Gaussian/period score with the full shared variance term."""
    values=np.asarray(values,float);mb=np.asarray(loading_mean,float);vb=np.asarray(loading_covariance,float)
    base=evaluate_spatial_private(cache,values) if base_evaluation is None else base_evaluation
    stats=spatial_shared_grid_statistics(cache,carriers) if grid_statistics is None else grid_statistics
    ns=cache["n_state"];paths=len(cache["gain"]);r=np.arange(paths)//ns;s=np.arange(paths)%ns
    e=cache["states"]["activity"][s];fi=np.maximum(cache["states"]["foreground_index"][s],0)
    bi=np.maximum(cache["states"]["background_index"][s],0)
    l=cache["layout"];time=l["time"][l["observed"]];at=np.searchsorted(carriers["time"],time)
    source_loading=cache["base_loading"][r,e][:,l["obs_view"]]*np.sqrt(cache["kappa"])[None,None]
    shared_rhs=np.stack([source_loading[:,:,0]*carriers["mean"][0,fi[:,None],at[None]],
                         source_loading[:,:,1]*carriers["mean"][1,bi[:,None],at[None]]],axis=1)
    transformed=evaluate_spatial_private(cache,shared_rhs)
    cross=np.einsum("no,pso->pns",values,transformed["residual_precision"],optimize=True)
    gram=np.einsum("pso,pto->pst",shared_rhs,transformed["residual_precision"],optimize=True)
    energy=base["residual_energy"]-2.*np.einsum("ns,pns->pn",mb,cross,optimize=True)
    energy+=np.einsum("ns,pst,nt->pn",mb,gram,mb,optimize=True)
    likelihood=-.5*(energy+cache["density_normalizer"][:,None])
    alpha=base["residual_precision"]-np.einsum("ns,pso->pno",mb,transformed["residual_precision"],optimize=True)
    beta=base["trend_mean"]-np.einsum("ns,psd->pnd",mb,transformed["trend_mean"],optimize=True)
    mean_shared=np.einsum("ns,pso->pno",mb,shared_rhs,optimize=True)
    noise_at=cache["noise"][r][:,l["obs_view"]]
    residual_white=spatial_ou_whiten_observations(l,mean_shared)+noise_at[:,None]*spatial_ou_inverse_transpose(l,alpha)
    second_b=vb+mb[:,:,None]*mb[:,None,:]
    penalty=np.zeros_like(likelihood);loading_information=np.zeros((paths,2,2))
    for view,st in enumerate(stats):
        a=cache["base_loading"][r,e,view]*np.sqrt(cache["kappa"])[None]
        inv=1./cache["noise"][r,view]
        cf=st["covariance_FF"][fi];cb=st["covariance_BB"][bi];cfb=st["covariance_FB"][fi,bi]
        mf=st["mean_square_FF"][fi];m_bg=st["mean_square_BB"][bi];mfb=st["mean_cross_FB"][fi,bi]
        af=a[:,0]**2*inv;ab=a[:,1]**2*inv;afb=a[:,0]*a[:,1]*inv
        penalty+=af[:,None]*(cf[:,None]*second_b[None,:,0,0]+mf[:,None]*vb[None,:,0,0])
        penalty+=ab[:,None]*(cb[:,None]*second_b[None,:,1,1]+m_bg[:,None]*vb[None,:,1,1])
        penalty+=2.*afb[:,None]*(cfb[:,None]*second_b[None,:,0,1]+mfb[:,None]*vb[None,:,0,1])
        loading_information[:,0,0]+=af*(cf+mf);loading_information[:,1,1]+=ab*(cb+m_bg)
        loading_information[:,0,1]+=afb*(cfb+mfb);loading_information[:,1,0]=loading_information[:,0,1]
    return {"log_evidence":likelihood,"log_score":likelihood-.5*penalty,"shared_variance_penalty":penalty,
        "residual_precision":alpha,"trend_mean":beta,"mean_shared_raw":mean_shared,
        "private_residual_white":residual_white,"shared_mean_channels_white":spatial_ou_whiten_observations(l,shared_rhs),
        "loading_information":loading_information,"noise_at_observation":noise_at,
        "grid_statistics":stats,"base_evaluation":base}


def spatial_loading_information_from_local(cache,local_probability,local):
    q=np.asarray(local_probability,float).reshape(len(local_probability),-1)
    precision=np.einsum("np,pst->nst",q,local["loading_information"],optimize=True)
    h=np.empty((len(q),2))
    for source in range(2):
        weighted=local["shared_mean_channels_white"][:,source]/local["noise_at_observation"]
        h[:,source]=np.einsum("np,po,pno->n",q,weighted,local["private_residual_white"],optimize=True)
    return precision,h


def solve_spatial_loading_information(prior_mean,precision,linear):
    m=np.asarray(prior_mean,float);variance=1.-m*m
    prior=np.diag(1./np.sqrt(variance));target=prior@m
    factor,obs_target=_spatial_psd_information_factor(precision,linear)
    result=_spatial_gaussian_factor_solve(prior,target,[factor],[obs_target])
    result["second"]=result["covariance"]+np.outer(result["mean"],result["mean"])
    return result


def accumulate_spatial_shared_from_local(blocks,cache,shared_time,local_probability,
                                         loading_mean,loading_covariance,local,phi=None):
    """Exact period-moment aggregation for shared U, without a per-state big G."""
    from scipy.sparse import csr_matrix
    l=cache["layout"];q=np.asarray(local_probability,float).reshape(len(local_probability),-1)
    mb=np.asarray(loading_mean,float);vb=np.asarray(loading_covariance,float)
    second=vb+mb[:,:,None]*mb[:,None,:]
    ns=cache["n_state"];paths=len(cache["gain"])
    # Point-reference support does not change the model's full carrier grid.
    if phi is None:phi=_raw_source_design(shared_time,cache["period"],0.,np.eye(4))
    p=len(cache["period"]);assert len(phi)==p
    r=np.arange(paths)//ns;s=np.arange(paths)%ns;e=cache["states"]["activity"][s]
    fi=np.maximum(cache["states"]["foreground_index"][s],0)
    bi=np.maximum(cache["states"]["background_index"][s],0)
    select_f=csr_matrix((np.ones(paths),(fi,np.arange(paths))),shape=(p,paths))
    select_b=csr_matrix((np.ones(paths),(bi,np.arange(paths))),shape=(p,paths))
    pair=fi*p+bi
    for view,tau in enumerate(l["tau"]):
        positions=np.flatnonzero(l["obs_view"]==view)
        times=l["time"][l["observed"][positions]];cur=np.searchsorted(shared_time,times)
        prev=np.r_[cur[:1],cur[:-1]]
        alpha=np.zeros(len(cur));rho=np.ones(len(cur))
        if tau>0. and len(cur)>1:
            alpha[1:]=np.exp(-np.diff(times)/tau);rho[1:]=np.sqrt(-np.expm1(-2.*np.diff(times)/tau))
        current_phi=phi[:,cur];previous_phi=phi[:,prev]
        a=cache["base_loading"][r,e,view]*np.sqrt(cache["kappa"])[None];inv=1./cache["noise"][r,view]
        wf=np.bincount(fi,weights=(q.T@second[:,0,0])*a[:,0]**2*inv,minlength=p)
        wb=np.bincount(bi,weights=(q.T@second[:,1,1])*a[:,1]**2*inv,minlength=p)
        wfb=np.bincount(pair,weights=(q.T@second[:,0,1])*a[:,0]*a[:,1]*inv,minlength=p*p).reshape(p,p)
        ffcc=np.einsum("p,poi,poj->oij",wf,current_phi,current_phi,optimize=True)
        ffcp=np.einsum("p,poi,poj->oij",wf,current_phi,previous_phi,optimize=True)
        ffpp=np.einsum("p,poi,poj->oij",wf,previous_phi,previous_phi,optimize=True)
        bbcc=np.einsum("p,poi,poj->oij",wb,current_phi,current_phi,optimize=True)
        bbcp=np.einsum("p,poi,poj->oij",wb,current_phi,previous_phi,optimize=True)
        bbpp=np.einsum("p,poi,poj->oij",wb,previous_phi,previous_phi,optimize=True)
        mixed_cur=np.einsum("pq,qoj->poj",wfb,current_phi,optimize=True)
        mixed_prev=np.einsum("pq,qoj->poj",wfb,previous_phi,optimize=True)
        fbcc=np.einsum("poi,poj->oij",current_phi,mixed_cur,optimize=True)
        fbcp=np.einsum("poi,poj->oij",current_phi,mixed_prev,optimize=True)
        fbpc=np.einsum("poi,poj->oij",previous_phi,mixed_cur,optimize=True)
        fbpp=np.einsum("poi,poj->oij",previous_phi,mixed_prev,optimize=True)
        cc=np.zeros((len(cur),8,8));cp=cc.copy();pp=cc.copy()
        cc[:,:4,:4]=ffcc;cc[:,4:,4:]=bbcc;cc[:,:4,4:]=fbcc;cc[:,4:,:4]=fbcc.swapaxes(-1,-2)
        cp[:,:4,:4]=ffcp;cp[:,4:,4:]=bbcp;cp[:,:4,4:]=fbcp;cp[:,4:,:4]=fbpc.swapaxes(-1,-2)
        pp[:,:4,:4]=ffpp;pp[:,4:,4:]=bbpp;pp[:,:4,4:]=fbpp;pp[:,4:,:4]=fbpp.swapaxes(-1,-2)
        cc/=rho[:,None,None]**2
        cp*=-alpha[:,None,None]/rho[:,None,None]**2
        pp*=alpha[:,None,None]**2/rho[:,None,None]**2
        linear_current=np.zeros((len(cur),8));linear_previous=linear_current.copy()
        residual=local["private_residual_white"][:,:,positions]
        for source,selector in [(0,select_f),(1,select_b)]:
            weighted=np.einsum("np,n,pno->po",q,mb[:,source],residual,optimize=True)
            weighted*=a[:,source,None]*inv[:,None]
            reduced=selector@weighted
            hc=np.einsum("po,poj->oj",reduced,current_phi,optimize=True)/rho[:,None]
            hp=-alpha[:,None]*np.einsum("po,poj->oj",reduced,previous_phi,optimize=True)/rho[:,None]
            linear_current[:,4*source:4*source+4]=hc
            linear_previous[:,4*source:4*source+4]=hp
        for j in range(len(cur)):
            if j==0:
                nodes=(int(cur[j]),);precision=cc[j];linear=linear_current[j]
            else:
                nodes=(int(cur[j]),int(prev[j]))
                precision=np.block([[cc[j],cp[j]],[cp[j].T,pp[j]]])
                linear=np.r_[linear_current[j],linear_previous[j]]
            if nodes not in blocks:blocks[nodes]=[np.zeros_like(precision),np.zeros_like(linear)]
            blocks[nodes][0]+=precision;blocks[nodes][1]+=linear
    return blocks


SPATIAL_GRAPH_GENERATION="spatial_co_rotating_ou_family_A_v4"


def initialize_spatial_shared_envelope(times,parameters):
    """Data-independent OU prior, built directly in innovation coordinates."""
    from scipy.linalg import solve_triangular
    prior=spatial_envelope_prior_factors(times,parameters);n=len(prior)
    root=solve_triangular(prior,np.eye(n),lower=True)
    logdet=2.*np.sum(np.log(abs(np.diag(prior))))
    return {"time":np.asarray(times),"mean":np.zeros((len(times),8)),
        "covariance_root":root,"covariance":root@root.T,"logdet_precision":float(logdet),
        "entropy":float(.5*(n*(1.+np.log(2.*np.pi))-logdet)),"kl_to_prior":0.}


def spatial_shared_kl(shared,parameters):
    from scipy.sparse import csr_matrix
    prior=spatial_envelope_prior_factors(shared["time"],parameters)
    mean=np.asarray(shared["mean"]).reshape(-1);root=shared["covariance_root"]
    mapped=csr_matrix(prior)@root;residual=prior@mean
    logdet_prior=2.*np.sum(np.log(abs(np.diag(prior))))
    return float(.5*(residual@residual+np.sum(mapped*mapped)-len(mean)+
                     shared["logdet_precision"]-logdet_prior))


def spatial_loading_kl(mean,covariance,prior_mean):
    mean=np.asarray(mean);covariance=np.asarray(covariance);m=np.asarray(prior_mean)
    v=1.-m*m;delta=mean-m[None]
    return .5*(np.sum(np.diagonal(covariance,axis1=-2,axis2=-1)/v[None]+delta*delta/v[None],axis=1)-
                 2.+np.sum(np.log(v))-np.linalg.slogdet(covariance)[1])


def prepare_spatial_source_groups(data,parameters,rows,*,reference=None,qualified=None,
        fg_rows=(),fg_values=(),bg_reference=None,bg_qualified=None,bg_rows=(),bg_values=()):
    """Bind original observations/reference masks without manufacturing peers."""
    rows=np.asarray(rows,int);n=len(data["trace_id"]);time=np.asarray(data["time"])
    fref=np.full(n,np.nan) if reference is None else np.asarray(reference,float)
    bref=np.full(n,np.nan) if bg_reference is None else np.asarray(bg_reference,float)
    fq=np.zeros(n,bool) if qualified is None else np.asarray(qualified,bool)
    bq=np.zeros(n,bool) if bg_qualified is None else np.asarray(bg_qualified,bool)
    maps=[{int(i):np.asarray(v,float) for i,v in zip(fg_rows,fg_values)},
          {int(i):np.asarray(v,float) for i,v in zip(bg_rows,bg_values)}]
    assert set(maps[0]).issubset(set(rows)) and set(maps[1]).issubset(set(rows))
    scale=float(parameters["signal_scale"]);layouts={};runs={}
    for row in rows:
        raw=[data["signal"][row],maps[0].get(int(row)),maps[1].get(int(row))]
        masks=[np.asarray(data["mask"][row],bool)]+[
            np.zeros(len(time),bool) if value is None else np.isfinite(value) for value in raw[1:]]
        lk=(tuple(mask.tobytes() for mask in masks),float(data["tau_selected"][row]))
        if lk not in layouts:layouts[lk]=source_state_layout(time,masks,lk[-1])
        layout=layouts[lk]
        values=np.asarray([raw[layout["views"][v]][i] for i,v in zip(layout["observed"],layout["obs_view"])])/scale
        fp=float(fref[row]) if fq[row] and np.isfinite(fref[row]) else None
        bp=float(bref[row]) if bq[row] and np.isfinite(bref[row]) else None
        states=paired_source_period_states(data["period"],foreground_reference=int(row) in maps[0],
            background_reference=int(row) in maps[1],foreground_period=fp,background_period=bp)
        key=(lk,states["foreground_index"].tobytes(),states["background_index"].tobytes(),states["activity"].tobytes())
        run=int(data["run_index"][row]);entry=runs.setdefault(run,{"records":[],"support":np.zeros(len(time),bool)})
        entry["support"]|=np.logical_or.reduce(masks)
        entry["records"].append({"row":int(row),"values":values,"states":states,"layout":layout,
                                 "layout_key":lk,"geometry_key":key,"has_point":fp is not None or bp is not None})
    output=[]
    for run,entry in runs.items():
        records=entry["records"];buckets={}
        for record in records:buckets.setdefault(record["geometry_key"],[]).append(record)
        group_rows=np.asarray(sorted(record["row"] for record in records),int);batches=[]
        for key,records in buckets.items():
            first=records[0];selected=np.asarray([record["row"] for record in records])
            batches.append({"record_index":selected,"group_position":np.searchsorted(group_rows,selected),
                "values":np.stack([record["values"] for record in records]),"states":first["states"],
                "point_log_likelihood":np.stack([record["states"]["point_log_likelihood"] for record in records]),
                "has_point":np.asarray([record["has_point"] for record in records],bool),
                "layout":first["layout"],"layout_key":first["layout_key"],"geometry_key":key})
        output.append({"run":run,"record_index":group_rows,"time":np.unique(np.r_[0.,time[entry["support"]]]),
                       "batches":batches,"n_record":len(group_rows)})
    return output


def _spatial_active_batches(group,point_only):
    output=[]
    for batch in group["batches"]:
        selected=batch["has_point"] if point_only else np.ones(len(batch["record_index"]),bool)
        if not selected.any():continue
        current=dict(batch)
        for key in ["record_index","group_position","values","point_log_likelihood","has_point"]:
            current[key]=batch[key][selected]
        output.append(current)
    return output


def _spatial_local_prior(batch,prior,mu_f,mu_b):
    state=batch["states"];f=state["foreground_index"];b=state["background_index"]
    ef=(prior["kernel_f"]@mu_f)[np.maximum(f,0)]
    eb=(prior["kernel_b"]@mu_b)[np.maximum(b,0)]
    score=prior["log_regime"][:,None]+prior["log_activity"][state["activity"]][None]
    score=score+np.where(f>=0,ef,0.)[None]+np.where(b>=0,eb,0.)[None]
    return score[None]+batch["point_log_likelihood"][:,None]


def _spatial_mu_posteriors(batches,probabilities,prior,p):
    cf=np.zeros(p);cb=np.zeros(p)
    for batch,local in zip(batches,probabilities):
        weight=local.sum(axis=(0,1));state=batch["states"]
        f=state["foreground_index"];b=state["background_index"]
        cf+=np.bincount(f[f>=0],weights=weight[f>=0],minlength=p)
        cb+=np.bincount(b[b>=0],weights=weight[b>=0],minlength=p)
    return (_probability(prior["log_mu_f"]+cf@prior["kernel_f"]),
            _probability(prior["log_mu_b"]+cb@prior["kernel_b"]))


def infer_spatial_source_group(group,parameters,period,*,point_only=False,maxiter=8,tolerance=1e-6,
                               initial_state=None,cache_bank=None,progress=False):
    """Structured family-A CAVI with same-source views and own carriers."""
    period=np.asarray(period,float);prior=_paired_period_priors(parameters,period)
    nc=len(parameters["foreground_coherence"]);nr=len(parameters["regime_probability"]);p=len(period)
    m=np.asarray(parameters.get("spatial_loading_prior_mean",np.full(2,1./np.sqrt(2))),float)
    initial_cov=np.diag(1.-m*m);batches=_spatial_active_batches(group,point_only)
    if not batches:return None
    bank={} if cache_bank is None else cache_bank
    active_position=np.concatenate([batch["group_position"] for batch in batches])
    active_position=np.unique(active_position)
    branches=[];branch_bounds=[];started=_time.perf_counter()
    for c in range(nc):
        warm=None if initial_state is None else initial_state["branches"][c]
        shared=initialize_spatial_shared_envelope(group["time"],parameters) if warm is None else warm["shared"]
        bmean=np.broadcast_to(m,(group["n_record"],2)).copy() if warm is None else np.asarray(warm["loading_mean"]).copy()
        bcov=np.broadcast_to(initial_cov,(group["n_record"],2,2)).copy() if warm is None else np.asarray(warm["loading_covariance"]).copy()
        mu_f=np.exp(prior["log_mu_f"]) if warm is None else np.asarray(warm["foreground_mu_posterior"]).copy()
        mu_b=np.exp(prior["log_mu_b"]) if warm is None else np.asarray(warm["background_mu_posterior"]).copy()
        prepared=[]
        for batch in batches:
            key=(c,batch["geometry_key"])
            if key not in bank:bank[key]=build_spatial_private_cache(batch["layout"],parameters,batch["states"],c)
            cache=bank[key]
            prepared.append((cache,evaluate_spatial_private(cache,batch["values"])))
        history=[];latest=None;probabilities=None
        for iteration in range(int(maxiter)):
            carriers=spatial_shared_carrier_bank(parameters,shared);grid_cache={};latest=[];probabilities=[]
            for batch,(cache,base) in zip(batches,prepared):
                lk=batch["layout_key"]
                if lk not in grid_cache:grid_cache[lk]=spatial_shared_grid_statistics(cache,carriers)
                pos=batch["group_position"]
                local=evaluate_spatial_local_given_shared(cache,batch["values"],bmean[pos],bcov[pos],
                    carriers,base_evaluation=base,grid_statistics=grid_cache[lk])
                log_prior=_spatial_local_prior(batch,prior,mu_f,mu_b)
                probability=_probability(local["log_score"].T.reshape(len(pos),nr,-1)+log_prior,axis=(1,2))
                probabilities.append(probability);latest.append(local)
            mu_f,mu_b=_spatial_mu_posteriors(batches,probabilities,prior,p)
            bound=0.
            for batch,local,probability in zip(batches,latest,probabilities):
                scores=local["log_score"].T.reshape(probability.shape)
                logprior=_spatial_local_prior(batch,prior,mu_f,mu_b)
                bound+=float(np.sum(probability*(scores+logprior-np.log(np.maximum(probability,np.finfo(float).tiny)))))
            bound+=float(mu_f@(prior["log_mu_f"]-np.log(np.maximum(mu_f,np.finfo(float).tiny))))
            bound+=float(mu_b@(prior["log_mu_b"]-np.log(np.maximum(mu_b,np.finfo(float).tiny))))
            bound-=spatial_shared_kl(shared,parameters)
            bound-=float(spatial_loading_kl(bmean[active_position],bcov[active_position],m).sum())
            history.append(bound)
            if progress:print("SPATIAL_CAVI",json.dumps({"run":group["run"],"coherence":c,"iteration":iteration,
                "bound":bound,"active_No":len(active_position)}),flush=True)
            converged=len(history)>1 and abs(history[-1]-history[-2])<=tolerance*(1.+abs(history[-2]))
            if converged or iteration+1==int(maxiter):break
            # q(private|T,r,e,c) stays at the recorded local Gaussian while
            # loading and U update. Its next coordinate update is the next scan.
            for batch,(cache,_),local,probability in zip(batches,prepared,latest,probabilities):
                pp,hh=spatial_loading_information_from_local(cache,probability,local)
                pos=batch["group_position"]
                for j,location in enumerate(pos):
                    fitted=solve_spatial_loading_information(m,pp[j],hh[j])
                    bmean[location]=fitted["mean"];bcov[location]=fitted["covariance"]
            blocks={}
            for batch,(cache,_),local,probability in zip(batches,prepared,latest,probabilities):
                pos=batch["group_position"]
                accumulate_spatial_shared_from_local(blocks,cache,group["time"],probability,
                    bmean[pos],bcov[pos],local,phi=carriers["phi"])
            shared=solve_spatial_shared_envelope(group["time"],parameters,blocks)
        # The final private Gaussian is fully specified by alpha and its fixed
        # covariance cache. CAVI-only RHS/base arrays are released before the
        # next run, retaining every original period and every observation.
        for local in latest:
            for field in ["base_evaluation","mean_shared_raw","private_residual_white",
                          "shared_mean_channels_white","loading_information","noise_at_observation","grid_statistics"]:
                local.pop(field,None)
        branch={"shared":shared,"loading_mean":bmean,"loading_covariance":bcov,
            "foreground_mu_posterior":mu_f,"background_mu_posterior":mu_b,
            "local_posterior":probabilities,"local_gaussian":latest,"batches":batches,
            "private_caches":[entry[0] for entry in prepared],"elbo_history":np.asarray(history)}
        branches.append(branch);branch_bounds.append(history[-1])
    coherence=_probability(prior["log_coherence"]+np.asarray(branch_bounds))
    total=float(logsumexp(prior["log_coherence"]+np.asarray(branch_bounds)))
    predictions=[]
    for j,batch in enumerate(batches):
        n=len(batch["record_index"]);fp=np.zeros((n,p));bp=np.zeros((n,p))
        activity=np.zeros((n,4));regimes=np.zeros((n,nr))
        state=batch["states"];f=state["foreground_index"];b=state["background_index"]
        for c,branch in enumerate(branches):
            local=branch["local_posterior"][j];weight=local.sum(axis=1)
            fore=weight[:,f>=0]@np.eye(p)[f[f>=0]]
            back=weight[:,b>=0]@np.eye(p)[b[b>=0]]
            fore+=weight[:,f<0].sum(axis=1)[:,None]*(np.exp(prior["kernel_f"])@branch["foreground_mu_posterior"])[None]
            back+=weight[:,b<0].sum(axis=1)[:,None]*(np.exp(prior["kernel_b"])@branch["background_mu_posterior"])[None]
            fp+=coherence[c]*fore;bp+=coherence[c]*back
            activity+=coherence[c]*(weight@np.eye(4)[state["activity"]])
            regimes+=coherence[c]*local.sum(axis=2)
        predictions.append({"record_index":batch["record_index"],"posterior":fp,"background_period_posterior":bp,
            "activity_posterior":activity,"foreground_null_probability":activity[:,0]+activity[:,2],
            "background_null_probability":activity[:,0]+activity[:,1],"regime_posterior":regimes})
    return {"branches":branches,"coherence_posterior":coherence,"elbo":total,"predictions":predictions,
            "elapsed_s":_time.perf_counter()-started,"group":group,"point_only":bool(point_only)}


def spatial_group_warm_state(result):
    """Only variational fields needed by the next first-coordinate update."""
    return {"coherence_posterior":np.asarray(result["coherence_posterior"]).copy(),
        "branches":[{"shared":branch["shared"],"loading_mean":branch["loading_mean"].copy(),
            "loading_covariance":branch["loading_covariance"].copy(),
            "foreground_mu_posterior":branch["foreground_mu_posterior"].copy(),
            "background_mu_posterior":branch["background_mu_posterior"].copy()}
             for branch in result["branches"]]}


@njit(cache=True)
def _spatial_private_covariance_path(times,obs_time,obs_view,periods,damping,
        stationary,initial,loading,noise,tau,gain,innovation_variance,precision_trend,beta_covariance):
    """Information smoother from cached gains; no inverse of predicted P."""
    nt=len(times);nv=len(tau);d=8+nv
    filtered=np.empty((nt,d,d));predicted=np.empty_like(filtered)
    transition=np.zeros_like(filtered);update=np.empty_like(filtered)
    p=np.diag(np.concatenate((initial,np.ones(nv))));pos=0
    for k in range(nt):
        f=np.eye(d)
        if k>0:
            delta=times[k]-times[k-1];ff,qq=_ssm_transition(delta,periods,damping,stationary)
            f[:8,:8]=ff;q=np.zeros(d);q[:8]=qq
            for v in range(nv):
                a=0. if tau[v]<=0. else np.exp(-delta/tau[v])
                f[8+v,8+v]=a;q[8+v]=1.-a*a
            p=f@p@f.T+np.diag(q);p=.5*(p+p.T)
        transition[k]=f;predicted[k]=p;amap=np.eye(d)
        while pos<len(obs_time) and obs_time[pos]==k:
            h=_spatial_observation_row(loading,noise,obs_view[pos],d)
            projection=np.eye(d)-np.outer(gain[pos],h)
            p=projection@p@projection.T;p=.5*(p+p.T)
            amap=projection@amap;pos+=1
        filtered[k]=p;update[k]=amap
    response=_spatial_private_prior_response(times,obs_time,obs_view,precision_trend.T,
        periods,damping,stationary,initial,loading,noise,tau)
    covariance=np.empty_like(filtered);lag=np.zeros_like(filtered)
    information=np.empty_like(filtered);future=np.zeros((d,d));pos=len(obs_time)-1
    for k in range(nt-1,-1,-1):
        cp=filtered[k]-filtered[k]@future@filtered[k]
        covariance[k]=.5*(cp+cp.T)+response[k]@beta_covariance@response[k].T
        current=future.copy()
        while pos>=0 and obs_time[pos]==k:
            h=_spatial_observation_row(loading,noise,obs_view[pos],d)
            projection=np.eye(d)-np.outer(gain[pos],h)
            current=np.outer(h,h)/innovation_variance[pos]+projection.T@current@projection
            current=.5*(current+current.T);pos-=1
        information[k]=current
        if k>0:future=transition[k].T@current@transition[k]
    for k in range(1,nt):
        lag[k]=(np.eye(d)-predicted[k]@information[k])@transition[k]@filtered[k-1]
        lag[k]+=response[k]@beta_covariance@response[k-1].T
    return covariance,lag,filtered,predicted,transition,update,information,response


def spatial_private_covariance(cache,path):
    path=int(path);r=path//cache["n_state"];s=path%cache["n_state"]
    e=int(cache["states"]["activity"][s]);l=cache["layout"]
    return _spatial_private_covariance_path(l["union_time"],l["obs_time"],l["obs_view"],
        cache["period_pair"][s],cache["damping"],cache["stationary"],cache["initial"],
        cache["loading"][r,e],cache["noise"][r],l["tau"],cache["gain"][path],
        cache["innovation_variance"][path],cache["precision_trend"][path],
        cache["inverse_trend_gram"][path])


def spatial_shared_point_moments(cache,carriers):
    l=cache["layout"];p=len(cache["period"]);o=l["n_observed"]
    mean=np.zeros((2,p,o));ff=np.zeros((p,o));bb=ff.copy();fb=np.zeros((p,p,o))
    for view in _spatial_shared_view_moments(l,carriers):
        pos=view["position"];means=view["mean"];root=view["root"]
        mean[:,:,pos]=means
        ff[:,pos]=np.einsum("pod,pod->po",root[0],root[0],optimize=True)
        bb[:,pos]=np.einsum("pod,pod->po",root[1],root[1],optimize=True)
        fb[:,:,pos]=np.einsum("pod,qod->pqo",root[0],root[1],optimize=True)
    return mean,ff,bb,fb


@njit(cache=True)
def _spatial_private_em_path_reduce(path,times,obs_time,obs_view,views,period_pair,fi,bi,activity,damping,stationary,initial,loading,shared_loading,noise,tau,gain,innovation_variance,precision_trend,beta_covariance,alpha,weights,bmean,bcov,carrier_mean,carrier_ff,carrier_bb,carrier_fb,dt_index,n_dt,ini,tr,obs):
    ns=len(activity);n=alpha.shape[1];nv=len(tau);d=8+nv;nt=len(times)
    w=weights[path];mass=np.sum(w)
    if mass==0.:return
    r=path//ns;s=path%ns;e=activity[s]
    load=loading[r,e];per=period_pair[s];fidx=max(0,fi[s]);bidx=max(0,bi[s])
    cov,lag,pf,pp,ff,amap,info,response=_spatial_private_covariance_path(
        times,obs_time,obs_view,per,damping,stationary,initial,load,noise[r],tau,
        gain[path],innovation_variance[path],precision_trend[path],beta_covariance[path])
    mean=_spatial_private_prior_response(times,obs_time,obs_view,alpha[path],
        per,damping,stationary,initial,load,noise[r],tau)
    for block in range(4):
        a=2*block;trace=cov[0,a,a]+cov[0,a+1,a+1]
        ini[block,0]+=mass
        ini[block,1]+=mass*trace
        for i in range(n):ini[block,1]+=w[i]*(mean[0,a,i]**2+mean[0,a+1,i]**2)
    for k in range(1,nt):
        delta=times[k]-times[k-1];f=ff[k];_,qsrc=_ssm_transition(delta,per,damping,stationary)
        q=np.zeros(d);q[:8]=qsrc
        for v in range(nv):q[8+v]=1.-ff[k,8+v,8+v]**2
        dr=response[k]-f@response[k-1]
        # Innovation covariance Q-Q*N*Q stays stable for tiny process Q.
        ecov=np.diag(q)-(q[:,None]*info[k])*q[None,:]+dr@beta_covariance[path]@dr.T
        cross=-(q[:,None]*info[k])@f@pf[k-1]+dr@beta_covariance[path]@response[k-1].T
        emean=mean[k]-f@mean[k-1]
        for block in range(4):
            a=2*block;dt=dt_index[k-1];target=tr[block,dt]
            angle=2.*np.pi*(1+block%2)*delta/per[block//2]
            co=np.cos(angle);si=np.sin(angle)
            target[0]+=mass
            target[1]+=mass*(ecov[a,a]+ecov[a+1,a+1])
            target[2]+=mass*(co*(cross[a,a]+cross[a+1,a+1])+si*(cross[a,a+1]-cross[a+1,a]))
            target[3]+=mass*(cov[k-1,a,a]+cov[k-1,a+1,a+1])
            for i in range(n):
                target[1]+=w[i]*(emean[a,i]**2+emean[a+1,i]**2)
                target[2]+=w[i]*(co*(emean[a,i]*mean[k-1,a,i]+emean[a+1,i]*mean[k-1,a+1,i])+
                    si*(emean[a,i]*mean[k-1,a+1,i]-emean[a+1,i]*mean[k-1,a,i]))
                target[3]+=w[i]*(mean[k-1,a,i]**2+mean[k-1,a+1,i]**2)
    previous=np.full(nv,-1,np.int64)
    for pos in range(len(obs_time)):
        v=obs_view[pos];k=obs_time[pos];old=previous[v];aou=0.;rho=1.
        if old>=0 and tau[v]>0.:
            delta=times[k]-times[old];aou=np.exp(-delta/tau[v]);rho=np.sqrt(-np.expm1(-2.*delta/tau[v]))
        if aou>0.:
            if old==k-1:crosscov=lag[k]
            else:
                filt_cross=pf[old].copy()
                for j in range(old+1,k+1):
                    filt_cross=ff[j]@filt_cross
                    if j<k:filt_cross=amap[j]@filt_cross
                crosscov=(np.eye(d)-pp[k]@info[k])@filt_cross
                crosscov+=response[k]@beta_covariance[path]@response[old].T
            dcov=(cov[k]+aou*aou*cov[old]-aou*(crosscov+crosscov.T))/(rho*rho)
        else:dcov=cov[k]
        mf=carrier_mean[0,fidx,pos];mb=carrier_mean[1,bidx,pos]
        cf=carrier_ff[fidx,pos];cb=carrier_bb[bidx,pos];cfb=carrier_fb[fidx,bidx,pos]
        old_shared=shared_loading[r,e,v]
        sigma=noise[r,v];root_sigma=np.sqrt(sigma)
        for i in range(n):
            wi=w[i]
            if wi==0.:continue
            dm=mean[k,:,i].copy()
            if old>=0:dm=(dm-aou*mean[old,:,i])/rho
            z=np.empty(4);z[0]=dm[0]+dm[2];z[1]=dm[4]+dm[6]
            z[2]=bmean[i,0]*mf;z[3]=bmean[i,1]*mb
            e00=(bcov[i,0,0]+bmean[i,0]**2)*cf+bcov[i,0,0]*mf*mf
            e11=(bcov[i,1,1]+bmean[i,1]**2)*cb+bcov[i,1,1]*mb*mb
            e01=(bcov[i,0,1]+bmean[i,0]*bmean[i,1])*cfb+bcov[i,0,1]*mf*mb
            zz=np.outer(z,z)
            zz[0,0]+=dcov[0,0]+dcov[0,2]+dcov[2,0]+dcov[2,2]
            zz[1,1]+=dcov[4,4]+dcov[4,6]+dcov[6,4]+dcov[6,6]
            crosspriv=dcov[0,4]+dcov[0,6]+dcov[2,4]+dcov[2,6]
            zz[0,1]+=crosspriv;zz[1,0]+=crosspriv
            zz[2,2]+=e00;zz[3,3]+=e11;zz[2,3]+=e01;zz[3,2]+=e01
            ew=root_sigma*dm[8+v]
            ez=ew*z
            ez[0]+=root_sigma*(dcov[8+v,0]+dcov[8+v,2])
            ez[1]+=root_sigma*(dcov[8+v,4]+dcov[8+v,6])
            ez[2]-=old_shared[0]*e00+old_shared[1]*e01
            ez[3]-=old_shared[0]*e01+old_shared[1]*e11
            extra=old_shared[0]**2*e00+2.*old_shared[0]*old_shared[1]*e01+old_shared[1]**2*e11
            target=obs[r,e,views[v]]
            target[0]+=wi;target[1]+=wi*(ew*ew+sigma*dcov[8+v,8+v]+extra)
            for j in range(4):target[2+j]+=wi*ez[j]
            index=6
            for j in range(4):
                for h in range(j,4):target[index]+=wi*zz[j,h];index+=1
        previous[v]=k

@njit(cache=True,parallel=True)
def _spatial_private_em_reduction(times,obs_time,obs_view,views,period_pair,fi,bi,activity,damping,stationary,initial,loading,shared_loading,noise,tau,gain,innovation_variance,precision_trend,beta_covariance,alpha,weights,bmean,bcov,carrier_mean,carrier_ff,carrier_bb,carrier_fb,dt_index,n_dt):
    threads=get_num_threads();nr=loading.shape[0]
    ini=np.zeros((threads,4,2));tr=np.zeros((threads,4,n_dt,4));obs=np.zeros((threads,nr,4,3,16))
    for path in prange(len(gain)):
        thread=get_thread_id()
        _spatial_private_em_path_reduce(path,times,obs_time,obs_view,views,period_pair,fi,bi,activity,damping,stationary,initial,loading,shared_loading,noise,tau,gain,innovation_variance,precision_trend,beta_covariance,alpha,weights,bmean,bcov,carrier_mean,carrier_ff,carrier_bb,carrier_fb,dt_index,n_dt,ini[thread],tr[thread],obs[thread])
    return ini.sum(axis=0),tr.sum(axis=0),obs.sum(axis=0)


def spatial_observation_base_loading(parameters):
    nc=len(parameters["foreground_coherence"]);nr=len(parameters["regime_probability"])
    output=np.empty((nc,nr,4,3,4));views=np.arange(3)
    for c in range(nc):
        k=np.asarray([parameters["foreground_coherence"][c],parameters["background_shared_fraction"]])
        for r in range(nr):
            for e in range(4):
                a=_source_state_components(parameters,r,e,c,views)[4]
                output[c,r,e]=np.concatenate([a*np.sqrt(1.-k)[None],a*np.sqrt(k)[None]],axis=1)
    return output


def spatial_source_graph_em_statistics(results,parameters):
    """The end-E sufficient statistics, weighted by q(c), preserving all No."""
    dt=np.unique(np.concatenate([np.diff(result["group"]["time"]) for result in results]))
    nr=len(parameters["regime_probability"]);nc=len(parameters["foreground_coherence"])
    output={"initial":np.zeros((4,2)),"transition":np.zeros((4,len(dt),4)),
        "observation":np.zeros((nc,nr,4,3,16)),"regime_count":np.zeros(nr),
        "activity_count":np.zeros(4),"coherence_count":np.zeros(nc),
        "loading_prior":np.zeros((2,3)),"delta_time":dt,
        "observation_base_loading":spatial_observation_base_loading(parameters)}
    damping=np.r_[parameters["foreground_damping"],parameters["background_damping"]]
    output["transition_base_decay"]=np.exp(-damping[:,None]*dt[None])
    for result in results:
        cp=result["coherence_posterior"];output["coherence_count"]+=cp
        for c,branch in enumerate(result["branches"]):
            if cp[c]==0.:continue
            shared=branch["shared"];m=shared["mean"];root=shared["covariance_root"].reshape(len(m),8,-1)
            for block in range(4):
                a=2*block;mu=m[:,a:a+2];rr=root[:,a:a+2]
                output["initial"][block]+=cp[c]*np.asarray([1.,np.sum(rr[0]**2)+mu[0]@mu[0]])
                decay=np.exp(-damping[block]*np.diff(shared["time"]))
                dm=mu[1:]-decay[:,None]*mu[:-1];dr=rr[1:]-decay[:,None,None]*rr[:-1]
                moments=np.column_stack([np.ones(len(decay)),np.sum(dr*dr,axis=(1,2))+np.sum(dm*dm,axis=1),
                    np.sum(dr*rr[:-1],axis=(1,2))+np.sum(dm*mu[:-1],axis=1),
                    np.sum(rr[:-1]**2,axis=(1,2))+np.sum(mu[:-1]**2,axis=1)])
                np.add.at(output["transition"][block],np.searchsorted(dt,np.diff(shared["time"])),cp[c]*moments)
            carriers=spatial_shared_carrier_bank(parameters,shared);points={}
            active=np.unique(np.concatenate([batch["group_position"] for batch in branch["batches"]]))
            bm=branch["loading_mean"][active];bc=branch["loading_covariance"][active]
            output["loading_prior"][:,0]+=cp[c]*len(active)
            output["loading_prior"][:,1]+=cp[c]*bm.sum(axis=0)
            output["loading_prior"][:,2]+=cp[c]*(np.diagonal(bc,axis1=-2,axis2=-1)+bm*bm).sum(axis=0)
            for batch,cache,local,q in zip(branch["batches"],branch["private_caches"],
                    branch["local_gaussian"],branch["local_posterior"]):
                key=batch["layout_key"]
                if key not in points:points[key]=spatial_shared_point_moments(cache,carriers)
                cm,cf,cb,cfb=points[key];layout=cache["layout"];states=cache["states"]
                delta=np.diff(layout["union_time"]);di=np.searchsorted(dt,delta)
                assert np.allclose(dt[di],delta,rtol=0.,atol=1e-12)
                pos=batch["group_position"];weights=cp[c]*q.reshape(len(pos),-1).T
                ini,tr,obs=_spatial_private_em_reduction(layout["union_time"],layout["obs_time"],
                    layout["obs_view"],layout["views"],cache["period_pair"],states["foreground_index"],
                    states["background_index"],states["activity"],cache["damping"],cache["stationary"],
                    cache["initial"],cache["loading"],cache["base_loading"]*np.sqrt(cache["kappa"])[None,None,None],
                    cache["noise"],layout["tau"],cache["gain"],cache["innovation_variance"],
                    cache["precision_trend"],cache["inverse_trend_gram"],local["residual_precision"],
                    np.ascontiguousarray(weights),branch["loading_mean"][pos],branch["loading_covariance"][pos],
                    cm,cf,cb,cfb,di,len(dt))
                output["initial"]+=ini;output["transition"]+=tr;output["observation"][c]+=obs
                output["regime_count"]+=cp[c]*q.sum(axis=(0,2))
                output["activity_count"]+=cp[c]*q.sum(axis=(0,1))@np.eye(4)[states["activity"]]
    return output


def spatial_source_graph_em_mstep(statistics,parameters,*,maxiter=50):
    """29 continuous parameters: centered complete-data variational M objective."""
    import torch
    dtype=torch.float64;r=len(parameters["regime_probability"]);eps=np.finfo(float).eps
    def logit(value):
        value=float(np.clip(value,eps,1.-eps));return np.log(value)-np.log1p(-value)
    means=np.asarray(parameters.get("spatial_loading_prior_mean",np.full(2,1./np.sqrt(2))))
    initial=np.r_[np.log(np.asarray(parameters["regime_variance"])).reshape(-1),
        np.log([parameters["reference_foreground_scale"],parameters["reference_background_scale"]]),
        np.log([parameters["reference_foreground_noise_variance"],parameters["reference_background_noise_variance"]]),
        logit(parameters["foreground_h2"]),logit(parameters["background_h2"]),
        logit(parameters["foreground_coherence"][1]),logit(parameters["background_shared_fraction"]),
        [logit(value) for value in means],
        np.log([parameters["foreground_damping"][0],parameters["background_damping"][0]]),
        np.log([np.sum(parameters["foreground_process_variance"]),np.sum(parameters["background_process_variance"])])]
    obs=torch.as_tensor(statistics["observation"],dtype=dtype)
    base=torch.as_tensor(statistics["observation_base_loading"],dtype=dtype)
    ini=torch.as_tensor(statistics["initial"],dtype=dtype)
    trans=torch.as_tensor(statistics["transition"],dtype=dtype)
    old_decay=torch.as_tensor(statistics["transition_base_decay"],dtype=dtype)
    dt=torch.as_tensor(statistics["delta_time"],dtype=dtype)
    bs=torch.as_tensor(statistics["loading_prior"],dtype=dtype)
    upper=np.triu_indices(4);zz=np.zeros((*statistics["observation"].shape[:-1],4,4))
    zz[...,upper[0],upper[1]]=statistics["observation"][...,6:]
    zz[...,upper[1],upper[0]]=statistics["observation"][...,6:]
    zz=torch.as_tensor(zz,dtype=dtype)
    active=torch.as_tensor([[0.,0.],[1.,0.],[0.,1.],[1.,1.]],dtype=dtype)
    zero=torch.zeros((),dtype=dtype)
    def objective(array):
        theta=torch.tensor(array,dtype=dtype,requires_grad=True)
        variance=torch.exp(theta[:3*r]).reshape(r,3);alpha=torch.exp(theta[3*r:3*r+2])
        rn=torch.exp(theta[3*r+2:3*r+4])
        hf,hb,kf,kb=torch.sigmoid(theta[3*r+4:3*r+8]).unbind()
        m=torch.sigmoid(theta[3*r+8:3*r+10])
        gamma=torch.exp(theta[3*r+10:3*r+12]);power=torch.exp(theta[3*r+12:3*r+14])
        no=torch.sqrt(variance[:,:2])[:,None]*active[None]
        f=torch.stack([alpha[0],zero]);b=torch.stack([zero,alpha[1]])
        gains=torch.stack([no,f[None,None].expand(r,4,2),b[None,None].expand(r,4,2)],dim=2)
        # sqrt(0) is a fixed constant, not a differentiable zero-valued kappa.
        priv=torch.stack([torch.stack([torch.ones_like(kf),torch.sqrt(1.-kb)]),
                          torch.stack([torch.sqrt(1.-kf),torch.sqrt(1.-kb)])])
        share=torch.stack([torch.stack([zero,torch.sqrt(kb)]),torch.stack([torch.sqrt(kf),torch.sqrt(kb)])])
        loading=torch.cat([gains[None]*priv[:,None,None,None],gains[None]*share[:,None,None,None]],dim=-1)
        noise=torch.stack([variance[:,2],rn[0].expand(r),rn[1].expand(r)],dim=-1)[None,:,None]
        change=loading-base
        residual=obs[...,1]-2.*torch.sum(change*obs[...,2:6],dim=-1)
        residual+=torch.einsum("crevi,crevij,crevj->crev",change,zz,change)
        loss=.5*torch.sum(obs[...,0]*(np.log(2.*np.pi)+torch.log(noise))+residual/noise)
        shape=torch.stack([1.-hf,hf,1.-hb,hb])
        loss+=.5*torch.sum(2.*ini[:,0]*(np.log(2.*np.pi)+torch.log(shape))+ini[:,1]/shape)
        rate=gamma.repeat_interleave(2);qscale=power.repeat_interleave(2)*shape
        decay=torch.exp(-rate[:,None]*dt[None])
        q=qscale[:,None]*(-torch.expm1(-2.*rate[:,None]*dt[None]))
        change_decay=decay-old_decay
        process_residual=trans[...,1]-2.*change_decay*trans[...,2]+change_decay**2*trans[...,3]
        loss+=.5*torch.sum(2.*trans[...,0]*(np.log(2.*np.pi)+torch.log(q))+process_residual/q)
        bv=1.-m*m
        loss+=.5*torch.sum(bs[:,0]*(np.log(2.*np.pi)+torch.log(bv))+
                          (bs[:,2]-2.*m*bs[:,1]+m*m*bs[:,0])/bv)
        loss.backward()
        return float(loss.detach()),theta.grad.detach().numpy().copy()
    before,gradient=objective(initial);started=_time.perf_counter()
    limit=float(-np.log(eps))
    fitted=minimize(objective,initial,jac=True,method="L-BFGS-B",
        bounds=[(-limit,limit)]*(3*r+4)+[(-limit,limit)]*6+[(-30.,20.)]*4,
        options={"maxiter":int(maxiter),"ftol":1e-9,"maxls":30})
    x=fitted.x;shape=expit(x[3*r+4:3*r+8]);out=dict(parameters)
    out.update(regime_variance=np.exp(x[:3*r]).reshape(r,3),
        reference_foreground_scale=float(np.exp(x[3*r])),reference_background_scale=float(np.exp(x[3*r+1])),
        reference_foreground_noise_variance=float(np.exp(x[3*r+2])),
        reference_background_noise_variance=float(np.exp(x[3*r+3])),
        foreground_h2=float(shape[0]),background_h2=float(shape[1]),
        foreground_coherence=np.asarray([0.,shape[2]]),background_shared_fraction=float(shape[3]),
        spatial_loading_prior_mean=expit(x[3*r+8:3*r+10]))
    rate=np.exp(x[3*r+10:3*r+12]);power=np.exp(x[3*r+12:3*r+14])
    for source,j in [("foreground",0),("background",1)]:
        h=float(out[source+"_h2"]);out[source+"_damping"]=np.full(2,rate[j])
        out[source+"_process_variance"]=power[j]*np.asarray([1.-h,h])
    for name,count in [("regime_probability","regime_count"),("source_activity_probability","activity_count"),
                       ("foreground_coherence_probability","coherence_count")]:
        mass=np.asarray(statistics[count])+eps;out[name]=mass/mass.sum()
    out["foreground_null"]=float(out["source_activity_probability"][[0,2]].sum())
    out["shared_background_null"]=float(out["source_activity_probability"][[0,1]].sum())
    return out,{"initial_expected_nll":before,"final_expected_nll":float(fitted.fun),
        "nit":int(fitted.nit),"nfev":int(fitted.nfev),"success":bool(fitted.success),
        "message":str(fitted.message),"elapsed_s":_time.perf_counter()-started,
        "n_parameters":len(initial),"initial_gradient_max_abs":float(np.max(abs(gradient))),
        "Kalman_calls_in_M_step":0,"transition_center":"old conditional innovation; Q-Q*N*Q"}


def _save_spatial_training(path,parameters,metadata,warm,trace_id,fg_id,bg_id,maxiter):
    path=Path(path);nc=len(parameters["foreground_coherence"])
    meta=dict(metadata,warm_groups=[int(run) for run in warm],n_coherence=nc)
    payload={"schema":np.asarray("respi_spatial_source_training_checkpoint_v1"),
        "training_trace_id":np.asarray(trace_id),"foreground_wave_trace_id":np.asarray(fg_id),
        "background_wave_trace_id":np.asarray(bg_id),"optimizer_budget":np.asarray(maxiter),
        "metadata_json":np.asarray(json.dumps(meta))}
    payload.update({"graph_parameter__"+key:np.asarray(value) for key,value in parameters.items()})
    for run,state in warm.items():
        payload["warm__%d__coherence_posterior"%run]=state["coherence_posterior"]
        for c,branch in enumerate(state["branches"]):
            prefix="warm__%d__%d__"%(run,c)
            for key in ["loading_mean","loading_covariance","foreground_mu_posterior","background_mu_posterior"]:
                payload[prefix+key]=np.asarray(branch[key])
            for key in ["time","mean","covariance_root","logdet_precision","entropy"]:
                payload[prefix+"shared__"+key]=np.asarray(branch["shared"][key])
    pending=path.with_suffix(".pending.npz");np.savez_compressed(pending,**payload);pending.replace(path)


def _load_spatial_training(path,trace_id,fg_id,bg_id,maxiter):
    with np.load(path,allow_pickle=False) as z:
        assert str(z["schema"])=="respi_spatial_source_training_checkpoint_v1"
        assert np.array_equal(z["training_trace_id"],trace_id)
        assert np.array_equal(z["foreground_wave_trace_id"],fg_id)
        assert np.array_equal(z["background_wave_trace_id"],bg_id)
        assert int(z["optimizer_budget"])==int(maxiter)
        parameters={}
        for key in z.files:
            if key.startswith("graph_parameter__"):
                value=z[key];parameters[key[len("graph_parameter__"):]]=value.item() if value.ndim==0 else value.copy()
        meta=json.loads(str(z["metadata_json"]));warm={}
        for run in meta["warm_groups"]:
            state={"coherence_posterior":z["warm__%d__coherence_posterior"%run].copy(),"branches":[]}
            for c in range(meta["n_coherence"]):
                prefix="warm__%d__%d__"%(run,c)
                branch={key:z[prefix+key].copy() for key in
                    ["loading_mean","loading_covariance","foreground_mu_posterior","background_mu_posterior"]}
                branch["shared"]={}
                for key in ["time","mean","covariance_root","logdet_precision","entropy"]:
                    value=z[prefix+"shared__"+key]
                    branch["shared"][key]=value.item() if value.ndim==0 else value.copy()
                state["branches"].append(branch)
            warm[int(run)]=state
    return parameters,meta,warm


def fit_spatial_source_graph(data,*,training,reference,qualified,fg_rows,fg_values,
        bg_reference,bg_qualified,bg_rows,bg_values,initial_parameters,
        initial_reference_metadata=None,maxiter=900,progress=False,checkpoint_path=None,
        source_id=None,unit=None,bg_source_id=None,initialization_only=False):
    """AGY13 USG-Spatial-SSM: common envelopes, point warm stage, full-data VB EM."""
    training=np.asarray(training,bool);rows=np.flatnonzero(training);period=np.asarray(data["period"])
    identity=(data["trace_id"][rows],data["trace_id"][np.asarray(fg_rows,int)],
              data["trace_id"][np.asarray(bg_rows,int)])
    checkpoint=None if checkpoint_path is None else Path(checkpoint_path)
    resumed=checkpoint is not None and checkpoint.is_file()
    if resumed:
        parameters,saved,warm=_load_spatial_training(checkpoint,*identity,maxiter)
        assert parameters["source_graph_generation"]==SPATIAL_GRAPH_GENERATION
        if saved["phase"]=="trained":return parameters,saved["summary"]
        if progress:print("SPATIAL_TRAINING_RESUMED",saved["phase"],saved["next_outer"],flush=True)
    else:
        parameters={k:np.array(v,copy=True) if isinstance(v,np.ndarray) else v for k,v in initial_parameters.items()}
        parameters.update(period=period,source_graph_generation=SPATIAL_GRAPH_GENERATION,
            topology="paired_individual_sources",source_state_anchor=0.,
            regime_probability=np.full(5,.2),source_activity_probability=np.full(4,.25),
            foreground_null=.5,shared_background_null=.5,foreground_coherence=np.asarray([0.,.5]),
            foreground_coherence_probability=np.asarray([.5,.5]),background_shared_fraction=.5,
            spatial_loading_prior_mean=np.full(2,1./np.sqrt(2)))
        for key in ["regime_variance","foreground_coefficient_cholesky","background_coefficient_cholesky"]:
            parameters.pop(key,None)
        span=float(np.ptp(data["time"]))
        for source in ["foreground","background"]:
            h=float(parameters[source+"_h2"]);parameters[source+"_damping"]=np.full(2,1./span)
            parameters[source+"_process_variance"]=np.asarray([1.-h,h])
            parameters.setdefault("reference_"+source+"_scale",1.)
            parameters.setdefault("reference_"+source+"_noise_variance",1.)
        ref_path=None if checkpoint is None else checkpoint.with_name(
            checkpoint.name.replace(".training.npz","_reference.npz"))
        stage_keys=[key for name in ["foreground","background"] for key in
            [name+"_damping",name+"_process_variance",name+"_h2",
             "reference_"+name+"_scale","reference_"+name+"_noise_variance"]]
        if ref_path is not None and ref_path.is_file():
            with np.load(ref_path,allow_pickle=False) as z:
                assert str(z["schema"])=="respi_spatial_common_envelope_reference_v1"
                assert np.array_equal(z["foreground_trace_id"],identity[1])
                assert np.array_equal(z["background_trace_id"],identity[2])
                assert np.array_equal(z["time"],data["time"]) and np.array_equal(z["period"],period)
                assert float(z["signal_scale"])==float(parameters["signal_scale"])
                assert float(z["noise_tau"])==float(parameters["noise_tau"])
                for key in stage_keys:parameters[key]=z[key].item() if z[key].ndim==0 else z[key].copy()
                stage_a=json.loads(str(z["metadata_json"]))["reports"]
            if progress:print("SPATIAL_COMMON_REFERENCE_REUSED",str(ref_path),flush=True)
        else:
            parameters,stage_a=fit_source_state_reference_dynamics(data,parameters,fg_rows,fg_values,
                reference,bg_rows,bg_values,bg_reference,maxiter=min(100,int(maxiter)//9),
                source_id=source_id,unit=unit,bg_source_id=bg_source_id,shape_tied=True)
            if ref_path is not None:
                payload={key:np.asarray(parameters[key]) for key in stage_keys}
                payload.update(schema=np.asarray("respi_spatial_common_envelope_reference_v1"),
                    foreground_trace_id=identity[1],background_trace_id=identity[2],
                    time=data["time"],period=period,signal_scale=np.asarray(parameters["signal_scale"]),
                    noise_tau=np.asarray(parameters["noise_tau"]),
                    metadata_json=np.asarray(json.dumps({"reports":stage_a,"query_reference_rows":0})))
                pending=ref_path.with_suffix(".pending.npz");np.savez_compressed(pending,**payload);pending.replace(ref_path)
        stage_state={key:np.asarray(parameters[key]).tolist() for key in stage_keys}
        parameters,init=initialize_source_state_loadings(data,parameters,training=training,
            reference=reference,qualified=qualified,fg_rows=fg_rows,fg_values=fg_values,
            bg_reference=bg_reference,bg_qualified=bg_qualified,bg_rows=bg_rows,bg_values=bg_values,
            stage_a=stage_a,source_id=source_id,unit=unit,bg_source_id=bg_source_id)
        used=sum(z.get("nit",0) for z in stage_a)
        saved={"phase":"point_warm","next_outer":0,"stage_A":stage_a,"stage_A_state":stage_state,
            "reference_first_initialization":init,"history":[],"M_reports":[],"used":used}
        warm={}
        if checkpoint is not None:_save_spatial_training(checkpoint,parameters,saved,warm,*identity,maxiter)
        if progress:print("SPATIAL_REFERENCE_FIRST_INIT",json.dumps(init),flush=True)
    if initialization_only:return parameters,dict(saved,initialized_only=True)
    groups=prepare_spatial_source_groups(data,parameters,rows,reference=reference,qualified=qualified,
        fg_rows=fg_rows,fg_values=fg_values,bg_reference=bg_reference,bg_qualified=bg_qualified,
        bg_rows=bg_rows,bg_values=bg_values)
    stages=[("point_warm",True,8,30),("full_data",False,5,50)]
    start_stage=next(i for i,stage in enumerate(stages) if stage[0]==saved["phase"])
    history=list(saved["history"]);reports=list(saved["M_reports"]);used=int(saved["used"])
    from threadpoolctl import threadpool_limits
    for stage_index in range(start_stage,len(stages)):
        phase,point_only,n_em,m_limit=stages[stage_index]
        first_outer=int(saved["next_outer"]) if stage_index==start_stage else 0
        active=[group for group in groups if _spatial_active_batches(group,point_only)]
        if not active:
            if progress:print("SPATIAL_POINT_STAGE_SKIPPED","no legal point-period training rows",flush=True)
            continue
        for outer in range(first_outer,n_em+1):
            started=_time.perf_counter();bank={};results=[]
            with threadpool_limits(limits=1,user_api="blas"):
                for group in active:
                    fitted=infer_spatial_source_group(group,parameters,period,point_only=point_only,
                        maxiter=8,tolerance=1e-6,initial_state=warm.get(group["run"]),cache_bank=bank)
                    results.append(fitted)
                    if progress:print("SPATIAL_EM_GROUP",phase,outer,group["run"],
                        "ELBO",fitted["elbo"],"s",fitted["elapsed_s"],flush=True)
                elbo=float(sum(result["elbo"] for result in results))
                warm={result["group"]["run"]:spatial_group_warm_state(result) for result in results}
                item={"phase":phase,"outer":outer,"elbo":elbo,"elapsed_E_s":_time.perf_counter()-started,
                      "n_active_No":sum(sum(len(b["record_index"]) for b in r["branches"][0]["batches"]) for r in results)}
                if outer<n_em:total=spatial_source_graph_em_statistics(results,parameters)
            history.append(item)
            if progress:print("SPATIAL_EM_E",json.dumps(item),flush=True)
            if outer<n_em:
                limit=min(m_limit,int(maxiter)-used);assert limit>0
                parameters,report=spatial_source_graph_em_mstep(total,parameters,maxiter=limit)
                used+=report["nit"];reports.append(dict(report,phase=phase,outer=outer+1))
                saved.update(phase=phase,next_outer=outer+1,history=history,M_reports=reports,used=used)
                if progress:print("SPATIAL_EM_M",phase,outer+1,json.dumps(report),flush=True)
                if checkpoint is not None:_save_spatial_training(checkpoint,parameters,saved,warm,*identity,maxiter)
                del total
            elif stage_index+1<len(stages):
                saved.update(phase=stages[stage_index+1][0],next_outer=0,history=history,M_reports=reports,used=used)
                if checkpoint is not None:_save_spatial_training(checkpoint,parameters,saved,warm,*identity,maxiter)
            del results,bank
    summary={"source_graph_generation":SPATIAL_GRAPH_GENERATION,"stage_A":saved["stage_A"],
        "stage_A_state":saved["stage_A_state"],"reference_first_initialization":saved["reference_first_initialization"],
        "joint_training_elbo":history,"M_reports":reports,"total_optimizer_iterations":used,
        "training_optimizer_budget":int(maxiter),"point_warm_EM_rounds":8 if any(h["phase"]=="point_warm" for h in history) else 0,
        "full_data_EM_rounds":5,"E_CAVI_limit":8,"training_rows":len(rows),
        "foreground_wave_rows":len(fg_rows),"background_wave_rows":len(bg_rows),"reference_query_rows_used":0,
        "variational_family":"q(c)q(U|c)prod_i q(b_i|c)q(TFi,TBi,r,e|c)q(private,beta|TFi,TBi,r,e,c)",
        "source_period_ownership":"each individual TF_i/TB_i; co-rotating shared coefficient OU envelopes; no shared carrier clock",
        "source_unit":"c'P0c=1; common gamma/q per source across harmonics; E prior b^2=1",
        "M_step":"centered innovations and observation moments; no Kalman calls inside M",
        "warm_start":"exact q(U) covariance-root and full q(b) covariance; saved after each M",
        "unused_optimizer_budget":int(maxiter)-used}
    if checkpoint is not None:
        _save_spatial_training(checkpoint,parameters,{"phase":"trained","summary":summary},{},*identity,maxiter)
    return parameters,summary


def predict_spatial_source_graph_observations(data,parameters,*,maxiter=900,tolerance=1e-8,
                                               progress=False,prediction_mask=None):
    n=len(data["trace_id"]);p=len(data["period"]);g=len(data["run_names"])
    selected=np.ones(n,bool) if prediction_mask is None else np.asarray(prediction_mask,bool)
    runs=np.unique(data["run_index"][selected]);rows=np.flatnonzero(np.isin(data["run_index"],runs))
    groups=prepare_spatial_source_groups(data,parameters,rows)
    posterior=np.full((n,p),np.nan);background=posterior.copy();null=np.full(n,np.nan);bn=null.copy()
    regime=np.full((n,len(parameters["regime_probability"])),np.nan);activity=np.full((n,4),np.nan)
    coherence=np.full((g,len(parameters["foreground_coherence"])),np.nan);reports=[]
    from threadpoolctl import threadpool_limits
    bank={}
    with threadpool_limits(limits=1,user_api="blas"):
        for group in groups:
            result=infer_spatial_source_group(group,parameters,data["period"],maxiter=maxiter,
                tolerance=tolerance,cache_bank=bank)
            for pred in result["predictions"]:
                row=pred["record_index"];posterior[row]=pred["posterior"];background[row]=pred["background_period_posterior"]
                null[row]=pred["foreground_null_probability"];bn[row]=pred["background_null_probability"]
                regime[row]=pred["regime_posterior"];activity[row]=pred["activity_posterior"]
            run=group["run"];coherence[run]=result["coherence_posterior"]
            histories=[branch["elbo_history"] for branch in result["branches"]]
            report={"run":str(data["run_names"][run]),"n_record":group["n_record"],
                "iterations":max(len(x) for x in histories),"elapsed_s":result["elapsed_s"],
                "final_elbo":result["elbo"],"branch_initial_elbo":[float(x[0]) for x in histories],
                "branch_final_elbo":[float(x[-1]) for x in histories],"query_references_used":0}
            reports.append(report)
            if progress:print("SPATIAL_GRAPH_CONTEXT",json.dumps(report),flush=True)
    estimate=posterior@data["period"];mean=np.full(g,np.nan)
    for run in runs:mean[run]=np.mean(estimate[data["run_index"]==run])
    return {"posterior":posterior,"background_period_posterior":background,"estimate":estimate,
        "group_mean":mean,"deviation":estimate-mean[data["run_index"]],
        "foreground_null_probability":null,"background_null_probability":bn,"regime_posterior":regime,
        "activity_posterior":activity,"foreground_coherence_posterior":coherence,
        "trace_id":data["trace_id"],"run_names":data["run_names"],"run_index":data["run_index"],
        "graph":make_source_graph(data,"paired_individual_sources"),"context_summary":reports}



def _spatial_shared_view_moments(layout,carriers):
    """Exact per-observation carrier moments in a thin common row-root basis."""
    from scipy.linalg import qr
    phi=carriers["phi"];state_root=carriers["state_root"];periods=len(phi)
    root_cache=carriers.setdefault("node_root_cache",{})
    moment_cache=carriers.setdefault("view_moment_cache",{})
    output=[]
    for view,tau in enumerate(layout["tau"]):
        pos=np.flatnonzero(layout["obs_view"]==view)
        t=layout["time"][layout["observed"][pos]]
        at=np.searchsorted(carriers["time"],t);key=(at.tobytes(),float(tau))
        if key not in moment_cache:
            previous=np.r_[at[:1],at[:-1]];a=np.zeros(len(at));rho=np.ones(len(at))
            if tau>0. and len(at)>1:
                a[1:]=np.exp(-np.diff(t)/tau);rho[1:]=np.sqrt(-np.expm1(-2.*np.diff(t)/tau))
            means=carriers["mean"][:,:,at].copy()
            means[:,:,1:]=(means[:,:,1:]-a[None,None,1:]*means[:,:,:-1])/rho[None,None,1:]
            projected=np.empty((2,periods,len(at),16))
            for j,(now,old) in enumerate(zip(at,previous)):
                nodes=(int(now),int(old))
                if nodes not in root_cache:
                    block=np.concatenate([state_root[now],state_root[old]],axis=0)
                    # B' = Q R, so B B' = R' R. Householder QR retains tiny
                    # innovations without forming/subtracting covariance blocks.
                    triangular=qr(block.T,mode="r",check_finite=False)[0][:16]
                    root_cache[nodes]=triangular.T
                small=root_cache[nodes]
                for s in range(2):
                    current=phi[:,now]@small[4*s:4*s+4]
                    past=phi[:,old]@small[8+4*s:8+4*s+4]
                    projected[s,:,j]=(current-a[j]*past)/rho[j]
            moment_cache[key]=(means,projected)
        means,projected=moment_cache[key]
        output.append({"position":pos,"mean":means,"root":projected})
    return output


DIRECTED_SOURCE_GENERATION="directed_snr_neutral_EM_v7"


def directed_unit_source_transition(delta,period,coherence_rate,h2):
    """Stationary latent correlation; deterministic damping belongs to H(t)."""
    angle=2.*np.pi*np.asarray([1.,2.])*float(delta)/float(period)
    decay=np.exp(-float(coherence_rate)*float(delta))
    f=np.zeros((4,4))
    for j in range(2):
        c=decay*np.cos(angle[j]);s=decay*np.sin(angle[j]);k=2*j
        f[k:k+2,k:k+2]=np.asarray([[c,s],[-s,c]])
    shape=np.asarray([1.-h2,1.-h2,h2,h2],float)
    innovation=shape*(-np.expm1(-2.*float(coherence_rate)*float(delta)))
    return f,np.diag(innovation)


def directed_damped_observation(time,source_gain,damping_rate):
    """Physical envelope, separate from stationary OU correlation memory."""
    return np.asarray(source_gain,float)*np.exp(-np.asarray(time,float)*float(damping_rate))


def directed_role_posterior(base_log_score,features,coefficient):
    """One observation-conditioned source factor, normalised over joint states."""
    logits=np.asarray(base_log_score,float)+np.einsum("nsd,d->ns",features,coefficient,optimize=True)
    normalizer=logsumexp(logits,axis=1,keepdims=True)
    return {"posterior":np.exp(logits-normalizer),"log_joint":logits-normalizer,
            "log_normalizer":normalizer[:,0]}


def fit_directed_role_potential(base_log_score,features,target_log_mass,reference_weight,
        *,swap_log_mass=None,swap_weight=None,uniform_projection=None,uniform_weight=None,
        initial_coefficient=None,prior_scale=1.,maxiter=500):
    """Reference-labelled conditional role likelihood, without a second No sample.

    target_log_mass encodes original grid interpolation and known contribution
    states. Pure-BG views can additionally project inactive FG to uniform mass.
    Role-swap supervision uses a zero-margin pairwise logistic likelihood;
    coincident identical assignments then contribute a constant, not a force.
    """
    import torch
    x=np.asarray(features,float);n,s,d=x.shape
    initial=np.zeros(d) if initial_coefficient is None else np.asarray(initial_coefficient,float)
    dtype=torch.float64
    bx=torch.as_tensor(np.asarray(base_log_score,float),dtype=dtype)
    fx=torch.as_tensor(x,dtype=dtype);target=torch.as_tensor(target_log_mass,dtype=dtype)
    weight=torch.as_tensor(reference_weight,dtype=dtype)
    sw=None if swap_log_mass is None else torch.as_tensor(swap_log_mass,dtype=dtype)
    ww=None if swap_weight is None else torch.as_tensor(swap_weight,dtype=dtype)
    projection=None if uniform_projection is None else torch.as_tensor(uniform_projection,dtype=dtype)
    uw=None if uniform_weight is None else torch.as_tensor(uniform_weight,dtype=dtype)
    def objective(array):
        beta=torch.tensor(array,dtype=dtype,requires_grad=True)
        logits=bx+torch.einsum("nsd,d->ns",fx,beta)
        logz=torch.logsumexp(logits,dim=1)
        truth=torch.logsumexp(logits+target,dim=1)
        nll=torch.sum(weight*(logz-truth))
        loss=nll+.5*torch.sum(beta*beta)/(float(prior_scale)**2)
        if sw is not None:
            swapped=torch.logsumexp(logits+sw,dim=1)
            loss+=torch.sum(ww*torch.nn.functional.softplus(swapped-truth))
        if projection is not None:
            marginal=torch.softmax(logits,dim=1)@projection
            kl=torch.sum(marginal*torch.log(marginal.clamp_min(torch.finfo(dtype).tiny))+
                         marginal*np.log(projection.shape[1]),dim=1)
            loss+=torch.sum(uw*kl)
        loss.backward()
        return float(loss.detach()),beta.grad.detach().numpy().copy()
    before,gradient=objective(initial);start=_time.perf_counter()
    fitted=minimize(objective,initial,jac=True,method="L-BFGS-B",
                    options={"maxiter":int(maxiter),"ftol":1e-9,"maxls":30})
    return fitted.x,{"initial_objective":before,"final_objective":float(fitted.fun),
        "nit":int(fitted.nit),"success":bool(fitted.success),"n_features":d,
        "initial_gradient_max_abs":float(np.max(abs(gradient))),
        "elapsed_s":_time.perf_counter()-start,"raw_observation_factors_per_record":1,
        "role_model":"conditional joint energy; not a second independent No likelihood",
        "swap_margin":0.}


def directed_source_readouts(time,state_mean,state_covariance,period_mass,period_grid,
        active_probability,rhythmicity_probability,coherence_rate,damping_rate,source_scale=1.):
    """Named physical readouts; probability fields require their actual models."""
    t=np.asarray(time,float);mu=np.asarray(state_mean,float);cov=np.asarray(state_covariance,float)
    mass=np.asarray(period_mass,float);grid=np.asarray(period_grid,float)
    expectation=mass@grid
    variance=mass@(grid*grid)-expectation*expectation
    cdf=np.cumsum(mass,axis=1);levels=np.asarray([.025,.05,.95,.975])
    at=np.sum(cdf[:,:,None]<levels[None,None],axis=1).clip(0,len(grid)-1)
    envelope=directed_damped_observation(t,source_scale,damping_rate)
    amplitude=np.sqrt(np.maximum(mu[:,:,0]**2+mu[:,:,1]**2+
        cov[:,:,0,0]+cov[:,:,1,1],0.))*envelope[None]
    complex_mean=mu[:,:,0]-1j*mu[:,:,1]
    phase=np.unwrap(np.angle(complex_mean),axis=1)
    phase=np.where(abs(complex_mean)>0.,phase,np.nan)
    return {"active_prob":np.asarray(active_probability,float),
        "rhythmicity_prob":np.asarray(rhythmicity_probability,float),
        "period_posterior":mass,"period_mean":expectation,
        "period_sd":np.sqrt(np.maximum(variance,0.)),
        "period_interval_90":grid[at[:,[1,2]]],"period_interval_95":grid[at[:,[0,3]]],
        "phase_reference_rad":phase[:,0],"phase_instantaneous_rad":phase,
        "amplitude_envelope_rms":amplitude,
        "damping_rate":float(damping_rate),"coherence_rate":float(coherence_rate),
        "readout_semantics":"phase of posterior H1 mean; RMS H1 amplitude; raw posterior uncertainty"}


def directed_period_states(period,background_enabled=True):
    """Off / nonperiodic-contributing / periodic states for each source."""
    p=len(period);f=np.arange(-2,p,dtype=np.int64)
    b=np.arange(-2,p,dtype=np.int64) if background_enabled else np.asarray([-2],np.int64)
    ff,bb=np.meshgrid(f,b,indexing="ij");ff=ff.ravel();bb=bb.ravel()
    return {"foreground_index":ff,"background_index":bb,
        "foreground_mode":np.where(ff==-2,0,np.where(ff==-1,1,2)),
        "background_mode":np.where(bb==-2,0,np.where(bb==-1,1,2))}


@njit(cache=True)
def _directed_path_statistics(times,values,tau,period_pair,modes,rates,damping,higher,gains,noise):
    """Exact eight-state innovations; physical envelopes are in H, not Q."""
    n,m=values.shape;shape=np.empty(8)
    for s in range(2):
        shape[4*s:4*s+4]=np.asarray([1.-higher[s],1.-higher[s],higher[s],higher[s]])
    p=np.diag(shape);x=np.zeros((8,n+2));gram=np.zeros((n,3));gd=np.zeros((2,2))
    previous=np.zeros(n+2);previous_h=np.zeros(8);logdet=0.
    midpoint=.5*(times[0]+times[-1]);span=times[-1]-times[0]
    for k in range(m):
        delta=times[k]-(times[k-1] if k else 0.)
        f=np.zeros((8,8));q=np.zeros(8);h=np.zeros(8)
        for s in range(2):
            decay=np.exp(-rates[s]*delta)
            gain=gains[s]*np.exp(-damping[s]*times[k]) if modes[s]>0 else 0.
            h[4*s]=gain;h[4*s+2]=gain
            for j in range(2):
                angle=2.*np.pi*(j+1)*delta/period_pair[s] if modes[s]==2 else 0.
                c=decay*np.cos(angle);si=decay*np.sin(angle);z=4*s+2*j
                f[z,z]=c;f[z,z+1]=si;f[z+1,z]=-si;f[z+1,z+1]=c
                q[z]=shape[z]*(-np.expm1(-2.*rates[s]*delta));q[z+1]=q[z]
        raw=np.empty(n+2);raw[:n]=values[:,k];raw[n]=1.;raw[n+1]=(times[k]-midpoint)/span
        if k==0:
            p=f@p@f.T+np.diag(q);x=f@x
            ph=p@h;v=h@ph+noise;gain=ph/v;innovation=raw-h@x
            x+=np.outer(gain,innovation);p-=np.outer(ph,ph)/v
        else:
            alpha=0. if tau<=0. else np.exp(-delta/tau)
            rho=1. if tau<=0. else np.sqrt(-np.expm1(-2.*delta/tau))
            a=(f.T@h-alpha*previous_h)/rho
            v=a@p@a+noise+np.sum(h*h*q)/(rho*rho)
            gain=(f@p@a+q*h/rho)/v
            innovation=(raw-alpha*previous)/rho-a@x
            p=f@p@f.T+np.diag(q)-v*np.outer(gain,gain)
            x=f@x+np.outer(gain,innovation)
        p=.5*(p+p.T);logdet+=np.log(v)
        z=innovation[n:];gd+=np.outer(z,z)/v
        for i in range(n):
            gram[i,0]+=innovation[i]**2/v
            gram[i,1:]+=innovation[i]*z/v
        previous=raw;previous_h=h
    inverse=np.linalg.inv(gd);out=np.empty(n)
    for i in range(n):
        out[i]=gram[i,0]-gram[i,1:]@inverse@gram[i,1:]
    return out,logdet+np.linalg.slogdet(gd)[1]


@njit(cache=True)
def _directed_path_nll(times,values,tau,period_pair,modes,rates,damping,higher,gains,noise):
    quadratic,logdet=_directed_path_statistics(times,values,tau,period_pair,modes,
        rates,damping,higher,gains,noise)
    return .5*((len(times)-2)*np.log(2.*np.pi)+logdet+quadratic)


@njit(cache=True,parallel=True)
def _directed_message_bank(times,values,tau,period,fi,bi,fmode,bmode,
        coherence,aperiodic_rate,damping,higher,regime):
    n=len(values);s=len(fi);r=len(regime);out=np.empty((n,s,r))
    for path in prange(s*r):
        j=path//r;k=path%r
        modes=np.asarray([fmode[j],bmode[j]])
        rates=np.asarray([coherence[0] if modes[0]==2 else aperiodic_rate[0],
                          coherence[1] if modes[1]==2 else aperiodic_rate[1]])
        per=np.asarray([period[max(fi[j],0)],period[max(bi[j],0)]])
        v=_directed_path_nll(times,values,tau,per,modes,rates,damping,higher,
            np.sqrt(regime[k,:2]),regime[k,2])
        for i in range(n):out[i,j,k]=-v[i]
    return out


def directed_source_messages(data,parameters,states):
    n=len(data["trace_id"]);s=len(states["foreground_index"])
    r=len(parameters["regime_probability"]);out=np.empty((n,s,r))
    for layout in data["layouts"]:
        rows=layout["record_index"];observed=layout["observed"]
        raw=np.ascontiguousarray(data["signal"][rows][:,observed]/parameters["signal_scale"])
        out[rows]=_directed_message_bank(np.asarray(data["time"])[observed],raw,float(layout["tau"]),
            np.asarray(data["period"]),states["foreground_index"],states["background_index"],
            states["foreground_mode"],states["background_mode"],parameters["directed_coherence_rate"],
            parameters["directed_aperiodic_rate"],parameters["directed_damping_rate"],
            parameters["directed_h2"],parameters["regime_variance"])
    return out


def _directed_data_subset(data,rows,signal=None):
    rows=np.asarray(rows,int)
    raw=np.asarray(data["signal"])[rows] if signal is None else np.asarray(signal,float)
    mask=np.asarray(data["mask"])[rows]&np.isfinite(raw)
    bundle={k:np.asarray(data[k])[rows] for k in ["trace_id","run_index","tau_selected"]}
    bundle.update(time=data["time"],period=data["period"],run_names=data["run_names"],
        time_unit=np.asarray(data["time_unit"]),signal=np.where(mask,raw,0.),mask=mask)
    return prepare_source_graph_observations(bundle)


def _directed_fit_reference_process(data,rows,waves,point,parameters,source,weight,limit,aperiodic=False):
    """Only legal source waves; unknown periods integrated, never invented gold."""
    rows=np.asarray(rows,int);waves=np.asarray(waves,float)
    if not len(rows):return parameters,{"source":source,"wave_rows":0,"nit":0}
    ss=0 if source=="foreground" else 1;span=float(np.ptp(data["time"]))
    physical=np.asarray(parameters["directed_h2"]);initial=np.r_[
        np.log(parameters["directed_aperiodic_rate"][ss]*span if aperiodic else
               parameters["directed_coherence_rate"][ss]*span),
        parameters["directed_damping_rate"][ss]*span,
        np.log(physical[ss])-np.log1p(-physical[ss]),
        np.log(parameters["directed_reference_gain"][ss]),
        np.log(parameters["directed_reference_noise"][ss])]
    records=[]
    for row,wave in zip(rows,waves):
        observed=np.flatnonzero(data["mask"][row]&np.isfinite(wave))
        per=(np.asarray([point[row]],float) if np.isfinite(point[row]) else np.asarray(data["period"]))
        records.append((np.ascontiguousarray(data["time"][observed]),
            np.ascontiguousarray(wave[observed][None]/parameters["signal_scale"]),
            float(data["tau_selected"][row]),per))
    def decode(theta):
        rates=np.asarray(parameters["directed_coherence_rate"],float).copy()
        rates[ss]=np.exp(theta[0])/span
        damp=np.asarray(parameters["directed_damping_rate"],float).copy()
        if not aperiodic:damp[ss]=theta[1]/span
        h=np.asarray(parameters["directed_h2"],float).copy()
        if not aperiodic:h[ss]=expit(theta[2])
        gain=np.zeros(2);gain[ss]=np.exp(theta[3])
        return rates,damp,h,gain,float(np.exp(theta[4]))
    def objective(theta):
        rates,damp,h,gain,noise=decode(theta);total=0.
        modes=np.zeros(2,np.int64);modes[ss]=1 if aperiodic else 2
        for w,(time,y,tau,per) in zip(weight,records):
            score=np.empty(len(per))
            for j,p in enumerate(per):
                periods=np.full(2,p)
                score[j]=-_directed_path_nll(time,y,tau,periods,modes,rates,damp,h,gain,noise)[0]
            total+=w*(-logsumexp(score)+np.log(len(per)))
        return float(total)
    start=_time.perf_counter();before=objective(initial)
    # lambda=0 is an attainable undamped boundary, not a hand-chosen floor.
    fit=minimize(objective,initial,method="L-BFGS-B",
        bounds=[(-20.,20.),(0.,None),(-16.,16.),(-30.,30.),(-30.,30.)],
        options={"maxiter":int(limit),"ftol":1e-8,"maxls":25})
    rates,damp,h,gain,noise=decode(fit.x);out=dict(parameters)
    key="directed_aperiodic_rate" if aperiodic else "directed_coherence_rate"
    out[key]=np.asarray(parameters[key]).copy();out[key][ss]=rates[ss]
    if not aperiodic:
        out["directed_damping_rate"]=damp;out["directed_h2"]=h
        out["directed_reference_gain"]=np.asarray(parameters["directed_reference_gain"]).copy()
        out["directed_reference_noise"]=np.asarray(parameters["directed_reference_noise"]).copy()
        out["directed_reference_gain"][ss]=gain[ss];out["directed_reference_noise"][ss]=noise
    return out,{"source":source,"model":"aperiodic_OU_comparator" if aperiodic else "unit_stationary_damped_oscillator",
        "wave_rows":len(rows),"known_period_rows":int(np.isfinite(np.asarray(point)[rows]).sum()),
        "initial_nll":before,"final_nll":float(fit.fun),"nit":int(fit.nit),
        "coherence_rate":float(rates[ss]),"damping_rate":float(damp[ss]),"h2":float(h[ss]),
        "gain":float(gain[ss]),"noise_variance":noise,"success":bool(fit.success),
        "message":str(fit.message),"elapsed_s":_time.perf_counter()-start}


def _directed_known_pair_fit(data,rows,reference,bg_reference,parameters,weights,limit,
        fit_dynamics=False):
    """Continuous legal scalar-pair calibration, before discrete conditional fit."""
    rows=np.asarray(rows,int)
    if not len(rows):return parameters,{"point_pair_rows":0,"nit":0}
    span=float(np.ptp(data["time"]));base=np.mean(parameters["regime_variance"],axis=0)
    theta=np.log(base)
    if fit_dynamics:
        h=parameters["directed_h2"]
        theta=np.r_[theta,np.log(parameters["directed_coherence_rate"]*span),
            parameters["directed_damping_rate"]*span,np.log(h)-np.log1p(-h)]
    records=[]
    for row in rows:
        observed=np.flatnonzero(data["mask"][row])
        records.append((np.ascontiguousarray(data["time"][observed]),
            np.ascontiguousarray(data["signal"][row,observed][None]/parameters["signal_scale"]),
            float(data["tau_selected"][row]),np.asarray([reference[row],bg_reference[row]],float)))
    def decode(x):
        variance=np.exp(x[:3])
        rate=parameters["directed_coherence_rate"] if not fit_dynamics else np.exp(x[3:5])/span
        damp=parameters["directed_damping_rate"] if not fit_dynamics else x[5:7]/span
        h=parameters["directed_h2"] if not fit_dynamics else expit(x[7:9])
        return variance,rate,damp,h
    def objective(x):
        variance,rate,damp,h=decode(x);out=0.
        for w,(t,y,tau,periods) in zip(weights,records):
            out+=w*_directed_path_nll(t,y,tau,periods,np.asarray([2,2]),
                rate,damp,h,np.sqrt(variance[:2]),variance[2])[0]
        return float(out)
    start=_time.perf_counter();before=objective(theta)
    bounds=[(-30.,30.)]*3+([(-20.,20.)]*2+[(0.,None)]*2+[(-16.,16.)]*2 if fit_dynamics else [])
    fit=minimize(objective,theta,method="L-BFGS-B",bounds=bounds,
        options={"maxiter":int(limit),"ftol":1e-8,"maxls":25})
    variance,rate,damp,h=decode(fit.x);out=dict(parameters)
    multipliers=np.asarray([[1.,1.,1.],[2.,.5,1.],[.5,2.,1.],[2.,2.,.5],[.5,.5,2.]])
    out.update(regime_variance=multipliers*variance[None],
        directed_coherence_rate=np.asarray(rate),directed_damping_rate=np.asarray(damp),
        directed_h2=np.asarray(h))
    return out,{"point_pair_rows":len(rows),"fit_dynamics_from_scalar_pairs":bool(fit_dynamics),
        "initial_nll":before,"final_nll":float(fit.fun),"nit":int(fit.nit),
        "success":bool(fit.success),"source_gain_variance":variance.tolist(),
        "coherence_rate":np.asarray(rate).tolist(),"damping_rate":np.asarray(damp).tolist(),
        "elapsed_s":_time.perf_counter()-start}


def directed_observation_statistics(data):
    """Current observations only; singleton contexts retain own coordinates."""
    from respi_hb_observation import build_source_filter_ou_statistics
    n=len(data["trace_id"]);g=len(data["run_names"])
    membership=np.zeros((g,n));membership[np.asarray(data["run_index"],int),np.arange(n)]=1.
    return build_source_filter_ou_statistics(dict(data,membership=membership,
        peer_coherence_weight=np.ones(n)),unpaired_own=True)


def directed_candidate_features(data,statistics,transfer_coefficient,period_scale):
    from respi_hb_observation import (build_temporal_source_transfer_statistics,
        apply_temporal_source_transfer)
    stat=statistics;idx=np.asarray(stat["source_geometry_index"],int)
    rhs=np.asarray(stat["source_rhs_h2"]);inverse=stat["source_inverse_h2"][idx]
    beta=np.einsum("npij,npjk->npik",inverse,rhs,optimize=True)
    power=np.einsum("npik,npik->npk",rhs,beta,optimize=True)
    rhs1=stat["source_rhs_h1"];iv1=stat["source_inverse_h1"][idx]
    beta1=np.einsum("npij,npjk->npik",iv1,rhs1,optimize=True)
    p1=np.einsum("npik,npik->npk",rhs1,beta1,optimize=True)
    energy=np.diagonal(stat["source_covariance"],axis1=1,axis2=2)
    tiny=np.finfo(float).tiny
    r2=np.divide(power,energy[:,None],out=np.zeros_like(power),where=energy[:,None]>tiny)
    r1=np.divide(p1,energy[:,None],out=np.zeros_like(power),where=energy[:,None]>tiny)
    nuisance=stat["source_nuisance_coefficient"]
    rr=rhs[:,:,:,0]-np.einsum("ni,npki->npk",nuisance,rhs[:,:,:,1:],optimize=True)
    bb=np.einsum("npij,npj->npi",inverse,rr,optimize=True)
    residual_energy=energy[:,0]-np.einsum("ni,ni->n",nuisance,stat["source_covariance"][:,1:,0])
    fwl=np.einsum("npi,npi->np",rr,bb,optimize=True)
    fwl=np.divide(fwl,residual_energy[:,None],out=np.zeros_like(fwl),where=residual_energy[:,None]>tiny)
    own=beta[:,:,0,0]-1j*beta[:,:,1,0];peer=beta[:,:,0,1]-1j*beta[:,:,1,1]
    relative=np.divide(own*np.conj(peer),abs(own)*abs(peer),
        out=np.zeros_like(own),where=(abs(own)*abs(peer))>tiny)
    harmonic=beta[:,:,2,0]-1j*beta[:,:,3,0]
    shape=np.divide(harmonic*np.conj(own)**2,abs(harmonic)*abs(own)**2,
        out=np.zeros_like(own),where=(abs(harmonic)*abs(own)**2)>tiny)
    transfer=build_temporal_source_transfer_statistics(stat,period_scale)
    recognition=[]
    for coefficient in np.asarray(transfer_coefficient):
        score=apply_temporal_source_transfer(transfer,coefficient)["period_log_score"]
        recognition.append(score-score.mean(axis=1,keepdims=True))
    covariance=stat["source_covariance"]
    cross=np.divide(covariance[:,0,1],np.sqrt(energy[:,0]*energy[:,1]),
        out=np.zeros(len(energy)),where=(energy[:,0]*energy[:,1])>tiny)
    columns=[r1[:,:,0],r2[:,:,0],r2[:,:,0]-r1[:,:,0],r1[:,:,1],r2[:,:,1],
        fwl,relative.real,relative.imag,shape.real*r1[:,:,0],shape.imag*r1[:,:,0],
        recognition[0],recognition[1],np.broadcast_to(cross[:,None],fwl.shape),
        np.broadcast_to(stat["source_coverage"][:,None],fwl.shape)]
    names=["own_H1_R2","own_H2_R2","own_added_H2_R2","LOO_H1_R2","LOO_H2_R2",
        "own_perpendicular_to_LOO_H2_R2","initial_phase_cos","initial_phase_sin",
        "relative_H2_cos","relative_H2_sin","reconstructed_FG_score","reconstructed_BG_score",
        "own_LOO_correlation","observed_peer_coverage"]
    reliability=np.sqrt(np.clip(r1[:,:,0]*r1[:,:,1],0.,1.))
    phase=np.stack([relative.real,relative.imag],axis=-1)*reliability[:,:,None]
    gate=np.stack([np.ones_like(fwl),r1[:,:,0],r1[:,:,1]],axis=-1)
    return {"candidate":np.stack(columns,axis=-1),"names":names,"phase":phase,
        "gate":gate,"peer_complex":peer,"transfer":transfer,"beta":beta}


def directed_pair_features(data,candidate):
    """Actual-time joint H1/H2 projections expose directed conditional roles."""
    n=len(data["trace_id"]);p=len(data["period"]);tiny=np.finfo(float).tiny
    out=np.empty((n,p,p,10));alignment=np.empty((n,p,p,2,2))
    for layout in data["layouts"]:
        rows=layout["record_index"];design=layout["design"];y=layout["value"]
        gram=np.einsum("pdk,qdl->pqkl",design,design,optimize=True)
        full=np.empty((p,p,8,8));diagonal=gram[np.arange(p),np.arange(p)]
        full[:,:,:4,:4]=diagonal[:,None];full[:,:,4:,4:]=diagonal[None]
        full[:,:,:4,4:]=gram;full[:,:,4:,:4]=np.swapaxes(gram,-1,-2)
        inverse=np.linalg.pinv(full,hermitian=True,rcond=1e-12)
        rhs=np.einsum("nd,pdk->npk",y,design,optimize=True)
        yy=np.sum(y*y,axis=1)
        joint=np.concatenate([np.broadcast_to(rhs[:,:,None],(len(rows),p,p,4)),
                              np.broadcast_to(rhs[:,None],(len(rows),p,p,4))],axis=-1)
        beta=np.einsum("pqij,npqj->npqi",inverse,joint,optimize=True)
        fitted=np.einsum("npqi,npqi->npq",joint,beta,optimize=True)
        single=np.einsum("npi,pij,npj->np",rhs,np.linalg.pinv(diagonal,hermitian=True,rcond=1e-12),
            rhs,optimize=True)
        ff=np.maximum(fitted-single[:,None,:],0.)
        bb=np.maximum(fitted-single[:,:,None],0.)
        denom=yy[:,None,None]
        ff=np.divide(ff,denom,out=np.zeros_like(ff),where=denom>tiny)
        bb=np.divide(bb,denom,out=np.zeros_like(bb),where=denom>tiny)
        total=np.divide(fitted,denom,out=np.zeros_like(fitted),where=denom>tiny)
        fg=beta[:,:,:,0]-1j*beta[:,:,:,1];bg=beta[:,:,:,4]-1j*beta[:,:,:,5]
        f2=beta[:,:,:,2]-1j*beta[:,:,:,3];b2=beta[:,:,:,6]-1j*beta[:,:,:,7]
        amplitude=abs(fg)**2+abs(bg)**2
        fraction=np.divide(abs(fg)**2,amplitude,out=np.zeros_like(amplitude),where=amplitude>tiny)
        h2total=abs(f2)**2+abs(b2)**2
        h2fraction=np.divide(abs(f2)**2,h2total,out=np.zeros_like(h2total),where=h2total>tiny)
        pf=candidate["peer_complex"][rows,:,None];pb=candidate["peer_complex"][rows,None,:]
        af=np.divide(fg*np.conj(pf),abs(fg)*abs(pf),out=np.zeros_like(fg),where=(abs(fg)*abs(pf))>tiny)
        ab=np.divide(bg*np.conj(pb),abs(bg)*abs(pb),out=np.zeros_like(bg),where=(abs(bg)*abs(pb))>tiny)
        cf=np.divide(f2*np.conj(fg)**2,abs(f2)*abs(fg)**2,
            out=np.zeros_like(fg),where=(abs(f2)*abs(fg)**2)>tiny)
        cb=np.divide(b2*np.conj(bg)**2,abs(b2)*abs(bg)**2,
            out=np.zeros_like(bg),where=(abs(b2)*abs(bg)**2)>tiny)
        frequency=(np.asarray(data["period"])[:,None]-np.asarray(data["period"])[None])/np.mean(data["period"])
        out[rows]=np.stack([ff,bb,total,fraction,h2fraction,af.real,ab.real,
            cf.real,cb.real,np.broadcast_to(frequency,ff.shape)],axis=-1)
        reliability_f=np.sqrt(np.clip(ff*candidate["candidate"][rows,:,None,3],0.,1.))
        reliability_b=np.sqrt(np.clip(bb*candidate["candidate"][rows,None,:,3],0.,1.))
        alignment[rows,:,:,0]=np.stack([af.real,af.imag],axis=-1)*reliability_f[:,:,:,None]
        alignment[rows,:,:,1]=np.stack([ab.real,ab.imag],axis=-1)*reliability_b[:,:,:,None]
    return out,alignment


def directed_role_features(data,parameters,states,statistics=None):
    stat=directed_observation_statistics(data) if statistics is None else statistics
    scale=float(parameters["directed_period_scale"])
    candidate=directed_candidate_features(data,stat,parameters["directed_transfer_coefficient"],scale)
    pair,phase_pair=directed_pair_features(data,candidate)
    fi=states["foreground_index"];bi=states["background_index"]
    fm=states["foreground_mode"];bm=states["background_mode"];n=len(data["trace_id"])
    f=np.maximum(fi,0);b=np.maximum(bi,0)
    fx=candidate["candidate"][:,f]*(fm==2)[None,:,None]
    bx=candidate["candidate"][:,b]*(bm==2)[None,:,None]
    px=pair[:,f,b]*((fm==2)&(bm==2))[None,:,None]
    mode=np.stack([fm==1,fm==2,bm==1,bm==2,(fm>0)&(bm>0)],axis=-1).astype(float)
    prior_f=np.log(parameters["foreground_period_prior"])[f]*(fm==2)
    prior_b=np.log(parameters["background_period_prior"])[b]*(bm==2)
    features=np.concatenate([fx,bx,px,np.broadcast_to(mode[None],(n,)+mode.shape),
        np.broadcast_to(np.stack([prior_f,prior_b],axis=-1)[None],(n,len(f),2))],axis=-1)
    phase=np.stack([candidate["phase"][:,f]*(fm==2)[None,:,None],
        candidate["phase"][:,b]*(bm==2)[None,:,None]],axis=2)
    both=(fm==2)&(bm==2)
    phase[:,both]=phase_pair[:,f[both],b[both]]
    gate=np.stack([candidate["gate"][:,f],candidate["gate"][:,b]],axis=2)
    names=(["FG_"+s for s in candidate["names"]]+["BG_"+s for s in candidate["names"]]+
        ["pair_conditional_FG","pair_conditional_BG","pair_total_R2","pair_H1_FG_fraction",
         "pair_H2_FG_fraction","pair_t0_FG_alignment","pair_t0_BG_alignment",
         "pair_FG_H2_shape","pair_BG_H2_shape","signed_period_order"]+
        ["FG_aperiodic","FG_periodic","BG_aperiodic","BG_periodic","both_contributing",
         "FG_legal_reference_period_support","BG_legal_reference_period_support"])
    if parameters.get("directed_scale_marginal",False):
        keep=np.asarray(["observed_peer_coverage" not in name for name in names])
        features=features[:,:,keep];names=[name for name,selected in zip(names,keep) if selected]
    if parameters.get("directed_role_feature_kind","")=="asymmetric_pair_energy_v7":
        fi=names.index("pair_conditional_FG");bi=names.index("pair_conditional_BG")
        foreground=features[:,:,fi];background=features[:,:,bi];total=foreground+background
        difference=foreground-background
        fraction=np.divide(foreground-background,total,out=np.zeros_like(total),where=total>0.)
        keep=np.asarray([name not in {"pair_conditional_FG","pair_conditional_BG","pair_total_R2"} for name in names])
        features=np.concatenate([features[:,:,keep],difference[:,:,None],fraction[:,:,None]],axis=2)
        names=[name for name,selected in zip(names,keep) if selected]+["pair_FG_minus_BG_conditional","pair_signed_conditional_fraction"]
    return features,phase,gate,names


def directed_state_prior(states,period):
    p=len(period);fm=states["foreground_mode"];bm=states["background_mode"]
    logprior=-np.log(3.)-(fm==2)*np.log(p)
    if np.any(states["background_index"]!=-2):
        logprior=logprior-np.log(3.)-(bm==2)*np.log(p)
    return logprior


def directed_period_projection(states,period,source="foreground"):
    index=states[source+"_index"];projection=np.full((len(index),len(period)),1./len(period))
    rows=np.flatnonzero(index>=0);projection[rows]=0.;projection[rows,index[rows]]=1.
    return projection


def directed_supervision(data,states,reference,qualified,bg_reference,bg_qualified,kind):
    n=len(data["trace_id"]);s=len(states["foreground_index"]);p=len(data["period"])
    target=np.zeros((n,s));swapped=np.full((n,s),-np.inf)
    fm=states["foreground_mode"];bm=states["background_mode"]
    f=np.maximum(states["foreground_index"],0);b=np.maximum(states["background_index"],0)
    weight_swap=np.zeros(n);uniform=np.zeros(n)
    for row in range(n):
        fp=float(reference[row]) if qualified[row] and np.isfinite(reference[row]) else None
        bp=float(bg_reference[row]) if bg_qualified[row] and np.isfinite(bg_reference[row]) else None
        if kind[row]=="foreground":
            target[row,bm!=0]=-np.inf
            target[row,fm==0]=-np.inf
        elif kind[row]=="background":
            target[row,fm!=0]=-np.inf;target[row,bm==0]=-np.inf;uniform[row]=1.
        elif fp is not None:
            target[row,fm==0]=-np.inf
        if fp is not None and kind[row]!="background":
            mass=_period_mass(data["period"],np.asarray([fp]))[0]
            legal=(fm==2)&(mass[f]>0.);target[row,~legal]=-np.inf
            target[row,legal]+=np.log(mass[f[legal]])
        if bp is not None and kind[row]!="foreground":
            mass=_period_mass(data["period"],np.asarray([bp]))[0]
            legal=(bm==2)&(mass[b]>0.);target[row,~legal]=-np.inf
            target[row,legal]+=np.log(mass[b[legal]])
        if fp is not None and bp is not None and kind[row]=="mixture":
            ff=_period_mass(data["period"],np.asarray([bp]))[0]
            bb=_period_mass(data["period"],np.asarray([fp]))[0]
            legal=(fm==2)&(bm==2)&(ff[f]>0.)&(bb[b]>0.)
            swapped[row,legal]=np.log(ff[f[legal]])+np.log(bb[b[legal]])
            weight_swap[row]=1.
        else:
            # Finite non-participating rows keep autodiff from 0 * (-inf).
            swapped[row]=target[row]
    assert np.all(np.isfinite(target).any(axis=1))
    return target,swapped,weight_swap,uniform


def fit_directed_conditional_field(dynamic,features,phase,gate,prior,target,swapped,
        weight,swap_weight,uniform_weight,projection,*,prior_scale,maxiter,
        initial_parameters=None,unscaled_indices=None):
    """One conditional normalizer; trainable temperature and t0-only phase gate."""
    import torch
    x=np.asarray(features,float);n,s,d=x.shape
    center=np.einsum("n,nsd->d",weight,x,optimize=True)/s
    variance=np.einsum("n,nsd->d",weight,(x-center)**2,optimize=True)/s
    scale=np.sqrt(variance);scale=np.where(scale>np.finfo(float).eps,scale,1.)
    if unscaled_indices is not None:scale[np.asarray(unscaled_indices,int)]=1.
    x=np.ascontiguousarray((x-center)/scale)
    dtype=torch.float64
    fx=torch.as_tensor(x,dtype=dtype);dyn=torch.as_tensor(dynamic,dtype=dtype)
    ph=torch.as_tensor(phase,dtype=dtype);gc=torch.as_tensor(gate,dtype=dtype)
    pr=torch.as_tensor(prior,dtype=dtype);tar=torch.as_tensor(target,dtype=dtype)
    sw=torch.as_tensor(swapped,dtype=dtype);ww=torch.as_tensor(weight,dtype=dtype)
    ws=torch.as_tensor(weight*swap_weight,dtype=dtype)
    wu=torch.as_tensor(weight*uniform_weight,dtype=dtype)
    proj=torch.as_tensor(projection,dtype=dtype)
    def objective(array):
        theta=torch.tensor(array,dtype=dtype,requires_grad=True)
        beta=theta[:d];pc=theta[d:d+4].reshape(2,2);pg=theta[d+4:d+10].reshape(2,3)
        temperature=torch.exp(theta[-1])
        gate_logit=torch.einsum("nsck,ck->nsc",gc,pg)
        concentration=torch.linalg.vector_norm(pc,dim=1)[None,None]*torch.linalg.vector_norm(ph,dim=3)
        phase_energy=torch.einsum("nsck,ck->nsc",ph,pc)-torch.log(torch.special.i0e(concentration))-concentration
        phase_value=torch.logaddexp(torch.nn.functional.logsigmoid(-gate_logit),
            torch.nn.functional.logsigmoid(gate_logit)+phase_energy)
        logits=temperature*dyn+pr+torch.einsum("nsd,d->ns",fx,beta)+phase_value.sum(dim=2)
        logz=torch.logsumexp(logits,dim=1);truth=torch.logsumexp(logits+tar,dim=1)
        exchange=torch.logsumexp(logits+sw,dim=1)
        loss=torch.sum(ww*(logz-truth))+torch.sum(ws*torch.nn.functional.softplus(exchange-truth))
        mass=torch.softmax(logits,dim=1)@proj
        kl=torch.sum(mass*torch.log(mass.clamp_min(torch.finfo(dtype).tiny))*1.+
            mass*np.log(projection.shape[1]),dim=1)
        loss+=torch.sum(wu*kl)
        # Unit-balanced Gaussian regularization; no hard winner/timing thresholds.
        loss+=.5*torch.sum(theta*theta)/(float(prior_scale)**2)
        loss.backward()
        return float(loss.detach()),theta.grad.detach().numpy().copy()
    initial=np.zeros(d+11)
    if initial_parameters is not None and "directed_field_coefficient" in initial_parameters:
        initial=np.r_[initial_parameters["directed_field_coefficient"],initial_parameters["directed_phase_coefficient"].ravel(),
            initial_parameters["directed_phase_gate"].ravel(),np.log(initial_parameters["directed_temperature"])]
    before,gradient=objective(initial);started=_time.perf_counter()
    fit=minimize(objective,initial,jac=True,method="L-BFGS-B",
        bounds=[(None,None)]*(d+10)+[(-12.,12.)],
        options={"maxiter":int(maxiter),"ftol":1e-9,"maxls":30})
    theta=fit.x
    return {"directed_field_coefficient":theta[:d],"directed_phase_coefficient":theta[d:d+4].reshape(2,2),
        "directed_phase_gate":theta[d+4:d+10].reshape(2,3),"directed_temperature":float(np.exp(theta[-1])),
        "directed_feature_center":center,"directed_feature_scale":scale},{
        "initial_objective":before,"final_objective":float(fit.fun),"nit":int(fit.nit),
        "success":bool(fit.success),"message":str(fit.message),"elapsed_s":_time.perf_counter()-started,
        "feature_count":d,"coefficient_count":len(theta),"initial_gradient_max":float(abs(gradient).max()),
        "temperature":float(np.exp(theta[-1])),"source_observation_factors":1,
        "role_swap_margin":0.,"phase_gate":"learned sigmoid at time-zero phase alignment only",
        "objective":"conditional joint label likelihood + zero-margin role-swap + pure-BG FG uniform KL",
        "period_evidence":"damped unit-stationary dynamic likelihood; nonperiodic OU comparator",
        "regularization_prior_scale":float(prior_scale)}


def directed_conditional_logits(dynamic,features,phase,gate,states,period,parameters):
    x=(features-parameters["directed_feature_center"])/parameters["directed_feature_scale"]
    from scipy.special import i0e
    gate_logit=np.einsum("nsck,ck->nsc",gate,parameters["directed_phase_gate"],optimize=True)
    concentration=np.linalg.norm(parameters["directed_phase_coefficient"],axis=1)[None,None]*np.linalg.norm(phase,axis=3)
    energy=np.einsum("nsck,ck->nsc",phase,parameters["directed_phase_coefficient"],optimize=True)-np.log(i0e(concentration))-concentration
    phase_value=np.logaddexp(-np.logaddexp(0.,gate_logit),-np.logaddexp(0.,-gate_logit)+energy).sum(axis=2)
    gate_probability=expit(gate_logit+energy)
    prior=directed_mixture_state_prior(states,period,parameters) if parameters.get("directed_scale_marginal",False) else directed_state_prior(states,period)
    return (parameters["directed_temperature"]*dynamic+prior[None]+
        np.einsum("nsd,d->ns",x,parameters["directed_field_coefficient"],optimize=True)+phase_value,
        gate_probability)


def _directed_initial_parameters(data,training,initial,reference,qualified,bg_reference,bg_qualified,
        source_id,unit,bg_source_id):
    rows=np.flatnonzero(training);weights=_weights(source_id[rows],unit[rows])
    scale=float(np.sqrt(weights@data["record_energy"][rows]));span=float(np.ptp(data["time"]))
    energy=float(weights@data["record_energy"][rows]/(scale*scale))
    center=np.asarray(initial.get("regime_variance",np.tile([energy/3.]*3,(5,1))),float).mean(axis=0)
    multipliers=np.asarray([[1.,1.,1.],[2.,.5,1.],[.5,2.,1.],[2.,2.,.5],[.5,.5,2.]])
    out={"source_graph_generation":DIRECTED_SOURCE_GENERATION,"topology":"paired_individual_sources",
        "signal_scale":scale,"source_state_anchor":0.,"directed_period_scale":float(np.exp(np.mean(np.log(data["period"])))),
        "directed_coherence_rate":np.full(2,1./span),"directed_aperiodic_rate":np.full(2,1./np.mean(data["period"])),
        "directed_damping_rate":np.zeros(2),"directed_h2":np.full(2,.1),
        "directed_reference_gain":np.ones(2),"directed_reference_noise":np.full(2,energy/3.),
        "regime_variance":multipliers*_positive(center),"regime_probability":np.full(5,.2),
        "directed_background_enabled":bool(initial.get("directed_background_enabled",True))}
    for name,point,qual,ids in [("foreground",reference,qualified,source_id),
                              ("background",bg_reference,bg_qualified,bg_source_id)]:
        selected=rows[np.asarray(qual,bool)[rows]&np.isfinite(np.asarray(point)[rows])]
        prior=np.full(len(data["period"]),1./len(data["period"]))
        if len(selected):
            weight=_weights(ids[selected],unit[selected]);mean=float(weight@point[selected])
            variance=float(weight@((point[selected]-mean)**2))
            # Grid-cell resolution is the measurement support when labels coincide.
            variance+=float(np.mean(np.diff(data["period"])**2)/12.)
            prior=_probability(-.5*(np.asarray(data["period"])-mean)**2/variance)
        out[name+"_period_prior"]=np.maximum(prior,np.finfo(float).tiny)
        out[name+"_period_prior"]/=out[name+"_period_prior"].sum()
    return out


def fit_directed_source_graph(data,*,training,reference,qualified,fg_rows,fg_values,
        bg_reference,bg_qualified,bg_rows,bg_values,initial_parameters,
        initial_reference_metadata=None,maxiter=900,progress=False,checkpoint_path=None,
        source_id=None,unit=None,bg_source_id=None):
    """Scale-integrated all-No source learning and decoupled typed recognition."""
    training=np.asarray(training,bool);rows=np.flatnonzero(training)
    fg_rows=np.asarray(fg_rows,int);bg_rows=np.asarray(bg_rows,int)
    source=np.asarray(data["trace_id"] if source_id is None else source_id).astype(str)
    bg_source=np.asarray(source if bg_source_id is None else bg_source_id).astype(str)
    units=np.asarray(data["run_index"] if unit is None else unit).astype(str)
    assert np.all(training[fg_rows]) and np.all(training[bg_rows])
    identity=(data["trace_id"][rows],data["trace_id"][fg_rows],data["trace_id"][bg_rows])
    checkpoint=None if checkpoint_path is None else Path(checkpoint_path)
    resumed=checkpoint is not None and checkpoint.is_file()
    saved={}
    if resumed:
        parameters,saved,_=_load_source_state_training(checkpoint,*identity,maxiter)
        assert saved["generation"]==DIRECTED_SOURCE_GENERATION
        if saved["phase"]=="trained":return parameters,saved["summary"]
        reports=saved["reports"];used=int(saved["used"])
        if progress:print("DIRECTED_SNR_CHECKPOINT_RESUMED",saved["phase"],saved.get("next_outer",0),flush=True)
    else:
        parameters=_directed_initial_parameters(data,training,initial_parameters,reference,qualified,
            bg_reference,bg_qualified,source,units,bg_source)
        ratios=np.asarray(initial_parameters.get("regime_variance",parameters["regime_variance"]))
        center=np.exp(np.mean(np.log(ratios[:,:2]/ratios[:,2,None]),axis=0))
        parameters.update(directed_scale_marginal=True,directed_scale_df=2.,
            directed_scale_variance=float(np.median(data["record_energy"][rows]/parameters["signal_scale"]**2)/(1.+center.sum())),
            directed_reference_snr=np.ones(2),directed_reference_df=np.full(2,2.),directed_reference_scale=np.ones(2),
            directed_aperiodic_reference_snr=np.ones(2),directed_aperiodic_reference_df=np.full(2,2.),
            directed_aperiodic_reference_scale=np.ones(2),directed_mixture_mode_probability=np.full((3,3),1./9.),
            noise_tau_policy="original_No_selected_tau",source_graph_generation=DIRECTED_SOURCE_GENERATION,
            directed_role_feature_kind="asymmetric_pair_energy_v7")
        # Logarithmic SNR spread from the original training No shape evidence.
        snr_evidence=np.empty(len(data["trace_id"]))
        for layout in data["layouts"]:
            rr=layout["record_index"];design=layout["design"];value=layout["value"]
            gram=np.einsum("pdi,pdj->pij",design,design,optimize=True)
            rhs=np.einsum("nd,pdk->npk",value,design,optimize=True)
            fitted=np.einsum("npi,pij,npj->np",rhs,np.linalg.pinv(gram,hermitian=True,rcond=1e-12),rhs,optimize=True)
            energy=np.sum(value*value,axis=1)
            r2=np.max(fitted/energy[:,None],axis=1)
            r2=np.clip(r2,np.finfo(float).eps,1.-np.finfo(float).eps)
            snr_evidence[rr]=r2/(1.-r2)
        log_snr=np.log(snr_evidence[rows]);weights=_weights(source[rows],units[rows])
        order=np.argsort(log_snr,kind="stable");cdf=np.cumsum(weights[order])-.5*weights[order]
        quantiles=np.interp([.1,.5,.9],cdf,log_snr[order]);spread=.5*(quantiles[2]-quantiles[0])
        offsets=np.asarray([[quantiles[0]-quantiles[1]]*2,[0.,0.],[spread,-spread],
                            [-spread,spread],[quantiles[2]-quantiles[1]]*2])
        parameters["directed_regime_snr"]=np.exp(np.log(center)[None]+offsets)
        reports=[];used=0
        for name,rr,wave,point,ids in [
            ("foreground",fg_rows,fg_values,np.where(qualified,reference,np.nan),source),
            ("background",bg_rows,bg_values,np.where(bg_qualified,bg_reference,np.nan),bg_source)]:
            weight=_weights(ids[rr],units[rr]) if len(rr) else np.empty(0)
            parameters,report=_directed_snr_reference_fit(data,rr,wave,point,parameters,name,weight,
                min(60,maxiter//15),aperiodic=False)
            reports.append(report);used+=report["nit"]
            if progress:print("DIRECTED_SNR_REFERENCE",json.dumps(report),flush=True)
            parameters,report=_directed_snr_reference_fit(data,rr,wave,point,parameters,name,weight,
                min(30,maxiter//30),aperiodic=True)
            reports.append(report);used+=report["nit"]
            if progress:print("DIRECTED_SNR_APERIODIC",json.dumps(report),flush=True)
        paired=rows[qualified[rows]&np.isfinite(reference[rows])&bg_qualified[rows]&np.isfinite(bg_reference[rows])]
        weight=_weights(source[paired],units[paired]) if len(paired) else np.empty(0)
        parameters,report=_directed_snr_pair_fit(data,paired,reference,bg_reference,parameters,weight,
            min(60,maxiter//15),fit_dynamics=not(len(fg_rows) or len(bg_rows)))
        reports.append(report);used+=report["nit"]
        if progress:print("DIRECTED_SNR_POINT_CALIBRATION",json.dumps(report),flush=True)
        # One prior-predictive uniform pseudo-source gives finite heavy tails.
        for name,point,qual,physical in [("foreground",reference,qualified,source),("background",bg_reference,bg_qualified,bg_source)]:
            marked=training&qual&np.isfinite(point)
            count=len(np.unique(np.column_stack([units[marked],physical[marked]]),axis=0))
            mixing=1./(count+1.)
            parameters[name+"_period_prior"]=(1.-mixing)*parameters[name+"_period_prior"]+mixing/len(data["period"])
        if checkpoint is not None:
            _save_source_state_training(checkpoint,parameters,{"phase":"calibrated","generation":DIRECTED_SOURCE_GENERATION,
                "reports":reports,"used":used},{},*identity,maxiter)
    stat=directed_observation_statistics(data)
    from respi_hb_observation import build_temporal_source_transfer_statistics,fit_temporal_source_transfer
    transfer=build_temporal_source_transfer_statistics(stat,float(parameters["directed_period_scale"]))
    operator_reports=saved.get("operator_reports",[])
    if "directed_transfer_coefficient" not in parameters:
        operator=[]
        for name,rr,wave,ids in [("foreground",fg_rows,fg_values,source),("background",bg_rows,bg_values,bg_source)]:
            if len(rr):
                result=fit_temporal_source_transfer(transfer,wave,rr,ids,units)
                coefficient=result["coefficient"]
                operator_reports.append({k:result[k] for k in ["source_reconstruction_mse",
                    "independent_source_count","effective_training_units","normal_equation_residual"]}|{"source":name,"wave_rows":len(rr)})
            else:
                coefficient=np.zeros(transfer["features"].shape[-1]);coefficient[transfer["identity_index"]]=1.
                operator_reports.append({"source":name,"wave_rows":0,"operator":"own-channel identity"})
            operator.append(coefficient)
        parameters["directed_transfer_coefficient"]=np.asarray(operator)
    states=directed_period_states(data["period"],bool(parameters["directed_background_enabled"]))
    features,phase,gate,names=directed_role_features(data,parameters,states,statistics=stat)
    pieces=[_directed_data_subset(data,rows)]
    kinds=[np.repeat("mixture",len(rows))];ids_parts=[source[rows]];unit_parts=[units[rows]]
    references=[reference[rows]];qualities=[qualified[rows]];breferences=[bg_reference[rows]];bqualities=[bg_qualified[rows]]
    feature_parts=[features[rows]];phase_parts=[phase[rows]];gate_parts=[gate[rows]]
    mode_columns=np.asarray([names.index(key) for key in ["FG_aperiodic","FG_periodic","BG_aperiodic","BG_periodic","both_contributing"]])
    prior_columns=np.asarray([names.index("FG_legal_reference_period_support"),names.index("BG_legal_reference_period_support")])
    for name,rr,wave,ids in [("foreground",fg_rows,fg_values,source),("background",bg_rows,bg_values,bg_source)]:
        if not len(rr):continue
        pure=_directed_data_subset(data,rr,signal=wave);pieces.append(pure)
        fx,ph,gc,pnames=directed_role_features(pure,parameters,states);assert pnames==names
        fx[:,:,mode_columns]=0.
        feature_parts.append(fx);phase_parts.append(ph);gate_parts.append(gc)
        kinds.append(np.repeat(name,len(rr)));ids_parts.append(ids[rr]);unit_parts.append(units[rr])
        references.append(reference[rr]);qualities.append(qualified[rr] if name=="foreground" else np.zeros(len(rr),bool))
        breferences.append(bg_reference[rr]);bqualities.append(bg_qualified[rr] if name=="background" else np.zeros(len(rr),bool))
    forward_parts=[data]+pieces[1:]
    joined_bundle={key:np.concatenate([part[key] for part in forward_parts]) for key in
        ["signal","mask","tau_selected","run_index"]}
    joined_bundle.update(time=data["time"],period=data["period"],run_names=data["run_names"],time_unit=np.asarray(data["time_unit"]),
        trace_id=np.concatenate([np.char.add(str(j)+"::",part["trace_id"]) for j,part in enumerate(forward_parts)]))
    joined=prepare_source_graph_observations(joined_bundle)
    forward_offsets=np.cumsum([len(part["trace_id"]) for part in forward_parts])
    all_features=np.concatenate(feature_parts);all_phase=np.concatenate(phase_parts);all_gate=np.concatenate(gate_parts)
    kind=np.concatenate(kinds);ids_train=np.concatenate(ids_parts);units_train=np.concatenate(unit_parts)
    target,swap,swap_weight,uniform_weight=directed_supervision({"period":data["period"],"trace_id":ids_train},
        states,np.concatenate(references),np.concatenate(qualities),np.concatenate(breferences),np.concatenate(bqualities),kind)
    labelled=np.any(~np.isfinite(target),axis=1);weight=np.zeros(len(kind))
    weight[labelled]=_weights(ids_train[labelled],units_train[labelled])
    no_weight=_weights(source[rows],units[rows]);n_no=len(rows);p=len(data["period"])
    parameters["directed_feature_names"]=np.asarray(names)
    role_reports=saved.get("role_reports",[]);em_reports=saved.get("em_reports",[])
    begin=int(saved.get("next_outer",0))
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1,user_api="blas"):
        for outer in range(begin,3):
            start=_time.perf_counter()
            # E evaluates full support for every original No and typed view.
            joined_ll,joined_q,joined_ld,joined_df=directed_snr_messages(joined,parameters,states)
            nn=len(data["trace_id"]);ll=joined_ll[:nn];q=joined_q[:nn];ld=joined_ld[:nn];df=joined_df[:nn]
            no_dynamic=logsumexp(ll+np.log(parameters["regime_probability"])[None,None],axis=2)
            dynamic_parts=[no_dynamic[rows]]
            for left,right in zip(forward_offsets[:-1],forward_offsets[1:]):
                dynamic_parts.append(logsumexp(joined_ll[left:right]+np.log(parameters["regime_probability"])[None,None],axis=2))
            dynamic=np.concatenate(dynamic_parts)
            if progress:print("DIRECTED_SNR_JOINED_E_MESSAGES",outer,
                json.dumps({"No":nn,"typed":len(joined["trace_id"])-nn,"elapsed_s":_time.perf_counter()-start}),flush=True)
            priors=np.broadcast_to(directed_state_prior(states,data["period"]),(len(kind),len(states["foreground_index"]))).copy()
            priors[:n_no]=directed_mixture_state_prior(states,data["period"],parameters)
            limit=min(240 if outer==0 else 100,max(1,maxiter-used))
            fitted,role_report=fit_directed_conditional_field(dynamic,all_features,all_phase,all_gate,priors,
                target,swap,weight,swap_weight,uniform_weight,directed_period_projection(states,data["period"]),
                prior_scale=np.sqrt(len(np.unique(units_train[labelled]))),maxiter=limit,
                initial_parameters=parameters,unscaled_indices=prior_columns)
            parameters.update(fitted);used+=role_report["nit"];role_reports.append(role_report)
            if progress:print("DIRECTED_SNR_ROLE",outer,json.dumps(role_report),flush=True)
            # No-only logits have the mixture mode prior; typed baselines are flat.
            logits,gate_probability=directed_conditional_logits(dynamic,all_features,all_phase,all_gate,
                states,data["period"],parameters)
            logits+=priors-directed_mixture_state_prior(states,data["period"],parameters)[None]
            constrained=_probability(logits+target)
            regime_cond=_probability(ll[rows]+np.log(parameters["regime_probability"])[None,None],axis=2)
            joint=constrained[:n_no,:,None]*regime_cond
            if outer==2:
                if progress:print("DIRECTED_SNR_FINAL_E",json.dumps({"outer":outer,"elapsed_s":_time.perf_counter()-start}),flush=True)
                break
            parameters["regime_probability"]=np.einsum("n,nsr->r",no_weight,joint,optimize=True)
            parameters["regime_probability"]/=parameters["regime_probability"].sum()
            occupancy=np.zeros((3,3))
            for fm in range(3):
                for bm in range(3):
                    selected=(states["foreground_mode"]==fm)&(states["background_mode"]==bm)
                    occupancy[fm,bm]=np.sum(no_weight[:,None]*constrained[:n_no,selected])
            parameters["directed_mixture_mode_probability"]=np.maximum(occupancy,np.finfo(float).tiny)
            parameters["directed_mixture_mode_probability"]/=parameters["directed_mixture_mode_probability"].sum()
            parameters,scale_report=_directed_scale_mstep(q[rows],ld[rows],df[rows],joint,no_weight,
                parameters,min(30,max(1,maxiter-used)))
            used+=scale_report["nit"]
            parameters,m_report=_directed_snr_dynamics_mstep(data,rows,states,joint,reference,bg_reference,
                fg_rows,fg_values,bg_rows,bg_values,source,units,bg_source,parameters,min(40,max(1,maxiter-used)))
            used+=m_report["nit"]
            report={"outer":outer,"scale_update":scale_report,"dynamics_update":m_report,
                "regime_probability":parameters["regime_probability"].tolist(),
                "mixture_mode_probability":parameters["directed_mixture_mode_probability"].tolist(),
                "used":used,"elapsed_s":_time.perf_counter()-start}
            em_reports.append(report)
            if progress:print("DIRECTED_SNR_ALL_NO_EM",json.dumps(report),flush=True)
            if checkpoint is not None:
                _save_source_state_training(checkpoint,parameters,{"phase":"em","generation":DIRECTED_SOURCE_GENERATION,
                    "next_outer":outer+1,"reports":reports,"used":used,"operator_reports":operator_reports,
                    "role_reports":role_reports,"em_reports":em_reports},{},*identity,maxiter)
    summary={"source_graph_generation":DIRECTED_SOURCE_GENERATION,"training_rows":len(rows),
        "foreground_wave_rows":len(fg_rows),"background_wave_rows":len(bg_rows),"reference_query_rows_used":0,
        "continuous_dynamics_calibration":reports,"source_operator":operator_reports,"role_field":role_reports[-1],
        "role_reports":role_reports,"EM_reports":em_reports,"all_No_EM_rounds":2,
        "supervised_No_rows":int(labelled[:n_no].sum()),"unlabelled_No_rows":int((~labelled[:n_no]).sum()),
        "supervised_typed_rows":int(labelled[n_no:].sum()),"zero_loss_No_weight_in_role_fit":0.,
        "total_optimizer_iterations":used,"training_optimizer_budget":int(maxiter),
        "nu_0":float(parameters["directed_scale_df"]),"s0_squared":float(parameters["directed_scale_variance"]),
        "regime_snr":parameters["directed_regime_snr"].tolist(),"regime_probability":parameters["regime_probability"].tolist(),
        "source_modes":["absent","aperiodic_contribution","periodic_contribution"],
        "deterministic_damping_rate":parameters["directed_damping_rate"].tolist(),
        "stochastic_coherence_rate":parameters["directed_coherence_rate"].tolist(),
        "cross_record_phase_structure":"learned t0 recognition gate; latent initial Gaussian isotropic",
        "state_trajectory_readout":"K=8 posterior quadrature conditional on source contribution/periodic modes; captured mass exported",
        "raw_observation_factor":"one scale-integrated SSM plus directed conditional field",
        "noise_tau_policy":"original per-record No-selected tau; retained observation masks",
        "approximate_M_step":"deterministic posterior-mass quadrature; E preserves every original state",
        "dynamics_initialization":"physical neutral rates=1/span, lambda=0, h2=.1; no inherited boundary endpoints",
        "M_step_iteration_limit":40}
    assert used<=int(maxiter)
    data["_directed_cached"]={"owner":parameters,"ll":ll,"dynamic":no_dynamic,"quadratic":q,
        "logdet":ld,"df":df,"features":features,"phase":phase,"gate":gate,"states":states}
    if checkpoint is not None:
        _save_source_state_training(checkpoint,parameters,{"phase":"trained","generation":DIRECTED_SOURCE_GENERATION,
            "summary":summary},{},*identity,maxiter)
    return parameters,summary

def directed_conditional_state_smoother(data,parameters,row,period_pair,modes,regime):
    """Exact Gaussian source moments at a stated joint-MAP configuration."""
    t=np.asarray(data["time"],float);observed=np.flatnonzero(data["mask"][row]);u=t[observed]
    delta=u[:,None]-u[None,:];n=len(u);tau=float(data["tau_selected"][row])
    variance=(np.r_[parameters["directed_regime_snr"][regime],1.] if parameters.get("directed_scale_marginal",False)
              else np.asarray(parameters["regime_variance"])[regime])
    gain=np.sqrt(variance[:2]);noise=float(variance[2])
    c=noise*(np.eye(n) if tau<=0 else np.exp(-abs(delta)/tau))
    h=np.asarray(parameters["directed_h2"]);damp=parameters["directed_damping_rate"]
    gamma=np.where(np.asarray(modes)==2,parameters["directed_coherence_rate"],parameters["directed_aperiodic_rate"])
    for ss in range(2):
        if modes[ss]==0:continue
        angle=2.*np.pi*delta/period_pair[ss] if modes[ss]==2 else np.zeros_like(delta)
        envelope=gain[ss]*np.exp(-damp[ss]*u)
        c+=np.outer(envelope,envelope)*np.exp(-gamma[ss]*abs(delta))*(
            (1-h[ss])*np.cos(angle)+h[ss]*np.cos(2.*angle))
    factor=cho_factor(c,lower=True,check_finite=False)
    x=np.column_stack([np.ones(n),(u-.5*(u[0]+u[-1]))/np.ptp(u)])
    ix=cho_solve(factor,x,check_finite=False);g=x.T@ix;ibeta=np.linalg.inv(g)
    y=data["signal"][row,observed]/parameters["signal_scale"]
    iy=cho_solve(factor,y,check_finite=False);beta=ibeta@(x.T@iy);residual=iy-ix@beta
    precision=cho_solve(factor,np.eye(n),check_finite=False)-ix@ibeta@ix.T
    mean=np.zeros((len(t),2,4));cov=np.zeros((len(t),2,4,4))
    lag=t[:,None]-u[None,:]
    for ss in range(2):
        shape=np.asarray([1-h[ss],1-h[ss],h[ss],h[ss]])
        if modes[ss]==0:continue
        omega=2.*np.pi/period_pair[ss] if modes[ss]==2 else 0.
        common=np.exp(-gamma[ss]*abs(lag))*gain[ss]*np.exp(-damp[ss]*u)[None]
        cross=np.stack([shape[0]*np.cos(omega*lag),-shape[1]*np.sin(omega*lag),
            shape[2]*np.cos(2.*omega*lag),-shape[3]*np.sin(2.*omega*lag)],axis=1)*common[:,None]
        mean[:,ss]=cross@residual
        cov[:,ss]=np.diag(shape)[None]-np.einsum("tki,ij,tlj->tkl",cross,precision,cross,optimize=True)
        cov[:,ss]=.5*(cov[:,ss]+np.swapaxes(cov[:,ss],-1,-2))
    if parameters.get("directed_scale_marginal",False):
        quadratic=float(y@residual)
        posterior_scale=(parameters["directed_scale_df"]*parameters["directed_scale_variance"]+max(quadratic,0.))/(parameters["directed_scale_df"]+n-4.)
        cov*=posterior_scale
    return mean,cov,gain


def predict_directed_source_graph_observations(data,parameters,*,maxiter=900,tolerance=1e-8,
        progress=False,prediction_mask=None):
    if parameters.get("directed_scale_marginal",False):
        return predict_directed_snr_source_graph(data,parameters,progress=progress,prediction_mask=prediction_mask)
    n=len(data["trace_id"]);p=len(data["period"]);g=len(data["run_names"])
    selected=np.ones(n,bool) if prediction_mask is None else np.asarray(prediction_mask,bool)
    runs=np.unique(data["run_index"][selected]);work=np.flatnonzero(np.isin(data["run_index"],runs))
    cached=data.get("_directed_cached")
    if cached is not None and cached["owner"] is parameters:
        states=cached["states"];ll=cached["ll"];dynamic=cached["dynamic"]
        features=cached["features"];phase=cached["phase"];gate=cached["gate"]
    else:
        states=directed_period_states(data["period"],bool(parameters["directed_background_enabled"]))
        ll=directed_source_messages(data,parameters,states)
        dynamic=logsumexp(ll+np.log(parameters["regime_probability"])[None,None],axis=2)
        features,phase,gate,_=directed_role_features(data,parameters,states)
    logits,gate_cond=directed_conditional_logits(dynamic[work],features[work],phase[work],gate[work],
        states,data["period"],parameters)
    joint=_probability(logits)
    pf=joint@directed_period_projection(states,data["period"],"foreground")
    pb=joint@directed_period_projection(states,data["period"],"background")
    fmode=states["foreground_mode"];bmode=states["background_mode"]
    fgactive=joint@(fmode>0);bgactive=joint@(bmode>0)
    fgrhythm=joint@(fmode==2);bgrhythm=joint@(bmode==2)
    regime_cond=_probability(ll[work]+np.log(parameters["regime_probability"])[None,None],axis=2)
    rposterior=np.einsum("ns,nsr->nr",joint,regime_cond,optimize=True)
    gate_prob=np.einsum("ns,nsc->nc",joint,gate_cond,optimize=True)
    activity=np.zeros((len(work),4))
    mark=(fmode>0).astype(int)+2*(bmode>0).astype(int)
    for m in range(4):activity[:,m]=joint[:,mark==m].sum(axis=1)
    mapstate=np.argmax(joint,axis=1)
    mapregime=np.argmax(regime_cond[np.arange(len(work)),mapstate],axis=1)
    posterior=np.full((n,p),np.nan);background=posterior.copy();posterior[work]=pf;background[work]=pb
    estimate=posterior@data["period"];mean=np.full(g,np.nan);coherence=np.full((g,2),np.nan)
    active=np.full((n,4),np.nan);active[work]=activity
    rp=np.full((n,len(parameters["regime_probability"])),np.nan);rp[work]=rposterior
    outputs={"posterior":posterior,"background_period_posterior":background,"estimate":estimate,
        "group_mean":mean,"deviation":None,"foreground_null_probability":np.full(n,np.nan),
        "background_null_probability":np.full(n,np.nan),"regime_posterior":rp,"activity_posterior":active,
        "foreground_coherence_posterior":coherence,"trace_id":data["trace_id"],
        "run_names":data["run_names"],"run_index":data["run_index"],
        "graph":make_source_graph(data,"paired_individual_sources"),"context_summary":[]}
    outputs["foreground_null_probability"][work]=1.-fgactive
    outputs["background_null_probability"][work]=1.-bgactive
    for run in runs:
        mean[run]=np.mean(estimate[data["run_index"]==run])
        group=work[data["run_index"][work]==run];pos=np.flatnonzero(data["run_index"][work]==run)
        cg=float(np.mean(gate_prob[pos,0]));coherence[run]=[1.-cg,cg]
        report={"run":str(data["run_names"][run]),"n_record":len(group),
            "inference":"normalised full joint conditional source field; no t>0 spatial coupling"}
        outputs["context_summary"].append(report)
        if progress:print("DIRECTED_SOURCE_CONTEXT",json.dumps(report),flush=True)
    outputs["deviation"]=estimate-mean[data["run_index"]]
    moments_mean=np.zeros((len(work),len(data["time"]),2,4))
    moments_cov=np.zeros((len(work),len(data["time"]),2,4,4));gains=np.zeros((len(work),2))
    for k,row in enumerate(work):
        si=mapstate[k]
        modes=np.asarray([fmode[si],bmode[si]],int)
        per=np.asarray([data["period"][max(0,states["foreground_index"][si])],
                        data["period"][max(0,states["background_index"][si])]])
        mm,cc,gg=directed_conditional_state_smoother(data,parameters,row,per,modes,int(mapregime[k]))
        moments_mean[k]=mm;moments_cov[k]=cc;gains[k]=gg
    for ss,name,mass,act,rhythm in [(0,"foreground",pf,fgactive,fgrhythm),
                                  (1,"background",pb,bgactive,bgrhythm)]:
        # The trajectory is conditional-MAP; period uncertainty remains full-grid.
        envelope=np.exp(-parameters["directed_damping_rate"][ss]*data["time"])
        normalized_mean=moments_mean[:,:,ss];normalized_cov=moments_cov[:,:,ss]
        rms=np.sqrt(np.maximum(normalized_mean[:,:,0]**2+normalized_mean[:,:,1]**2+
            normalized_cov[:,:,0,0]+normalized_cov[:,:,1,1],0.))
        amplitude=rms*envelope[None]*gains[:,ss,None]*parameters["signal_scale"]
        complex_mean=normalized_mean[:,:,0]-1j*normalized_mean[:,:,1]
        cyclic=np.unwrap(np.angle(complex_mean),axis=1)
        smode=fmode[mapstate] if ss==0 else bmode[mapstate]
        cyclic=np.where((smode==2)[:,None]&(abs(complex_mean)>0.),cyclic,np.nan)
        variance=mass@(np.asarray(data["period"])**2)-(mass@data["period"])**2
        cdf=np.cumsum(mass,axis=1);levels=np.asarray([.025,.05,.95,.975])
        at=np.sum(cdf[:,:,None]<levels[None,None],axis=1).clip(0,p-1)
        readouts={"active_prob":act,"rhythmicity_prob":rhythm,"period_sd":np.sqrt(np.maximum(variance,0.)),
            "period_interval_90":np.asarray(data["period"])[at[:,[1,2]]],
            "period_interval_95":np.asarray(data["period"])[at[:,[0,3]]],
            "phase_reference_rad":cyclic[:,0],"phase_instantaneous_rad":cyclic,
            "amplitude_envelope_rms":amplitude,"initial_phase_gate_prob":gate_prob[:,ss],
            "damping_rate":np.full(len(work),parameters["directed_damping_rate"][ss]),
            "coherence_rate":np.full(len(work),parameters["directed_coherence_rate"][ss]),
            "joint_map_source_mode":smode}
        for key,value in readouts.items():
            full=np.full((n,)+np.asarray(value).shape[1:],np.nan);full[work]=value
            outputs[name+"_"+key]=full
    return outputs


def directed_scale_loglik(quadratic,logdet,df,nu,scale2):
    """Analytical inverse-gamma residual-scale integral, including its normalizer."""
    from scipy.special import gammaln
    q=np.maximum(np.asarray(quadratic,float),0.)
    df=np.asarray(df,float);nu=float(nu);scale2=float(scale2)
    return (-.5*np.asarray(logdet)+gammaln(.5*(nu+df))-gammaln(.5*nu)
        +.5*nu*np.log(nu*scale2)-.5*(nu+df)*np.log(nu*scale2+q)-.5*df*np.log(np.pi))


@njit(cache=True,parallel=True)
def _directed_snr_stat_bank(times,values,tau,period,fi,bi,fmode,bmode,
        coherence,aperiodic_rate,damping,higher,snr):
    n=len(values);s=len(fi);r=len(snr);quadratic=np.empty((n,s,r));determinant=np.empty((s,r))
    for path in prange(s*r):
        j=path//r;k=path%r;modes=np.asarray([fmode[j],bmode[j]])
        rates=np.asarray([coherence[0] if modes[0]==2 else aperiodic_rate[0],
                          coherence[1] if modes[1]==2 else aperiodic_rate[1]])
        per=np.asarray([period[max(fi[j],0)],period[max(bi[j],0)]])
        q,ld=_directed_path_statistics(times,values,tau,per,modes,rates,damping,higher,
            np.sqrt(snr[k]),1.)
        quadratic[:,j,k]=q;determinant[j,k]=ld
    return quadratic,determinant


def directed_snr_messages(data,parameters,states):
    n=len(data["trace_id"]);s=len(states["foreground_index"]);r=len(parameters["regime_probability"])
    q=np.empty((n,s,r));ld=np.empty_like(q);df=np.empty(n)
    for layout in data["layouts"]:
        rows=layout["record_index"];observed=layout["observed"]
        raw=np.ascontiguousarray(data["signal"][rows][:,observed]/parameters["signal_scale"])
        qq,dd=_directed_snr_stat_bank(data["time"][observed],raw,float(layout["tau"]),data["period"],
            states["foreground_index"],states["background_index"],states["foreground_mode"],states["background_mode"],
            parameters["directed_coherence_rate"],parameters["directed_aperiodic_rate"],
            parameters["directed_damping_rate"],parameters["directed_h2"],parameters["directed_regime_snr"])
        q[rows]=qq;ld[rows]=dd;df[rows]=len(observed)-2
    ll=directed_scale_loglik(q,ld,df[:,None,None],parameters["directed_scale_df"],
        parameters["directed_scale_variance"])
    return ll,q,ld,df


def _directed_snr_reference_fit(data,rows,waves,point,parameters,source,weights,limit,aperiodic=False):
    rows=np.asarray(rows,int)
    if not len(rows):return parameters,{"source":source,"wave_rows":0,"nit":0}
    ss=0 if source=="foreground" else 1;span=float(np.ptp(data["time"]))
    prefix="directed_aperiodic_reference_" if aperiodic else "directed_reference_"
    h=float(parameters["directed_h2"][ss]);ratekey="directed_aperiodic_rate" if aperiodic else "directed_coherence_rate"
    records=[];energy=[]
    for row,wave in zip(rows,waves):
        observed=np.flatnonzero(data["mask"][row]&np.isfinite(wave))
        t=np.ascontiguousarray(data["time"][observed]);y=np.ascontiguousarray(wave[observed][None]/parameters["signal_scale"])
        x=np.column_stack([np.ones(len(t)),t]);residual=y[0]-x@np.linalg.lstsq(x,y[0],rcond=None)[0]
        energy.append(float(residual@residual/(len(t)-2)))
        per=np.asarray([point[row]],float) if np.isfinite(point[row]) else np.asarray(data["period"])
        records.append((t,y,float(data["tau_selected"][row]),per))
    initial=np.r_[np.log(parameters[ratekey][ss]*span),parameters["directed_damping_rate"][ss]*span,
        np.log(h)-np.log1p(-h),np.log(parameters[prefix+"snr"][ss]),
        np.log(parameters[prefix+"df"][ss]),np.log(np.median(energy)/(1.+parameters[prefix+"snr"][ss]))]
    def decode(theta):
        rate=np.asarray(parameters["directed_coherence_rate"]).copy();rate[ss]=np.exp(theta[0])/span
        damp=np.asarray(parameters["directed_damping_rate"]).copy()
        higher=np.asarray(parameters["directed_h2"]).copy()
        if not aperiodic:damp[ss]=theta[1]/span;higher[ss]=expit(theta[2])
        gains=np.zeros(2);gains[ss]=np.sqrt(np.exp(theta[3]))
        return rate,damp,higher,gains,np.exp(theta[4]),np.exp(theta[5])
    pure=_directed_data_subset(data,rows,signal=waves)
    known=np.isfinite(np.asarray(point)[rows])
    fixed=known if not aperiodic else np.ones(len(rows),bool)
    fixed_rows=np.flatnonzero(fixed)
    fixed_period=np.asarray(point)[rows][fixed].copy()
    fixed_period[~np.isfinite(fixed_period)]=data["period"][0]
    fixed_pairs=np.broadcast_to(fixed_period[:,None,None],(len(fixed_rows),1,2)).copy()
    fixed_modes=np.zeros((len(fixed_rows),1,2),np.int64);fixed_modes[:,:,ss]=1 if aperiodic else 2
    grid=np.arange(len(data["period"]),dtype=np.int64);off=np.full(len(grid),-2,np.int64)
    fi=grid if ss==0 else off;bi=grid if ss==1 else off
    fm=np.full(len(grid),2 if ss==0 else 0,np.int64);bm=np.full(len(grid),2 if ss==1 else 0,np.int64)
    def objective(theta):
        rate,damp,higher,gains,nu,scale=decode(theta);total=0.
        if len(fixed_rows):
            q,ld,df=_directed_representative_statistics(data["time"],pure["signal"][fixed_rows],
                pure["mask"][fixed_rows],pure["tau_selected"][fixed_rows],fixed_pairs,fixed_modes,
                np.zeros((len(fixed_rows),1),np.int64),gains[None]**2,gains**2,
                np.full(len(fixed_rows),-1,np.int64),rate,rate,damp,higher,parameters["signal_scale"])
            scores=directed_scale_loglik(q[:,0],ld[:,0],df,nu,scale)
            total-=float(weights[fixed_rows]@scores)
        if not aperiodic:
            for layout in pure["layouts"]:
                rr=layout["record_index"];rr=rr[~known[rr]]
                if not len(rr):continue
                observed=layout["observed"]
                values=np.ascontiguousarray(pure["signal"][rr][:,observed]/parameters["signal_scale"])
                q,ld=_directed_snr_stat_bank(data["time"][observed],values,float(layout["tau"]),data["period"],
                    fi,bi,fm,bm,rate,rate,damp,higher,gains[None]**2)
                scores=directed_scale_loglik(q[:,:,0],ld[None,:,0],len(observed)-2,nu,scale)
                total+=float(weights[rr]@(-logsumexp(scores,axis=1)+np.log(len(grid))))
        return float(total)
    started=_time.perf_counter();before=objective(initial)
    fit=minimize(objective,initial,method="L-BFGS-B",
        bounds=[(-20.,20.),(0.,None),(-16.,16.),(-20.,20.),(-8.,12.),(-30.,30.)],
        options={"maxiter":int(limit),"ftol":1e-8,"maxls":25})
    rate,damp,higher,gains,nu,scale=decode(fit.x);out=dict(parameters)
    out[ratekey]=np.asarray(parameters[ratekey]).copy();out[ratekey][ss]=rate[ss]
    if not aperiodic:out["directed_damping_rate"]=damp;out["directed_h2"]=higher
    for key,value in [("snr",gains[ss]**2),("df",nu),("scale",scale)]:
        out[prefix+key]=np.asarray(parameters[prefix+key]).copy();out[prefix+key][ss]=value
    return out,{"source":source,"model":"scale_integrated_aperiodic" if aperiodic else "scale_integrated_periodic",
        "wave_rows":len(rows),"nit":int(fit.nit),"initial_nll":before,"final_nll":float(fit.fun),
        "success":bool(fit.success),"snr":float(gains[ss]**2),"nu":float(nu),"scale2":float(scale),
        "coherence_rate":float(rate[ss]),"damping_rate":float(damp[ss]),"h2":float(higher[ss]),
        "elapsed_s":_time.perf_counter()-started}


def _directed_snr_pair_fit(data,rows,reference,bg_reference,parameters,weight,limit,fit_dynamics=False):
    rows=np.asarray(rows,int)
    if not len(rows):return parameters,{"point_pair_rows":0,"nit":0}
    span=float(np.ptp(data["time"]));center=np.exp(np.mean(np.log(parameters["directed_regime_snr"]),axis=0))
    theta=np.r_[np.log(center),np.log(parameters["directed_scale_df"]),np.log(parameters["directed_scale_variance"])]
    if fit_dynamics:
        h=parameters["directed_h2"]
        theta=np.r_[theta,np.log(parameters["directed_coherence_rate"]*span),
            parameters["directed_damping_rate"]*span,np.log(h)-np.log1p(-h)]
    records=[]
    for row in rows:
        observed=np.flatnonzero(data["mask"][row]);t=np.ascontiguousarray(data["time"][observed])
        y=np.ascontiguousarray(data["signal"][row,observed][None]/parameters["signal_scale"])
        records.append((t,y,float(data["tau_selected"][row]),np.asarray([reference[row],bg_reference[row]],float)))
    def decode(x):
        rates=parameters["directed_coherence_rate"] if not fit_dynamics else np.exp(x[4:6])/span
        damp=parameters["directed_damping_rate"] if not fit_dynamics else x[6:8]/span
        h=parameters["directed_h2"] if not fit_dynamics else expit(x[8:10])
        return np.exp(x[:2]),np.exp(x[2]),np.exp(x[3]),rates,damp,h
    period_pairs=np.column_stack([reference[rows],bg_reference[rows]])[:,None]
    modes=np.full((len(rows),1,2),2,np.int64)
    def objective(x):
        snr,nu,scale,rates,damp,h=decode(x)
        q,ld,df=_directed_representative_statistics(data["time"],data["signal"][rows],data["mask"][rows],
            data["tau_selected"][rows],period_pairs,modes,np.zeros((len(rows),1),np.int64),
            snr[None],snr,np.full(len(rows),-1,np.int64),rates,rates,damp,h,parameters["signal_scale"])
        return float(-weight@directed_scale_loglik(q[:,0],ld[:,0],df,nu,scale))
    before=objective(theta);started=_time.perf_counter()
    bounds=[(-20.,20.)]*2+[(-8.,12.),(-30.,30.)]+([(-20.,20.)]*2+[(0.,None)]*2+[(-16.,16.)]*2 if fit_dynamics else [])
    fit=minimize(objective,theta,method="L-BFGS-B",bounds=bounds,options={"maxiter":int(limit),"ftol":1e-8,"maxls":25})
    snr,nu,scale,rates,damp,h=decode(fit.x);out=dict(parameters)
    # Retain a data-derived logarithmic spread, while all 10 SNR coordinates are
    # subsequently free to learn in the all-No M step.
    oldlog=np.log(parameters["directed_regime_snr"]);offset=oldlog-oldlog.mean(axis=0)
    out.update(directed_regime_snr=np.exp(np.log(snr)[None]+offset),directed_scale_df=float(nu),
        directed_scale_variance=float(scale),directed_coherence_rate=np.asarray(rates),
        directed_damping_rate=np.asarray(damp),directed_h2=np.asarray(h))
    return out,{"point_pair_rows":len(rows),"nit":int(fit.nit),"initial_nll":before,"final_nll":float(fit.fun),
        "success":bool(fit.success),"center_snr":snr.tolist(),"nu":float(nu),"scale2":float(scale),
        "fit_dynamics_from_scalar_pairs":bool(fit_dynamics),"elapsed_s":_time.perf_counter()-started}


def directed_mixture_state_prior(states,period,parameters):
    fm=states["foreground_mode"];bm=states["background_mode"]
    prior=np.asarray(parameters["directed_mixture_mode_probability"])
    return np.log(np.maximum(prior[fm,bm],np.finfo(float).tiny))-((fm==2)+(bm==2).astype(int))*np.log(len(period))


def _directed_scale_mstep(quadratic,logdet,df,posterior,weight,parameters,limit):
    import torch
    q=torch.as_tensor(np.maximum(quadratic,0.),dtype=torch.float64)
    degrees=torch.as_tensor(df[:,None,None],dtype=torch.float64)
    w=torch.as_tensor(posterior*weight[:,None,None],dtype=torch.float64)
    def objective(array):
        x=torch.tensor(array,dtype=torch.float64,requires_grad=True);nu=torch.exp(x[0]);s=torch.exp(x[1])
        loglik=(torch.lgamma(.5*(nu+degrees))-torch.lgamma(.5*nu)+.5*nu*torch.log(nu*s)-
                .5*(nu+degrees)*torch.log(nu*s+q))
        loss=-torch.sum(w*loglik);loss.backward()
        return float(loss.detach()),x.grad.detach().numpy().copy()
    initial=np.log([parameters["directed_scale_df"],parameters["directed_scale_variance"]])
    before,_=objective(initial)
    fit=minimize(objective,initial,jac=True,method="L-BFGS-B",bounds=[(-8.,12.),(-30.,30.)],
        options={"maxiter":int(limit),"ftol":1e-8})
    out=dict(parameters);out["directed_scale_df"]=float(np.exp(fit.x[0]));out["directed_scale_variance"]=float(np.exp(fit.x[1]))
    return out,{"nit":int(fit.nit),"initial_expected_nll":before,"final_expected_nll":float(fit.fun),
        "nu":out["directed_scale_df"],"scale2":out["directed_scale_variance"],"Kalman_calls":0}


def directed_mass_stratified_representatives(posterior,k=8):
    """Deterministic quadrature of the entire mass; no period support pruning."""
    n=posterior.shape[0];r=posterior.shape[2];flat=posterior.reshape(n,-1)
    order=np.argsort(-flat,axis=1,kind="stable")
    cdf=np.cumsum(np.take_along_axis(flat,order,axis=1),axis=1)
    cuts=(np.arange(k)+.5)/k
    at=np.sum(cdf[:,:,None]<cuts[None,None],axis=1).clip(0,flat.shape[1]-1)
    chosen=np.take_along_axis(order,at,axis=1)
    return chosen//r,chosen%r,np.full((n,k),1./k)


@njit(cache=True)
def _directed_representative_path(time,signal,mask,tau,period_pair,mode,regime_index,
        snr,reference_snr,reference_kind,coherence,aperiodic_rate,damping,higher,scale):
    observed=np.flatnonzero(mask)
    t=np.ascontiguousarray(time[observed])
    values=np.ascontiguousarray(signal[observed].reshape(1,len(observed))/scale)
    rate=np.asarray([coherence[0] if mode[0]==2 else aperiodic_rate[0],
                     coherence[1] if mode[1]==2 else aperiodic_rate[1]])
    rho=snr[regime_index] if reference_kind<0 else reference_snr
    q,ld=_directed_path_statistics(t,values,tau,period_pair,mode,rate,damping,higher,np.sqrt(rho),1.)
    return q[0],ld,len(t)-2


@njit(cache=True,parallel=True)
def _directed_representative_statistics(time,signal,mask,tau,period_pairs,modes,regime_index,
        snr,reference_snr,reference_kind,coherence,aperiodic_rate,damping,higher,scale):
    n,k=regime_index.shape;quadratic=np.empty((n,k));determinant=np.empty((n,k));df=np.empty(n)
    for path in prange(n*k):
        i=path//k;j=path%k
        q,ld,dof=_directed_representative_path(time,signal[i],mask[i],tau[i],period_pairs[i,j],
            modes[i,j],regime_index[i,j],snr,reference_snr,reference_kind[i],coherence,aperiodic_rate,
            damping,higher,scale)
        quadratic[i,j]=q;determinant[i,j]=ld
        if j==0:df[i]=dof
    return quadratic,determinant,df


def _directed_snr_dynamics_mstep(data,rows,states,posterior,reference,bg_reference,
        fg_rows,fg_values,bg_rows,bg_values,source,units,bg_source,parameters,limit):
    """All No masses drive a deterministic representative E/M update."""
    k=8;si,ri,rw=directed_mass_stratified_representatives(posterior,k)
    fi=states["foreground_index"][si];bi=states["background_index"][si]
    pp=np.stack([data["period"][np.maximum(fi,0)],data["period"][np.maximum(bi,0)]],axis=-1)
    modes=np.stack([states["foreground_mode"][si],states["background_mode"][si]],axis=-1)
    signals=[data["signal"][rows]];masks=[data["mask"][rows]];taus=[data["tau_selected"][rows]]
    ids=[source[rows]];uu=[units[rows]];kind=[np.full(len(rows),-1,int)]
    nu=[np.full((len(rows),k),parameters["directed_scale_df"])]
    scales=[np.full((len(rows),k),parameters["directed_scale_variance"])]
    periods=[pp];modeparts=[modes];regimes=[ri];repweight=[rw]
    for ss,rr,wave,point,physical in [(0,fg_rows,fg_values,reference,source),(1,bg_rows,bg_values,bg_reference,bg_source)]:
        if not len(rr):continue
        # Unknown reference periods are integrated by deterministic period-grid
        # quadrature; no invented scalar source labels enter this anchor.
        p_ref=np.broadcast_to(np.asarray(data["period"])[None],(len(rr),len(data["period"])))
        point=np.asarray(point)[rr];known=np.isfinite(point)
        index=np.floor((np.arange(k)+.5)*len(data["period"])/k).astype(int)
        selected=np.broadcast_to(p_ref[:,index],(len(rr),k)).copy()
        selected[known]=point[known,None]
        for jj in np.flatnonzero(~known):
            selected[jj]=_directed_reference_period_quadrature(data,int(rr[jj]),wave[jj],ss,parameters,k)
        pair=np.full((len(rr),k,2),float(data["period"][0]));pair[:,:,ss]=selected
        mode=np.zeros_like(pair,dtype=int);mode[:,:,ss]=2
        signals.append(np.where(np.isfinite(wave),wave,0.))
        masks.append(data["mask"][rr]&np.isfinite(wave));taus.append(data["tau_selected"][rr])
        ids.append(physical[rr]);uu.append(units[rr]);kind.append(np.full(len(rr),ss,int))
        periods.append(pair);modeparts.append(mode);regimes.append(np.zeros((len(rr),k),int));repweight.append(np.full((len(rr),k),1./k))
        nu.append(np.full((len(rr),k),parameters["directed_reference_df"][ss]))
        scales.append(np.full((len(rr),k),parameters["directed_reference_scale"][ss]))
    signal=np.concatenate(signals);mask=np.concatenate(masks);tau=np.concatenate(taus)
    period_pairs=np.concatenate(periods);mode=np.concatenate(modeparts);regime=np.concatenate(regimes)
    kinds=np.concatenate(kind);weights=_weights(np.concatenate(ids),np.concatenate(uu))[:,None]*np.concatenate(repweight)
    nus=np.concatenate(nu);s2=np.concatenate(scales);span=float(np.ptp(data["time"]))
    theta=np.r_[np.log(parameters["directed_regime_snr"]).ravel(),
        np.log(parameters["directed_coherence_rate"]*span),parameters["directed_damping_rate"]*span,
        np.log(parameters["directed_h2"])-np.log1p(-parameters["directed_h2"])]
    def decode(x):
        return np.exp(x[:10]).reshape(5,2),np.exp(x[10:12])/span,x[12:14]/span,expit(x[14:16])
    def objective(x):
        from scipy.special import gammaln
        snr,coherence,damp,h=decode(x)
        q,ld,df=_directed_representative_statistics(data["time"],signal,mask,tau,period_pairs,mode,regime,
            snr,parameters["directed_reference_snr"],kinds,coherence,parameters["directed_aperiodic_rate"],
            damp,h,parameters["signal_scale"])
        degrees=df[:,None];q=np.maximum(q,0.)
        ll=(-.5*ld+gammaln(.5*(nus+degrees))-gammaln(.5*nus)+.5*nus*np.log(nus*s2)
            -.5*(nus+degrees)*np.log(nus*s2+q)-.5*degrees*np.log(np.pi))
        return float(-np.sum(weights*ll))
    started=_time.perf_counter();before=objective(theta)
    fit=minimize(objective,theta,method="L-BFGS-B",
        bounds=[(-20.,20.)]*10+[(-20.,20.)]*2+[(0.,None)]*2+[(-16.,16.)]*2,
        options={"maxiter":int(limit),"ftol":1e-7,"maxls":15,"maxfun":int(limit)*40})
    snr,coherence,damp,h=decode(fit.x);out=dict(parameters)
    out.update(directed_regime_snr=snr,directed_coherence_rate=coherence,directed_damping_rate=damp,directed_h2=h)
    return out,{"nit":int(fit.nit),"initial_expected_nll":before,"final_expected_nll":float(fit.fun),
        "success":bool(fit.success),"message":str(fit.message),"elapsed_s":_time.perf_counter()-started,
        "No_rows":len(rows),"source_anchor_rows":len(signal)-len(rows),"representatives_per_row":k,
        "representative_rule":"deterministic stratified full posterior mass; full-grid E step retained",
        "regime_snr":snr.tolist(),"coherence_rate":coherence.tolist(),"damping_rate":damp.tolist(),"h2":h.tolist()}


def _directed_reference_period_quadrature(data,row,wave,source,parameters,k):
    """Pure-wave posterior quadrature when no scalar period label is available."""
    observed=np.flatnonzero(data["mask"][row]&np.isfinite(wave))
    t=np.ascontiguousarray(data["time"][observed])
    y=np.ascontiguousarray(wave[observed][None]/parameters["signal_scale"])
    modes=np.zeros(2,np.int64);modes[source]=2
    gain=np.zeros(2);gain[source]=np.sqrt(parameters["directed_reference_snr"][source])
    scores=np.empty(len(data["period"]))
    for j,p in enumerate(data["period"]):
        per=np.full(2,p)
        q,ld=_directed_path_statistics(t,y,float(data["tau_selected"][row]),per,modes,
            parameters["directed_coherence_rate"],parameters["directed_damping_rate"],
            parameters["directed_h2"],gain,1.)
        scores[j]=directed_scale_loglik(q[0],ld,len(t)-2,
            parameters["directed_reference_df"][source],parameters["directed_reference_scale"][source])
    mass=_probability(scores);cdf=np.cumsum(mass);cuts=(np.arange(k)+.5)/k
    return np.asarray(data["period"])[np.sum(cdf[:,None]<cuts[None],axis=0).clip(0,len(cdf)-1)]


def directed_snr_trajectory_quadrature(data,parameters,rows,states,joint,k=8,smoother=None):
    """Posterior-conditioned source readouts; no single-grid-cell on/off switch."""
    from threadpoolctl import threadpool_limits
    n=len(rows);nt=len(data["time"]);r=joint.shape[2]
    out={}
    for ss,name in [(0,"foreground"),(1,"background")]:
        out[name+"_phase_instantaneous_rad"]=np.full((n,nt),np.nan)
        out[name+"_amplitude_envelope_rms"]=np.zeros((n,nt))
        out[name+"_waveform_mean_approx"]=np.zeros((n,nt))
        out[name+"_phase_quadrature_mass"]=np.zeros(n)
        out[name+"_amplitude_quadrature_mass"]=np.zeros(n)
    with threadpool_limits(limits=1,user_api="blas"):
        for i,row in enumerate(rows):
            flat=joint[i].ravel();cache={}
            for ss,name in [(0,"foreground"),(1,"background")]:
                modes=states[name+"_mode"]
                active=np.repeat(modes>0,r);periodic=np.repeat(modes==2,r)
                pa=float(flat[active].sum());pr=float(flat[periodic].sum())
                for phase_only,allowed,denominator in [(False,active,pa),(True,periodic,pr)]:
                    if denominator<=0.:continue
                    ranked=np.argsort(-np.where(allowed,flat,-1.),kind="stable")[:k]
                    ranked=ranked[allowed[ranked]& (flat[ranked]>0.)]
                    captured=float(flat[ranked].sum())
                    weights=flat[ranked]/captured
                    squared=np.zeros(nt);source_mean=np.zeros(nt);circular=np.zeros(nt,dtype=complex)
                    circular_weight=np.zeros(nt)
                    for j,w in zip(ranked,weights):
                        st=int(j//r);reg=int(j%r);key=(st,reg)
                        if key not in cache:
                            mode=np.asarray([states["foreground_mode"][st],states["background_mode"][st]],int)
                            per=np.asarray([data["period"][max(0,states["foreground_index"][st])],
                                            data["period"][max(0,states["background_index"][st])]])
                            solver=directed_conditional_state_smoother if smoother is None else smoother
                            cache[key]=solver(data,parameters,int(row),per,mode,reg)
                        mean,cov,gains=cache[key]
                        envelope=gains[ss]*np.exp(-parameters["directed_damping_rate"][ss]*data["time"])*parameters["signal_scale"]
                        if phase_only:
                            complex_state=mean[:,ss,0]-1j*mean[:,ss,1]
                            good=abs(complex_state)>0.
                            unit=np.divide(complex_state,abs(complex_state),out=np.zeros_like(complex_state),where=good)
                            circular+=w*unit;circular_weight+=w*good
                        else:
                            squared+=w*(mean[:,ss,0]**2+mean[:,ss,1]**2+
                                cov[:,ss,0,0]+cov[:,ss,1,1])*envelope**2
                            source_mean+=w*(mean[:,ss,0]+mean[:,ss,2])*envelope
                    if phase_only:
                        phase=np.unwrap(np.angle(circular))
                        out[name+"_phase_instantaneous_rad"][i]=np.where(circular_weight>0.,phase,np.nan)
                        out[name+"_phase_quadrature_mass"][i]=captured/denominator
                    else:
                        out[name+"_amplitude_envelope_rms"][i]=np.sqrt(np.maximum(pa*squared,0.))
                        out[name+"_waveform_mean_approx"][i]=pa*source_mean
                        out[name+"_amplitude_quadrature_mass"][i]=captured/denominator
    return out


def predict_directed_snr_source_graph(data,parameters,*,progress=False,prediction_mask=None):
    n=len(data["trace_id"]);p=len(data["period"]);g=len(data["run_names"])
    selected=np.ones(n,bool) if prediction_mask is None else np.asarray(prediction_mask,bool)
    runs=np.unique(data["run_index"][selected]);work=np.flatnonzero(np.isin(data["run_index"],runs))
    cached=data.get("_directed_cached")
    if cached is not None and cached["owner"] is parameters:
        states=cached["states"];ll=cached["ll"];dynamic=cached["dynamic"]
        features=cached["features"];phase=cached["phase"];gate=cached["gate"]
    else:
        states=directed_period_states(data["period"],bool(parameters["directed_background_enabled"]))
        ll,_,_,_=directed_snr_messages(data,parameters,states)
        dynamic=logsumexp(ll+np.log(parameters["regime_probability"])[None,None],axis=2)
        features,phase,gate,_=directed_role_features(data,parameters,states)
    logits,gate_cond=directed_conditional_logits(dynamic[work],features[work],phase[work],gate[work],
        states,data["period"],parameters)
    posterior_joint=_probability(logits)
    regime_cond=_probability(ll[work]+np.log(parameters["regime_probability"])[None,None],axis=2)
    joint=posterior_joint[:,:,None]*regime_cond
    pf=posterior_joint@directed_period_projection(states,data["period"],"foreground")
    pb=posterior_joint@directed_period_projection(states,data["period"],"background")
    fmode=states["foreground_mode"];bmode=states["background_mode"]
    fa=posterior_joint@(fmode>0);ba=posterior_joint@(bmode>0)
    fr=posterior_joint@(fmode==2);br=posterior_joint@(bmode==2)
    gate_prob=np.einsum("ns,nsc->nc",posterior_joint,gate_cond,optimize=True)
    regime=np.einsum("ns,nsr->nr",posterior_joint,regime_cond,optimize=True)
    activity=np.zeros((len(work),4));mark=(fmode>0).astype(int)+2*(bmode>0).astype(int)
    for m in range(4):activity[:,m]=posterior_joint[:,mark==m].sum(axis=1)
    foreground=np.full((n,p),np.nan);background=foreground.copy();foreground[work]=pf;background[work]=pb
    estimate=foreground@data["period"];mean=np.full(g,np.nan);coherence=np.full((g,2),np.nan)
    summary=[]
    for run in runs:
        mean[run]=np.mean(estimate[data["run_index"]==run]);pos=np.flatnonzero(data["run_index"][work]==run)
        cg=float(np.mean(gate_prob[pos,0]));coherence[run]=[1.-cg,cg]
        report={"run":str(data["run_names"][run]),"n_record":len(pos),
            "inference":"full scale-integrated conditional posterior; K8 state-trajectory quadrature"}
        summary.append(report)
        if progress:print("DIRECTED_SNR_SOURCE_CONTEXT",json.dumps(report),flush=True)
    full_activity=np.full((n,4),np.nan);full_activity[work]=activity
    full_regime=np.full((n,len(parameters["regime_probability"])),np.nan);full_regime[work]=regime
    fn=np.full(n,np.nan);bn=fn.copy();fn[work]=1.-fa;bn[work]=1.-ba
    output={"posterior":foreground,"background_period_posterior":background,"estimate":estimate,
        "group_mean":mean,"deviation":estimate-mean[data["run_index"]],
        "foreground_null_probability":fn,"background_null_probability":bn,
        "regime_posterior":full_regime,"activity_posterior":full_activity,
        "foreground_coherence_posterior":coherence,"trace_id":data["trace_id"],
        "run_names":data["run_names"],"run_index":data["run_index"],
        "graph":make_source_graph(data,"paired_individual_sources"),"context_summary":summary}
    trajectories=directed_snr_trajectory_quadrature(data,parameters,work,states,joint,k=8)
    for key,value in trajectories.items():
        array=np.full((n,)+value.shape[1:],np.nan);array[work]=value;output[key]=array
    for ss,name,mass,active,rhythmic in [(0,"foreground",pf,fa,fr),(1,"background",pb,ba,br)]:
        variance=mass@(np.asarray(data["period"])**2)-(mass@data["period"])**2
        cdf=np.cumsum(mass,axis=1);levels=np.asarray([.025,.05,.95,.975])
        at=np.sum(cdf[:,:,None]<levels[None,None],axis=1).clip(0,p-1)
        values={"active_prob":active,"rhythmicity_prob":rhythmic,
            "period_sd":np.sqrt(np.maximum(variance,0.)),
            "period_interval_90":data["period"][at[:,[1,2]]],"period_interval_95":data["period"][at[:,[0,3]]],
            "phase_reference_rad":trajectories[name+"_phase_instantaneous_rad"][:,0],
            "initial_phase_gate_prob":gate_prob[:,ss],
            "damping_rate":np.full(len(work),parameters["directed_damping_rate"][ss]),
            "coherence_rate":np.full(len(work),parameters["directed_coherence_rate"][ss])}
        for key,value in values.items():
            array=np.full((n,)+np.asarray(value).shape[1:],np.nan);array[work]=value;output[name+"_"+key]=array
    return output
