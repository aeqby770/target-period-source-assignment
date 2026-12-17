"""ReSPI: one source-conditioned API for continuous traces and shared marked events."""
from pathlib import Path
import argparse
import json
import os
import numpy as np
import pandas as pd

__all__=["fit","predict","load","save","write_predictions","main"]


def load(path,case=0):
    """Load prediction parameters only from an explicitly selected current source model."""
    from respi_source_graph import source_graph_parameter_model
    path=Path(path)
    with np.load(path,allow_pickle=False) as archive:
        model=source_graph_parameter_model(archive,cases=[int(case)])
    if str(model["source_encoder_training"])!="unified_source_graph_reference_trajectory":
        raise ValueError("Use a current ReSPI source-model archive with this entry.")
    model["model_directory"]=np.asarray(str(path.resolve().parent))
    return model


def save(model,path):
    """Write the existing source-graph parameter format; observations/references are omitted."""
    from respi_source_graph import source_graph_parameter_model
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    parameters=source_graph_parameter_model(model)
    np.savez_compressed(path,**parameters)


def fit(observations,references,*,background=True,maxiter=900,streaming=False,
        stream_rows_per_chunk=512,events=None,event_parameters=None,checkpoint_path=None,progress=False):
    """Fit the current kernels with explicit legal training/source/unit declarations."""
    from respi_source_graph import GRAPH_SCHEMA,prepare_source_graph_observations,_weights,source_event_window_geometry
    from respi_joint_trajectory import population_student_period_prior
    from respi_quotient import LAW,fit_reference_trajectory
    obs=dict(observations);n=len(obs["trace_id"])
    training=np.asarray(references["training"],bool)
    reference=np.asarray(references.get("reference",np.full(n,np.nan)),float)
    qualified=np.asarray(references.get("qualified",np.isfinite(reference)),bool)
    source=np.asarray(references["source_id"]).astype(str);unit=np.asarray(references["unit"]).astype(str)
    if events is None:
        bg_reference=np.asarray(references.get("background_reference",np.full(n,np.nan)),float)
        bg_qualified=np.asarray(references.get("background_qualified",np.isfinite(bg_reference)),bool)
        fg_wave=np.asarray(references.get("foreground_waveform",np.full_like(obs["signal"],np.nan,dtype=float)),float)
        bg_wave=np.asarray(references.get("background_waveform",np.full_like(obs["signal"],np.nan,dtype=float)),float)
        fg_allowed=training&np.isfinite(fg_wave).any(axis=1)
        bg_allowed=training&np.isfinite(bg_wave).any(axis=1)
        if "foreground_waveform_allowed" in references:fg_allowed&=np.asarray(references["foreground_waveform_allowed"],bool)
        elif np.any(qualified&np.isfinite(reference)):fg_allowed&=qualified&np.isfinite(reference)
        if np.any(bg_qualified&np.isfinite(bg_reference)):bg_allowed&=bg_qualified&np.isfinite(bg_reference)
        bg_allowed&=np.asarray(references.get("background_waveform_allowed",np.ones(n,bool)),bool)
        fg=np.flatnonzero(fg_allowed);bg=np.flatnonzero(bg_allowed)
        parameters,summary=fit_reference_trajectory(prepare_source_graph_observations(obs),training=training,
            reference=reference,qualified=qualified,fg_rows=fg,fg_values=fg_wave[fg],bg_reference=bg_reference,
            bg_qualified=bg_qualified,bg_rows=bg,bg_values=bg_wave[bg],
            initial_parameters={"directed_background_enabled":bool(background)},source_id=source,unit=unit,
            bg_source_id=np.asarray(references.get("background_source_id",source)).astype(str),
            maxiter=maxiter,checkpoint_path=checkpoint_path,progress=progress,streaming=streaming,
            stream_rows_per_chunk=stream_rows_per_chunk)
        tau,count=np.unique(np.asarray(obs["tau_selected"])[training],return_counts=True)
        parameters["noise_tau"]=float(tau[np.argmax(count)])
        family="continuous";formula=LAW
    else:
        from respi_event_observation import fit_peak_renewal_quality
        obs["period"]=np.asarray(events["period"],float)
        owner=np.asarray(events["source_index"],int);g=len(events["source_id"])
        origin,duration=source_event_window_geometry(obs)
        known=training&qualified&np.isfinite(reference)
        count=np.bincount(owner[known],minlength=g)
        total=np.bincount(owner[known],weights=reference[known],minlength=g)
        target=np.divide(total,count,out=np.zeros(g),where=count>0);legal=np.flatnonzero(count>0)
        ids,first=np.unique(owner,return_index=True);np.testing.assert_array_equal(ids,np.arange(g))
        weight=_weights(source[first[legal]],unit[first[legal]])
        raw=event_parameters
        quality,calibration=fit_peak_renewal_quality(
            events["source_event_time"][0,legal]-origin[legal,None],events["source_event_count"][0,legal],
            target[legal],duration[legal],weight,float(np.asarray(raw["renewal_RR_variance"]).ravel()[0]),
            float(np.asarray(raw["renewal_timing_variance"]).ravel()[0]),
            float(np.asarray(raw["renewal_detector_precision"]).ravel()[0]),
            float(np.asarray(raw["renewal_detector_recall"]).ravel()[0]),maxiter=maxiter,progress=progress,
            mark_probability=events["source_event_probability"][0,legal])
        prior,prior_summary=population_student_period_prior(obs["period"],reference,known,source,unit)
        parameters=dict(quality,period=obs["period"],schema=GRAPH_SCHEMA,topology="shared_event_source",
            observation_factor_kind="finite_window_marked_gamma_renewal_poisson_clutter",
            source_graph_generation="reference_source_graph_event_factor",
            source_period_readout="continuous_CDF_source_period_median",foreground_period_prior=prior,
            foreground_null=quality["event_uninformative_probability"],noise_tau=0.)
        parameters.update({"renewal__"+key:np.asarray(value) for key,value in raw.items()})
        summary={"population_prior":prior_summary,"event_quality_calibration":calibration,"query_reference_rows_used":0}
        family="finite_window_marked_gamma_renewal_poisson_clutter";formula="reference_source_graph_marked_renewal"
    model={"schema":np.asarray(GRAPH_SCHEMA),"algorithm":np.asarray("ReSPI"),"period":np.asarray(obs["period"]),
        "time_unit":np.asarray(str(obs["time_unit"])),"case_index":np.asarray([0]),
        "source_transfer_operator":np.asarray("reference_source_graph"),
        "source_encoder_training":np.asarray("unified_source_graph_reference_trajectory"),
        "source_observation_grouping":np.asarray("shared_within_run" if events is not None else "independent_records"),
        "source_graph_formula_version":np.asarray(formula),"observation_family":np.asarray(family),
        "readout_kind":np.asarray("continuous_CDF_source_period_median")}
    model.update({"graph_parameter__"+key:np.asarray(value)[None] for key,value in parameters.items()})
    return model,summary


def predict(model,observations,*,case=None,input_time_unit=None,streaming=False,events=None):
    """Infer from current observations and embedded parameters; return named source arrays."""
    from respi_source_graph import predict_source_graph
    if isinstance(model,(str,Path)):model=load(model,0 if case is None else case)
    cases=None if case is None else [int(case)]
    if not isinstance(observations,pd.DataFrame):
        observations=dict(observations,period=np.asarray(model["period"]))
    return predict_source_graph(observations,model,cases=cases,device="cpu",input_time_unit=input_time_unit,
        streaming=streaming,event_observation=events)


def write_predictions(result,path):
    """CSV holds scalar source readouts; same-stem NPZ retains full distributions/trajectories."""
    path=Path(path)
    if path.suffix.lower()!=".csv":raise ValueError("Output must name a CSV; its companion NPZ retains full distributions.")
    path.parent.mkdir(parents=True,exist_ok=True)
    n=len(result["trace_id"]);cases=np.asarray(result["case_index"])
    table=pd.DataFrame({"case_index":np.repeat(cases,n),"trace_id":np.tile(result["trace_id"],len(cases)),
        "run":np.tile(result["run_names"][result["run_index"]],len(cases)),
        "period":np.asarray(result["estimate"]).reshape(-1),
        "cohort_mean":np.asarray(result["group_mean"])[:,result["run_index"]].reshape(-1),
        "deviation":np.asarray(result["deviation"]).reshape(-1),"time_unit":str(result["time_unit"])})
    for source in ("foreground","background"):
        for name in ("period_point_estimate","period_sd","active_prob","rhythmicity_prob"):
            key=source+"_"+name
            if key in result:table[key]=np.asarray(result[key]).reshape(-1)
        key=source+"_period_interval_95"
        if key in result:
            interval=np.asarray(result[key]).reshape(-1,2)
            table[source+"_period_low95"]=interval[:,0];table[source+"_period_high95"]=interval[:,1]
    for key in ("informative_probability","posterior_standard_deviation","event_peak_count"):
        if key in result:table[key]=np.asarray(result[key]).reshape(-1)
    table.to_csv(path,index=False,encoding="utf-8",lineterminator="\n")
    np.savez_compressed(path.with_suffix(".npz"),**result)
    return table


def _npz(path):
    with np.load(path,allow_pickle=False) as archive:return dict(archive)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest="command",required=True)
    train=commands.add_parser("fit",help="fit current source factors from an observation/reference NPZ pair")
    train.add_argument("--observations",type=Path,required=True);train.add_argument("--references",type=Path,required=True)
    train.add_argument("--model",type=Path,required=True);train.add_argument("--single",action="store_true")
    train.add_argument("--events",type=Path);train.add_argument("--event-calibration",type=Path)
    train.add_argument("--maxiter",type=int,default=900);train.add_argument("--streaming",action="store_true")
    train.add_argument("--checkpoint",type=Path);train.add_argument("--threads",type=int,default=os.cpu_count())
    query=commands.add_parser("predict",help="predict with explicit current ReSPI model parameters")
    query.add_argument("--input",type=Path,required=True);query.add_argument("--model",type=Path,required=True)
    query.add_argument("--output",type=Path,required=True);query.add_argument("--case",type=int,default=0)
    query.add_argument("--input-time-unit",choices=["s","min","h","d"]);query.add_argument("--events",type=Path)
    query.add_argument("--streaming",action="store_true");query.add_argument("--threads",type=int,default=os.cpu_count())
    args=parser.parse_args(argv)
    inputs=([args.observations,args.references,args.events,args.event_calibration] if args.command=="fit" else
        [args.input,args.model,args.events])
    protected={path.resolve() for path in inputs if path is not None}
    outputs=([args.model] if args.command=="fit" else [args.output,args.output.with_suffix(".npz")])
    if args.command=="fit" and args.checkpoint is not None:
        if args.model.resolve()==args.checkpoint.resolve():parser.error("Choose distinct checkpoint and model outputs.")
        outputs.append(args.checkpoint)
    if any(path.resolve() in protected for path in outputs):
        parser.error("Choose output paths distinct from observations, references, event calibration and model inputs.")
    import torch,numba
    from threadpoolctl import threadpool_limits
    torch.set_num_threads(args.threads);numba.set_num_threads(args.threads)
    with threadpool_limits(limits=args.threads):
        if args.command=="fit":
            model,summary=fit(_npz(args.observations),_npz(args.references),background=not args.single,
                maxiter=args.maxiter,streaming=args.streaming,checkpoint_path=args.checkpoint,progress=True,
                events=None if args.events is None else _npz(args.events),
                event_parameters=None if args.event_calibration is None else _npz(args.event_calibration))
            save(model,args.model);print(json.dumps(summary),flush=True)
        else:
            source=(_npz(args.input) if args.input.suffix.lower()==".npz" else
                pd.read_parquet(args.input) if args.input.suffix.lower() in {".parquet",".pq"} else
                pd.read_csv(args.input,encoding="utf-8-sig"))
            result=predict(load(args.model,args.case),source,input_time_unit=args.input_time_unit,
                streaming=args.streaming,events=None if args.events is None else _npz(args.events))
            table=write_predictions(result,args.output)
            print("ReSPI",len(table),"records",str(args.output),str(args.output.with_suffix(".npz")),flush=True)


if __name__=="__main__":main()
