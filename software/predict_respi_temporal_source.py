"""Predict with a fitted temporal-source model from current No and embedded parameters.

Raw input columns: trace_id, run, condition, x, signal_y. Keep whole peer cohorts
and actual observed timestamps. No calibration references are read at prediction.
"""
from pathlib import Path
import os
CONFIG = {"threads":os.cpu_count()}
os.environ["OMP_NUM_THREADS"] = str(CONFIG["threads"])
os.environ["OPENBLAS_NUM_THREADS"] = str(CONFIG["threads"])
os.environ["MKL_NUM_THREADS"] = str(CONFIG["threads"])
import argparse
import numpy as np
import pandas as pd
import torch
from respi_joint_generator import predict_temporal_source_file

parser = argparse.ArgumentParser(description=__doc__)
inputs = parser.add_mutually_exclusive_group(required=True)
inputs.add_argument("--input", type=Path, help="standardized raw No CSV or Parquet")
inputs.add_argument("--observation-cache", type=Path, help="existing complete No observation bundle; never rewritten")
parser.add_argument("--model", type=Path, required=True, help="embedded prediction parameters or full fitted temporal-source model")
parser.add_argument("--output", type=Path, required=True, help="prediction CSV; companion NPZ retains predictive period masses")
parser.add_argument("--cases", type=int, nargs="+", default=[0], help="actual model case IDs; default deployment0, never an automatic OOF replacement")
parser.add_argument("--input-time-unit", choices=["s","min","h","d"], help="raw timestamp unit; feature bundles must already use the model unit")
parser.add_argument("--device", choices=["cpu","cuda"], default="cpu")
parser.add_argument("--streaming", action="store_true")
parser.add_argument("--stream-rows-per-chunk", type=int, default=1024)
args = parser.parse_args()
if args.output.suffix.lower() != ".csv":
    parser.error("--output must name a CSV; its same-stem NPZ contains period masses")
torch.set_num_threads(CONFIG["threads"])
predict_temporal_source_file(args.model,args.output,input_path=args.input,
    observation_cache=args.observation_cache,cases=args.cases,input_time_unit=args.input_time_unit,
    device=args.device,streaming=args.streaming,stream_rows_per_chunk=args.stream_rows_per_chunk)
