# ReSPI: calibration and prediction

ReSPI estimates a target period from a mixed time series. Calibration runs supply known periods, resolved waveforms or both. For prediction, supply all mixed traces recorded in the same run together.

## Fit a model

From the repository root, install the package with `python -m pip install ./software`. The [worked example](../examples/mixed_rhythms.py) constructs the two input dictionaries in memory. You can also pass them to the command line as NumPy archives.

```sh
python -m respi fit --observations observations.npz --references references.npz --model fitted_model.npz --maxiter 900
```

For a single source, add `--single`. A new calibration is stored as case 0. For a study model, choose the case that matches the experimental design.

### Observations

For *N* traces sampled on a grid of *L* times, with *R* runs and *P* candidate periods:

| Key | Shape | Meaning |
| --- | --- | --- |
| `signal`, `mask` | N × L | Measured values and a Boolean indicator of observed samples |
| `time` | L | Sampling times relative to the experimental time origin |
| `time_unit` | scalar | s, min, h or d |
| `period` | P | Candidate periods in ascending order, in the same unit |
| `trace_id`, `run_index` | N | Unique trace identifier and zero-based run index |
| `run_names` | R | Run labels |
| `tau_selected` | N | Noise correlation time for each trace; the example uses zero |

### References

Supply `training` (Boolean), `source_id` and `unit` for all *N* traces. For measured periods, use `reference` and `qualified` for the target, with `background_reference`, `background_qualified` and `background_source_id` for the companion. Periods share the unit of the candidate grid.

Resolved signals go in `foreground_waveform` and `background_waveform`, each of shape *N* × *L*. Mark missing samples with NaN. Use an entire row of NaN for an unavailable channel. The optional `foreground_waveform_allowed` and `background_waveform_allowed` masks specify which channels can contribute to calibration.

In Python:

```python
import respi

model, summary = respi.fit(observations, references, background=True)
respi.save(model, "fitted_model.npz")
```

## Predict from a mixed recording

Use a CSV or Parquet file with one row per observation. The columns are `trace_id`, `run`, `condition`, `x` (time) and `signal_y` (measurement). Traces from the same run share a run identifier. The condition labels group the results. Keep the experimental time origin consistent across recordings.

```sh
python -m respi predict --input input.csv --model fitted_model.npz --input-time-unit h --output prediction.csv
```

The equivalent call in Python is:

```python
import pandas as pd
import respi

model = respi.load("fitted_model.npz", case=0)
data = pd.read_csv("input.csv")
prediction = respi.predict(model, data, input_time_unit="h")
respi.write_predictions(prediction, "prediction.csv")
```

## Read the estimates

The `period` column is the median of the calibrated period distribution. Use the reported 90% and 95% intervals for uncertainty. The companion NPZ file contains the distributions, phase trajectories and amplitude envelopes. Calibration moves the quantiles while keeping the ends of the period grid fixed. Recovering a median from the bin centers can therefore give a slightly different value.

For treatment effects, first average the individual medians within each run. Comparing those averages gives equal weight to runs of different sizes. To study variation among cells, examine the deviations within each run separately.

## How ReSPI assigns periods

A harmonic fit measures how much variation one candidate period explains after fitting its companion. Each unordered pair receives a probability. A second score divides that probability between the two possible assignments. When the two periods coincide there is only one assignment.

In repeated measurements, subtracting the run mean removes a shared waveform. The amount of energy left in each reference channel determines the weight given to that representation. With measured reference periods, ReSPI can also correct the mean period of a run and adjust the spread among its members. The individual corrections sum to zero before clipping. A single trace has no within-run contrast.

Phase and amplitude describe the waveform in observation time. The separate event model estimates the mean interval in seconds from simultaneous leads. For event fits, provide the event times, counts, source ownership and mark probabilities through `events=`, and the detector calibration through `event_parameters=`. The command-line options are `--events` and `--event-calibration`. Keep the detector file beside its model and load only trusted serialized files.

Set `RESPI_DEVICE=cpu` or `RESPI_DEVICE=cuda` to select a backend. Traces with the same time grid and mask share their design matrices.
