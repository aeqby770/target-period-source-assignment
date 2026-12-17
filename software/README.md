# ReSPI | Reference-calibrated Source-specific Period Inference

ReSPI estimates the clock of a named source from a mixed recording. Calibration accepts
period marks, source-resolved waveforms, or both. A query includes the measured series,
its time grid and its observation group. It contains no reference signals.

## Install and run

From the checkout root, run `python -m pip install ./software` with Python 3.11+
and `python examples/clock_invariance_example.py` in a fresh directory.
The example calibrates on constructed reference runs and tests the mixed traces:

~~~bash
python -m respi predict --input respi_demo/mixed.csv --model respi_demo/calibration.npz --input-time-unit h --output respi_demo/replayed.csv
~~~

For your own recordings use a model calibrated for the same assay. A new fit
uses case 0; a distributed study file can have another case index. For example,
with your own fitted_model.npz and matching long table:

~~~bash
python -m respi predict --input input.csv --model fitted_model.npz --input-time-unit h --output prediction.csv
~~~

The input CSV or Parquet table has columns
trace_id, run, condition, x and signal_y. Supply one row per observed time in each
trace. Assign the same run to jointly observed replicates, preserving all members.
A condition is a report label only. The time units are s, min, h or d.
For a detector-based model, keep the associated joblib file alongside its model.
Load model and detector files only from trusted sources.

~~~python
import pandas as pd
import respi

model = respi.load("fitted_model.npz", case=0)
data = pd.read_csv("input.csv")
prediction = respi.predict(model, data, input_time_unit="h")
respi.write_predictions(prediction, "prediction.csv")
~~~

## How the calibrated period is obtained

The continuous model uses the projective source-clock law. At every candidate pair it
fits temporal subspaces after removing the linear nuisance trend. The unordered clock
mass is normalized before a signed assignment of the two sources. A second coordinate
system uses the within-group contrast and the group mean. Its contribution follows
from the relative contrast energies of the two calibration channels. Where those
channels are unavailable the model uses the paired temporal geometry. The one-source
case uses a single carrier field.

At a fixed identifiable clock pair, projecting out the companion removes its arbitrary
gain. At rank zero for the shared nuisance, the target's contrast cancels any common
additive waveform at observed times. A common time-varying part of the target can also
be removed in this limit. Coincident clocks identify the sum, not a unique decomposition.
The harmonic gain readout uses a symmetric minimum-energy split on the diagonal.
All supported periods are retained. No run names, cross-condition correspondences
or dataset-specific coefficients are supplied at inference.

A group mean and individual deviations have different sources of information.
The fitted period law uses two orthogonal corrections when training references
have more within-group variation than the carrier estimates. A peak distribution
from differences between observations supplies the group shift. Within a run,
a ridge direction combines Fourier phases with residual power. The calibration
uses correlations on omitted training runs obtained from the block hat matrix.
When the evidence for a displacement vanishes, its coefficient is zero. A group
with only one member has no contrast correction. Keep the experimental time
origin fixed across recordings and supply all observations of a group together.

The continuous period CDF is moved by a monotone map fixing both endpoints.
Its transported quantiles give the point estimate and intervals. Posterior
arrays contain the corresponding bin masses; use the supplied quantiles rather
than treating the mass within a transported bin as uniform again. Harmonic
amplitudes and phases describe the fitted signal in observation time and do
not use this reporter-period calibration. Predictions need the matching
distributed coefficients, including transport_gains and transport_direction.

Each continuous record returns a posterior median, 90% and 95% intervals, activity,
rhythmicity, a phase trajectory, a fundamental RMS amplitude envelope, a waveform,
the log-envelope decay slope and angular-frequency uncertainty. The NPZ retains
the full period distributions. Group initial moments summarize decoded coefficients;
they are not shared phases. The five power cells summarize relative carrier power.
Phase and amplitude are integrated over the full support; the compatibility fields
for quadrature mass describe coverage of the active support. Missing-source periods
use the uniform component of the clock law. Treatment contrasts are differences
between means of the declared individual medians.

The separate event likelihood handles marked events with finite recording windows,
gamma renewal times and Poisson clutter. Synchronous leads share one event source;
the reported time is the window-level interval in seconds. Preserve all leads.

## Calibrate on a new system

~~~powershell
python -m respi fit --observations observations.npz --references references.npz --model fitted_model.npz --maxiter 900
~~~

For N records, L times, R runs and P candidate periods, observations.npz contains
signal and mask of shape [N,L], time [L] in the model unit, tau_selected [N],
period [P] in ascending order, trace_id and zero-based run_index [N], run_names [R]
and the scalar time_unit. Use the physical origin of the recording as time zero.
The mask, not a padded value, identifies missing observations.

The references dictionary declares training [N] (bool), source_id [N] and unit [N].
It may supply reference and qualified [N], background_reference, background_qualified,
background_source_id, foreground_waveform and background_waveform [N,L] with missing
samples as NaN. Optional foreground_waveform_allowed and background_waveform_allowed
masks explicitly delimit allowed training channels. Keep an unavailable waveform
row entirely NaN. Scalar labels must be in the same units as the support.

Use --single for one source. The API is model, summary = respi.fit(observations,
references, background=True), then respi.save(model, "fitted_model.npz"). A new fit
is stored as case 0. --checkpoint writes the fitted continuous parameter state.
The benchmark commits each complete case atomically. A case is a calibration
partition. Choose it by measurement design, never by its test error.

For an event fit, supply prepared source ownership, times, event counts and mark
probabilities via events=, with the allowed detector calibration in event_parameters=.
The fit CLI equivalents are --events and --event-calibration.

## Computing

The design matrices are shared by time grid and mask. Complete groups are processed
together. The linear fields use PyTorch and select CUDA when capacity is available.
Set RESPI_DEVICE=cpu or RESPI_DEVICE=cuda to select a backend explicitly.
The same projection and clock law is used on both. Model files contain parameters
only. The distributed example does not contain the original observations or test labels.
