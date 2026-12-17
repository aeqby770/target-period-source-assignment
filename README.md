# ReSPI

Two oscillators contribute to a recording. If one grows brighter, the strongest peak can move even when both periods stay fixed. **ReSPI estimates the period of a specified source** from these mixed signals. It learns how to assign periods to sources from reference runs in which the source periods or waveforms are known.

![A pair of candidate periods can be assigned to the two sources in either order. The two probabilities add up to the probability of the pair.](docs/workflow.svg)

A mixed trace may support periods of 24 and 25 hours equally well in either order. Phase, harmonic shape and reference measurements help identify which period belongs to the target. When several traces were recorded together, ReSPI also uses the differences between each trace and the run mean. [See the full method diagram](docs/period_inference.svg).

## Run the example

Use Python 3.11 or later. From a terminal:

```sh
git clone https://github.com/aeqby770/target-period-source-assignment.git respi
cd respi
python -m pip install ./software
python examples/mixed_rhythms.py
```

The [example](examples/mixed_rhythms.py) generates its own signals. In the first experiment, the companion gets brighter across four runs while the target period stays fixed. In the next two runs, the target period increases by two hours. A second experiment introduces a time-varying background shared by all traces and omits some observations.

Open `respi_demo/periods.csv` and average the `period` column within each run. The first four means should be close to 21.25 h and the final two close to 23.25 h. These values refer to the first, simulated experiment.

To repeat the prediction with the saved calibration:

```sh
python -m respi predict --input respi_demo/mixed.csv --model respi_demo/calibration.npz --input-time-unit h --output respi_demo/replayed.csv
```

The example creates a new `respi_demo` directory each time. Run it from a fresh directory if you want to keep previous results. For CPU settings, short Windows paths and a comparison of the two CSV files, see [Running ReSPI](software/REPRODUCING.md).

## Analyze a recording

Fit a model with references from your assay. For each new run, provide the mixed traces together, with one row per observation:

| Column | Value |
| --- | --- |
| `trace_id` | Unique identifier for the trace |
| `run` | Identifier shared by traces recorded together |
| `condition` | Experimental condition, used to group results |
| `x` | Observation time in the declared unit |
| `signal_y` | Measured signal |

Keep the original observation times and omit missing samples. For a treatment comparison, average the estimated periods within each run before comparing runs. To assess cell-to-cell differences, compare individual estimates with resolved measurements.

[Calibration and prediction](software/README.md) · [Data sources](DATA_SOURCES.md) · [Software citation](CITATION.cff) · [MIT license](LICENSE)
