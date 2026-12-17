# Running ReSPI

Create a virtual environment in the repository root with `python -m venv .venv`. Activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in bash.

```sh
python -m pip install ./software
python -m respi --help
python examples/mixed_rhythms.py
```

For a CPU run, set `$env:RESPI_DEVICE = "cpu"` in PowerShell or `export RESPI_DEVICE=cpu` in bash before running Python. On Windows, building a wheel in a deeply nested directory can cause `WinError 206`. Use a short checkout path such as `D:\respi`.

## Compare two predictions

The first simulation uses eight calibration runs and six test runs. Each run has twelve traces. The example saves the fitted parameters in `respi_demo/calibration.npz` and writes the 72 test traces to `respi_demo/mixed.csv`. To read the same traces through the command line:

```sh
python -m respi predict --input respi_demo/mixed.csv --model respi_demo/calibration.npz --input-time-unit h --output respi_demo/replayed.csv
```

In Python, match the trace identifiers before comparing the output files:

```python
import pandas as pd

def read_periods(name):
    return pd.read_csv(f"respi_demo/{name}.csv").set_index("trace_id").sort_index()

original = read_periods("periods")
replayed = read_periods("replayed")
pd.testing.assert_frame_equal(original, replayed, rtol=1e-7, atol=1e-7)
print(replayed.groupby("run").period.mean())
```

Each row of `periods.csv` contains the estimates for one trace. The corresponding distributions and trajectories are in `periods.npz`. The second simulation prints the effect of changing the gain of a shared background and the effect of a two-hour increase in the target period.

## Reproducing the study

The [source index](../DATA_SOURCES.md) identifies the recordings and simulation models. Supplementary Files 3–9 contain the figure data, analysis scripts and fitted parameters. Extract them into one directory, then follow the instructions in `ReSPI/README.md`. Replotting uses the supplied arrays. A full refit also requires the original recordings, calibration partitions and comparison software.

The study models record the source identifier `44bdfd40a82fb7fe45d02d17c5dac5f827d76135fe324d65c50557eebd9c26c1`. This identifies the source snapshot used for fitting. Cite the Git commit for the checkout you run. Earlier study scripts use the data layout of their corresponding release.
