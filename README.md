# ReSPI

**Reference-calibrated source-specific period inference** estimates the period of a named reporter from mixed light. Use a set of calibration runs where the reporters have been measured separately. In each new run, give ReSPI the total light from all the cells measured together.

![Training uses resolved references. At prediction, mixed light alone supplies candidate pairs, reporter orders and run and cell corrections.](docs/workflow.svg)

## Try the whole route on a CPU

Start from a fresh checkout with Python 3.11 or later (tested with 3.12). The example constructs its own signals. You don't need to download data, fit a study cohort, or have a GPU.

On Windows, start from a short local path. Deeply nested ZIP extraction folders can trigger `WinError 206` while building a wheel. If that happens, put the checkout in a short folder such as `D:\respi` and run the install there.

```bash
git clone https://github.com/aeqby770/target-period-source-assignment.git respi
cd respi
python -m pip install ./software
python examples/clock_invariance_example.py
```

To select the CPU on a machine that also has CUDA, set `RESPI_DEVICE=cpu` before running Python (PowerShell: `$env:RESPI_DEVICE = "cpu"`; bash: `export RESPI_DEVICE=cpu`). For a clean environment, start with [installation and checks](software/REPRODUCING.md).

The first example fits on eight calibration runs and predicts **72 traces from six held-out runs**. Compare the first four runs, which change only the brightness of the companion, with the last two, where the clock also slows by two hours. The second example uses a shared, nonstationary background and missing observations. Both are constructed demonstrations, not experimental results.

The script writes a new `respi_demo/` directory. Keep it for the next command. To repeat the fit, use a fresh working directory.

| File | What to look for |
| --- | --- |
| `mixed.csv` | One row per observed time; no reference periods or resolved channels. |
| `calibration.npz` | Parameters for the first example, case 0. |
| `periods.csv` | Target and companion estimates, run means, individual deviations and intervals. |
| `periods.npz` | Corresponding distributions and trajectories. |

Replay the constructed test set with the installed command:

```bash
python -m respi predict --input respi_demo/mixed.csv --model respi_demo/calibration.npz --input-time-unit h --output respi_demo/replayed.csv
```

Read the `period` column. For this example the first four run means are approximately 21.25 hours and the last two approximately 23.25 hours. Do not use these demonstration coefficients on biological data.

## Use your own recordings

1. **Calibrate on your assay.** Use separate reference measurements from the training runs. The [API and array formats](software/README.md) describe both waveform and period references.
2. **Keep whole runs together.** Prepare a long table with `trace_id,run,condition,x,signal_y`. Keep the original times and omit unobserved samples. A condition label identifies a reporting group; it is not a predictor.
3. **Choose a readout.** For a treatment screen, compare run means against matched controls at the intended recording duration. If you need the ordering of individual cells or the lag between reporters, verify those quantities against resolved measurements. A good run mean can coexist with poorly resolved cell differences.

## Why estimate an order as well as periods?

Two sinusoidal components can trade labels without changing their sum. ReSPI separates the amount of evidence for a candidate pair from the probability of each reporter order. Calibration also determines how much to use differences from the group mean. Where reference periods are available, a shared shift and a centered cellular correction adjust the marginal medians.

See [reproduction notes](software/REPRODUCING.md), [data sources](DATA_SOURCES.md), and the [MIT license](LICENSE). The current package uses `respi` as its public entry point. Historical experiments and release assets have their own input and model formats; use the code at the corresponding tag to reproduce them.