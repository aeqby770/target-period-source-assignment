# Running ReSPI from source

The current project metadata is in [pyproject.toml](pyproject.toml). The installed program is `respi` (equivalently `python -m respi`). Run the example from the checkout root, outside the software directory, so imports resolve to the installed package.

## Isolated environment

With Python 3.12, run `python -m venv .venv`, then activate it:

- Windows PowerShell: `.\.venv\Scripts\Activate.ps1`
- macOS or Linux: `source .venv/bin/activate`

```bash
python -m pip install ./software
python -m respi --help
python examples/clock_invariance_example.py
python -m respi predict --input respi_demo/mixed.csv --model respi_demo/calibration.npz --input-time-unit h --output respi_demo/replayed.csv
```

Alternatively, with uv on Windows: `uv venv --python 3.12`, activate that environment and use `uv pip install --torch-backend cpu ./software` for an explicit CPU build of PyTorch. A CUDA installation is optional. The source example uses no private files or downloaded calibration models.

## What a successful replay means

The example fits a deterministic constructed recording, stores the calibration, then predicts again using only the six held-out runs from the CSV. It checks the individual periods against the original in-memory predictions. The command above makes an independent CLI call from the saved input and parameters. From the checkout root, this compares the two CSV outputs after matching by trace ID:

```python
import pandas as pd

base = pd.read_csv("respi_demo/periods.csv").set_index("trace_id").sort_index()
test = pd.read_csv("respi_demo/replayed.csv").set_index("trace_id").sort_index()
pd.testing.assert_frame_equal(base, test, rtol=1e-7, atol=1e-7)
print(test.groupby("run").period.mean())
```

The second, shared-background example reports the two gain-only differences and two changes after adding two hours to the target. The recovered changes can be smaller than the imposed ones. The example checks software behavior; biological accuracy requires a separate experiment.

## Applying the method to a new study

Keep both colors and the total signal in independent calibration runs. Check timing, units, reporter order and the grouping of simultaneously recorded cells. For the evaluation, keep test references out of calibration even if the cells are measured on the same day. Choose a recording duration before evaluating treatment effects.

- Use the [fitting and prediction interfaces](README.md) for new reference data. A new fit produces case 0. Study models may contain different case identifiers.
- Compare complete experimental runs. An average across all cells gives bigger runs more weight than an average of run means.
- Check both signs of the within-cell period gap. A rule that always picks the longer period can score well if the reverse order is rare.
- For a common background, compare other estimators after the same centering operation. A zero shift under changed background gain tests stability, not closeness to the isolated signal.

## Study scope

The installable package and the constructed example are self-contained. The accompanying study archives separate the fit parameters, tabulated measurements and plotting scripts from this public checkout. The original observations, reference permissions, masks and fold definitions are needed for a biological refit. See the [source index](../DATA_SOURCES.md). The cardiac interval example in the study uses a separate event likelihood.

For clarity, the frozen software identifier used to prepare this code is `44bdfd40a82fb7fe45d02d17c5dac5f827d76135fe324d65c50557eebd9c26c1` (the manifest covers the study source snapshot, not the Git tree). The version in the project metadata is unchanged. Use the commit ID to identify the software revision. The older experimental scripts retained for provenance are outside the installed API and are not the reproduction entry point for this study.