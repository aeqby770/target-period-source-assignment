# Recordings and simulations

## Plant reporters

- **Single and Dual.** [Watanabe et al. (2021)](https://doi.org/10.1093/pcp/pcab037) recorded luminescence from duckweed cells. Single uses green-pass measurements. Dual uses the unfiltered signal as input and the two resolved reporters as references.
- **Native.** [Watanabe et al. (2023)](https://doi.org/10.1093/plphys/kiad218) measured the response to genetic and osmotic perturbations. The analysis includes 777 cells, of which 506 had an eligible clock-reporter period.

## Neural rhythms

The mouse suprachiasmatic nucleus recordings come from [Shan et al. (2020)](https://doi.org/10.1016/j.neuron.2020.07.012). We combined recorded waveforms computationally to vary the contribution of a shared background. The source traces are available in the [authors’ repository](https://github.com/YongliShan/Shan_Neuron_2020/tree/59a08d7ebf8e069be28b18d61814c792eb037a55).

## Simulations

The controlled mixtures vary the target period, companion amplitude and sampling window. The coupled oscillators use the model of [Wang et al. (2026)](https://doi.org/10.1038/s41467-025-68218-x), [code version 1.1.0](https://doi.org/10.5281/zenodo.17861530). The reference periods for each window come from its simulated phase trajectories.

The [example](examples/mixed_rhythms.py) constructs a separate set of signals locally.

## Cardiac intervals

The event model uses the [Abdominal and Direct Fetal ECG Database 1.0.0](https://physionet.org/content/adfecgdb/1.0.0/) ([DOI](https://doi.org/10.13026/C2RP4B), ODC Attribution 1.0). The four simultaneous abdominal leads belong to one interval estimate per window. Please cite [Jezewski et al. (2012)](https://doi.org/10.1515/bmt-2011-0130) and [Pollard et al. (2026)](https://doi.org/10.1038/s44360-026-00096-z).

The MIT license covers the ReSPI software. Each dataset and third-party method retains its own access and attribution terms.
