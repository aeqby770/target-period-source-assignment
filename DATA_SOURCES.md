# Data sources

| Resource | Source and role |
| --- | --- |
| Native duckweed reporters | Watanabe et al. 2023, DOI 10.1093/plphys/kiad218; 777 measured inputs and 506 qualified foreground references. Optical foreground/background components provide reference training. |
| Single- and dual-reporter transfer | Watanabe et al. 2021, DOI 10.1093/pcp/pcab037. The single-reporter cohort uses Green-pass inputs; dual-reporter inputs use their complete recorded windows. |
| SCN sources | Shan et al. 2020, DOI 10.1016/j.neuron.2020.07.012; https://github.com/YongliShan/Shan_Neuron_2020 at commit 59a08d7ebf8e069be28b18d61814c792eb037a55. No explicit data redistribution license is stated upstream. SCN mixtures in the study were constructed computationally from the recorded traces. The upstream source stays with its authors; see the pinned commit for the data. |
| Coupled clocks | Wang et al. 2026, DOI 10.1038/s41467-025-68218-x; model source v1.1.0, DOI 10.5281/zenodo.17861530. References are realized finite-window phase periods. |
| Fetal ECG | Abdominal and Direct Fetal ECG Database 1.0.0, https://physionet.org/content/adfecgdb/1.0.0/, DOI 10.13026/C2RP4B, ODC Attribution 1.0. Cite Jezewski et al. 2012, DOI 10.1515/bmt-2011-0130, and Pollard et al. 2026, DOI 10.1038/s44360-026-00096-z. |

The package example uses only analytic signals and does not fetch or redistribute any of the above datasets. The Single, Dual and Native assays use published plant measurements. The SCN background-gain comparison uses remixed recordings. Controlled mixtures and the coupled-clock simulations supply known targets. Simultaneous ECG channels address a separate event-interval problem.

Software is licensed under MIT. Please follow the original citation, license and access conditions for each dataset and third-party program. Historical archives on earlier tags belong to the associated historical code.