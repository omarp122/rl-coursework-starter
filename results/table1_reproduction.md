Table 1 reproduction (test set, %, mean ± 95% CI over seeds). Paper: Demirel et al. 2023, Table 1.

| method      | source   | VEB_acc    | VEB_sen    | VEB_spe    | VEB_ppr    | SVEB_acc   | SVEB_sen   | SVEB_spe   | SVEB_ppr   | flops_reduction   |   n_seeds |
|:------------|:---------|:-----------|:-----------|:-----------|:-----------|:-----------|:-----------|:-----------|:-----------|:------------------|----------:|
| Baseline-Fs | paper    | 98.9       | 96.1       | 99.2       | 93.2       | 96.5       | 66.5       | 98.1       | 61.1       | 1.0x              |           |
| Baseline-Fs | ours     | 98.6 ± 0.2 | 95.6 ± 1.2 | 98.9 ± 0.3 | 90.7 ± 2.1 | 96.9 ± 0.4 | 63.9 ± 1.9 | 98.6 ± 0.5 | 70.0 ± 6.8 | 1.0x              |         5 |
| Adaptive    | paper    | 97.6       | 92.1       | 98.2       | 85.2       | 97.2       | 62.1       | 98.9       | 75.2       | 7.3x              |           |
| Adaptive    | ours     | 97.8 ± 0.4 | 92.6 ± 1.7 | 98.3 ± 0.3 | 85.8 ± 2.1 | 97.1 ± 0.2 | 59.7 ± 2.8 | 99.0 ± 0.2 | 75.0 ± 4.5 | 6.9 ± 2.0x        |         5 |
