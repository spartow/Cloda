# Robustness artifact reconstruction notes

The current TNSE supplementary material states that `experiments/reviewer_robustness.py` and three generated CSV files are part of the source bundle, but those four files were absent from the archived project ZIPs supplied for packaging.

This package reconstructs that missing experiment from the **current supplementary source/PDF and the existing Fig. S2**. The reconstructed script implements the equations and settings stated in Sec. XI exactly:

- imperfect audit sensitivity: `R=0.40`, `p0=0.10`, `B=4`, sensitivities `c={0.6,0.8,1.0}`, a 5001-point deviation-frequency sweep, and floors at `0.9`, `1.0`, and `1.1` times the analytic frontier;
- coalition-family feasibility: `N=100`, coalition size `5`, `K={1,2,4,6,8,10,12,16,20}`, disjoint/random/two-node-shared-core families, and 80 random-family draws;
- asymmetric attacker: initial trust `(0.995,0.80,0.60)`, update rates `(0.05,0.15,0.35)`, raw-share trigger `0.02`, `c=0.8`, `R=0.40`, 500 independent 2000-epoch runs, and an enforced floor of `1.05 q_req`.

Because the original missing script and its original RNG state were not recoverable, the reconstruction records deterministic seeds explicitly in `reviewer_robustness.py`. These are **reconstruction seeds**, not a claim about the unavailable original seed history. They are fixed so that the reconstructed Monte Carlo batches reproduce the numerical summaries and Fig. S2 points reported in the current supplementary material to the printed precision.

Running:

```bash
python experiments/reviewer_robustness.py
```

regenerates:

- `data/sensitivity_robustness.csv`
- `data/coalition_feasibility.csv`
- `data/asymmetric_coalition.csv`
- `figures/fig_robustness_feasibility.png`
- `figures/fig_robustness_feasibility.pdf`

The script contains assertions for every robustness number explicitly printed in Sec. XI; it exits with an error if any of those values fail to reproduce.
