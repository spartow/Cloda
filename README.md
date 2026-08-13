# CLODA TNSE reproducibility package

This archive contains the executable code, tests, result tables, public-network inputs, figures, and manuscript-source snapshot associated with **CLODA: Closed-Loop Deterrence Analysis for Auditable Multi-Agent Governance Networks**.

## Contents

- `experiments/generate_results.py` — mechanism-level simulations and synthetic-network results.
- `experiments/empirical_networks.py` — Bitcoin-Alpha, Bitcoin-OTC, and Wiki-RfA empirical-network experiments.
- `experiments/generate_workflow_figure.py` — workflow figure generator.
- `experiments/reviewer_robustness.py` — imperfect-sensitivity, coalition-family-feasibility, and heterogeneous non-stationary attacker checks from Supplement Sec. XI.
- `tests/test_mechanism.py` — unit checks for the detection law, share floor, fixed point, structural bound, and diversion sign.
- `data/*.csv`, `data/*.json` — generated numerical results.
- `data/raw_networks/` — bundled public SNAP inputs used by the empirical-network script.
- `figures/` — generated PDF/PNG outputs.
- `main.tex`, `supplementary.tex`, `references.bib` — source snapshot matching the submitted study.
- `RECONSTRUCTION_NOTES.md` — provenance of the reconstructed robustness artifact.
- `requirements.txt` — Python dependencies.
- `EMPIRICAL_NETWORKS.md` — empirical preprocessing and reproduction notes.

## Reproduce

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python experiments/generate_results.py
python experiments/empirical_networks.py --local data/raw_networks
python experiments/generate_workflow_figure.py
python experiments/reviewer_robustness.py
```

No LLM API calls are required.

## Robustness validation

`reviewer_robustness.py` contains automated assertions that reproduce the robustness numbers printed in the current supplementary material, including:

- sensitivity-adjusted required shares `0.1607 / 0.1205 / 0.0964`;
- residual normalized payoffs `0.0102 / 0.0087 / 0.0077` at `0.9 q_req` and zero at/above the frontier;
- random-family `K=20, q_min=0.10` median reserve mass `0.80` with `79/80` feasible draws;
- `q_min=0.15` feasibility `66.25%` at `K=12` and `1.25%` at `K=20`;
- asymmetric-attacker detection/payoff summaries `0.1241 ± 0.0010 / 0.2759` unconstrained and `0.4136 ± 0.0020 / -0.0136` with the enforced floor.

See `RECONSTRUCTION_NOTES.md` for the provenance of the reconstructed missing robustness script and RNG seeds.

## Public empirical data

The empirical script documents the source datasets as SNAP Bitcoin-Alpha, Bitcoin-OTC, and Wiki-RfA and performs the preprocessing described in `EMPIRICAL_NETWORKS.md`.
