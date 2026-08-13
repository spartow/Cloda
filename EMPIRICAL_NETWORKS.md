# Integrated empirical trust and governance networks

The final manuscript reports results from Bitcoin-Alpha, Bitcoin-OTC, and Wiki-RfA. The bundled script uses no LLM calls and runs directly on the canonical raw files included under `data/raw_networks/`.

## Reproduce

```bash
python experiments/empirical_networks.py --local data/raw_networks
```

Accepted local names:

- `soc-sign-bitcoinalpha.csv.gz` or `bitcoinalpha.csv`
- `soc-sign-bitcoinotc.csv.gz` or `bitcoinotc.csv`
- `wiki-RfA.txt.gz` or `wiki-RfA.txt`

Outputs:

- `data/empirical_networks.csv`
- `data/empirical_diversion.csv`
- `data/empirical_summary.json`
- `figures/fig_empirical_networks.pdf`

## Preprocessing and placement

Only positive Bitcoin ratings and positive Wiki-RfA votes are retained. Bitcoin weights are divided by ten, support votes have unit weight, and the largest weakly connected component is incoming-normalized. Coalition hub placement uses pre-normalization incoming strength. All sorting uses deterministic stable tie breaking.

## Verified final results

- Bitcoin-Alpha: 3,670 nodes, 22,639 positive edges.
- Bitcoin-OTC: 5,551 nodes, 32,007 positive edges.
- Wiki-RfA: 9,955 nodes, 139,245 positive edges.
- Structural bound never exceeds the exact share in any of 480 configurations.
- Bound fractions at lambda 0.5: 99.3%, 99.0%, and 76.7%.
- Diversion sign agreement: 24 of 24 perturbations.

## Bound-slack diagnostic

The empirical figure plots `p_d - p_0` on a logarithmic scale in panel (a). Wiki-RfA has zero incoming support weight for 69.965% of nodes and mean normalized incoming column sum 0.300352. At `lambda=0.5`, the denominator-cap predictor `(1 + lambda*cbar)/(1 + lambda)` is 0.766784, matching the measured 0.766647 bound fraction. The Bitcoin networks have mean column sum about 0.9869 and predicted tightness about 0.9956.
