#!/usr/bin/env python3
"""Empirical trust/governance network experiments for the CLODA TNSE paper.

Adds three real directed networks to the topology evaluation:

  * Bitcoin-Alpha  (SNAP soc-sign-bitcoin-alpha): directed, weighted trust ratings
  * Bitcoin-OTC    (SNAP soc-sign-bitcoin-otc):   directed, weighted trust ratings
  * Wiki-RfA       (SNAP wiki-RfA):               directed adminship-election votes

Preprocessing (stated in the manuscript):
  * positive edges only -- an interaction edge must represent a channel along
    which suspicion legitimately raises audit priority; distrust edges are a
    different semantic object and are excluded (noted as future work);
  * bitcoin weights rating/10 in (0,1]; Wiki-RfA support votes weight 1;
  * largest weakly connected component of the positive subgraph;
  * incoming normalization identical to directed_normalized_matrix, but sparse.

Experiments (all reuse the exact model equations from generate_results.py):
  E1  lambda sweep of the exact full-trust structural share q_G and the
      two-sided bound, over sampled coalition placements (95% CI);
  E2  q_G vs incoming boundary volume across placements (Theorem 3 monotonicity);
  E3  detection at real scale: fixed B=4 vs B=ceil(0.2N)  (dilution design rule);
  E4  directed diversion sign agreement (distant vs reciprocated framing).

Run:  python experiments/empirical_networks.py            (downloads from SNAP)
      python experiments/empirical_networks.py --local DIR (use pre-downloaded files)

No LLM calls are required.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import sys
import urllib.request
from pathlib import Path

import matplotlib.pyplot as plt
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
DATA = ROOT / "data"
RAW = ROOT / "data" / "raw_networks"
for d in (FIG, DATA, RAW):
    d.mkdir(parents=True, exist_ok=True)

# Reuse the package's canonical model functions and defaults.
sys.path.insert(0, str(ROOT / "experiments"))
from generate_results import P, detection_from_share, ci95  # noqa: E402

SNAP = {
    "BTC-Alpha": ("https://snap.stanford.edu/data/soc-sign-bitcoinalpha.csv.gz",
                  ("soc-sign-bitcoinalpha.csv.gz", "bitcoinalpha.csv")),
    "BTC-OTC": ("https://snap.stanford.edu/data/soc-sign-bitcoinotc.csv.gz",
                ("soc-sign-bitcoinotc.csv.gz", "bitcoinotc.csv")),
    "Wiki-RfA": ("https://snap.stanford.edu/data/wiki-RfA.txt.gz",
                 ("wiki-RfA.txt.gz", "wiki-RfA.txt")),
}


# --------------------------------------------------------------------------
# Loading and preprocessing
# --------------------------------------------------------------------------
def _fetch(name: str, local_dir: Path | None) -> Path:
    url, candidates = SNAP[name]
    if local_dir is not None:
        for fname in candidates:
            path = local_dir / fname
            if path.exists():
                return path
        expected = ", ".join(str(local_dir / f) for f in candidates)
        raise FileNotFoundError(f"none of [{expected}] exists; source: {url}")
    path = RAW / candidates[0]
    if not path.exists():
        print(f"downloading {url}")
        urllib.request.urlretrieve(url, path)
    return path


def _open_text(path: Path):
    """Open either a SNAP .gz file or an uncompressed local mirror."""
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8-sig", errors="replace")
    return path.open("rt", encoding="utf-8-sig", errors="replace")


def _load_bitcoin(path: Path) -> list[tuple[int, int, float]]:
    """SOURCE,TARGET,RATING,TIME with RATING in [-10,10]. Keep positive edges."""
    edges = []
    with _open_text(path) as f:
        for row in csv.reader(f):
            if len(row) < 3:
                continue
            u, v, r = int(row[0]), int(row[1]), float(row[2])
            if r > 0 and u != v:
                edges.append((u, v, r / 10.0))
    return edges


def _load_wiki_rfa(path: Path) -> list[tuple[int, int, float]]:
    """Multi-line records with SRC:/TGT:/VOT: fields. Keep support votes (VOT=1)."""
    ids: dict[str, int] = {}

    def nid(name: str) -> int:
        return ids.setdefault(name, len(ids))

    edges = []
    src = tgt = None
    vot = 0
    with _open_text(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith("SRC:"):
                src = line[4:].strip()
            elif line.startswith("TGT:"):
                tgt = line[4:].strip()
            elif line.startswith("VOT:"):
                try:
                    vot = int(line[4:].strip())
                except ValueError:
                    vot = 0
            elif line == "":
                if src and tgt and src != tgt and vot == 1:
                    edges.append((nid(src), nid(tgt), 1.0))
                src = tgt = None
                vot = 0
    if src and tgt and src != tgt and vot == 1:
        edges.append((nid(src), nid(tgt), 1.0))
    return edges


def _largest_wcc(edges: list[tuple[int, int, float]]) -> tuple[sp.csr_matrix, int]:
    """Build sparse adjacency restricted to the largest weakly connected component."""
    nodes = sorted({u for u, _, _ in edges} | {v for _, v, _ in edges})
    remap = {x: i for i, x in enumerate(nodes)}
    n = len(nodes)
    rows = np.array([remap[u] for u, _, _ in edges])
    cols = np.array([remap[v] for _, v, _ in edges])
    vals = np.array([w for _, _, w in edges], dtype=float)
    A = sp.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()
    A.sum_duplicates()
    ncomp, labels = sp.csgraph.connected_components(A, directed=True, connection="weak")
    if ncomp > 1:
        counts = np.bincount(labels)
        keep = np.where(labels == counts.argmax())[0]
        A = A[np.ix_(keep, keep)].tocsr()
    return A, A.shape[0]


def _normalize_incoming(A: sp.csr_matrix) -> sp.csr_matrix:
    """Sparse analogue of directed_normalized_matrix: column sums <= 1 (exactly 1
    for nodes with incoming weight)."""
    W = sp.csr_matrix(abs(A))
    col = np.asarray(W.sum(axis=0)).ravel()
    scale = np.where(col > 0, 1.0 / np.maximum(col, 1e-300), 0.0)
    return (W @ sp.diags(scale)).tocsr()


def load_network(name: str, local_dir: Path | None) -> tuple[sp.csr_matrix, np.ndarray]:
    path = _fetch(name, local_dir)
    edges = _load_bitcoin(path) if name.startswith("BTC") else _load_wiki_rfa(path)
    if not edges:
        raise ValueError(f"{name}: no positive non-self edges after parsing {path}")
    A, n = _largest_wcc(edges)
    raw_in_strength = np.asarray(abs(A).sum(axis=0)).ravel()
    print(f"{name}: n={n}, positive edges={A.nnz}")
    return _normalize_incoming(A), raw_in_strength


# --------------------------------------------------------------------------
# Sparse versions of the model quantities (identical semantics to the dense code)
# --------------------------------------------------------------------------
def graph_scores_sparse(W: sp.csr_matrix, s: np.ndarray, alpha: float, lam: float) -> np.ndarray:
    base = np.power(np.clip(s, 0.0, 1.0), alpha)
    return base + lam * (W.T @ base)


def coalition_share_sparse(W: sp.csr_matrix, s: np.ndarray, idx: np.ndarray,
                           alpha: float, lam: float) -> float:
    z = graph_scores_sparse(W, s, alpha, lam)
    den = z.sum()
    return 0.0 if den <= 0 else float(z[idx].sum() / den)


def incoming_boundary_sparse(W: sp.csr_matrix, idx: np.ndarray) -> float:
    mask = np.ones(W.shape[0], dtype=bool)
    mask[idx] = False
    return float(W[mask][:, idx].sum())


def structural_bound_sparse(W: sp.csr_matrix, idx: np.ndarray, *, lam: float,
                            smin: float, smax: float, alpha: float) -> float:
    n, m = W.shape[0], len(idx)
    din = incoming_boundary_sparse(W, idx)
    a = lam * (smin ** alpha) * din
    b = (n - m) * (1.0 + lam) * (smax ** alpha)
    return 0.0 if a + b <= 0 else float(a / (a + b))


def diversion_delta_sparse(W: sp.csr_matrix, idx: np.ndarray, intensity: float,
                           mode: str, base_s: float) -> tuple[float, int, int]:
    """Sparse mirror of diversion_delta: identical selection rule and condition."""
    n = W.shape[0]
    coalition_mask = np.zeros(n, dtype=bool)
    coalition_mask[idx] = True
    s0 = np.full(n, base_s)
    s0[idx] = 0.10
    q0 = coalition_share_sparse(W, s0, idx, P.alpha, P.lambda_prop)
    omega = np.asarray(W[:, idx].sum(axis=1)).ravel()
    candidates = np.where(~coalition_mask)[0]
    quarter = max(1, len(candidates) // 4)
    if mode == "reciprocated":
        selected = candidates[np.argsort(omega[candidates], kind="stable")[-quarter:]]
    elif mode == "distant":
        selected = candidates[np.argsort(omega[candidates], kind="stable")[:quarter]]
    else:
        raise ValueError(mode)
    s1 = s0.copy()
    s1[selected] = np.clip(s1[selected] + intensity, 0.0, 1.0)
    q1 = coalition_share_sparse(W, s1, idx, P.alpha, P.lambda_prop)

    z0 = graph_scores_sparse(W, s0, P.alpha, P.lambda_prop)
    Zc, Zn = z0[idx].sum(), z0[~coalition_mask].sum()
    delta_mass = np.power(s1, P.alpha) - np.power(s0, P.alpha)
    kappa = np.asarray(W[:, ~coalition_mask].sum(axis=1)).ravel()
    lhs = P.lambda_prop * float((omega * delta_mass)[~coalition_mask].sum())
    rhs = ((Zc / Zn) * float(((1.0 + P.lambda_prop * kappa) * delta_mass)[~coalition_mask].sum())
           if Zn > 0 else np.inf)
    predicted = -1 if lhs < rhs else (1 if lhs > rhs else 0)
    observed = -1 if q1 < q0 else (1 if q1 > q0 else 0)
    return q1 - q0, predicted, observed


# --------------------------------------------------------------------------
# Coalition placement sampling
# --------------------------------------------------------------------------
def sample_coalitions(W: sp.csr_matrix, raw_in_strength: np.ndarray,
                      m: int, k: int, seed: int) -> dict[str, list[np.ndarray]]:
    """Sample distinct connected coalitions and two stress placements.

    Hub placement uses pre-normalization incoming strength. Using the column
    sums of W would be incorrect because incoming normalization makes almost
    every non-isolated column sum to one.
    """
    rng = np.random.default_rng(seed)
    n = W.shape[0]
    U = (W + W.T).tocsr()
    random_sets: list[np.ndarray] = []
    seen: set[tuple[int, ...]] = set()
    attempts = 0
    while len(random_sets) < k and attempts < 50 * k:
        attempts += 1
        start = int(rng.integers(0, n))
        frontier, chosen = [start], {start}
        while frontier and len(chosen) < m:
            node = frontier.pop(0)
            nbrs = U.indices[U.indptr[node]:U.indptr[node + 1]].copy()
            rng.shuffle(nbrs)
            for x in nbrs:
                x = int(x)
                if x in chosen:
                    continue
                chosen.add(x)
                frontier.append(x)
                if len(chosen) >= m:
                    break
        key = tuple(sorted(chosen))
        if len(key) == m and key not in seen:
            seen.add(key)
            random_sets.append(np.asarray(key, dtype=int))
    if len(random_sets) < k:
        print(f"warning: obtained {len(random_sets)} distinct connected coalitions; requested {k}")
    hub = np.argsort(raw_in_strength, kind="stable")[-m:]
    hub = np.array(sorted(int(x) for x in hub), dtype=int)
    low = min(random_sets, key=lambda c: incoming_boundary_sparse(W, c)) if random_sets else hub
    return {"random": random_sets, "hub": [hub], "low_boundary": [low]}


# --------------------------------------------------------------------------
# Experiments
# --------------------------------------------------------------------------
def run(local_dir: Path | None, coalition_samples: int = 30,
        networks: tuple[str, ...] = tuple(SNAP)) -> None:
    lambdas = np.array([0.0, 0.25, 0.50, 0.75, 1.0])
    rows, div_rows = [], []
    summary: dict[str, dict] = {}

    for name in networks:
        W, raw_in_strength = load_network(name, local_dir)
        n = W.shape[0]
        placements = sample_coalitions(W, raw_in_strength, P.coalition_size,
                                       coalition_samples, seed=7)
        s_bg = P.nonmember_suspicion

        # E1/E2: full-trust structural share, bound, and boundary across placements.
        for mode, coalitions in placements.items():
            for c_id, idx in enumerate(coalitions):
                s = np.full(n, s_bg)
                s[idx] = 0.0
                din = incoming_boundary_sparse(W, idx)
                for lam in lambdas:
                    q = coalition_share_sparse(W, s, idx, P.alpha, float(lam))
                    qb = structural_bound_sparse(W, idx, lam=float(lam),
                                                 smin=s_bg, smax=s_bg, alpha=P.alpha)
                    # E3 at the default lambda: real-scale budget comparison.
                    B_scaled = max(P.B, math.ceil(0.20 * n))
                    rows.append({
                        "kind": name, "placement": mode, "coalition": c_id, "n": n,
                        "lambda": float(lam), "q_exact": q, "q_bound": qb,
                        "pd_exact_B4": detection_from_share(q, B=P.B),
                        "pd_bound_B4": detection_from_share(qb, B=P.B),
                        "pd_exact_BpropN": detection_from_share(q, B=B_scaled),
                        "din": din, "B_scaled": B_scaled,
                        "tightness": qb / q if q > 0 else 1.0,
                    })

        # E4: diversion sign agreement on the hub coalition (matches synthetic setup).
        hub_idx = placements["hub"][0]
        for intensity in (0.05, 0.10, 0.20, 0.40):
            for mode in ("distant", "reciprocated"):
                dq, pred, obs = diversion_delta_sparse(W, hub_idx, intensity, mode, s_bg)
                div_rows.append({"kind": name, "mode": mode, "intensity": intensity,
                                 "delta_q": dq, "predicted": pred, "observed": obs,
                                 "agree": int(pred == obs or dq == 0.0)})

        sub = pd.DataFrame([r for r in rows if r["kind"] == name])
        at_default = sub[np.isclose(sub["lambda"], P.lambda_prop)]
        normalized_in = np.asarray(W.sum(axis=0)).ravel()
        mean_in = float(normalized_in.mean())
        zero_in = float(np.mean(np.isclose(normalized_in, 0.0)))
        cap_prediction = float((1.0 + P.lambda_prop * mean_in) / (1.0 + P.lambda_prop))
        summary[name] = {
            "n": int(n),
            "positive_edges": int(W.nnz),
            "zero_incoming_fraction": zero_in,
            "mean_normalized_incoming_column_sum": mean_in,
            "denominator_cap_tightness_prediction": cap_prediction,
            "bound_fraction_lambda_0_5":
                float(at_default["q_bound"].sum() / max(at_default["q_exact"].sum(), 1e-300)),
            "median_qG_lambda_0_5": float(at_default["q_exact"].median()),
            "pd_gain_BpropN_minus_B4":
                float((at_default["pd_exact_BpropN"] - at_default["pd_exact_B4"]).median()),
        }

    df = pd.DataFrame(rows)
    df.to_csv(DATA / "empirical_networks.csv", index=False)
    ddf = pd.DataFrame(div_rows)
    ddf.to_csv(DATA / "empirical_diversion.csv", index=False)
    summary["diversion_sign_agreement"] = float(ddf["agree"].mean())
    (DATA / "empirical_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    make_figure(df)


def make_figure(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.0))
    colors = {"BTC-Alpha": "tab:blue", "BTC-OTC": "tab:orange", "Wiki-RfA": "tab:green"}

    # (a) structural detection increment vs lambda on a log scale. Lambda=0
    # has exactly zero increment and is omitted from the logarithmic curves.
    ax = axes[0]
    for name, color in colors.items():
        sub = df[(df["kind"] == name) & (df["placement"] == "random")]
        lams = [lam for lam in sorted(sub["lambda"].unique()) if lam > 0]
        mean_e, ci_e, mean_b = [], [], []
        for lam in lams:
            grp = sub[np.isclose(sub["lambda"], lam)]
            m, c = ci95(grp["pd_exact_B4"] - P.p0)
            mean_e.append(m); ci_e.append(c)
            mean_b.append((grp["pd_bound_B4"] - P.p0).mean())
        mean_e, ci_e, mean_b = map(np.asarray, (mean_e, ci_e, mean_b))
        lower = np.maximum(mean_e - ci_e, np.finfo(float).tiny)
        upper = mean_e + ci_e
        ax.plot(lams, mean_e, color=color, marker="o", markersize=2.5, label=name)
        ax.fill_between(lams, lower, upper, color=color, alpha=0.2)
        ax.plot(lams, mean_b, color=color, linestyle="--", linewidth=1.0)
    ax.set_yscale("log")
    ax.set_xlabel(r"propagation $\lambda$")
    ax.set_ylabel(r"structural increment $p_d-p_0$ ($B{=}4$)")
    ax.set_title("(a) increment vs. propagation")
    ax.legend(fontsize=7)

    # (b) q_G vs incoming boundary at default lambda, all placements.
    ax = axes[1]
    markers = {"random": "o", "hub": "^", "low_boundary": "s"}
    for name, color in colors.items():
        sub = df[(df["kind"] == name) & np.isclose(df["lambda"], P.lambda_prop)]
        for mode, mk in markers.items():
            grp = sub[sub["placement"] == mode]
            ax.scatter(grp["din"], grp["q_exact"], s=14, color=color, marker=mk,
                       alpha=0.7, label=f"{name} {mode}" if mode == "random" else None)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(r"incoming boundary $\partial_{\mathrm{in}}(\mathcal{C})$")
    ax.set_ylabel(r"structural share $q_G$")
    ax.set_title("(b) share vs. boundary")
    network_handles = [Line2D([0], [0], marker="o", linestyle="none",
                              markerfacecolor=color, markeredgecolor=color,
                              label=name, markersize=4)
                       for name, color in colors.items()]
    placement_handles = [Line2D([0], [0], marker=mk, linestyle="none",
                                color="black", label=label, markersize=4)
                         for label, mk in (("random", "o"), ("hub", "^"),
                                           ("low boundary", "s"))]
    leg1 = ax.legend(handles=network_handles, fontsize=5.7, loc="upper left")
    ax.add_artist(leg1)
    ax.legend(handles=placement_handles, fontsize=5.7, loc="lower right")

    # (c) real-scale budget comparison at default lambda.
    ax = axes[2]
    width = 0.35
    names = list(colors)
    for pos, name in enumerate(names):
        sub = df[(df["kind"] == name) & np.isclose(df["lambda"], P.lambda_prop)
                 & (df["placement"] == "random")]
        m4, c4 = ci95(sub["pd_exact_B4"])
        ms, cs = ci95(sub["pd_exact_BpropN"])
        ax.bar(pos - width / 2, m4, width, yerr=c4, color="0.75",
               edgecolor="black", linewidth=0.5, capsize=2)
        ax.bar(pos + width / 2, ms, width, yerr=cs, color="white",
               edgecolor="black", linewidth=0.5, hatch="///", capsize=2)
    ax.axhline(P.p0, color="gray", linestyle=":", linewidth=1.0)
    ax.set_xticks(range(len(names)), names, fontsize=7)
    ax.set_ylabel("full-trust detection")
    ax.set_title("(c) budget at real scale")
    ax.legend(handles=[Patch(facecolor="0.75", edgecolor="black", label=r"$B{=}4$"),
                       Patch(facecolor="white", edgecolor="black", hatch="///",
                             label=r"$B{=}\lceil0.2N\rceil$")],
              fontsize=7)

    fig.tight_layout()
    fig.savefig(FIG / "fig_empirical_networks.pdf")
    fig.savefig(FIG / "fig_empirical_networks.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--local", type=Path, default=None,
                    help="directory containing pre-downloaded SNAP files")
    ap.add_argument("--samples", type=int, default=30)
    ap.add_argument("--networks", nargs="+", choices=tuple(SNAP), default=list(SNAP),
                    help="subset of empirical networks to process")
    args = ap.parse_args()
    run(args.local, args.samples, tuple(args.networks))
