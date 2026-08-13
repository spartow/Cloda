#!/usr/bin/env python3
"""Reproducible mechanism-level experiments for the CLODA TNSE paper.

The simulator uses one model throughout:
  * coalition audit share q_C = sum_{i in C} z_i / sum_j z_j;
  * B independent audit opportunities with replacement;
  * detection p_d(q) = p0 + (1-p0) [1-(1-q)^B];
  * persistent coalition identities and EWMA trust.

No LLM calls are required.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})
import networkx as nx
import numpy as np
import pandas as pd
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
DATA = ROOT / "data"
FIG.mkdir(exist_ok=True)
DATA.mkdir(exist_ok=True)


@dataclass(frozen=True)
class Params:
    p0: float = 0.10
    B: int = 4
    alpha: float = 2.0
    eta: float = 0.15
    N: int = 20
    coalition_size: int = 3
    nonmember_suspicion: float = 0.15
    lambda_prop: float = 0.50
    epochs: int = 6000
    burn_in: int = 1000
    seeds: int = 30
    graph_draws: int = 20


P = Params()


def detection_from_share(q: np.ndarray | float, p0: float = P.p0, B: int = P.B) -> np.ndarray | float:
    q_arr = np.asarray(q, dtype=float)
    value = p0 + (1.0 - p0) * (1.0 - np.power(1.0 - np.clip(q_arr, 0.0, 1.0), B))
    return float(value) if np.ndim(value) == 0 else value


def required_share_floor(R: float, p0: float = P.p0, B: int = P.B) -> float:
    if R <= p0:
        return 0.0
    if R >= 1.0:
        return 1.0
    return 1.0 - ((1.0 - R) / (1.0 - p0)) ** (1.0 / B)


def flat_share(u: float, *, m: int = P.coalition_size, n: int = P.N,
               alpha: float = P.alpha, sbar: float = P.nonmember_suspicion) -> float:
    numerator = m * max(u, 0.0) ** alpha
    denominator = numerator + (n - m) * sbar ** alpha
    if denominator <= 0:
        return 0.0
    return numerator / denominator


def flat_share_array(u: np.ndarray, *, m: int = P.coalition_size, n: int = P.N,
                     alpha: float = P.alpha, sbar: float = P.nonmember_suspicion) -> np.ndarray:
    u = np.asarray(u, dtype=float)
    numerator = m * np.power(np.clip(u, 0.0, 1.0), alpha)
    denominator = numerator + (n - m) * sbar ** alpha
    return np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)


def compute_pd_curve(*, regime: str, q_floor: float = 0.0, p0: float = P.p0,
                     B: int = P.B, alpha: float = P.alpha, grid_size: int = 1601) -> tuple[np.ndarray, np.ndarray]:
    phis = np.linspace(0.0, 1.0, grid_size)
    if regime == "full_evidence":
        u = phis
    elif regime == "detected_only":
        # Monotone iteration from u=0 converges to the least fixed point.
        # This is the conservative high-trust branch available after trust farming.
        u = np.zeros_like(phis)
        for _ in range(2000):
            q_now = np.maximum(flat_share_array(u, alpha=alpha), q_floor)
            new_u = phis * detection_from_share(q_now, p0=p0, B=B)
            if np.max(np.abs(new_u - u)) < 1e-12:
                u = new_u
                break
            u = new_u
    else:
        raise ValueError(regime)
    q = np.maximum(flat_share_array(u, alpha=alpha), q_floor)
    return phis, np.asarray(detection_from_share(q, p0=p0, B=B), dtype=float)


def pd_from_u(u: float, *, q_floor: float = 0.0, p0: float = P.p0,
              B: int = P.B, m: int = P.coalition_size, n: int = P.N,
              alpha: float = P.alpha, sbar: float = P.nonmember_suspicion) -> float:
    q = max(flat_share(u, m=m, n=n, alpha=alpha, sbar=sbar), q_floor)
    return detection_from_share(q, p0=p0, B=B)


def solve_detected_only_u(phi: float, *, q_floor: float = 0.0, p0: float = P.p0,
                          B: int = P.B, m: int = P.coalition_size, n: int = P.N,
                          alpha: float = P.alpha, sbar: float = P.nonmember_suspicion) -> float:
    if phi <= 0:
        return 0.0

    def f(u: float) -> float:
        return u - phi * pd_from_u(u, q_floor=q_floor, p0=p0, B=B, m=m, n=n,
                                   alpha=alpha, sbar=sbar)

    # Iterate the monotone map from zero to obtain the least fixed point.
    u = 0.0
    for _ in range(4000):
        new_u = phi * pd_from_u(u, q_floor=q_floor, p0=p0, B=B, m=m, n=n,
                                alpha=alpha, sbar=sbar)
        if abs(new_u - u) < 1e-13:
            return float(new_u)
        u = new_u
    raise RuntimeError("detected-only fixed-point iteration did not converge")


def equilibrium(R: float, *, regime: str, q_floor: float = 0.0, p0: float = P.p0,
                B: int = P.B, alpha: float = P.alpha,
                grid_size: int = 1601) -> tuple[float, float, float]:
    phis, pdv = compute_pd_curve(regime=regime, q_floor=q_floor, p0=p0, B=B,
                                 alpha=alpha, grid_size=grid_size)
    payoff = phis * (R - pdv)
    idx = int(np.argmax(payoff))
    return float(phis[idx]), float(pdv[idx]), float(payoff[idx])


def directed_normalized_matrix(g: nx.DiGraph) -> tuple[np.ndarray, list[int]]:
    nodes = list(g.nodes())
    index = {node: i for i, node in enumerate(nodes)}
    W = np.zeros((len(nodes), len(nodes)), dtype=float)
    for u, v, data in g.edges(data=True):
        if u == v:
            continue
        w = abs(float(data.get("weight", 1.0)))
        W[index[u], index[v]] += w
    col_sums = W.sum(axis=0)
    nonzero = col_sums > 0
    W[:, nonzero] /= col_sums[nonzero]
    return W, nodes


def to_bidirected(g: nx.Graph) -> nx.DiGraph:
    d = nx.DiGraph()
    d.add_nodes_from(g.nodes())
    for u, v, data in g.edges(data=True):
        w = float(data.get("weight", 1.0))
        d.add_edge(u, v, weight=w)
        d.add_edge(v, u, weight=w)
    return d


def make_graph(kind: str, n: int, seed: int, mean_degree: int = 4) -> nx.DiGraph:
    rng = np.random.default_rng(seed)
    if kind == "ER":
        p = min(0.95, mean_degree / max(n - 1, 1))
        g = nx.gnp_random_graph(n, p, seed=seed, directed=True)
    elif kind == "WS":
        k = min(n - 1, max(2, mean_degree + (mean_degree % 2)))
        if k % 2 == 1:
            k -= 1
        g = to_bidirected(nx.watts_strogatz_graph(n, max(2, k), 0.20, seed=seed))
    elif kind == "BA":
        m = max(1, min(n - 1, mean_degree // 2))
        g = to_bidirected(nx.barabasi_albert_graph(n, m, seed=seed))
    elif kind == "SBM":
        sizes = [n // 2, n - n // 2]
        pin = min(0.95, 1.6 * mean_degree / max(n, 2))
        pout = max(0.002, 0.25 * pin)
        g = to_bidirected(nx.stochastic_block_model(sizes, [[pin, pout], [pout, pin]], seed=seed))
    elif kind == "Karate":
        g = to_bidirected(nx.karate_club_graph())
    else:
        raise ValueError(kind)
    # Ensure no isolated node has an undefined audit score solely because of graph construction.
    for node in list(g.nodes()):
        if g.in_degree(node) == 0 and len(g) > 1:
            other = int(rng.integers(0, len(g)))
            if other == node:
                other = (other + 1) % len(g)
            g.add_edge(other, node, weight=1.0)
    return g


def choose_coalition(g: nx.DiGraph, m: int, mode: str = "high_centrality") -> list[int]:
    if mode == "high_centrality":
        pr = nx.pagerank(g)
        return [x for x, _ in sorted(pr.items(), key=lambda kv: kv[1], reverse=True)[:m]]
    rng = np.random.default_rng(0)
    return list(rng.choice(list(g.nodes()), size=m, replace=False))


def graph_scores(W: np.ndarray, suspicion: np.ndarray, alpha: float, lam: float) -> np.ndarray:
    base = np.power(np.clip(suspicion, 0.0, 1.0), alpha)
    return base + lam * (W.T @ base)


def coalition_share_graph(W: np.ndarray, suspicion: np.ndarray, coalition_idx: np.ndarray,
                          alpha: float, lam: float) -> float:
    z = graph_scores(W, suspicion, alpha, lam)
    den = z.sum()
    return 0.0 if den <= 0 else float(z[coalition_idx].sum() / den)


def incoming_boundary(W: np.ndarray, coalition_idx: np.ndarray) -> float:
    mask = np.ones(W.shape[0], dtype=bool)
    mask[coalition_idx] = False
    return float(W[np.ix_(mask, np.isin(np.arange(W.shape[1]), coalition_idx))].sum())


def structural_bound(W: np.ndarray, coalition_idx: np.ndarray, *, lam: float,
                     smin: float, smax: float, alpha: float) -> float:
    n = W.shape[0]
    m = len(coalition_idx)
    din = incoming_boundary(W, coalition_idx)
    a = lam * (smin ** alpha) * din
    b = (n - m) * (1.0 + lam) * (smax ** alpha)
    return 0.0 if a + b <= 0 else float(a / (a + b))


def ci95(values: Iterable[float]) -> tuple[float, float]:
    arr = np.asarray(list(values), dtype=float)
    if len(arr) <= 1:
        return float(arr.mean()), 0.0
    return float(arr.mean()), float(1.96 * arr.std(ddof=1) / math.sqrt(len(arr)))


def simulate_trust_batch(phi: float, eta: float, convention: str, *,
                         seeds: int = P.seeds, epochs: int = P.epochs,
                         burn_in: int = P.burn_in, c_audit: float = 1.0,
                         seed_offset: int = 0) -> list[dict[str, float]]:
    """Vectorized persistent-coalition simulation across independent seeds."""
    rng = np.random.default_rng(1729 + seed_offset)
    T = np.ones(seeds, dtype=float)
    sum_t = np.zeros(seeds)
    sum_t2 = np.zeros(seeds)
    sum_pd = np.zeros(seeds)
    count = 0
    for t in range(epochs):
        u = 1.0 - T
        q = flat_share_array(u)
        audit_prob = 1.0 - np.power(1.0 - q, P.B)
        audit_hit = rng.random(seeds) < audit_prob
        external_hit = rng.random(seeds) < P.p0
        dev = rng.random(seeds) < phi
        audit_detect = audit_hit & (rng.random(seeds) < c_audit)
        detected = dev & (external_hit | audit_detect)
        if convention == "every_epoch_detected_only":
            y = (~detected).astype(float)
            T = (1.0 - eta) * T + eta * y
        elif convention == "full_evidence":
            y = (~dev).astype(float)
            T = (1.0 - eta) * T + eta * y
        elif convention == "update_on_audit":
            audit_failure = dev & (rng.random(seeds) < c_audit)
            y = (~audit_failure).astype(float)
            T[audit_hit] = (1.0 - eta) * T[audit_hit] + eta * y[audit_hit]
        else:
            raise ValueError(convention)
        if t >= burn_in:
            pd_now = detection_from_share(flat_share_array(1.0 - T))
            sum_t += T
            sum_t2 += T * T
            sum_pd += pd_now
            count += 1
    mean_t = sum_t / count
    var_t = np.maximum(0.0, (sum_t2 - count * mean_t * mean_t) / max(count - 1, 1))
    mean_pd = sum_pd / count
    pd_mean_t = detection_from_share(flat_share_array(1.0 - mean_t))
    return [
        {"mean_T": float(mean_t[i]), "var_T": float(var_t[i]),
         "mean_pd": float(mean_pd[i]), "pd_at_mean_T": float(pd_mean_t[i])}
        for i in range(seeds)
    ]


def generate_equilibrium_and_floor() -> pd.DataFrame:
    rows = []
    R_values = np.linspace(0.04, 0.95, 183)
    for alpha in (1.0, 2.0, 3.0):
        for regime in ("full_evidence", "detected_only"):
            phis, pdv = compute_pd_curve(regime=regime, alpha=alpha)
            for R in R_values:
                payoff = phis * (R - pdv)
                idx = int(np.argmax(payoff))
                rows.append({"alpha": alpha, "R": R, "regime": regime,
                             "phi_star": float(phis[idx]), "pd_star": float(pdv[idx]),
                             "payoff": float(payoff[idx])})
    df = pd.DataFrame(rows)
    df.to_csv(DATA / "equilibrium_curves.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.55))
    ax = axes[0]
    sub = df[df.alpha == 2.0]
    for regime, label in (("detected_only", "detected only"), ("full_evidence", "full evidence")):
        ss = sub[sub.regime == regime]
        ax.plot(ss.R, ss.phi_star, label=label)
    ax.axvline(P.p0, linestyle="--", linewidth=1, label=r"floor $p_0$")
    ax.axvspan(P.p0, 0.60, alpha=0.12, label="static over-certification")
    ax.set(xlabel=r"incentive ratio $R$", ylabel=r"equilibrium deviation $\varphi^*$", ylim=(-0.02, 1.02))
    ax.legend(fontsize=7, frameon=False)
    ax.set_title("(a) endogenous equilibrium")

    ax = axes[1]
    q = np.linspace(0.0, 0.65, 240)
    for B in (1, 4, 10):
        ax.plot(q, detection_from_share(q, B=B), label=fr"$B={B}$")
    for R in (0.25, 0.40, 0.55):
        qreq = required_share_floor(R)
        ax.scatter([qreq], [R], s=18)
        ax.annotate(fr"$R={R:.2f}$", (qreq, R), xytext=(3, 3), textcoords="offset points", fontsize=6)
    ax.set(xlabel=r"guaranteed coalition audit share $q_{\min}$", ylabel=r"deterrable ratio $P_B(q_{\min})$", ylim=(0.08, 1.01))
    ax.legend(fontsize=7, frameon=False)
    ax.set_title("(b) constructive probability floor")
    fig.tight_layout(pad=0.45)
    fig.savefig(FIG / "fig_equilibrium_floor.pdf", bbox_inches="tight")
    fig.savefig(FIG / "fig_equilibrium_floor.png", dpi=250, bbox_inches="tight")
    plt.close(fig)
    return df


def generate_stochastic_validation() -> pd.DataFrame:
    rows = []
    phis = np.linspace(0.0, 1.0, 11)
    for cidx, convention in enumerate(("every_epoch_detected_only", "full_evidence", "update_on_audit")):
        for pidx, phi in enumerate(phis):
            vals = simulate_trust_batch(float(phi), P.eta, convention, seed_offset=10000*cidx+pidx)
            for seed, val in enumerate(vals):
                rows.append({"convention": convention, "phi": phi, "eta": P.eta, "seed": seed, **val})
    for eidx, eta in enumerate((0.02, 0.05, 0.15, 0.30, 0.60, 0.85)):
        vals = simulate_trust_batch(0.45, eta, "full_evidence", seed_offset=50000+eidx)
        for seed, val in enumerate(vals):
            rows.append({"convention": "eta_sweep", "phi": 0.45, "eta": eta, "seed": seed, **val})
    df = pd.DataFrame(rows)
    df.to_csv(DATA / "stochastic_validation.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.55))
    ax = axes[0]
    for convention, label, marker in (
        ("every_epoch_detected_only", "detected only", "o"),
        ("full_evidence", "full evidence", "s"),
("update_on_audit", "audit-only, no floor", "^"),
    ):
        sub = df[df.convention == convention]
        agg = sub.groupby("phi").mean(numeric_only=True).reset_index()
        ci = sub.groupby("phi")["mean_T"].agg(lambda x: 1.96 * x.std(ddof=1) / math.sqrt(len(x))).values
        ax.errorbar(agg.phi, agg.mean_T, yerr=ci, marker=marker, markersize=3, linewidth=1, label=label)
    ax.plot(phis, 1.0 - phis, linestyle="--", linewidth=1, label=r"full-evidence mean $1-\varphi$")
    _, pd_mf = compute_pd_curve(regime="detected_only", grid_size=len(phis))
    ax.plot(phis, 1.0 - phis * pd_mf, linestyle=":", linewidth=1.2,
            label="detected-only mean field")
    ax.set(xlabel=r"deviation frequency $\varphi$", ylabel=r"stationary mean trust $\mathbb{E}[T_C]$", ylim=(-0.02, 1.02))
    ax.legend(fontsize=6.5, frameon=False)
    ax.set_title("(a) persistent-coalition validation")

    ax = axes[1]
    sub = df[df.convention == "eta_sweep"].copy()
    agg = sub.groupby("eta").var_T.agg(["mean", "std", "count"]).reset_index()
    ci = 1.96 * agg["std"] / np.sqrt(agg["count"])
    ax.errorbar(agg.eta, agg["mean"], yerr=ci, marker="o", markersize=3, label="simulation")
    eta_grid = np.linspace(0.0, 0.9, 180)
    theta = 0.45
    exact_var = eta_grid / (2.0 - eta_grid) * theta * (1.0 - theta)
    ax.plot(eta_grid, exact_var, linestyle="--", linewidth=1, label="EWMA variance")
    ax.set(xlabel=r"trust step $\eta$", ylabel=r"stationary $\mathrm{Var}(T_C)$")
    ax.set_title("(b) finite-step trust variability")
    ax.legend(fontsize=6.5, frameon=False)
    fig.tight_layout(pad=0.45)
    fig.savefig(FIG / "fig_stochastic_validation.pdf", bbox_inches="tight")
    fig.savefig(FIG / "fig_stochastic_validation.png", dpi=250, bbox_inches="tight")
    plt.close(fig)
    return df


def generate_structural_results() -> pd.DataFrame:
    rows = []
    kinds = ("ER", "WS", "BA", "SBM", "Karate")
    lambdas = np.array([0.0, 0.25, 0.50, 0.75, 1.0])
    for kind in kinds:
        draws = 1 if kind == "Karate" else P.graph_draws
        for draw in range(draws):
            n = 34 if kind == "Karate" else 20
            g = make_graph(kind, n, seed=100 + draw)
            W, nodes = directed_normalized_matrix(g)
            coalition_nodes = choose_coalition(g, min(P.coalition_size, n - 1))
            idx = np.array([nodes.index(x) for x in coalition_nodes], dtype=int)
            suspicion = np.full(n, P.nonmember_suspicion, dtype=float)
            suspicion[idx] = 0.0
            for lam in lambdas:
                q = coalition_share_graph(W, suspicion, idx, P.alpha, float(lam))
                qb = structural_bound(W, idx, lam=float(lam), smin=P.nonmember_suspicion,
                                      smax=P.nonmember_suspicion, alpha=P.alpha)
                rows.append({"kind": kind, "draw": draw, "n": n, "lambda": lam,
                             "q_exact": q, "q_bound": qb,
                             "pd_exact": detection_from_share(q),
                             "pd_bound": detection_from_share(qb),
                             "din": incoming_boundary(W, idx),
                             "tightness": (qb / q if q > 0 else 1.0)})

    # Dilution experiment.
    for n in (20, 50, 100, 200, 500):
        for draw in range(10):
            g = make_graph("ER", n, seed=3000 + draw, mean_degree=4)
            W, nodes = directed_normalized_matrix(g)
            c_nodes = choose_coalition(g, P.coalition_size)
            idx = np.array([nodes.index(x) for x in c_nodes])
            s = np.full(n, P.nonmember_suspicion)
            s[idx] = 0.0
            q = coalition_share_graph(W, s, idx, P.alpha, P.lambda_prop)
            rows.append({"kind": "ER_scale_fixedB", "draw": draw, "n": n, "lambda": P.lambda_prop,
                         "q_exact": q, "q_bound": structural_bound(W, idx, lam=P.lambda_prop,
                         smin=P.nonmember_suspicion, smax=P.nonmember_suspicion, alpha=P.alpha),
                         "pd_exact": detection_from_share(q, B=P.B),
                         "pd_bound": detection_from_share(structural_bound(W, idx, lam=P.lambda_prop,
                         smin=P.nonmember_suspicion, smax=P.nonmember_suspicion, alpha=P.alpha), B=P.B),
                         "din": incoming_boundary(W, idx), "tightness": np.nan, "B_used": P.B})
            Bscaled = max(P.B, math.ceil(0.20 * n))
            rows.append({"kind": "ER_scale_BpropN", "draw": draw, "n": n, "lambda": P.lambda_prop,
                         "q_exact": q, "q_bound": np.nan,
                         "pd_exact": detection_from_share(q, B=Bscaled),
                         "pd_bound": np.nan, "din": incoming_boundary(W, idx),
                         "tightness": np.nan, "B_used": Bscaled})
    df = pd.DataFrame(rows)
    df.to_csv(DATA / "structural_floor.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.45))
    ax = axes[0]
    base = df[df.kind.isin(kinds)]
    for kind in kinds:
        sub = base[base.kind == kind]
        agg = sub.groupby("lambda").pd_exact.mean()
        ax.plot(agg.index, agg.values, marker="o", markersize=2.5, label=kind)
    bound = base[base.kind == "ER"].groupby("lambda").pd_bound.mean()
    ax.plot(bound.index, bound.values, linestyle="--", linewidth=1.2, label="ER bound")
    ax.set(xlabel=r"propagation $\lambda$", ylabel=r"full-trust detection floor")
    ax.set_title("(a) floor vs. propagation")
    ax.legend(fontsize=5.7, ncol=2, frameon=False)

    ax = axes[1]
    positive = base[base["lambda"] > 0]
    for kind in kinds:
        sub = positive[positive.kind == kind]
        if len(sub):
            ax.scatter(sub.din, sub.pd_exact - P.p0, s=8, label=kind, alpha=0.6)
    ax.set(xlabel=r"incoming boundary $\partial_{in}(C)$", ylabel=r"structural increment $p_d-p_0$")
    ax.set_title("(b) floor vs. boundary")

    ax = axes[2]
    for kind, label in (("ER_scale_fixedB", "fixed $B=4$"), ("ER_scale_BpropN", r"$B=\lceil0.2N\rceil$")):
        sub = df[df.kind == kind]
        agg = sub.groupby("n").pd_exact.agg(["mean", "std", "count"])
        ci = 1.96 * agg["std"] / np.sqrt(agg["count"])
        ax.errorbar(agg.index, agg["mean"], yerr=ci, marker="o", markersize=2.5, label=label)
    ax.axhline(P.p0, linestyle="--", linewidth=0.8)
    ax.set(xlabel=r"population $N$", ylabel=r"detection floor")
    ax.set_xscale("log")
    ax.set_title("(c) budget scaling")
    ax.legend(fontsize=6, frameon=False)
    fig.tight_layout(pad=0.35)
    fig.savefig(FIG / "fig_structural_floor.pdf", bbox_inches="tight")
    fig.savefig(FIG / "fig_structural_floor.png", dpi=250, bbox_inches="tight")
    plt.close(fig)
    return df


def diversion_delta(W: np.ndarray, idx: np.ndarray, intensity: float, mode: str,
                    base_s: float = P.nonmember_suspicion) -> tuple[float, float, float]:
    n = W.shape[0]
    coalition_mask = np.zeros(n, dtype=bool)
    coalition_mask[idx] = True
    s0 = np.full(n, base_s)
    s0[idx] = 0.10
    q0 = coalition_share_graph(W, s0, idx, P.alpha, P.lambda_prop)
    omega = W[:, idx].sum(axis=1)
    candidates = np.where(~coalition_mask)[0]
    if mode == "reciprocated":
        selected = candidates[np.argsort(omega[candidates])[-max(1, len(candidates)//4):]]
    elif mode == "distant":
        selected = candidates[np.argsort(omega[candidates])[:max(1, len(candidates)//4)]]
    else:
        raise ValueError(mode)
    s1 = s0.copy()
    s1[selected] = np.clip(s1[selected] + intensity, 0.0, 1.0)
    q1 = coalition_share_graph(W, s1, idx, P.alpha, P.lambda_prop)

    z0 = graph_scores(W, s0, P.alpha, P.lambda_prop)
    Zc = z0[idx].sum()
    Zn = z0[~coalition_mask].sum()
    delta_mass = np.power(s1, P.alpha) - np.power(s0, P.alpha)
    lhs = P.lambda_prop * float((omega * delta_mass)[~coalition_mask].sum())
    kappa = W[:, ~coalition_mask].sum(axis=1)
    rhs = (Zc / Zn) * float(((1.0 + P.lambda_prop * kappa) * delta_mass)[~coalition_mask].sum()) if Zn > 0 else np.inf
    predicted = -1 if lhs < rhs else (1 if lhs > rhs else 0)
    observed = -1 if q1 < q0 else (1 if q1 > q0 else 0)
    return q1 - q0, predicted, observed


def simulate_myopic_detected_only(eta: float, seed: int, epochs: int = 120) -> np.ndarray:
    rng = np.random.default_rng(seed)
    T = 1.0
    trace = []
    R = 0.35
    for _ in range(epochs):
        pdv = pd_from_u(1.0 - T)
        dev = pdv < R
        detected = dev and (rng.random() < pdv)
        y = 0.0 if detected else 1.0
        T = (1.0 - eta) * T + eta * y
        trace.append(T)
    return np.asarray(trace)


def deterministic_myopic(eta: float, epochs: int = 80) -> np.ndarray:
    R = 0.35
    # Monotone threshold for the exact share-based detection map.
    f = lambda u: pd_from_u(u) - R
    u_star = brentq(f, 0.0, 1.0)
    T_star = 1.0 - u_star
    T = 1.0
    out = []
    for _ in range(epochs):
        if T > T_star:
            T = (1.0 - eta) * T  # full-evidence deviation branch
        else:
            T = (1.0 - eta) * T + eta
        out.append(T)
    return np.asarray(out)


def generate_diversion_and_dynamics() -> pd.DataFrame:
    rows = []
    kinds = ("ER", "WS", "BA", "SBM", "Karate")
    for kind in kinds:
        draws = 1 if kind == "Karate" else P.graph_draws
        for draw in range(draws):
            n = 34 if kind == "Karate" else 40
            g = make_graph(kind, n, seed=5000 + draw)
            W, nodes = directed_normalized_matrix(g)
            c_nodes = choose_coalition(g, P.coalition_size)
            idx = np.array([nodes.index(x) for x in c_nodes])
            for mode in ("distant", "reciprocated"):
                for intensity in np.linspace(0.0, 0.60, 7):
                    delta, pred, obs = diversion_delta(W, idx, float(intensity), mode)
                    rows.append({"kind": kind, "draw": draw, "mode": mode,
                                 "intensity": intensity, "delta_share": delta,
                                 "predicted_sign": pred, "observed_sign": obs})
    df = pd.DataFrame(rows)
    df.to_csv(DATA / "diversion_and_dynamics.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.55))
    ax = axes[0]
    for mode, label in (("distant", "frame distant nodes"), ("reciprocated", "frame in-neighbors")):
        sub = df[(df["kind"] != "Karate") & (df["mode"] == mode)]
        agg = sub.groupby("intensity").delta_share.agg(["mean", "std", "count"])
        ci = 1.96 * agg["std"] / np.sqrt(agg["count"])
        ax.errorbar(agg.index, agg["mean"], yerr=ci, marker="o", markersize=3, label=label)
    ax.axhline(0.0, linestyle="--", linewidth=0.8)
    ax.set(xlabel="framing intensity", ylabel=r"paired change $\Delta q_C$")
    ax.set_title("(a) diversion versus backfire")
    ax.legend(fontsize=6.5, frameon=False)

    ax = axes[1]
    t1 = deterministic_myopic(0.85)
    t2 = simulate_myopic_detected_only(0.85, seed=7, epochs=len(t1))
    ax.plot(np.arange(len(t1)), t1, label="full-evidence deterministic")
    ax.plot(np.arange(len(t2)), t2, label="detected-only stochastic", alpha=0.8)
    ax.set(xlabel="epoch", ylabel=r"coalition trust $T_C(t)$", ylim=(-0.02, 1.02))
    ax.set_title("(b) myopic recording regimes", pad=34)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        fontsize=5.9,
        frameon=False,
        borderaxespad=0.0,
        handlelength=2.0,
        labelspacing=0.25,
    )
    fig.tight_layout(pad=0.45)
    fig.savefig(FIG / "fig_diversion_dynamics.pdf", bbox_inches="tight")
    fig.savefig(FIG / "fig_diversion_dynamics.png", dpi=250, bbox_inches="tight")
    plt.close(fig)
    return df


def generate_floor_mitigation() -> pd.DataFrame:
    rows = []
    R_values = (0.25, 0.40, 0.55)
    for qmin in np.linspace(0.0, 0.65, 131):
        phis, pdv = compute_pd_curve(regime="detected_only", q_floor=float(qmin))
        for R in R_values:
            payoff = phis * (R - pdv)
            idx = int(np.argmax(payoff))
            rows.append({"R": R, "qmin": qmin, "phi_star": float(phis[idx]),
                         "pd_star": float(pdv[idx]), "payoff": float(payoff[idx]),
                         "required": required_share_floor(R)})
    df = pd.DataFrame(rows)
    df.to_csv(DATA / "floor_mitigation.csv", index=False)
    return df


def summarize(eq: pd.DataFrame, stoch: pd.DataFrame, struct: pd.DataFrame, div: pd.DataFrame, floor: pd.DataFrame) -> None:
    alpha2 = eq[eq.alpha == 2.0]
    samples = []
    for R in (0.08, 0.12, 0.25, 0.40, 0.55):
        for regime in ("detected_only", "full_evidence"):
            row = alpha2[(alpha2.regime == regime)].iloc[(alpha2[(alpha2.regime == regime)].R - R).abs().argmin()]
            samples.append({"R": R, "regime": regime, "phi_star": float(row.phi_star),
                            "payoff": float(row.payoff), "required_qmin": required_share_floor(R)})
    pd.DataFrame(samples).to_csv(DATA / "certificate_examples.csv", index=False)

    base = struct[(struct.kind.isin(["ER", "WS", "BA", "SBM"])) & (struct["lambda"] == 0.5)]
    tightness = base.q_bound.sum() / base.q_exact.sum()
    sign_rows = div[div.intensity > 0]
    sign_acc = float((sign_rows.predicted_sign == sign_rows.observed_sign).mean())
    eta_sub = stoch[stoch.convention == "eta_sweep"].copy()
    stats = {
        "parameters": asdict(P),
        "mean_structural_bound_fraction_at_lambda_0_5": float(tightness),
        "directed_diversion_sign_agreement": sign_acc,
        "trust_variance_eta_0_15": float(eta_sub[np.isclose(eta_sub.eta, 0.15)].var_T.mean()),
        "trust_variance_eta_0_85": float(eta_sub[np.isclose(eta_sub.eta, 0.85)].var_T.mean()),
        "required_qmin_R_0_25": required_share_floor(0.25),
        "required_qmin_R_0_40": required_share_floor(0.40),
        "required_qmin_R_0_55": required_share_floor(0.55),
    }
    (DATA / "summary.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")


if __name__ == "__main__":
    eq = generate_equilibrium_and_floor()
    stoch = generate_stochastic_validation()
    struct = generate_structural_results()
    div = generate_diversion_and_dynamics()
    floor = generate_floor_mitigation()
    summarize(eq, stoch, struct, div, floor)
    print((DATA / "summary.json").read_text())
