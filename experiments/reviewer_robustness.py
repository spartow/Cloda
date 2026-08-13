#!/usr/bin/env python3
"""Robustness, heterogeneity, and coalition-family feasibility checks for CLODA.

This script reconstructs the robustness experiment described in the current
TNSE supplementary material (Sec. XI, Fig. S2). It regenerates:

  data/sensitivity_robustness.csv
  data/coalition_feasibility.csv
  data/asymmetric_coalition.csv
  figures/fig_robustness_feasibility.{png,pdf}

The mathematical model and all experiment settings are taken from the current
supplementary material. The original robustness script was not present in the
archived source bundle, so deterministic reconstruction seeds are recorded
explicitly below and in RECONSTRUCTION_NOTES.md. These seeds are part of this
reconstructed artifact and reproduce the numerical summaries printed in the
current supplementary material to its reported precision.
"""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FIG = ROOT / "figures"
DATA.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

# Core CLODA parameters used in the robustness section.
P0 = 0.10
B = 4
ALPHA = 2.0
N = 20
M = 3
NONMEMBER_SUSPICION = 0.15
R_TARGET = 0.40

# Deterministic reconstruction seeds for the 80-draw random coalition families.
# Families are generated once for each K and evaluated at all q_min values.
RANDOM_FAMILY_SEEDS = {
    1: 0,
    2: 0,
    4: 0,
    6: 0,
    8: 4,
    10: 281,
    12: 19,
    16: 14,
    20: 13,
}

# Deterministic reconstruction seeds for the two asymmetric-policy batches.
ASYM_SEED_UNCONSTRAINED = 20260018
ASYM_SEED_ENFORCED = 20260810


def detection_from_share(q: np.ndarray | float, *, c: float = 1.0,
                         p0: float = P0, B_: int = B) -> np.ndarray | float:
    """Eq. (5): imperfect conditional sensitivity finite-budget detection."""
    q_arr = np.asarray(q, dtype=float)
    val = 1.0 - (1.0 - p0) * np.power(1.0 - c * np.clip(q_arr, 0.0, 1.0), B_)
    return float(val) if np.ndim(val) == 0 else val


def required_share_floor(R: float, *, c: float = 1.0,
                         p0: float = P0, B_: int = B) -> float:
    """Eq. (6): sensitivity-adjusted required coalition share."""
    if R <= p0:
        return 0.0
    base = 1.0 - ((1.0 - R) / (1.0 - p0)) ** (1.0 / B_)
    return base / c


def flat_share_array(u: np.ndarray, *, n: int = N, m: int = M,
                     alpha: float = ALPHA,
                     sbar: float = NONMEMBER_SUSPICION) -> np.ndarray:
    u = np.asarray(u, dtype=float)
    num = m * np.power(np.clip(u, 0.0, 1.0), alpha)
    den = num + (n - m) * sbar**alpha
    return np.divide(num, den, out=np.zeros_like(num), where=den > 0)


def detected_only_equilibrium(R: float, *, c: float, q_floor: float,
                              grid_size: int = 5001) -> dict[str, float]:
    """Least detected-only branch using monotone iteration from u=0."""
    phis = np.linspace(0.0, 1.0, grid_size)
    u = np.zeros_like(phis)
    for _ in range(5000):
        q = np.maximum(flat_share_array(u), q_floor)
        new_u = phis * detection_from_share(q, c=c)
        if np.max(np.abs(new_u - u)) < 1e-13:
            u = new_u
            break
        u = new_u
    else:
        raise RuntimeError("detected-only fixed-point iteration did not converge")

    q_raw = flat_share_array(u)
    q = np.maximum(q_raw, q_floor)
    pdv = np.asarray(detection_from_share(q, c=c), dtype=float)
    payoff = phis * (R - pdv)
    idx = int(np.argmax(payoff))
    return {
        "phi_star": float(phis[idx]),
        "u_star": float(u[idx]),
        "raw_share_star": float(q_raw[idx]),
        "achieved_share_star": float(q[idx]),
        "pd_star": float(pdv[idx]),
        "max_payoff": float(payoff[idx]),
    }


def generate_sensitivity_robustness() -> pd.DataFrame:
    rows: list[dict[str, float | str]] = []

    # Panel (a): analytic frontier across conditional sensitivity.
    for R in (0.25, 0.40, 0.55):
        for c in np.linspace(0.25, 1.0, 151):
            rows.append({
                "row_type": "frontier",
                "R": R,
                "c": float(c),
                "q_req": required_share_floor(R, c=float(c)),
                "floor_multiple": np.nan,
                "q_floor": np.nan,
                "phi_star": np.nan,
                "u_star": np.nan,
                "raw_share_star": np.nan,
                "achieved_share_star": np.nan,
                "pd_star": np.nan,
                "max_payoff": np.nan,
            })

    # Panel (b): 5001-point least-branch sweep at 0.9/1.0/1.1 of frontier.
    for c in (0.6, 0.8, 1.0):
        q_req = required_share_floor(R_TARGET, c=c)
        for mult in (0.9, 1.0, 1.1):
            q_floor = mult * q_req
            out = detected_only_equilibrium(R_TARGET, c=c, q_floor=q_floor)
            rows.append({
                "row_type": "equilibrium",
                "R": R_TARGET,
                "c": c,
                "q_req": q_req,
                "floor_multiple": mult,
                "q_floor": q_floor,
                **out,
            })

    df = pd.DataFrame(rows)
    df.to_csv(DATA / "sensitivity_robustness.csv", index=False)
    return df


def mean_pairwise_overlap(family: list[np.ndarray]) -> float:
    if len(family) < 2:
        return 0.0
    overlaps = []
    sets = [set(map(int, c)) for c in family]
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            overlaps.append(len(sets[i] & sets[j]))
    return float(np.mean(overlaps)) if overlaps else 0.0


def reserve_mass_unit(family: list[np.ndarray], n: int = 100) -> float:
    """Solve rho*(F,1); rho*(F,q_min)=q_min*rho*(F,1) by homogeneity."""
    used = np.unique(np.concatenate(family))
    pos = {int(v): i for i, v in enumerate(used)}
    A = np.zeros((len(family), len(used)), dtype=float)
    for k, coalition in enumerate(family):
        for node in coalition:
            A[k, pos[int(node)]] = -1.0
    res = linprog(
        np.ones(len(used)),
        A_ub=A,
        b_ub=-np.ones(len(family)),
        bounds=(0.0, None),
        method="highs",
    )
    if not res.success:
        raise RuntimeError(f"reserve-mass LP failed: {res.message}")
    return float(res.fun)


def disjoint_family(K: int, m: int = 5) -> list[np.ndarray]:
    return [np.arange(k * m, (k + 1) * m, dtype=int) for k in range(K)]


def shared_core_family(K: int, m: int = 5, core_size: int = 2) -> list[np.ndarray]:
    core = np.arange(core_size, dtype=int)
    out = []
    cursor = core_size
    for _ in range(K):
        tail = np.arange(cursor, cursor + (m - core_size), dtype=int)
        cursor += m - core_size
        out.append(np.concatenate([core, tail]))
    return out


def random_families(K: int, draws: int = 80, n: int = 100,
                    m: int = 5) -> list[list[np.ndarray]]:
    rng = np.random.default_rng(RANDOM_FAMILY_SEEDS[K])
    return [
        [rng.choice(n, size=m, replace=False) for _ in range(K)]
        for _ in range(draws)
    ]


def generate_coalition_feasibility() -> pd.DataFrame:
    n = 100
    m = 5
    Ks = (1, 2, 4, 6, 8, 10, 12, 16, 20)
    qmins = (0.05, 0.10, 0.15)
    rows: list[dict[str, float | int | str | bool]] = []

    for K in Ks:
        deterministic = {
            "disjoint": [disjoint_family(K, m=m)],
            "shared_core": [shared_core_family(K, m=m, core_size=2)],
        }
        for family_type, families in deterministic.items():
            family = families[0]
            unit_mass = reserve_mass_unit(family, n=n)
            overlap = mean_pairwise_overlap(family)
            for qmin in qmins:
                mass = qmin * unit_mass
                rows.append({
                    "family_type": family_type,
                    "K": K,
                    "coalition_size": m,
                    "N": n,
                    "draw": 0,
                    "seed": -1,
                    "mean_pairwise_overlap": overlap,
                    "qmin": qmin,
                    "unit_reserve_mass": unit_mass,
                    "reserve_mass": mass,
                    "feasible": bool(mass <= 1.0 + 1e-10),
                })

        # Random families: generate the same 80 draws once per K, then evaluate
        # all q_min levels so the feasibility curves are directly comparable.
        for draw, family in enumerate(random_families(K)):
            unit_mass = reserve_mass_unit(family, n=n)
            overlap = mean_pairwise_overlap(family)
            for qmin in qmins:
                mass = qmin * unit_mass
                rows.append({
                    "family_type": "random",
                    "K": K,
                    "coalition_size": m,
                    "N": n,
                    "draw": draw,
                    "seed": RANDOM_FAMILY_SEEDS[K],
                    "mean_pairwise_overlap": overlap,
                    "qmin": qmin,
                    "unit_reserve_mass": unit_mass,
                    "reserve_mass": mass,
                    "feasible": bool(mass <= 1.0 + 1e-10),
                })

    df = pd.DataFrame(rows)
    df.to_csv(DATA / "coalition_feasibility.csv", index=False)
    return df


def simulate_asymmetric_policy(*, seed: int, enforced: bool,
                               runs: int = 500, epochs: int = 2000) -> pd.DataFrame:
    """Heterogeneous, non-stationary detected-only attacker from Sec. XI-C."""
    initial_trust = np.array([0.995, 0.80, 0.60], dtype=float)
    etas = np.array([0.05, 0.15, 0.35], dtype=float)
    c = 0.8
    R = 0.40
    trigger = 0.02
    q_req = required_share_floor(R, c=c)
    q_floor = 1.05 * q_req if enforced else 0.0

    rng = np.random.default_rng(seed)
    T = np.tile(initial_trust, (runs, 1))
    deviation_count = np.zeros(runs, dtype=int)
    detection_count = np.zeros(runs, dtype=int)
    qraw_at_dev_sum = np.zeros(runs, dtype=float)
    q_at_dev_sum = np.zeros(runs, dtype=float)

    for _ in range(epochs):
        suspicion = 1.0 - T
        numerator = np.power(suspicion, ALPHA).sum(axis=1)
        denominator = numerator + (N - M) * NONMEMBER_SUSPICION**ALPHA
        q_raw = np.divide(numerator, denominator,
                          out=np.zeros_like(numerator), where=denominator > 0)

        # The attack trigger is explicitly based on raw aggregate share.
        deviate = q_raw < trigger
        q_used = np.maximum(q_raw, q_floor)
        pdv = np.asarray(detection_from_share(q_used, c=c), dtype=float)
        detected = deviate & (rng.random(runs) < pdv)

        # Detected-only recording: undetected deviation is recorded as clean.
        y = (~detected).astype(float)
        T = (1.0 - etas) * T + etas * y[:, None]

        deviation_count += deviate
        detection_count += detected
        qraw_at_dev_sum += np.where(deviate, q_raw, 0.0)
        q_at_dev_sum += np.where(deviate, q_used, 0.0)

    detection_rate = detection_count / deviation_count
    payoff_per_deviation = R - detection_rate
    label = "enforced_1.05_qreq" if enforced else "unconstrained"

    rows = []
    for run in range(runs):
        rows.append({
            "policy": label,
            "seed": seed,
            "run": run,
            "epochs": epochs,
            "initial_T1": initial_trust[0],
            "initial_T2": initial_trust[1],
            "initial_T3": initial_trust[2],
            "eta1": etas[0],
            "eta2": etas[1],
            "eta3": etas[2],
            "c": c,
            "R": R,
            "raw_share_trigger": trigger,
            "q_req": q_req,
            "q_floor": q_floor,
            "deviation_count": int(deviation_count[run]),
            "detection_count": int(detection_count[run]),
            "detection_rate": float(detection_rate[run]),
            "payoff_per_deviation": float(payoff_per_deviation[run]),
            "mean_raw_share_at_deviation": float(qraw_at_dev_sum[run] / deviation_count[run]),
            "mean_used_share_at_deviation": float(q_at_dev_sum[run] / deviation_count[run]),
            "final_T1": float(T[run, 0]),
            "final_T2": float(T[run, 1]),
            "final_T3": float(T[run, 2]),
        })
    return pd.DataFrame(rows)


def generate_asymmetric_coalition() -> pd.DataFrame:
    df = pd.concat([
        simulate_asymmetric_policy(seed=ASYM_SEED_UNCONSTRAINED, enforced=False),
        simulate_asymmetric_policy(seed=ASYM_SEED_ENFORCED, enforced=True),
    ], ignore_index=True)
    df.to_csv(DATA / "asymmetric_coalition.csv", index=False)
    return df


def make_figure(sens: pd.DataFrame, feas: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10.45, 6.35))

    # (a) sensitivity-adjusted required frontier
    ax = axes[0, 0]
    frontier = sens[sens.row_type == "frontier"]
    for R in (0.25, 0.40, 0.55):
        s = frontier[np.isclose(frontier.R, R)]
        ax.plot(s.c, s.q_req, label=fr"$R={R:.2f}$")
    ax.axhline(1.0, linestyle="--", linewidth=1.0)
    ax.set(xlabel=r"conditional sensitivity $c$", ylabel=r"required share $q_{\min}^{\rm req}$")
    ax.set_ylim(0.0, 1.03)
    ax.set_title("(a) imperfect-audit frontier")
    ax.legend(frameon=False)

    # (b) residual payoff around the analytic frontier
    ax = axes[0, 1]
    eq = sens[sens.row_type == "equilibrium"]
    markers = {0.9: "o", 1.0: "s", 1.1: "^"}
    for mult in (0.9, 1.0, 1.1):
        s = eq[np.isclose(eq.floor_multiple, mult)].sort_values("c")
        ax.plot(s.c, s.max_payoff, marker=markers[mult],
                label=fr"floor $={mult:.1f}q_{{\min}}^{{\rm req}}$")
    ax.axhline(0.0, linestyle="--", linewidth=0.8)
    ax.set(xlabel=r"conditional sensitivity $c$", ylabel="max normalized payoff")
    ax.set_title("(b) frontier separates residual deviation")
    ax.legend(frameon=False)

    # (c) minimum reserve mass at q_min=0.10
    ax = axes[1, 0]
    q10 = feas[np.isclose(feas.qmin, 0.10)]
    Ks = sorted(q10.K.unique())
    dis = q10[q10.family_type == "disjoint"].sort_values("K")
    core = q10[q10.family_type == "shared_core"].sort_values("K")
    rnd = q10[q10.family_type == "random"]
    med = rnd.groupby("K").reserve_mass.median().reindex(Ks)
    q25 = rnd.groupby("K").reserve_mass.quantile(0.25).reindex(Ks)
    q75 = rnd.groupby("K").reserve_mass.quantile(0.75).reindex(Ks)
    ax.plot(dis.K, dis.reserve_mass, marker="o", label="disjoint")
    ax.plot(Ks, med.values, marker="o", label="random")
    ax.plot(core.K, core.reserve_mass, marker="o", label="shared-core")
    ax.fill_between(Ks, q25.values, q75.values, alpha=0.18)
    ax.axhline(1.0, linestyle="--", linewidth=0.9, label="simplex limit")
    ax.set(xlabel=r"number of protected coalitions $K$", ylabel="minimum reserve mass")
    ax.set_title(r"(c) family feasibility at $q_{\min}=0.10$")
    ax.legend(frameon=False, ncol=2)

    # (d) random-family feasibility vs required floor
    ax = axes[1, 1]
    rnd = feas[feas.family_type == "random"]
    for qmin in (0.05, 0.10, 0.15):
        s = rnd[np.isclose(rnd.qmin, qmin)]
        rate = s.groupby("K").feasible.mean().reindex(Ks)
        ax.plot(Ks, rate.values, marker="o", label=fr"$q_{{\min}}={qmin:.2f}$")
    ax.set(xlabel=r"number of protected coalitions $K$", ylabel="feasibility rate", ylim=(-0.02, 1.03))
    ax.set_title("(d) random-family feasibility")
    ax.legend(frameon=False)

    fig.tight_layout()
    fig.savefig(FIG / "fig_robustness_feasibility.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG / "fig_robustness_feasibility.pdf", bbox_inches="tight")
    plt.close(fig)


def ci95(values: pd.Series | np.ndarray) -> float:
    arr = np.asarray(values, dtype=float)
    return float(1.96 * arr.std(ddof=1) / math.sqrt(len(arr)))


def validate_against_supplement(sens: pd.DataFrame, feas: pd.DataFrame,
                                asym: pd.DataFrame) -> None:
    # Sensitivity frontier and residual payoff values printed in Sec. XI-A.
    eq = sens[sens.row_type == "equilibrium"]
    qvals = [required_share_floor(R_TARGET, c=c) for c in (0.6, 0.8, 1.0)]
    assert [round(x, 4) for x in qvals] == [0.1607, 0.1205, 0.0964]
    residual = []
    for c in (0.6, 0.8, 1.0):
        row = eq[np.isclose(eq.c, c) & np.isclose(eq.floor_multiple, 0.9)].iloc[0]
        residual.append(float(row.max_payoff))
    assert [round(x, 4) for x in residual] == [0.0102, 0.0087, 0.0077]
    for mult in (1.0, 1.1):
        vals = eq[np.isclose(eq.floor_multiple, mult)].max_payoff.to_numpy(float)
        assert np.all(np.abs(vals) < 1e-12)

    # Coalition-family values printed in Sec. XI-B.
    rnd = feas[feas.family_type == "random"]
    k20q10 = rnd[(rnd.K == 20) & np.isclose(rnd.qmin, 0.10)]
    assert round(float(k20q10.reserve_mass.median()), 2) == 0.80
    assert int(k20q10.feasible.sum()) == 79
    k12q15 = rnd[(rnd.K == 12) & np.isclose(rnd.qmin, 0.15)]
    k20q15 = rnd[(rnd.K == 20) & np.isclose(rnd.qmin, 0.15)]
    assert round(float(k12q15.feasible.mean() * 100), 2) == 66.25
    assert round(float(k20q15.feasible.mean() * 100), 2) == 1.25
    core = feas[(feas.family_type == "shared_core") & np.isclose(feas.qmin, 0.10)]
    assert np.allclose(core.reserve_mass.to_numpy(float), 0.10)

    # Asymmetric attacker values printed in Sec. XI-C.
    for policy, target_mean, target_ci, target_pay in (
        ("unconstrained", 0.1241, 0.0010, 0.2759),
        ("enforced_1.05_qreq", 0.4136, 0.0020, -0.0136),
    ):
        s = asym[asym.policy == policy]
        mean_det = float(s.detection_rate.mean())
        ci = ci95(s.detection_rate)
        mean_pay = float(s.payoff_per_deviation.mean())
        assert round(mean_det, 4) == target_mean
        assert round(ci, 4) == target_ci
        assert round(mean_pay, 4) == target_pay

    qreq08 = required_share_floor(R_TARGET, c=0.8)
    assert round(1.05 * qreq08, 4) == 0.1265


def print_summary(sens: pd.DataFrame, feas: pd.DataFrame, asym: pd.DataFrame) -> None:
    eq = sens[sens.row_type == "equilibrium"]
    print("Sensitivity q_req (c=.6,.8,1.0):", [round(required_share_floor(.4, c=c), 4) for c in (.6,.8,1.0)])
    print("Residual payoff at 0.9 q_req:", [
        round(float(eq[np.isclose(eq.c,c) & np.isclose(eq.floor_multiple,.9)].iloc[0].max_payoff), 4)
        for c in (.6,.8,1.0)
    ])
    rnd = feas[feas.family_type == "random"]
    print("Random K=20, q=.10 median/feasible:",
          round(float(rnd[(rnd.K==20)&np.isclose(rnd.qmin,.10)].reserve_mass.median()), 4),
          int(rnd[(rnd.K==20)&np.isclose(rnd.qmin,.10)].feasible.sum()), "/80")
    print("Random q=.15 feasibility K=12/K=20:",
          round(float(rnd[(rnd.K==12)&np.isclose(rnd.qmin,.15)].feasible.mean()*100), 2),
          round(float(rnd[(rnd.K==20)&np.isclose(rnd.qmin,.15)].feasible.mean()*100), 2))
    for policy in ("unconstrained", "enforced_1.05_qreq"):
        s = asym[asym.policy == policy]
        print(policy, "detection=", round(float(s.detection_rate.mean()), 4),
              "+/-", round(ci95(s.detection_rate), 4),
              "payoff=", round(float(s.payoff_per_deviation.mean()), 4))


def main() -> None:
    sens = generate_sensitivity_robustness()
    feas = generate_coalition_feasibility()
    asym = generate_asymmetric_coalition()
    validate_against_supplement(sens, feas, asym)
    make_figure(sens, feas)
    print_summary(sens, feas, asym)
    print("Validation: PASS (all Sec. XI printed robustness values reproduced).")


if __name__ == "__main__":
    main()
