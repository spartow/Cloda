from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

import generate_results as gr  # noqa: E402


class MechanismTests(unittest.TestCase):
    def test_detection_boundaries(self) -> None:
        self.assertAlmostEqual(gr.detection_from_share(0.0), gr.P.p0)
        self.assertAlmostEqual(gr.detection_from_share(1.0), 1.0)

    def test_required_floor_inverts_detection(self) -> None:
        for ratio in (0.12, 0.25, 0.40, 0.55, 0.90):
            q = gr.required_share_floor(ratio)
            self.assertAlmostEqual(gr.detection_from_share(q), ratio, places=12)

    def test_flat_share_aggregates_members(self) -> None:
        u = 0.2
        m = 3
        n = 20
        sbar = 0.15
        expected = m * u**2 / (m * u**2 + (n - m) * sbar**2)
        self.assertAlmostEqual(gr.flat_share(u, m=m, n=n, alpha=2, sbar=sbar), expected)

    def test_least_fixed_point_satisfies_equation(self) -> None:
        for phi in (0.05, 0.25, 0.60, 1.0):
            u = gr.solve_detected_only_u(phi)
            rhs = phi * gr.pd_from_u(u)
            self.assertAlmostEqual(u, rhs, places=10)

    def test_structural_bound_is_lower_bound(self) -> None:
        for kind in ("ER", "WS", "BA", "SBM"):
            for seed in range(5):
                graph = gr.make_graph(kind, 20, seed=seed)
                W, nodes = gr.directed_normalized_matrix(graph)
                coalition = gr.choose_coalition(graph, gr.P.coalition_size)
                idx = np.array([nodes.index(node) for node in coalition], dtype=int)
                suspicion = np.full(len(nodes), gr.P.nonmember_suspicion)
                suspicion[idx] = 0.0
                exact = gr.coalition_share_graph(W, suspicion, idx, gr.P.alpha, gr.P.lambda_prop)
                bound = gr.structural_bound(
                    W,
                    idx,
                    lam=gr.P.lambda_prop,
                    smin=gr.P.nonmember_suspicion,
                    smax=gr.P.nonmember_suspicion,
                    alpha=gr.P.alpha,
                )
                self.assertLessEqual(bound, exact + 1e-12)

    def test_diversion_condition_predicts_sign(self) -> None:
        graph = gr.make_graph("ER", 40, seed=7)
        W, nodes = gr.directed_normalized_matrix(graph)
        coalition = gr.choose_coalition(graph, gr.P.coalition_size)
        idx = np.array([nodes.index(node) for node in coalition], dtype=int)
        for mode in ("distant", "reciprocated"):
            delta, predicted, observed = gr.diversion_delta(W, idx, 0.1, mode)
            self.assertNotEqual(predicted, 0)
            self.assertEqual(predicted, observed)
            self.assertEqual(int(math.copysign(1, delta)), observed)


if __name__ == "__main__":
    unittest.main()
