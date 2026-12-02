"""Тесты модуля сравнения стратегий досъёмки (repeat_optical)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from shapely.ops import unary_union

import sro_generator.repeat_optical as ro
from sro_generator.target_model import generate_target_objects


@pytest.fixture(scope="module")
def district():
    d, _ = ro.research_district()
    return d


@pytest.fixture(scope="module")
def target_union(district):
    t = generate_target_objects(ro.research_target_params("uniform"), district,
                                ro._rng(7, 0, ro._TARGET_SALT))
    return unary_union([o.geometry for o in t.objects])


class TestParams:
    def test_mode_for_rho(self):
        assert ro.mode_for_rho(0.0) == ro.MODE_INDEPENDENT
        assert ro.mode_for_rho(0.4) == ro.MODE_CORRELATED
        assert ro.mode_for_rho(1.0) == ro.MODE_PERSISTENT

    def test_validation(self):
        with pytest.raises(ValueError):
            ro.RepeatOpticalParams(q=0.0)
        with pytest.raises(ValueError):
            ro.RepeatOpticalParams(q=1.0)
        with pytest.raises(ValueError):
            ro.RepeatOpticalParams(rho=1.5)
        with pytest.raises(ValueError):
            ro.RepeatOpticalParams(n_shots_max=0)
        with pytest.raises(ValueError):
            ro.RepeatOpticalParams(n_shots_max=5, m_checkpoints=(1, 10))

    def test_default_checkpoints_adapt(self):
        p = ro.RepeatOpticalParams(n_shots_max=6)
        assert p.m_checkpoints == (1, 2, 3, 5)
        p = ro.RepeatOpticalParams(n_shots_max=1)
        assert p.m_checkpoints == (1,)


class TestMaskSequence:
    def test_cloudiness_calibrated(self, district):
        p = ro.RepeatOpticalParams(q=0.6, rho=0.0, n_shots_max=4)
        seq = ro.generate_mask_sequence(p, district, np.random.default_rng(11))
        assert len(seq.masks) == 4
        for q_a in seq.q_actual:
            assert abs(q_a - 0.6) <= max(p.cloud_tol, 0.05)

    def test_persistent_mode_identical_masks(self, district):
        p = ro.RepeatOpticalParams(q=0.4, rho=1.0, n_shots_max=5)
        seq = ro.generate_mask_sequence(p, district, np.random.default_rng(3))
        assert seq.mode == ro.MODE_PERSISTENT
        assert seq.n_reused == 4
        for u in seq.mask_unions[1:]:
            assert u.equals(seq.mask_unions[0])
        assert seq.jaccard_mean == pytest.approx(1.0)

    def test_independent_mode_no_reuse(self, district):
        p = ro.RepeatOpticalParams(q=0.4, rho=0.0, n_shots_max=5)
        seq = ro.generate_mask_sequence(p, district, np.random.default_rng(3))
        assert seq.mode == ro.MODE_INDEPENDENT
        assert seq.n_reused == 0
        assert len(seq.jaccard_consecutive) == 4

    def test_correlation_increases_overlap(self, district):
        """Степень перекрытия масок растёт с ρ (контроль корреляции)."""
        j_by_rho = {}
        for rho in (0.0, 0.9):
            js = []
            for s in range(4):
                p = ro.RepeatOpticalParams(q=0.4, rho=rho, n_shots_max=6)
                seq = ro.generate_mask_sequence(p, district, np.random.default_rng(100 + s))
                js.append(seq.jaccard_mean)
            j_by_rho[rho] = float(np.mean(js))
        assert j_by_rho[0.9] > j_by_rho[0.0]

    def test_reproducibility(self, district):
        p = ro.RepeatOpticalParams(q=0.4, rho=0.5, n_shots_max=6)
        a = ro.generate_mask_sequence(p, district, np.random.default_rng(42))
        b = ro.generate_mask_sequence(p, district, np.random.default_rng(42))
        assert a.q_actual == b.q_actual
        assert a.reused == b.reused
        assert a.jaccard_consecutive == b.jaccard_consecutive


class TestResidual:
    def test_residual_nested_and_monotone(self, district, target_union):
        p = ro.RepeatOpticalParams(q=0.4, rho=0.5, n_shots_max=8)
        seq = ro.generate_mask_sequence(p, district, np.random.default_rng(9))
        u_list = ro.residual_unions(target_union, seq.mask_unions)
        areas = [float(u.area) for u in u_list]
        for a_prev, a_next in zip(areas, areas[1:]):
            assert a_next <= a_prev + 1e-9
        p_opt = ro.optical_completeness(target_union, seq.mask_unions)
        assert all(0.0 <= v <= 1.0 for v in p_opt)
        for v_prev, v_next in zip(p_opt, p_opt[1:]):
            assert v_next >= v_prev - 1e-12
        # P_опт + P_скр = 1
        s_t = float(target_union.area)
        assert p_opt[0] + areas[0] / s_t == pytest.approx(1.0, abs=1e-9)

    def test_persistent_stalls(self, district, target_union):
        """При ρ = 1 повторная оптическая съёмка не даёт прироста."""
        p = ro.RepeatOpticalParams(q=0.5, rho=1.0, n_shots_max=6)
        seq = ro.generate_mask_sequence(p, district, np.random.default_rng(5))
        p_opt = ro.optical_completeness(target_union, seq.mask_unions)
        assert max(p_opt) - min(p_opt) < 1e-12


class TestThresholdCrossing:
    def test_basic(self):
        assert ro.threshold_crossing([0, 1, 2, 3], [0.5, 0.9, 0.95, 1.0], 0.9) == 1
        assert ro.threshold_crossing([0, 1], [0.5, 0.6], 0.9) is None
        assert ro.threshold_crossing([0, 1], [math.nan, 0.95], 0.9) == 1


class TestSummarize:
    def test_stats(self):
        s = ro.summarize_values([1.0, 2.0, 3.0, 4.0])
        assert s["n"] == 4
        assert s["m_star"] == pytest.approx(2.5)
        assert s["d_tilde"] == pytest.approx(5.0 / 3.0)
        assert s["sigma_tilde"] == pytest.approx(math.sqrt(5.0 / 3.0))
        assert s["ci_low"] < s["m_star"] < s["ci_high"]
        s1 = ro.summarize_values([1.0])
        assert s1["n"] == 1 and math.isnan(s1["m_star"])


@pytest.mark.slow
class TestStrategies:
    """Полный сценарий с орбитальной моделью plane_sar (медленные тесты)."""

    TASK = {"law": "uniform", "q": 0.4, "rho": 0.5, "seed": 321, "rep": 0,
            "m_max": 10, "m_checkpoints": (1, 3, 10),
            "k_checkpoints": (0, 5, 10, 30, 70), "with_orbital": True}

    @pytest.fixture(scope="class")
    def row(self):
        return ro.run_scenario(dict(self.TASK))

    def test_status_and_invariants(self, row):
        assert row["status"] == "ok"
        assert row["invariants_ok"], row["invariant_notes"]

    def test_curves_start_at_optical(self, row):
        # k = 0: итоговая полнота равна полноте повторной оптики
        assert row["B_p_t_k0"] == pytest.approx(row["p_opt_m1"], abs=1e-9)
        for m in (1, 3, 10):
            assert row[f"C{m}_p_t_k0"] == pytest.approx(row[f"p_opt_m{m}"], abs=1e-9)

    def test_monotone_in_k(self, row):
        for prefix in ("B", "C1", "C3", "C10"):
            vals = [row[f"{prefix}_p_t_k{k}"] for k in (0, 5, 10, 30, 70)]
            for a, b in zip(vals, vals[1:]):
                assert b >= a - 1e-12
            assert all(-1e-12 <= v <= 1 + 1e-9 for v in vals)

    def test_orbit_within_potential(self, row):
        assert row["reachable_orb"] <= row["reachable_pot"] + 1e-9

    def test_c_not_worse_than_b(self, row):
        # жадный отбор — эвристика: допускаем малый дефицит на промежуточных k
        for m in (3, 10):
            for k in (0, 5, 10, 30, 70):
                assert row[f"C{m}_p_t_k{k}"] >= row[f"B_p_t_k{k}"] - 1e-6

    def test_statistical_reproducibility(self, row):
        row2 = ro.run_scenario(dict(self.TASK))
        for key in ("p_opt_m1", "p_opt_m10", "B_p_t_k30", "C10_p_t_k30",
                    "B_k_95", "C10_k_95", "n_feasible_frames", "jaccard_mean"):
            assert row[key] == row2[key], key

    def test_seed_changes_result(self, row):
        row3 = ro.run_scenario({**self.TASK, "seed": 999})
        assert row3["p_opt_m1"] != row["p_opt_m1"]

    def test_without_orbital(self):
        row = ro.run_scenario({**self.TASK, "with_orbital": False, "seed": 55})
        assert row["status"] == "ok"
        assert "B_p_t_k0" not in row
        assert row["p_opt_m10"] >= row["p_opt_m1"]
