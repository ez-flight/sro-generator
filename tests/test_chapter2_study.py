"""Тесты стенда экспериментальных серий главы 2 (benchmarks/chapter2_joint_study.py).

Проверяются геометрические инварианты совместной модели (P_opt + P_hid = 1,
ΔP_T = P_hid·C_U, монотонность накопленных кривых, границы [0,1]), калибровка
площадной облачности, воспроизводимость по seed, логика порогов и механика
resume CSV. Полные серии здесь не запускаются — только малые сценарии.
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

_spec = importlib.util.spec_from_file_location(
    "chapter2_joint_study", ROOT / "benchmarks" / "chapter2_joint_study.py")
ch = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ch)


class TestProtocol:
    def test_five_laws(self):
        assert ch.LAWS == ["uniform", "cluster", "regular", "linear", "curved"]

    def test_target_params_valid_all_laws(self):
        for law in ch.LAWS:
            p = ch.target_params_for(law)
            assert p.model == law and p.count == 60

    def test_sinuosity_levels_valid(self):
        # все уровни серии C допустимы моделью v2.7 (1.05…2.6)
        for k_s in ch.SINUOSITIES_C:
            p = ch.target_params_for("curved", k_s)
            assert p.curve_sinuosity == k_s

    def test_cell_seed_unique(self):
        seeds = {ch.cell_seed(10_000_000, c, r) for c in range(20) for r in range(200)}
        assert len(seeds) == 20 * 200

    def test_threshold_k(self):
        assert ch.threshold_k([0.5, 0.9, 0.95], 0.90) == 1
        assert ch.threshold_k([0.5, 0.8], 0.90) is None
        assert ch.threshold_k([1.0], 0.95) == 0


class TestCloudCalibration:
    def test_q_actual_within_tolerance(self):
        district, _ = ch.research_district()
        for q in (0.2, 0.4, 0.6, 0.8):
            obstacles, q_act, n_clouds, n_adj, retries = ch.calibrate_clouds(q, district, seed=42)
            assert abs(q_act - q) <= ch.CLOUD_TOL
            assert n_clouds >= 1 and len(obstacles.objects) == n_clouds

    def test_calibration_deterministic(self):
        district, _ = ch.research_district()
        r1 = ch.calibrate_clouds(0.4, district, seed=7)
        r2 = ch.calibrate_clouds(0.4, district, seed=7)
        assert r1[1] == r2[1] and r1[2] == r2[2]


class TestScenarioInvariants:
    def test_geometry_only_invariants(self):
        row = ch.run_scenario({"series": "A", "law": "uniform", "q": 0.4,
                               "cell_index": 0, "rep": 0, "seed": 1234,
                               "with_frames": False, "algos": ()})
        assert row["status"] == "ok"
        assert row["invariants_ok"]
        assert abs(row["p_opt"] + row["p_hid"] - 1.0) < 1e-9
        assert row["n_targets"] == 60
        assert row["n_visible"] + row["n_partial"] + row["n_hidden"] == 60
        assert abs(row["q_actual"] - 0.4) <= ch.CLOUD_TOL

    def test_reproducibility_by_seed(self):
        task = {"series": "A", "law": "cluster", "q": 0.4, "cell_index": 0,
                "rep": 0, "seed": 321, "with_frames": False, "algos": ()}
        r1 = ch.run_scenario(dict(task))
        r2 = ch.run_scenario(dict(task))
        assert r1["p_opt"] == r2["p_opt"]
        assert r1["q_actual"] == r2["q_actual"]

    @pytest.mark.parametrize("algo", ["greedy", "softmax"])
    def test_frames_curves_invariants(self, algo):
        row = ch.run_scenario({"series": "B", "law": "uniform", "q": 0.4,
                               "cell_index": 0, "rep": 0, "seed": 555,
                               "with_frames": True, "algos": (algo,)})
        assert row["status"] == "ok" and row["invariants_ok"]
        curve = row[f"{algo}_curve"]
        pt = np.asarray(curve["p_t"])
        cu = np.asarray(curve["c_u"], dtype=float)
        g = np.asarray(curve["g"], dtype=float)
        # кривая k = 0…70, неубывание, границы [0,1]
        assert len(pt) == ch.K_BUDGET + 1
        assert np.all(np.diff(pt) >= -1e-12)
        assert np.all(pt >= -1e-12) and np.all(pt <= 1.0 + 1e-9)
        assert np.all(np.diff(g) >= -1e-9) and np.all(g <= 1.0 + 1e-9)
        # тождество ΔP_T = P_hid·C_U
        d = np.asarray(curve["d_p_t"])
        assert float(np.max(np.abs(d - row["p_hid"] * cu))) < 1e-9
        # P_T(0) = P_opt
        assert abs(pt[0] - row["p_opt"]) < 1e-12
        # контрольные точки и пороги присутствуют
        for kc in ch.K_CONTROL:
            assert f"{algo}_p_t_k{kc}" in row
        for gamma in ch.THRESHOLDS_PT:
            v = row[f"{algo}_k_{int(gamma * 100)}"]
            assert v == "not_reached" or (isinstance(v, int) and 0 <= v <= ch.K_BUDGET)

    def test_curved_series_c_fields(self):
        row = ch.run_scenario({"series": "C", "law": "curved", "q": 0.4,
                               "cell_index": 2, "rep": 0, "seed": 777,
                               "sinuosity": 2.0, "with_frames": True,
                               "algos": ("greedy",), "with_nn_stats": True})
        assert row["status"] == "ok"
        # фактический K_s в полосе ±10 % от цели (режим v2.7)
        assert abs(row["sinuosity_actual"] - 2.0) <= 0.2
        assert row["nn_mean_m"] > 0 and row["ce_r"] > 0
        assert row["curve_length_m"] > 25_000  # русло длиннее хорды района

    def test_paired_scenario_d(self):
        row = ch.run_paired_scenario({"law": "uniform", "rep": 0, "seed": 555})
        assert row["status"] == "ok"
        assert abs(row["p_opt_area"] + row["p_hid_area"] - 1.0) < 1e-9
        assert abs(row["p_opt_binary"] + row["p_hid_binary"] - 1.0) < 1e-9
        assert math.isfinite(row["d_p_t_k20"])
        assert math.isfinite(row["d_p_opt"])


class TestStatisticsAndResume:
    def test_summarize_values_known_data(self):
        vals = [1.0, 2.0, 3.0, 4.0, 5.0]
        s = ch.summarize_values(vals)
        assert s["n"] == 5
        assert abs(s["m_star"] - 3.0) < 1e-12
        assert abs(s["d_tilde"] - 2.5) < 1e-12          # деление на n−1
        assert abs(s["sigma_tilde"] - math.sqrt(2.5)) < 1e-12
        assert s["ci_low"] < s["m_star"] < s["ci_high"]
        assert s["min"] == 1.0 and s["max"] == 5.0
        assert s["q50"] == 3.0

    def test_summarize_values_skips_nan(self):
        s = ch.summarize_values([1.0, math.nan, 3.0])
        assert s["n"] == 2

    def test_csv_resume_roundtrip(self, tmp_path):
        rows = [
            {"series": "A", "law": "uniform", "q_target": 0.4, "sinuosity_target": "",
             "rep": 0, "seed": 1, "status": "ok"},
            {"series": "A", "law": "uniform", "q_target": 0.4, "sinuosity_target": "",
             "rep": 1, "seed": 2, "status": "ok"},
        ]
        path = tmp_path / "runs.csv"
        ch.append_csv(path, rows, ["series", "law", "q_target", "sinuosity_target",
                                   "rep", "seed", "status"])
        done = ch.load_done_keys(path)
        assert ("A", "uniform", 0.4, 0.0, 0) in done
        assert ("A", "uniform", 0.4, 0.0, 1) in done
        assert ("A", "uniform", 0.4, 0.0, 2) not in done
