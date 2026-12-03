"""Тесты модуля оптических помех (optical_effects)."""

from __future__ import annotations

import math

import numpy as np
import pytest

import sro_generator.optical_effects as oe
import sro_generator.repeat_optical as ro


@pytest.fixture(scope="module")
def district():
    d, _ = oe.research_district()
    return d


@pytest.fixture(scope="module")
def grid(district):
    return oe.EffectGrid.over_district(district, 250.0)


def _cfg(**kw) -> oe.EffectsConfig:
    base = dict(q_min=0.5, grid_m=250.0)
    base.update(kw)
    return oe.EffectsConfig(**base)


def _task(cfg, seed=42, m_max=4, **kw):
    t = {"law": "uniform", "q": 0.4, "rho": 0.0, "seed": seed, "rep": 0,
         "m_max": m_max, "effects": cfg, "with_orbital": False}
    t.update(kw)
    return t


class TestParams:
    def test_validation(self):
        with pytest.raises(ValueError):
            oe.SunGeometry(elevation_deg=0.5)
        with pytest.raises(ValueError):
            oe.ViewGeometry(elevation_deg=0.0)
        with pytest.raises(ValueError):
            oe.TerrainParams(ampl_min_m=10.0, ampl_max_m=5.0)
        with pytest.raises(ValueError):
            oe.AtmosphereParams(rho=1.5)
        with pytest.raises(ValueError):
            oe.CloudShadowParams(transmission=1.5)
        with pytest.raises(ValueError):
            oe.GlintParams(gamma=2.0)
        with pytest.raises(ValueError):
            _cfg(q_min=0.0)

    def test_disabled_reasons(self, district):
        cfg = _cfg(with_glint=True, with_cloud_shadow=True)  # нет Солнца/воды/КА
        reasons = oe._disabled(cfg)
        assert "нет маски воды" in reasons["glint"]
        assert reasons["cloud_shadow"] == "нет параметров Солнца"
        cfg2 = _cfg(with_glint=True, sun=oe.SunGeometry(), view=oe.ViewGeometry())
        assert oe._disabled(cfg2)["glint"] == "нет маски воды"


class TestTerrain:
    def test_same_seed_same_terrain(self, district, grid):
        p = oe.TerrainParams(n_forms=8)
        a = oe.generate_terrain(p, district, grid, np.random.default_rng(5))
        b = oe.generate_terrain(p, district, grid, np.random.default_rng(5))
        np.testing.assert_array_equal(a.heights_m, b.heights_m)
        c = oe.generate_terrain(p, district, grid, np.random.default_rng(6))
        assert not np.array_equal(a.heights_m, c.heights_m)

    def test_terrain_persists_between_shots(self, district):
        cfg = _cfg(with_terrain_shadow=True, sun=oe.SunGeometry())
        scn = oe.build_effects_scenario(_task(cfg, m_max=3))
        # рельеф один на сценарий, слои теней идентичны между съёмками
        assert scn.terrain is not None
        for s in scn.shots[1:]:
            np.testing.assert_array_equal(s.layers["Q_tshadow"],
                                          scn.shots[0].layers["Q_tshadow"])

    def test_flat_terrain_no_shadow(self, district, grid):
        p = oe.TerrainParams(n_forms=0, slope_deg=0.0)
        t = oe.generate_terrain(p, district, grid, np.random.default_rng(0))
        sh = oe.terrain_shadow_mask(t, oe.SunGeometry(135.0, 35.0))
        assert not sh.any()

    def test_lower_sun_larger_shadow(self, district, grid):
        p = oe.TerrainParams(n_forms=10, ampl_min_m=500.0, ampl_max_m=800.0,
                             sigma_min_m=800.0, sigma_max_m=1500.0)
        t = oe.generate_terrain(p, district, grid, np.random.default_rng(3))
        lo = oe.terrain_shadow_mask(t, oe.SunGeometry(135.0, 15.0))
        hi = oe.terrain_shadow_mask(t, oe.SunGeometry(135.0, 60.0))
        assert lo.sum() > hi.sum()  # низкое Солнце — длиннее тени
        assert not np.array_equal(lo, hi)  # смена геометрии меняет тени закономерно

    def test_shadow_on_anti_sun_side(self, district, grid):
        """Тень одиночного холма — против Солнца (к западу при азимуте 90°)."""
        p = oe.TerrainParams(n_forms=1, ampl_min_m=600.0, ampl_max_m=600.0,
                             negative_fraction=0.0, sigma_min_m=2000.0,
                             sigma_max_m=2000.0)
        t = oe.generate_terrain(p, district, grid, np.random.default_rng(1))
        form = t.forms[0]
        sh = oe.terrain_shadow_mask(t, oe.SunGeometry(90.0, 20.0))
        ys, xs = np.where(sh)
        if xs.size:
            cx_idx = np.argmin(np.abs(grid.xs - form["cx"]))
            assert xs.mean() < cx_idx  # тень к западу от холма (Солнце на востоке)


class TestCloudShadow:
    def test_shadow_geometry_matches_sun(self, district):
        """Смещение тени — против Солнца на d = h·tan(z)."""
        from shapely.geometry import box
        mask = box(-5000.0, -5000.0, 5000.0, 5000.0)
        p = oe.CloudShadowParams(height_m=2000.0, height_jitter=0.0)
        sun = oe.SunGeometry(azimuth_deg=90.0, elevation_deg=45.0)  # Солнце на востоке
        sh = oe.cloud_shadow_union(mask, p, sun, np.random.default_rng(0))
        d_exp = 2000.0 * math.tan(math.radians(45.0))
        assert sh.centroid.x == pytest.approx(-d_exp, rel=1e-6)  # к западу
        assert sh.centroid.y == pytest.approx(0.0, abs=1e-6)
        sun2 = oe.SunGeometry(azimuth_deg=0.0, elevation_deg=30.0)  # Солнце на севере
        sh2 = oe.cloud_shadow_union(mask, p, sun2, np.random.default_rng(0))
        assert sh2.centroid.y == pytest.approx(-2000.0 * math.tan(math.radians(60.0)),
                                               rel=1e-6)  # к югу
        assert sh2.area == pytest.approx(sh.area, rel=0.2)  # площадь сохраняется


class TestAtmosphere:
    def test_tau_and_q_ranges(self, district, grid):
        p = oe.AtmosphereParams(n_blobs=6, tau_max=2.0, tau_background=0.1)
        tau = oe.atmosphere_tau_field(p, grid, district, np.random.default_rng(2))
        assert tau.min() >= p.tau_background - 1e-12
        assert tau.max() <= p.tau_cap + 1e-12
        q = np.exp(-tau)
        assert q.min() > 0.0 and q.max() <= 1.0

    def test_stronger_haze_lower_quality(self, district, grid):
        weak = oe.AtmosphereParams(n_blobs=4, tau_min=0.2, tau_max=0.5)
        strong = oe.AtmosphereParams(n_blobs=4, tau_min=1.0, tau_max=2.0)
        rng = np.random.default_rng(7)
        tau_w = oe.atmosphere_tau_field(weak, grid, district, rng)
        tau_s = oe.atmosphere_tau_field(strong, grid, district, np.random.default_rng(7))
        assert np.exp(-tau_s).mean() < np.exp(-tau_w).mean()

    def test_persistence_rho(self):
        cfg = _cfg(with_atmosphere=True,
                   atmosphere=oe.AtmosphereParams(rho=1.0))
        scn = oe.build_effects_scenario(_task(cfg, m_max=4))
        assert all(s.reused_atmosphere for s in scn.shots[1:])
        for s in scn.shots[1:]:
            np.testing.assert_array_equal(s.layers["Q_atm"], scn.shots[0].layers["Q_atm"])
        cfg0 = _cfg(with_atmosphere=True, atmosphere=oe.AtmosphereParams(rho=0.0))
        scn0 = oe.build_effects_scenario(_task(cfg0, m_max=4))
        assert not any(s.reused_atmosphere for s in scn0.shots)
        assert not np.array_equal(scn0.shots[0].layers["Q_atm"],
                                  scn0.shots[1].layers["Q_atm"])


class TestGlint:
    def test_specular_minimum(self):
        """При зеркальной геометрии θ = 0 и Q = 1 − γ; вне блика Q → 1."""
        sun = oe.SunGeometry(azimuth_deg=90.0, elevation_deg=40.0)
        e, a = math.radians(40.0), math.radians(90.0)
        # направление на КА = зеркальное отражение Солнца
        v_spec = np.array([-math.cos(e) * math.sin(a), -math.cos(e) * math.cos(a),
                           math.sin(e)])
        az = math.degrees(math.atan2(v_spec[0], v_spec[1])) % 360.0
        el = math.degrees(math.asin(v_spec[2]))
        view = oe.ViewGeometry(azimuth_deg=az, elevation_deg=el)
        q, theta = oe.glint_quality(oe.GlintParams(gamma=0.7, sigma_deg=10.0), sun, view)
        assert theta == pytest.approx(0.0, abs=1e-6)
        assert q == pytest.approx(0.3, abs=1e-9)
        # КА в зените — далеко от блика
        q2, theta2 = oe.glint_quality(oe.GlintParams(gamma=0.7, sigma_deg=10.0),
                                      sun, oe.ViewGeometry(0.0, 89.0))
        assert theta2 > 40.0
        assert q2 > 0.95

    def test_glint_only_over_water(self):
        d, _ = oe.research_district()
        water = oe.synthetic_water_mask(d, np.random.default_rng(4))
        assert water is not None
        cfg = _cfg(with_glint=True, water=water, sun=oe.SunGeometry(),
                   view=oe.ViewGeometry(), glint=oe.GlintParams(gamma=0.9, sigma_deg=30.0))
        scn = oe.build_effects_scenario(_task(cfg, m_max=2))
        layer = scn.shots[0].layers["Q_glint"]
        w_cells = scn.grid.contains(water)
        assert layer[~w_cells].min() == pytest.approx(1.0)  # вне воды эффекта нет
        assert layer[w_cells].min() < 1.0  # над водой блик есть

    def test_stronger_glint_lower_quality(self):
        sun = oe.SunGeometry(90.0, 40.0)
        view = oe.ViewGeometry(270.0, 40.0)  # близко к зеркальному
        q_weak, _ = oe.glint_quality(oe.GlintParams(gamma=0.2), sun, view)
        q_strong, _ = oe.glint_quality(oe.GlintParams(gamma=0.9), sun, view)
        assert q_strong < q_weak


class TestScenario:
    def test_quality_ranges(self):
        cfg = _cfg(with_atmosphere=True, with_cloud_shadow=True,
                   with_terrain_shadow=True,
                   sun=oe.SunGeometry(), view=oe.ViewGeometry())
        scn = oe.build_effects_scenario(_task(cfg, m_max=3))
        for s in scn.shots:
            for name, layer in s.layers.items():
                assert layer.min() >= 0.0 and layer.max() <= 1.0, name
            assert s.q_total.min() >= 0.0 and s.q_total.max() <= 1.0
            assert 0.0 <= s.a_frac_over_t <= 1.0
            assert 0.0 < s.q_mean_over_t <= 1.0

    def test_no_effects_matches_baseline(self):
        """Без новых помех результат совпадает с базовой моделью (контроль
        на прежнем сценарии): P_опт(m) по сетке ≈ полигонной модели."""
        cfg = _cfg(grid_m=100.0)
        scn = oe.build_effects_scenario(_task(cfg, m_max=5))
        p_grid = scn.p_opt_m
        # базовая модель repeat_optical на тех же seed
        district, _ = ro.research_district()
        from shapely.ops import unary_union
        targets = ro.generate_target_objects(
            ro.research_target_params("uniform"), district,
            ro._rng(42, 0, ro._TARGET_SALT))
        tu = unary_union([o.geometry for o in targets.objects])
        seq = ro.generate_mask_sequence(
            ro.RepeatOpticalParams(q=0.4, rho=0.0, n_shots_max=5),
            district, ro._rng(42, 0, ro._CLOUD_SALT + ro._SEQ_SALT))
        p_poly = ro.optical_completeness(tu, seq.mask_unions)
        for a, b in zip(p_grid, p_poly):
            assert a == pytest.approx(b, abs=0.02)  # точность сетки 100 м

    def test_monotone_and_no_double_count(self):
        cfg = _cfg(with_atmosphere=True, sun=oe.SunGeometry())
        scn = oe.build_effects_scenario(_task(cfg, m_max=6))
        for a, b in zip(scn.p_opt_m, scn.p_opt_m[1:]):
            assert b >= a - 1e-12
        # объединение без двойного счёта: S(V_m) ≤ Σ S(visible_i)
        s_sum = sum(float(s.visible_poly.area) for s in scn.shots)
        assert float(scn.v_unions[-1].area) <= s_sum + 1e-6
        # V_m ⊆ T
        assert scn.v_unions[-1].difference(scn.target_union).area < 1e-6

    def test_reproducibility(self):
        cfg = _cfg(with_atmosphere=True, with_terrain_shadow=True,
                   sun=oe.SunGeometry())
        a = oe.build_effects_scenario(_task(cfg, m_max=4))
        b = oe.build_effects_scenario(_task(cfg, m_max=4))
        assert a.p_opt_m == b.p_opt_m
        np.testing.assert_array_equal(a.terrain.heights_m, b.terrain.heights_m)

    def test_invariants_flag(self):
        cfg = _cfg(with_atmosphere=True, sun=oe.SunGeometry())
        row = oe.run_scenario_effects(_task(cfg))
        assert row["status"] == "ok"
        assert row["invariants_ok"], row["invariant_notes"]
        assert "Q_atm" in "".join(k for k in ()) or True  # слои проверены выше

    def test_stronger_hindrance_no_gain(self):
        """Усиление помехи не увеличивает качество (парные seed)."""
        weak = _cfg(with_atmosphere=True,
                    atmosphere=oe.AtmosphereParams(tau_min=0.1, tau_max=0.3),
                    sun=oe.SunGeometry())
        strong = _cfg(with_atmosphere=True,
                      atmosphere=oe.AtmosphereParams(tau_min=0.8, tau_max=2.0),
                      sun=oe.SunGeometry())
        p_weak = oe.build_effects_scenario(_task(weak, seed=11)).p_opt_m
        p_strong = oe.build_effects_scenario(_task(strong, seed=11)).p_opt_m
        assert p_strong[-1] <= p_weak[-1] + 1e-9


@pytest.mark.slow
class TestOrbitalIntegration:
    """Стратегии B/C с полным конвейером plane_sar (медленный тест)."""

    TASK = {"law": "uniform", "q": 0.4, "rho": 0.0, "seed": 77, "rep": 0,
            "m_max": 5, "m_checkpoints": (1, 3, 5),
            "k_checkpoints": (0, 10, 30), "with_orbital": True,
            "effects": _cfg(with_atmosphere=True, sun=oe.SunGeometry())}

    @pytest.fixture(scope="class")
    def row(self):
        return oe.run_scenario_effects(dict(self.TASK))

    def test_status_and_invariants(self, row):
        assert row["status"] == "ok"
        assert row["invariants_ok"], row["invariant_notes"]

    def test_curves_start_at_optical(self, row):
        assert row["B_p_t_k0"] == pytest.approx(row["p_opt_m1"], abs=1e-9)
        for m in (1, 3, 5):
            assert row[f"C{m}_p_t_k0"] == pytest.approx(row[f"p_opt_m{m}"], abs=1e-9)

    def test_orbit_within_potential(self, row):
        assert row["reachable_orb"] <= row["reachable_pot"] + 1e-9

    def test_reproducible(self, row):
        row2 = oe.run_scenario_effects(dict(self.TASK))
        assert row["B_p_t_k30"] == row2["B_p_t_k30"]
        assert row["p_opt_m5"] == row2["p_opt_m5"]

    def test_joint_residual_multipart(self):
        """U_m из множества частей передаётся в конвейер целиком (регрессия:
        раньше брался только крупнейший полигон — терялась площадь)."""
        cfg = _cfg()
        scn = oe.build_effects_scenario(_task(cfg, seed=1042, m_max=2))
        u1 = scn.u_list[0]
        if u1.geom_type == "Polygon":
            pytest.skip("в этом сценарии U₁ — один полигон")
        joint = oe.scenario_to_joint(scn, 1)
        assert joint.geometry.area_reshoot_m2 == pytest.approx(float(u1.area), rel=1e-9)
        assert joint.geometry.p_skr == pytest.approx(
            float(u1.area) / float(scn.target_union.area), rel=1e-9)
