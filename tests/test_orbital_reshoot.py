"""Тесты связующего конвейера orbital_reshoot (совместная модель → plane_sar)."""

from datetime import datetime

import pytest

from sro_generator.geometry import LocalCRS, build_district_polygon
from sro_generator.joint_model import generate_joint_model
from sro_generator.orbital_reshoot import (
    GeometricFrameParams,
    OrbitalParams,
    build_candidate_frames,
    greedy_coverage_curve,
    run_orbital_reshoot,
)
from sro_generator.target_model import SpatialModelParams


@pytest.fixture(scope="module")
def local():
    return LocalCRS(55.0, 60.0)


@pytest.fixture(scope="module")
def district(local):
    return build_district_polygon(local, 25_000.0, 25_000.0, 0.0)


@pytest.fixture(scope="module")
def joint(district):
    tp = SpatialModelParams(model="uniform", count=60)
    op = SpatialModelParams(model="uniform", count=8, area_min_m2=20_000_000.0,
                            area_max_m2=60_000_000.0, boundary_margin_m=0.0,
                            allow_overlap=True)
    return generate_joint_model(tp, op, district, 42, 7)


@pytest.fixture(scope="module")
def result(joint, local):
    return run_orbital_reshoot(joint, local, OrbitalParams(horizon_h=24.0))


class TestOrbitalParams:
    def test_defaults(self):
        p = OrbitalParams()
        assert p.n_satellites == 1 and p.sensor.name

    def test_bad_preset(self):
        with pytest.raises(ValueError):
            OrbitalParams(sensor_preset="nope")

    def test_bad_planes(self):
        with pytest.raises(ValueError):
            OrbitalParams(n_planes=0)
        with pytest.raises(ValueError):
            OrbitalParams(per_plane=0)
        with pytest.raises(ValueError):
            OrbitalParams(horizon_h=0.0)


class TestGeometricFrames:
    def test_validation(self):
        with pytest.raises(ValueError):
            GeometricFrameParams(frame_km=0.0)
        with pytest.raises(ValueError):
            GeometricFrameParams(azimuths_deg=())

    def test_grid_covers_district(self, district, local, joint):
        frames = build_candidate_frames(district, local,
                                        joint.geometry.reshoot_union,
                                        GeometricFrameParams(azimuths_deg=(30.0,)))
        assert frames
        # потенциальный потолок = 1: сетка с шагом size/√2 покрывает район без просветов
        from shapely.geometry import GeometryCollection
        from sro_generator.monte_carlo import safe_union
        u = GeometryCollection()
        for f in frames:
            u = f.geom_u if u.is_empty else safe_union(u, f.geom_u)
        assert u.area / joint.geometry.area_reshoot_m2 == pytest.approx(1.0, abs=1e-9)

    def test_frame_fields(self, district, local, joint):
        frames = build_candidate_frames(district, local,
                                        joint.geometry.reshoot_union,
                                        GeometricFrameParams(azimuths_deg=(30.0,)))
        f = frames[0]
        assert f.area_u_m2 == pytest.approx(f.geom_u.area)
        assert f.area_district_m2 == pytest.approx(f.geom_d.area)
        assert abs(f.center_lat - 55.0) < 0.5 and abs(f.center_lon - 60.0) < 0.5


class TestGreedyCurve:
    def test_monotone_and_bounds(self, result):
        for curve in (result.curve_pot, result.curve_orb):
            ks = [r["k"] for r in curve]
            assert ks == sorted(ks)
            cus = [r["c_u"] for r in curve]
            gs = [r["g"] for r in curve]
            assert all(b >= a - 1e-12 for a, b in zip(cus, cus[1:]))
            assert all(b >= a - 1e-12 for a, b in zip(gs, gs[1:]))
            assert all(0.0 <= v <= 1.0 for v in cus + gs)

    def test_empty_candidates(self):
        curve = greedy_coverage_curve([], [], 1.0, 1.0, None)
        assert curve == [{"k": 0, "c_u": 0.0, "g": 0.0}]


class TestFullCycle:
    def test_invariants(self, result, joint):
        s = result.summary()
        # орбитально допустимые кадры — подмножество потенциальных
        assert s["reachable_orb"] <= s["reachable_pot"] + 1e-9
        assert s["n_feasible_frames"] <= s["n_candidate_frames"]
        assert 0.0 <= s["reachable_orb"] <= 1.0
        # потенциальный потолок = 1 (сетка покрывает район)
        assert s["reachable_pot"] == pytest.approx(1.0, abs=1e-9)
        assert s["area_u_m2"] == pytest.approx(joint.geometry.area_reshoot_m2)
        # орбитальная часть реально посчитана
        assert s["n_passes"] >= 1
        assert s["n_feasible_frames"] >= 1
        assert result.plan_rows

    def test_plan_rows_fields(self, result):
        row = result.plan_rows[0]
        for key in ("sat", "start_utc", "frame", "lat", "lon",
                    "squint_deg", "look_deg"):
            assert key in row
        feas = {f.frame_id for f in result.frames if f.feasible}
        assert {r["frame"] for r in result.plan_rows} <= feas

    def test_reproducible(self, joint, local, result):
        again = run_orbital_reshoot(joint, local, OrbitalParams(horizon_h=24.0))
        assert again.summary() == result.summary()

    def test_constellation_increases_feasible(self, joint, local, result):
        big = run_orbital_reshoot(
            joint, local, OrbitalParams(n_planes=2, per_plane=2, horizon_h=24.0))
        assert big.summary()["n_feasible_frames"] >= result.summary()["n_feasible_frames"]
        assert big.summary()["n_passes"] > result.summary()["n_passes"]

    def test_no_double_counting(self, result):
        # C_U при k = все кадры не превышает потолка объединения
        last_pot = result.curve_pot[-1]["c_u"]
        assert last_pot <= result.reachable_pot + 1e-9

    def test_no_hidden_area(self, district, local):
        tp = SpatialModelParams(model="uniform", count=20)
        joint = generate_joint_model(tp, None, district, 1, 2)
        res = run_orbital_reshoot(joint, local, OrbitalParams(horizon_h=12.0))
        s = res.summary()
        assert s["area_u_m2"] == 0.0
        assert s["n_feasible_frames"] == 0
        assert res.curve_orb[0]["c_u"] == 0.0


class TestWholeObjectMode:
    @pytest.fixture(scope="class")
    def whole(self, joint, local):
        return run_orbital_reshoot(joint, local, OrbitalParams(horizon_h=24.0),
                                   target_mode="whole_objects", theta=0.95)

    def test_bad_mode_and_theta(self, joint, local):
        with pytest.raises(ValueError):
            run_orbital_reshoot(joint, local, target_mode="nope")
        with pytest.raises(ValueError):
            run_orbital_reshoot(joint, local, target_mode="whole_objects", theta=0.0)
        with pytest.raises(ValueError):
            run_orbital_reshoot(joint, local, target_mode="whole_objects", theta=1.5)

    def test_target_union_superset(self, joint, local, result, whole):
        # U* ⊇ U: целевая область целых объектов не меньше скрытой области
        assert whole.area_u_m2 >= result.area_u_m2 - 1e-6
        assert whole.n_target_objects == result.n_target_objects > 0

    def test_c_obj_curve(self, whole):
        curve = whole.curve_orb
        assert all("c_obj" in p for p in curve)
        cobj = [p["c_obj"] for p in curve]
        assert cobj[0] == 0.0
        assert all(b >= a - 1e-12 for a, b in zip(cobj, cobj[1:]))
        assert all(0.0 <= v <= 1.0 for v in cobj)
        # потенциальная кривая тоже с c_obj; потолок c_obj потенциала = 1
        # (сетка покрывает район ⇒ каждый объект покрывается целиком)
        assert whole.curve_pot[-1]["c_obj"] == pytest.approx(1.0)

    def test_no_c_obj_in_hidden_mode(self, result):
        assert all("c_obj" not in p for p in result.curve_orb)

    def test_summary_fields(self, whole):
        s = whole.summary()
        assert s["target_mode"] == "whole_objects"
        assert s["theta"] == 0.95
        assert s["n_target_objects"] > 0

    def test_reproducible(self, joint, local, whole):
        again = run_orbital_reshoot(joint, local, OrbitalParams(horizon_h=24.0),
                                    target_mode="whole_objects", theta=0.95)
        assert again.summary() == whole.summary()

    def test_theta_effect(self, joint, local):
        strict = run_orbital_reshoot(joint, local, OrbitalParams(horizon_h=24.0),
                                     target_mode="whole_objects", theta=1.0)
        loose = run_orbital_reshoot(joint, local, OrbitalParams(horizon_h=24.0),
                                    target_mode="whole_objects", theta=0.8)
        # более мягкий порог не может дать меньшую объектную полноту ни на одном k
        for p_s, p_l in zip(strict.curve_orb, loose.curve_orb):
            assert p_l["c_obj"] >= p_s["c_obj"] - 1e-12
