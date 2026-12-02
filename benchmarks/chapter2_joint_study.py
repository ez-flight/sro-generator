"""Экспериментальные серии A–F главы 2: совместная модель района ДЗЗ
(пять законов размещения объектов × площадная облачность) и геометрическая
полнота РСА-досъёмки.

Отличие от исследования версии 1.3 (`monte_carlo.py`): облачность здесь —
ПЛОЩАДНАЯ (поля облаков B как полигоны, U = T ∩ B), а не побъектная бинарная
маска; результаты 1.3 (G ≈ 0.9846) к этим сериям не относятся. Побъектная
бинарная модель используется только в серии D как объект сравнения.

Протокол (см. «Промт_ИИ_агенту_эксперименты_глава_2.md»):
- район 25×25 км; 60 объектов 0,05–0,5 км²; законы uniform/cluster/regular/
  linear/curved (генераторы `target_model.py` без изменений);
- облачность B: равномерно размещённые сливающиеся поля 20–60 км²
  (`SpatialModelParams.allow_overlap=True`, как в референсе JOINT-SPATIAL-MODEL);
  фактическая доля q_B = S(B∩Ω)/S(Ω) измеряется, число полей калибруется
  итеративно до попадания в допуск; несоответствие фиксируется;
- кадры РСА: 5×5 км в центроидах объектов × 4 азимута {30,120,210,300}° —
  240 кандидатов (та же геометрия кадров, что в исследовательских стендах
  convergence/monte_carlo/cloud_coverage);
- отбор кадров: greedy (ленивая очередь) и softmax (T=0.25) — та же
  комбинированная целевая функция 0.5·(покрытие района + покрытие скрытой
  области U), что и в проверенном `monte_carlo._greedy_select`
  (переиспользуется напрямую);
- метрики: P_opt = S(V)/S(T), P_hid = S(U)/S(T), P_T(k) = P_opt + S(U∩F_k)/S(T),
  ΔP_T(k) = P_T(k) − P_opt = P_hid·C_U(k), C_U(k) = S(U∩F_k)/S(U)
  (not_applicable при S(U)=0), G_Ω(k) = S((V ∪ F_k)∩Ω)/S(Ω);
- k — число выбранных геометрических кадров, НЕ число пролётов КА.

Сиды: сценарий rep ячейки получает seed = seed_base + cell_index·100000 + rep;
потоки объектов/облачности/алгоритма — SeedSequence([seed, retry, salt]) с
солями 20261126 (объекты, как в joint_model), 20261201 (облачность, как в
joint_model), 97 (алгоритм, как в monte_carlo), 777 (бинарная маска серии D).
Повторы размещения (PlacementError) — детерминированный retry+1, число
повторов фиксируется в строке запуска.

Запуск:
    .venv/bin/python benchmarks/chapter2_joint_study.py --pilot 3 --series A
    .venv/bin/python benchmarks/chapter2_joint_study.py --series A,B,C,D,E --resume
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from shapely.affinity import rotate  # noqa: E402
from shapely.geometry import GeometryCollection, Polygon  # noqa: E402
from shapely.ops import unary_union  # noqa: E402

from sro_generator import __version__  # noqa: E402
from sro_generator.geometry import LocalCRS, build_district_polygon  # noqa: E402
from sro_generator.joint_model import (  # noqa: E402
    STATUS_HIDDEN,
    STATUS_PARTIAL,
    STATUS_VISIBLE,
    compute_joint_geometry,
)
from sro_generator.monte_carlo import (  # noqa: E402
    MonteCarloParams,
    _greedy_select,
    safe_intersection,
    safe_union,
    classical_series,
    required_trials,
    t_crit,
)
from sro_generator.placement import PlacementError  # noqa: E402
from sro_generator.target_model import (  # noqa: E402
    TARGET_MODELS,
    SpatialModelParams,
    generate_target_objects,
    nearest_neighbor_stats,
    sample_skewness,
)

# ---------------------------------------------------------------------------
# Протокол: константы
# ---------------------------------------------------------------------------

LAWS = list(TARGET_MODELS)                      # пять законов
Q_LEVELS_A = (0.2, 0.4, 0.6, 0.8)               # серия A
Q_LEVELS_B = (0.2, 0.4, 0.6)                    # серия B
SINUOSITIES_C = (1.05, 1.5, 2.0, 2.5)           # серия C (1.05 — минимум модели v2.7 вместо 1.0)
Q_C = 0.4
Q_D = 0.4                                       # серия D (спаренные)
K_BUDGET = 70
K_CONTROL = (0, 5, 10, 20, 30, 50, 70)          # контрольные точки кривой
THRESHOLDS_PT = (0.90, 0.95)                    # пороги P_T для K_γ
FRAME_KM = 5.0
FRAME_AZIMUTHS = (30.0, 120.0, 210.0, 300.0)    # как в стендах проекта
SOFTMAX_T = 0.25
CLOUD_AREA_MIN_M2 = 20e6                        # поля облаков 20–60 км²
CLOUD_AREA_MAX_M2 = 60e6
CLOUD_TOL = 0.03                                # допуск калибровки q_B (абс.)
N_REPS_FULL = 200
E_CONDITIONS = (("uniform", 0.4), ("curved", 0.4))   # серия E: ключевые условия
E_N = 1000
E_CHECKPOINTS = (25, 50, 100, 200, 500, 1000)
BETA = 0.95
EPS0_LEVELS = (0.01, 0.005)

_TARGET_SALT = 20261126
_OBSTACLE_SALT = 20261201
_ALGO_SALT = 97
_BINARY_SALT = 777


def research_district():
    """Исследовательский район 25×25 км (как в прежних стендах)."""
    local = LocalCRS(55.0, 60.0)
    return build_district_polygon(local, 25_000.0, 25_000.0, 0.0), local


def target_params_for(law: str, sinuosity: float | None = None) -> SpatialModelParams:
    """Параметры закона объектов T — исследовательский масштаб 2.1.0/2.7.0."""
    p = SpatialModelParams(
        model=law,
        count=60,
        vertices_min=3,
        vertices_max=10,
        area_min_m2=50_000.0,
        area_max_m2=500_000.0,
        irregularity=0.35,
        max_aspect_ratio=2.5,
        boundary_margin_m=500.0,
        min_distance_m=0.0,
        n_clusters=5,
        cluster_sigma_m=1_500.0,
        jitter_fraction=0.6,
        n_lines=4,
        line_sigma_m=400.0,
        curve_width_m=1_000.0,
        curve_correlation_m=8_000.0,
    )
    if law == "curved":
        p = replace(p, curve_sinuosity=(1.2 if sinuosity is None else float(sinuosity)))
    return p


def obstacle_params_for(count: int) -> SpatialModelParams:
    """Поля облачности: равномерные сливающиеся полигоны 20–60 км²."""
    return SpatialModelParams(
        model="uniform",
        count=int(count),
        vertices_min=6,
        vertices_max=10,
        area_min_m2=CLOUD_AREA_MIN_M2,
        area_max_m2=CLOUD_AREA_MAX_M2,
        irregularity=0.5,
        max_aspect_ratio=2.0,
        boundary_margin_m=0.0,
        min_distance_m=0.0,
        allow_overlap=True,
    )


# ---------------------------------------------------------------------------
# Генерация сценария: объекты T + калиброванная площадная облачность B
# ---------------------------------------------------------------------------

def _rng(seed: int, retry: int, salt: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([int(seed), int(retry), int(salt)]))


def _generate_with_retries(make, seed: int, max_retries: int = 100):
    """Детерминированная перегенерация при PlacementError (retry = 0,1,2,…)."""
    for retry in range(max_retries):
        try:
            return make(retry), retry
        except PlacementError:
            continue
    raise PlacementError(f"chapter2: не удалось построить реализацию за {max_retries} повторов "
                         f"(стартовый seed {seed}).")


def generate_targets(law: str, district: Polygon, seed: int, sinuosity: float | None = None):
    """Реализация объектов T с детерминированными повторами; возвращает
    (TargetModelResult, retries)."""
    params = target_params_for(law, sinuosity)

    def make(retry):
        return generate_target_objects(params, district, _rng(seed, retry, _TARGET_SALT))

    return _generate_with_retries(make, seed)


def calibrate_clouds(q_target: float, district: Polygon, seed: int,
                     tol: float = CLOUD_TOL, max_adjust: int = 12):
    """Площадная облачность с фактической долей q_B ≈ q_target.

    Число полей калибруется итеративно: старт — формула покрытия Пуассона
    n₀ = ⌈−ln(1−q)·S/Ā⌉, далее n ← n·ln(1−q)/ln(1−q̂) по измеренному q̂.
    Приёмка при |q̂−q| ≤ tol; иначе PlacementError (внешний retry по seed).
    Возвращает (TargetModelResult, q_actual, n_clouds, n_adjust, retries).
    """
    s_d = float(district.area)
    mean_area = 0.5 * (CLOUD_AREA_MIN_M2 + CLOUD_AREA_MAX_M2)

    def make(retry):
        n = max(1, math.ceil(-math.log(1.0 - q_target) * s_d / mean_area))
        best = None
        for adj in range(max_adjust):
            obstacles = generate_target_objects(
                obstacle_params_for(n), district, _rng(seed, retry, _OBSTACLE_SALT + adj))
            union = unary_union([o.geometry for o in obstacles.objects])
            q_meas = float(safe_intersection(union, district).area) / s_d
            if best is None or abs(q_meas - q_target) < abs(best[1] - q_target):
                best = (obstacles, q_meas, n, adj)
            if abs(q_meas - q_target) <= tol:
                return obstacles, q_meas, n, adj
            ratio = math.log(1.0 - q_target) / math.log(max(1.0 - q_meas, 1e-9))
            n = max(1, int(round(n * min(max(ratio, 0.25), 4.0))))
        obstacles, q_meas, n, adj = best
        if abs(q_meas - q_target) <= max(tol, 0.05):
            return obstacles, q_meas, n, adj
        raise PlacementError(
            f"калибровка облачности: q̂={q_meas:.3f} вне допуска от q={q_target}.")

    (obstacles, q_actual, n_clouds, n_adjust), retry = _generate_with_retries(make, seed)
    return obstacles, q_actual, n_clouds, n_adjust, retry


# ---------------------------------------------------------------------------
# Кадры-кандидаты РСА и отбор
# ---------------------------------------------------------------------------

def build_frame_candidates(targets, district: Polygon):
    """240 кадров 5×5 км: центроиды объектов × 4 азимута (геометрия проекта)."""
    half = FRAME_KM * 1000.0 / 2.0
    base = Polygon([(-half, -half), (half, -half), (half, half), (-half, half)])
    frames = []
    for o in targets.objects:
        cx, cy = o.geometry.centroid.x, o.geometry.centroid.y
        moved = Polygon([(x + cx, y + cy) for x, y in base.exterior.coords[:-1]])
        for az in FRAME_AZIMUTHS:
            geom = rotate(moved, az, origin=(cx, cy), use_radians=False)
            frames.append(safe_intersection(geom, district))
    return frames


def select_and_evaluate(cands_district, area_district, cands_u, area_u,
                        district_area, s_u, s_t, s_v, p_opt, p_hid,
                        algo: str, seed: int, retry: int, k_max: int = K_BUDGET):
    """Отбор кадров (greedy/softmax) и накопленные кривые метрик k = 0…k_max.

    Отбор — проверенный `monte_carlo._greedy_select` с комбинированной
    целевой функцией 0.5·(покрытие района + покрытие скрытой области U).
    Метрики на каждом шаге — точные геометрические площади:
    C_U(k) = S(U∩F_k)/S(U), ΔP_T = P_hid·C_U, P_T = P_opt + ΔP_T,
    G_Ω(k) = S((V ∪ F_k)∩Ω)/S(Ω).
    """
    params = MonteCarloParams(experiments=2, iterations=k_max, checkpoints=(2,),
                              selection=algo, temperature=SOFTMAX_T)
    algo_rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(retry), _ALGO_SALT]))
    order = _greedy_select(
        len(cands_district), params, algo_rng,
        cands_district, cands_u, area_district, area_u,
        district_area, s_u,
    )
    curve = {"k": [], "p_t": [], "d_p_t": [], "c_u": []}
    union_fu: object = GeometryCollection()   # ∪ (F_i ∩ U)

    def record(k):
        s_fu = float(union_fu.area)
        c_u = (s_fu / s_u) if s_u > 0.0 else math.nan
        d_p_t = s_fu / s_t
        curve["k"].append(k)
        curve["p_t"].append(min(p_opt + d_p_t, 1.0))
        curve["d_p_t"].append(d_p_t)
        curve["c_u"].append(c_u)

    record(0)
    for k, idx in enumerate(order[:k_max], start=1):
        union_fu = cands_u[idx] if union_fu.is_empty else safe_union(union_fu, cands_u[idx])
        record(k)
    return order, curve


def evaluate_g_curve(cands_district, order, visible_union, district_area, k_max):
    """Кривая G_Ω(k) = S((V ∪ F_k)∩Ω)/S(Ω) по порядку отбора (V ⊂ Ω)."""
    g_vals = [float(visible_union.area) / district_area]
    union_fd: object = GeometryCollection()
    for k, idx in enumerate(order[:k_max], start=1):
        union_fd = cands_district[idx] if union_fd.is_empty else safe_union(union_fd, cands_district[idx])
        g_vals.append(min(float(safe_union(visible_union, union_fd).area) / district_area, 1.0))
    return g_vals


def threshold_k(curve_p_t: list[float], gamma: float) -> int | None:
    """Первое k с P_T(k) ≥ γ; None — порог не достигнут в бюджете."""
    for k, v in enumerate(curve_p_t):
        if v >= gamma:
            return k
    return None


# ---------------------------------------------------------------------------
# Один сценарий (независимое испытание)
# ---------------------------------------------------------------------------

def run_scenario(task: dict) -> dict:
    """Одно независимое испытание: полный сценарий (объекты + облачность
    [+ кадры и досъёмка]). Возвращает plain-данные (dict)."""
    started = time.perf_counter()
    law = task["law"]
    q_target = task["q"]
    seed = int(task["seed"])
    with_frames = bool(task.get("with_frames", False))
    algos = task.get("algos", ())
    sinuosity = task.get("sinuosity")

    district, _ = research_district()
    s_d = float(district.area)

    row = {
        "series": task["series"], "law": law, "q_target": q_target,
        "sinuosity_target": sinuosity if sinuosity is not None else "",
        "rep": task["rep"], "seed": seed,
        "invariants_ok": True, "invariant_notes": "",
        "status": "ok",
    }
    try:
        targets, t_retries = generate_targets(law, district, seed, sinuosity)
        obstacles, q_actual, n_clouds, n_adjust, o_retries = calibrate_clouds(
            q_target, district, seed)
    except PlacementError as exc:
        row.update({"status": "placement_error", "error": str(exc)[:300],
                    "duration_s": round(time.perf_counter() - started, 3)})
        return row

    geom = compute_joint_geometry(targets.objects, obstacles.objects)
    s_t, s_u, s_v = geom.area_targets_m2, geom.area_reshoot_m2, geom.area_visible_m2
    p_opt, p_hid = geom.p_opt, geom.p_skr
    counts = {STATUS_VISIBLE: 0, STATUS_PARTIAL: 0, STATUS_HIDDEN: 0}
    for r in geom.per_object:
        counts[r["status"]] += 1

    notes = []
    if abs(p_opt + p_hid - 1.0) > 1e-9:
        notes.append("P_opt+P_hid != 1")
        row["invariants_ok"] = False
    if abs(q_actual - q_target) > CLOUD_TOL + 1e-12:
        notes.append(f"q_B={q_actual:.4f} вне допуска ±{CLOUD_TOL} от {q_target}")

    row.update({
        "target_retries": t_retries, "obstacle_retries": o_retries,
        "cloud_adjust_steps": n_adjust, "n_clouds": n_clouds,
        "q_actual": round(q_actual, 6),
        "n_targets": len(targets.objects),
        "area_targets_km2": round(s_t / 1e6, 6),
        "area_reshoot_km2": round(s_u / 1e6, 6),
        "p_opt": p_opt, "p_hid": p_hid,
        "n_visible": counts[STATUS_VISIBLE],
        "n_partial": counts[STATUS_PARTIAL],
        "n_hidden": counts[STATUS_HIDDEN],
        "share_fully_hidden_objects": counts[STATUS_HIDDEN] / len(targets.objects),
        "share_partially_hidden_objects": counts[STATUS_PARTIAL] / len(targets.objects),
    })
    if targets.params.model == "curved" and targets.curve_diagnostics:
        cd = targets.curve_diagnostics
        row["sinuosity_actual"] = cd.get("sinuosity_actual", "")
        row["curve_length_m"] = cd.get("river_length_m", "")
        row["curve_rejected_tracks"] = cd.get("rejected", "")
    if task.get("with_nn_stats"):
        from sro_generator.target_model import quadrant_stats
        centers = np.array([[o.center.x, o.center.y] for o in targets.objects])
        nn = nearest_neighbor_stats(centers, s_d, boundary=district)
        qs = quadrant_stats(centers, district, grid=5)
        row["nn_mean_m"] = nn["nn_mean_m"]
        row["ce_r"] = nn["ce_r"]
        row["dispersion_index"] = qs["dispersion_index"]

    if with_frames:
        cands = build_frame_candidates(targets, district)
        reshoot = geom.reshoot_union
        cands_district = cands
        area_district = [float(g.area) for g in cands]
        if s_u > 0.0:
            cands_u = [safe_intersection(g, reshoot) for g in cands]
            area_u = [float(g.area) for g in cands_u]
        else:
            cands_u = [GeometryCollection() for _ in cands]
            area_u = [0.0 for _ in cands]

        for algo in algos:
            order, curve = select_and_evaluate(
                cands_district, area_district, cands_u, area_u,
                s_d, s_u, s_t, s_v, p_opt, p_hid, algo, seed, 0)
            curve["g"] = evaluate_g_curve(cands_district, order, geom.visible_union,
                                          s_d, K_BUDGET)
            # контроль инвариантов кривой
            pt = np.asarray(curve["p_t"])
            cu = np.asarray(curve["c_u"], dtype=float)
            if np.any(np.diff(pt) < -1e-12) or np.any(pt < -1e-12) or np.any(pt > 1 + 1e-9):
                notes.append(f"{algo}: P_T(k) вне [0,1] или убывает")
                row["invariants_ok"] = False
            if s_u > 0.0:
                ident = np.abs(np.asarray(curve["d_p_t"]) - p_hid * cu)
                if float(ident.max()) > 1e-9:
                    notes.append(f"{algo}: ΔP_T ≠ P_hid·C_U (max {ident.max():.2e})")
                    row["invariants_ok"] = False
            row[f"{algo}_curve"] = curve
            for kc in K_CONTROL:
                row[f"{algo}_p_t_k{kc}"] = curve["p_t"][kc]
                row[f"{algo}_c_u_k{kc}"] = (curve["c_u"][kc] if s_u > 0.0 else "not_applicable")
                row[f"{algo}_g_k{kc}"] = curve["g"][kc]
            for gamma in THRESHOLDS_PT:
                kg = threshold_k(curve["p_t"], gamma)
                row[f"{algo}_k_{int(gamma * 100)}"] = kg if kg is not None else "not_reached"

    row["invariant_notes"] = "; ".join(notes)
    row["duration_s"] = round(time.perf_counter() - started, 3)
    return row


# ---------------------------------------------------------------------------
# Серия D: спаренное сравнение бинарной и площадной моделей облачности
# ---------------------------------------------------------------------------

def run_paired_scenario(task: dict) -> dict:
    """Спаренное испытание: одни и те же объекты T и кадры; облачность —
    площадная (q≈Q_D, калиброванная) против побъектной бинарной маски
    (каждый объект скрыт целиком с вероятностью p = фактическая P_hid
    площадной модели — сопоставление по скрытой площади)."""
    started = time.perf_counter()
    seed = int(task["seed"])
    district, _ = research_district()
    s_d = float(district.area)
    row = {"series": "D", "law": task["law"], "q_target": Q_D, "rep": task["rep"],
           "seed": seed, "status": "ok", "invariants_ok": True}
    try:
        targets, t_retries = generate_targets(task["law"], district, seed)
        obstacles, q_actual, n_clouds, n_adjust, o_retries = calibrate_clouds(Q_D, district, seed)
    except PlacementError as exc:
        row.update({"status": "placement_error", "error": str(exc)[:300],
                    "duration_s": round(time.perf_counter() - started, 3)})
        return row

    geom_a = compute_joint_geometry(targets.objects, obstacles.objects)
    # бинарная модель: каждый объект независимо скрыт с вероятностью p = P_hid площадной
    mask_rng = np.random.default_rng(np.random.SeedSequence([seed, 0, _BINARY_SALT]))
    flags = mask_rng.random(len(targets.objects)) < geom_a.p_skr
    hidden_objs = [o.geometry for o, f in zip(targets.objects, flags) if f]
    binary_union = unary_union(hidden_objs) if hidden_objs else Polygon()
    from types import SimpleNamespace
    geom_b = compute_joint_geometry(
        targets.objects,
        [SimpleNamespace(geometry=binary_union)] if not binary_union.is_empty else [])
    cands = build_frame_candidates(targets, district)
    area_d = [float(g.area) for g in cands]

    out = {}
    for tag, geom_x in (("area", geom_a), ("binary", geom_b)):
        s_u = geom_x.area_reshoot_m2
        if s_u > 0.0:
            cands_u = [safe_intersection(g, geom_x.reshoot_union) for g in cands]
            area_u = [float(g.area) for g in cands_u]
        else:
            cands_u = [GeometryCollection() for _ in cands]
            area_u = [0.0 for _ in cands]
        order, curve = select_and_evaluate(
            cands, area_d, cands_u, area_u, s_d,
            s_u, geom_x.area_targets_m2, geom_x.area_visible_m2,
            geom_x.p_opt, geom_x.p_skr, "greedy", seed, 0)
        out[tag] = {"geom": geom_x, "curve": curve, "s_u": s_u}

    row.update({
        "target_retries": t_retries, "obstacle_retries": o_retries,
        "n_clouds": n_clouds, "q_actual": round(q_actual, 6),
        "p_hid_area": geom_a.p_skr, "p_opt_area": geom_a.p_opt,
        "p_hid_binary": geom_b.p_skr, "p_opt_binary": geom_b.p_opt,
        "binary_hidden_area_fraction_of_targets": geom_b.p_skr,
        "d_p_opt": geom_a.p_opt - geom_b.p_opt,
        "d_p_t_k20": out["area"]["curve"]["p_t"][20] - out["binary"]["curve"]["p_t"][20],
        "d_c_u_k20": ((out["area"]["curve"]["c_u"][20] - out["binary"]["curve"]["c_u"][20])
                      if out["area"]["s_u"] > 0 and out["binary"]["s_u"] > 0 else math.nan),
        "p_t_k20_area": out["area"]["curve"]["p_t"][20],
        "p_t_k20_binary": out["binary"]["curve"]["p_t"][20],
        "c_u_k20_area": out["area"]["curve"]["c_u"][20],
        "c_u_k20_binary": out["binary"]["curve"]["c_u"][20],
        "duration_s": round(time.perf_counter() - started, 3),
    })
    return row


# ---------------------------------------------------------------------------
# Статистика ячеек (классическая школа: M*, D̃, σ̃, ε(β,n))
# ---------------------------------------------------------------------------

def summarize_values(values, beta: float = BETA) -> dict:
    """n, M*, D̃ (n−1), σ̃, ε(β,n), ДИ, min/max, квантили 0.05/0.5/0.95, асимметрия."""
    arr = np.asarray([v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))],
                     dtype=float)
    n = int(arr.size)
    if n < 2:
        return {"n": n, "m_star": math.nan, "d_tilde": math.nan, "sigma_tilde": math.nan,
                "epsilon": math.nan, "ci_low": math.nan, "ci_high": math.nan,
                "min": math.nan, "max": math.nan, "q05": math.nan, "q50": math.nan,
                "q95": math.nan, "skewness": math.nan}
    m = float(arr.mean())
    d = float(((arr - m) ** 2).sum() / (n - 1))
    s = math.sqrt(d)
    eps = t_crit(beta, n - 1) * s / math.sqrt(n)
    return {"n": n, "m_star": m, "d_tilde": d, "sigma_tilde": s, "epsilon": eps,
            "ci_low": m - eps, "ci_high": m + eps,
            "min": float(arr.min()), "max": float(arr.max()),
            "q05": float(np.quantile(arr, 0.05)), "q50": float(np.quantile(arr, 0.50)),
            "q95": float(np.quantile(arr, 0.95)),
            "skewness": float(sample_skewness(arr)) if n >= 3 else math.nan}


# ---------------------------------------------------------------------------
# Оркестрация серий
# ---------------------------------------------------------------------------

def cell_seed(seed_base: int, cell_index: int, rep: int) -> int:
    return seed_base + cell_index * 100_000 + rep


def series_cells(series: str) -> list[dict]:
    """Список ячеек серии: параметры + индекс ячейки для сидов."""
    cells = []
    if series == "A":
        i = 0
        for law in LAWS:
            for q in Q_LEVELS_A:
                cells.append({"series": "A", "law": law, "q": q, "cell_index": i,
                              "with_frames": False, "algos": ()})
                i += 1
    elif series == "B":
        i = 0
        for law in LAWS:
            for q in Q_LEVELS_B:
                cells.append({"series": "B", "law": law, "q": q, "cell_index": i,
                              "with_frames": True, "algos": ("greedy", "softmax")})
                i += 1
    elif series == "C":
        for i, k_s in enumerate(SINUOSITIES_C):
            cells.append({"series": "C", "law": "curved", "q": Q_C, "cell_index": i,
                          "sinuosity": k_s, "with_frames": True, "algos": ("greedy",),
                          "with_nn_stats": True})
    elif series == "D":
        cells.append({"series": "D", "law": "uniform", "q": Q_D, "cell_index": 0,
                      "paired": True})
    elif series == "E":
        for i, (law, q) in enumerate(E_CONDITIONS):
            cells.append({"series": "E", "law": law, "q": q, "cell_index": i,
                          "sinuosity": 1.2 if law == "curved" else None,
                          "with_frames": True, "algos": ("greedy",)})
    else:
        raise ValueError(f"Неизвестная серия: {series}")
    return cells


def _run_cell_tasks(series: str, cells: list[dict], n_reps: int, seed_base: int,
                    workers: int, done_keys: set, log) -> list[dict]:
    """Выполнить недостающие испытания серии (параллельно), вернуть новые строки."""
    tasks = []
    for cell in cells:
        for rep in range(n_reps):
            key = (series, cell["law"], cell["q"], cell.get("sinuosity") or 0, rep)
            if key in done_keys:
                continue
            t = dict(cell)
            t["rep"] = rep
            t["seed"] = cell_seed(seed_base, cell["cell_index"], rep)
            tasks.append(t)
    if not tasks:
        log(f"серия {series}: все {len(cells)}×{n_reps} испытаний уже есть (--resume)")
        return []
    log(f"серия {series}: к выполнению {len(tasks)} испытаний "
        f"({len(cells)} ячеек × {n_reps}, уже было {len(done_keys)})")
    runner = run_paired_scenario if series == "D" else run_scenario
    rows: list[dict] = []
    t0 = time.time()
    if workers <= 1:
        for t in tasks:
            rows.append(runner(t))
            if len(rows) % 25 == 0:
                log(f"  {series}: {len(rows)}/{len(tasks)}, {time.time() - t0:.0f} с")
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(runner, t) for t in tasks]
            for fut in as_completed(futs):
                rows.append(fut.result())
                if len(rows) % 25 == 0:
                    log(f"  {series}: {len(rows)}/{len(tasks)}, {time.time() - t0:.0f} с")
    log(f"серия {series}: выполнено {len(rows)} испытаний за {time.time() - t0:.0f} с")
    return rows


def key_of_row(row: dict):
    sin = row.get("sinuosity_target", "")
    sin = 0 if sin in ("", None) else sin
    return (row["series"], row["law"], float(row["q_target"]), float(sin), int(row["rep"]))


# ---------------------------------------------------------------------------
# CSV: чтение/дозапись (resume)
# ---------------------------------------------------------------------------

def _flatten_row(row: dict) -> dict:
    """Строка CSV: без вложенных кривых (кривые — в JSONL)."""
    return {k: v for k, v in row.items() if not k.endswith("_curve")}


def append_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    if not rows:
        return
    exists = path.exists()
    with path.open("a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        if not exists:
            w.writeheader()
        for r in rows:
            w.writerow(_flatten_row(r))


def append_curves_jsonl(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("a", encoding="utf-8") as f:
        for r in rows:
            curves = {k: v for k, v in r.items() if k.endswith("_curve")}
            if curves:
                f.write(json.dumps({"series": r["series"], "law": r["law"],
                                    "q_target": r["q_target"],
                                    "sinuosity_target": r.get("sinuosity_target", ""),
                                    "rep": r["rep"], "seed": r["seed"], **curves},
                                   ensure_ascii=False) + "\n")


def load_done_keys(path: Path) -> set:
    if not path.exists():
        return set()
    keys = set()
    with path.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            sin = r.get("sinuosity_target", "")
            keys.add((r["series"], r["law"], float(r["q_target"]),
                      float(sin) if sin not in ("", None) else 0.0, int(r["rep"])))
    return keys


RUN_FIELDS = [
    "series", "law", "q_target", "sinuosity_target", "rep", "seed", "status",
    "target_retries", "obstacle_retries", "cloud_adjust_steps", "n_clouds",
    "q_actual", "n_targets", "area_targets_km2", "area_reshoot_km2",
    "p_opt", "p_hid", "n_visible", "n_partial", "n_hidden",
    "share_fully_hidden_objects", "share_partially_hidden_objects",
    "sinuosity_actual", "curve_length_m", "curve_rejected_tracks",
    "invariants_ok", "invariant_notes", "duration_s",
] + [f"{a}_{m}_k{k}" for a in ("greedy", "softmax")
     for m in ("p_t", "c_u", "g") for k in K_CONTROL] \
    + [f"{a}_k_{int(g * 100)}" for a in ("greedy", "softmax") for g in THRESHOLDS_PT]

D_FIELDS = [
    "series", "law", "q_target", "rep", "seed", "status",
    "target_retries", "obstacle_retries", "n_clouds", "q_actual",
    "p_hid_area", "p_opt_area", "p_hid_binary", "p_opt_binary",
    "d_p_opt", "d_p_t_k20", "d_c_u_k20",
    "p_t_k20_area", "p_t_k20_binary", "c_u_k20_area", "c_u_k20_binary",
    "invariants_ok", "duration_s",
]


# ---------------------------------------------------------------------------
# Сводные таблицы серий
# ---------------------------------------------------------------------------

def _ok_rows(rows):
    return [r for r in rows if r.get("status") == "ok"]


def summarize_series_a(rows: list[dict]) -> list[dict]:
    """Сводка A: по ячейке (закон × q_B) статистика P_opt, P_hid, долей
    частично/полностью скрытых объектов, вероятность полного сокрытия."""
    out = []
    cells = sorted({(r["law"], float(r["q_target"])) for r in _ok_rows(rows)},
                   key=lambda c: (LAWS.index(c[0]), c[1]))
    for law, q in cells:
        cell = [r for r in _ok_rows(rows)
                if r["law"] == law and float(r["q_target"]) == q]
        row = {"law": law, "q_target": q,
               "n_attempts": len([r for r in rows if r["law"] == law
                                  and float(r["q_target"]) == q]),
               "n_ok": len(cell),
               "q_actual_mean": float(np.mean([r["q_actual"] for r in cell])),
               "placement_failures": len([r for r in rows if r["law"] == law
                                          and float(r["q_target"]) == q
                                          and r.get("status") != "ok"]),
               "retries_total": sum(r.get("target_retries", 0) + r.get("obstacle_retries", 0)
                                    for r in cell),
               "share_scenarios_with_full_hiding": float(np.mean(
                   [1.0 if r["n_hidden"] > 0 else 0.0 for r in cell]))}
        for metric in ("p_opt", "p_hid", "share_partially_hidden_objects",
                       "share_fully_hidden_objects"):
            s = summarize_values([r[metric] for r in cell])
            for k, v in s.items():
                row[f"{metric}_{k}"] = v
        out.append(row)
    return out


def summarize_series_b(rows: list[dict]) -> list[dict]:
    """Сводка B: по ячейке (закон × q × алгоритм × k) статистика P_T, C_U, G
    и статистика бюджета K_γ до порогов 0.90/0.95."""
    out = []
    ok = _ok_rows(rows)
    cells = sorted({(r["law"], float(r["q_target"])) for r in ok},
                   key=lambda c: (LAWS.index(c[0]), c[1]))
    for law, q in cells:
        cell = [r for r in ok if r["law"] == law and float(r["q_target"]) == q]
        for algo in ("greedy", "softmax"):
            for kc in K_CONTROL:
                row = {"law": law, "q_target": q, "algorithm": algo, "k": kc,
                       "n_ok": len(cell)}
                for metric, col in (("p_t", f"{algo}_p_t_k{kc}"),
                                    ("c_u", f"{algo}_c_u_k{kc}"),
                                    ("g", f"{algo}_g_k{kc}")):
                    vals = [r[col] for r in cell if r.get(col) not in ("not_applicable", None, "")]
                    s = summarize_values(vals)
                    for kk, vv in s.items():
                        row[f"{metric}_{kk}"] = vv
                    if metric == "c_u":
                        row["c_u_not_applicable"] = len(cell) - len(vals)
                out.append(row)
            # бюджет до порогов
            for gamma in THRESHOLDS_PT:
                col = f"{algo}_k_{int(gamma * 100)}"
                reached = [r[col] for r in cell if r.get(col) not in ("not_reached", None, "")]
                s = summarize_values(reached)
                out.append({"law": law, "q_target": q, "algorithm": algo,
                            "k": f"budget_{int(gamma * 100)}",
                            "n_ok": len(cell), "n_reached": len(reached),
                            "share_reached": len(reached) / len(cell) if cell else math.nan,
                            **{f"budget_{kk}": vv for kk, vv in s.items()}})
    return out


def summarize_series_c(rows: list[dict]) -> list[dict]:
    """Сводка C: по целевой извилистости — фактический K_s, d̄/R/I, P_opt,
    P_T(k), K_95, длина русла, отказы."""
    out = []
    ok = _ok_rows(rows)
    for k_s in sorted({float(r["sinuosity_target"]) for r in ok}):
        cell = [r for r in ok if float(r["sinuosity_target"]) == k_s]
        row = {"sinuosity_target": k_s, "n_ok": len(cell),
               "placement_failures": len([r for r in rows
                                          if float(r.get("sinuosity_target") or 0) == k_s
                                          and r.get("status") != "ok"]),
               "retries_total": sum(r.get("target_retries", 0) for r in cell)}
        for metric in ("sinuosity_actual", "curve_length_m", "nn_mean_m", "ce_r",
                       "dispersion_index", "p_opt", "p_hid"):
            vals = [r[metric] for r in cell if r.get(metric) not in (None, "")]
            s = summarize_values(vals)
            for kk, vv in s.items():
                row[f"{metric}_{kk}"] = vv
        for kc in K_CONTROL:
            s = summarize_values([r[f"greedy_p_t_k{kc}"] for r in cell])
            row[f"p_t_k{kc}_m_star"] = s["m_star"]
            row[f"p_t_k{kc}_epsilon"] = s["epsilon"]
        reached = [r["greedy_k_95"] for r in cell if r.get("greedy_k_95") not in ("not_reached", None)]
        s = summarize_values(reached)
        row["k95_n_reached"] = len(reached)
        row["k95_share_reached"] = len(reached) / len(cell) if cell else math.nan
        row["k95_m_star"] = s["m_star"]
        row["k95_epsilon"] = s["epsilon"]
        out.append(row)
    return out


def summarize_series_d(rows: list[dict]) -> list[dict]:
    """Сводка D: статистика спаренных разностей (площадная − бинарная)."""
    ok = _ok_rows(rows)
    out = []
    for metric in ("d_p_opt", "d_p_t_k20", "d_c_u_k20"):
        vals = [r[metric] for r in ok if not (isinstance(r[metric], float) and math.isnan(r[metric]))]
        s = summarize_values(vals)
        out.append({"metric": metric, "n_pairs": s["n"],
                    "mean_diff": s["m_star"], "std_diff": s["sigma_tilde"],
                    "epsilon95": s["epsilon"], "ci_low": s["ci_low"], "ci_high": s["ci_high"],
                    "skewness": s["skewness"]})
    for metric in ("p_opt_area", "p_opt_binary", "p_hid_area", "p_hid_binary",
                   "p_t_k20_area", "p_t_k20_binary", "c_u_k20_area", "c_u_k20_binary"):
        s = summarize_values([r[metric] for r in ok])
        out.append({"metric": metric, "n_pairs": s["n"], "mean_diff": s["m_star"],
                    "std_diff": s["sigma_tilde"], "epsilon95": s["epsilon"],
                    "ci_low": s["ci_low"], "ci_high": s["ci_high"], "skewness": s["skewness"]})
    return out


def summarize_series_e(rows: list[dict]) -> list[dict]:
    """Сводка E: классические кривые M*(n), D̃(n), σ̃(n), ε(β,n) на контрольных
    точках n для ключевых метрик; потребный объём испытаний при ε₀."""
    out = []
    ok = _ok_rows(rows)
    for law, q in E_CONDITIONS:
        cell = sorted([r for r in ok if r["law"] == law and float(r["q_target"]) == q],
                      key=lambda r: r["rep"])
        if len(cell) < 25:
            continue
        metrics = {"p_opt": [r["p_opt"] for r in cell]}
        for name, col in (("p_t_k20", "greedy_p_t_k20"), ("p_t_k70", "greedy_p_t_k70"),
                          ("c_u_k70", "greedy_c_u_k70"), ("g_k70", "greedy_g_k70")):
            metrics[name] = [r[col] for r in cell if r.get(col) not in ("not_applicable", None)]
        for name, vals in metrics.items():
            series = classical_series(vals, beta=BETA)
            by_n = {row["n"]: row for row in series}
            sigma_full = series[-1]["sigma_tilde"]
            for n in E_CHECKPOINTS:
                if n > len(vals):
                    continue
                r = by_n[n]
                out.append({"law": law, "q_target": q, "metric": name, "n": n,
                            "m_star": r["m_star"], "d_tilde": r["d_tilde"],
                            "sigma_tilde": r["sigma_tilde"], "epsilon": r["epsilon"],
                            "ci_low": r["ci_low"], "ci_high": r["ci_high"],
                            "skewness_full": sample_skewness(vals[:n]) if n >= 3 else math.nan})
            for eps0 in EPS0_LEVELS:
                req = required_trials(sigma_full, eps0, beta=BETA)
                out.append({"law": law, "q_target": q, "metric": name,
                            "n": f"required_eps{eps0}",
                            "m_star": series[-1]["m_star"],
                            "sigma_tilde": sigma_full,
                            "epsilon": eps0, "required_n": req["n_required"]})
    return out


def write_summary_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields: list[str] = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 8) if isinstance(v, float) else v) for k, v in r.items()})


# ---------------------------------------------------------------------------
# Графики (PNG 300 dpi + SVG)
# ---------------------------------------------------------------------------

def _save(fig, out: Path, name: str) -> dict:
    png = out / f"{name}.png"
    svg = out / f"{name}.svg"
    fig.savefig(png, dpi=300)
    fig.savefig(svg)
    import matplotlib.pyplot as plt
    plt.close(fig)
    return {"png": str(png), "svg": str(svg)}


def render_figures(out: Path, rows_a, rows_b, rows_c, rows_e, curves_b, curves_e,
                   example_joint=None) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paths = {}
    colors = {law: c for law, c in zip(LAWS, plt.cm.tab10.colors)}

    # FIG-A01: карта совместной модели (пример сценария)
    if example_joint is not None:
        from sro_generator.joint_model import render_joint_map
        p = out / "fig_A01_joint_scenarios.png"
        render_joint_map(example_joint, p)
        # пересохранить в 300 dpi + SVG: render_joint_map фиксирует dpi=130,
        # поэтому строим карту заново с нужным разрешением
        fig, ax = plt.subplots(figsize=(9, 9))
        g = example_joint.geometry
        from matplotlib.patches import Polygon as MplPolygon
        from sro_generator.joint_model import _polygonal_parts
        dx, dy = example_joint.district.exterior.xy
        ax.plot(dx, dy, "k-", linewidth=1.4, label="район Ω (25×25 км)")
        for i, poly in enumerate(_polygonal_parts(g.visible_union)):
            x, y = poly.exterior.xy
            ax.add_patch(MplPolygon(list(zip(x, y)), closed=True, facecolor="#2ca02c",
                                    edgecolor="none", alpha=0.55,
                                    label="V = T \\ B (видимо оптике)" if i == 0 else None))
        for i, o in enumerate(example_joint.targets.objects):
            x, y = o.geometry.exterior.xy
            ax.plot(x, y, color="black", linewidth=0.6,
                    label="объекты T" if i == 0 else None)
        if example_joint.targets.params.model == "curved" and example_joint.targets.line_chords:
            cx, cy = example_joint.targets.line_chords[0].xy
            ax.plot(cx, cy, color="0.4", linestyle="--", linewidth=1.2, label="осевая линия T")
        for i, poly in enumerate(_polygonal_parts(g.reshoot_union)):
            x, y = poly.exterior.xy
            ax.add_patch(MplPolygon(list(zip(x, y)), closed=True, facecolor="#d62728",
                                    edgecolor="#8b0000", linewidth=0.6, hatch="///",
                                    alpha=0.8, label="U = T ∩ B (досъёмка РСА)" if i == 0 else None))
        ax.set_aspect("equal")
        ax.set_xlabel("x, м (локальная СК)")
        ax.set_ylabel("y, м (локальная СК)")
        ax.set_title(f"Совместная модель: T — {example_joint.targets.params.model}, "
                     f"облачность q_B = {example_joint.geometry.p_skr * 0 + 0:.0f}"
                     )
        ax.set_title(f"Совместная модель района ДЗЗ: T — {example_joint.targets.params.model}, "
                     f"P_опт = {g.p_opt:.3f}, P_скр = {g.p_skr:.3f}")
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        paths["fig_A01"] = _save(fig, out, "fig_A01_joint_scenarios")
        p.unlink(missing_ok=True)

    # FIG-A02: P_opt от фактической облачности по законам
    ok = _ok_rows(rows_a)
    if ok:
        fig, ax = plt.subplots(figsize=(8, 5.5))
        for law in LAWS:
            qs, means, halves = [], [], []
            for q in Q_LEVELS_A:
                cell = [r["p_opt"] for r in ok if r["law"] == law and float(r["q_target"]) == q]
                if not cell:
                    continue
                s = summarize_values(cell)
                qs.append(float(np.mean([r["q_actual"] for r in ok
                                         if r["law"] == law and float(r["q_target"]) == q])))
                means.append(s["m_star"])
                halves.append(s["epsilon"])
            if qs:
                ax.errorbar(qs, means, yerr=halves, marker="o", capsize=3,
                            color=colors[law], linewidth=1.6, label=law)
        ax.plot([0, 1], [1, 0], "k:", linewidth=1.0, label="P_опт = 1 − q_B (теория)")
        ax.set_xlabel("фактическая доля облачности q_B = S(B∩Ω)/S(Ω)")
        ax.set_ylabel("P_опт = S(T \\ B)/S(T)")
        ax.set_title("Оптическая полнота по законам размещения (серия A, β = 0.95)")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        paths["fig_A02"] = _save(fig, out, "fig_A02_optical_by_cloud")

    # FIG-B03: прирост ΔP_T(k) и C_U(k) по числу кадров (q=0.4, оба алгоритма)
    if curves_b:
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
        for law in LAWS:
            for algo, ls in (("greedy", "-"), ("softmax", "--")):
                sel = [c for c in curves_b
                       if c["law"] == law and float(c["q_target"]) == 0.4 and f"{algo}_curve" in c]
                if not sel:
                    continue
                arr = np.asarray([c[f"{algo}_curve"]["d_p_t"] for c in sel], dtype=float)
                ks = np.asarray(sel[0][f"{algo}_curve"]["k"], dtype=float)
                mean = arr.mean(axis=0)
                half = arr.std(axis=0, ddof=1) / math.sqrt(arr.shape[0]) * t_crit(0.95, arr.shape[0] - 1)
                axes[0].fill_between(ks, mean - half, mean + half, color=colors[law], alpha=0.12)
                axes[0].plot(ks, mean, ls, color=colors[law], linewidth=1.5,
                             label=f"{law}, {algo}")
                arr_c = np.asarray([[v if not math.isnan(v) else np.nan
                                     for v in c[f"{algo}_curve"]["c_u"]] for c in sel], dtype=float)
                mean_c = np.nanmean(arr_c, axis=0)
                axes[1].plot(ks, mean_c, ls, color=colors[law], linewidth=1.5,
                             label=f"{law}, {algo}")
        axes[0].set_xlabel("число выбранных кадров k")
        axes[0].set_ylabel("ΔP_T(k) = P_T(k) − P_опт")
        axes[0].set_title("Прирост полноты объектов (q_B = 0.4, 95%-й ДИ)")
        axes[1].set_xlabel("число выбранных кадров k")
        axes[1].set_ylabel("C_U(k) = S(U∩F_k)/S(U)")
        axes[1].set_title("Полнота досъёмки скрытой области (q_B = 0.4)")
        for ax in axes:
            ax.legend(fontsize=6, ncol=2)
            ax.grid(True, alpha=0.3)
        fig.tight_layout()
        paths["fig_B03"] = _save(fig, out, "fig_B03_gain_by_frames")

    # FIG-B04: бюджет кадров до P_T ≥ 0.95
    ok_b = _ok_rows(rows_b)
    if ok_b:
        fig, ax = plt.subplots(figsize=(9, 5.5))
        positions, labels, data, cols = [], [], [], []
        pos = 0
        for law in LAWS:
            for algo in ("greedy", "softmax"):
                vals = [r[f"{algo}_k_95"] for r in ok_b
                        if r["law"] == law and float(r["q_target"]) == 0.4
                        and r.get(f"{algo}_k_95") not in ("not_reached", None)]
                n_all = len([r for r in ok_b if r["law"] == law and float(r["q_target"]) == 0.4])
                if vals:
                    data.append(vals)
                    positions.append(pos)
                    labels.append(f"{law}\n{algo} ({len(vals)}/{n_all})")
                    cols.append(colors[law])
                pos += 1
        if data:
            bp = ax.boxplot(data, positions=positions, widths=0.6, patch_artist=True,
                            showfliers=False)
            for patch, c in zip(bp["boxes"], cols):
                patch.set_facecolor(c)
                patch.set_alpha(0.6)
            ax.set_xticks(positions)
            ax.set_xticklabels(labels, fontsize=7)
        ax.set_ylabel("K_95 — число кадров до P_T ≥ 0.95")
        ax.set_title("Бюджет кадров до порога P_T = 0.95 (q_B = 0.4; в скобках — доля достигших)")
        ax.grid(True, alpha=0.3, axis="y")
        fig.tight_layout()
        paths["fig_B04"] = _save(fig, out, "fig_B04_budget_to_threshold")

    # FIG-C05: влияние извилистости на бюджет и полноту
    ok_c = _ok_rows(rows_c)
    if ok_c:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        ks_t = sorted({float(r["sinuosity_target"]) for r in ok_c})
        k_act, k_act_h, pt50, pt50_h, k95, k95_h = [], [], [], [], [], []
        for k_s in ks_t:
            cell = [r for r in ok_c if float(r["sinuosity_target"]) == k_s]
            s1 = summarize_values([r["sinuosity_actual"] for r in cell
                                   if r.get("sinuosity_actual") not in (None, "")])
            s2 = summarize_values([r["greedy_p_t_k50"] for r in cell])
            reached = [r["greedy_k_95"] for r in cell
                       if r.get("greedy_k_95") not in ("not_reached", None)]
            s3 = summarize_values(reached) if reached else None
            k_act.append(s1["m_star"]); k_act_h.append(s1["epsilon"])
            pt50.append(s2["m_star"]); pt50_h.append(s2["epsilon"])
            if s3:
                k95.append(s3["m_star"]); k95_h.append(s3["epsilon"])
            else:
                k95.append(math.nan); k95_h.append(0.0)
        axes[0].errorbar(ks_t, k_act, yerr=k_act_h, marker="o", capsize=3)
        axes[0].plot(ks_t, ks_t, "k:", linewidth=1.0, label="факт = цель")
        axes[0].set_xlabel("целевой K_s (режим curve_sinuosity, v2.7)")
        axes[0].set_ylabel("фактический коэффициент извилистости K_s")
        axes[0].legend(fontsize=8)
        axes[1].errorbar(ks_t, pt50, yerr=pt50_h, marker="s", capsize=3,
                         label="P_T(50), greedy")
        ax2 = axes[1].twinx()
        ax2.errorbar(ks_t, k95, yerr=k95_h, marker="^", capsize=3, color="#d62728",
                     label="K_95, greedy")
        ax2.set_ylabel("K_95 — кадров до P_T ≥ 0.95", color="#d62728")
        axes[1].set_xlabel("целевой K_s")
        axes[1].set_ylabel("P_T(50)", color="#1f77b4")
        axes[1].set_title("Полнота и бюджет против извилистости (q_B = 0.4)")
        h1, l1 = axes[1].get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        axes[1].legend(h1 + h2, l1 + l2, fontsize=8)
        for ax in axes:
            ax.grid(True, alpha=0.3)
        fig.tight_layout()
        paths["fig_C05"] = _save(fig, out, "fig_C05_sinuosity_budget")

    # FIG-E06: статистическая сходимость M*(n), D̃, σ̃, ε
    ok_e = _ok_rows(rows_e)
    if ok_e:
        fig, axes = plt.subplots(2, 2, figsize=(13, 9))
        for law, q in E_CONDITIONS:
            cell = sorted([r for r in ok_e if r["law"] == law and float(r["q_target"]) == q],
                          key=lambda r: r["rep"])
            if len(cell) < 25:
                continue
            vals = [r["greedy_p_t_k70"] for r in cell]
            series = classical_series(vals, beta=BETA)
            ns = np.asarray([r["n"] for r in series], dtype=float)
            lab = f"{law}, q={q}"
            axes[0][0].plot(ns, [r["m_star"] for r in series], linewidth=1.2, label=lab)
            axes[0][0].fill_between(ns, [r["ci_low"] for r in series],
                                    [r["ci_high"] for r in series], alpha=0.15)
            axes[0][1].plot(ns, [r["d_tilde"] for r in series], linewidth=1.2, label=lab)
            axes[1][0].plot(ns, [r["sigma_tilde"] for r in series], linewidth=1.2, label=lab)
            axes[1][1].plot(ns, [r["epsilon"] for r in series], linewidth=1.2, label=lab)
        axes[0][0].set_title("M*(n) — полнота P_T(70), 95%-й ДИ")
        axes[0][1].set_title("D̃(n) — исправленная дисперсия")
        axes[1][0].set_title("σ̃(n) — оценка СКО")
        axes[1][1].set_title("ε(0.95, n) — точность оценивания")
        axes[1][1].axhline(0.01, color="k", linestyle=":", linewidth=1.0, label="ε₀ = 0.01")
        axes[1][1].axhline(0.005, color="k", linestyle="--", linewidth=1.0, label="ε₀ = 0.005")
        for ax in axes.ravel():
            ax.set_xlabel("объём испытаний n")
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)
        fig.tight_layout()
        paths["fig_E06"] = _save(fig, out, "fig_E06_statistical_convergence")
    return paths


# ---------------------------------------------------------------------------
# article_results.json
# ---------------------------------------------------------------------------

def _entry(status, value, n=None, ci95=None, units="", source_files=(), notes=""):
    return {"status": status, "value": value, "n": n, "ci95": ci95, "units": units,
            "source_files": list(source_files), "notes": notes}


def build_article_results(out: Path, sum_a, sum_b, sum_c, sum_d, sum_e,
                          rows_a, rows_b, rows_c, rows_d, rows_e, fig_paths) -> dict:
    res = {}

    def src(name):
        return [str(out / name)]

    ok_a = _ok_rows(rows_a)
    if sum_a:
        table = [{
            "law": r["law"], "q_target": r["q_target"], "n": r["n_ok"],
            "q_actual_mean": round(r["q_actual_mean"], 4),
            "p_opt_mean": round(r["p_opt_m_star"], 4),
            "p_opt_ci95_half": round(r["p_opt_epsilon"], 4),
            "p_hid_mean": round(r["p_hid_m_star"], 4),
            "share_partial": round(r["share_partially_hidden_objects_m_star"], 4),
            "share_full_hidden": round(r["share_fully_hidden_objects_m_star"], 4),
            "prob_any_full_hiding": round(r["share_scenarios_with_full_hiding"], 4),
        } for r in sum_a]
        res["A-TABLE"] = _entry("ok", table, n=len(ok_a),
                                units="доли площади (0…1)",
                                source_files=src("experiment_A_summary.csv"),
                                notes="200 независимых сценариев на ячейку закон × q_B; "
                                      "q_B измерена геометрически (калибровка ±0.03).")
    else:
        res["A-TABLE"] = _entry("missing", None)

    if sum_b:
        table = [{
            "law": r["law"], "q_target": r["q_target"], "algorithm": r["algorithm"],
            "k": r["k"], "n": r.get("n_ok"),
            "p_t_mean": (round(r["p_t_m_star"], 4) if not math.isnan(r.get("p_t_m_star", math.nan)) else None),
            "p_t_ci95_half": (round(r["p_t_epsilon"], 4) if not math.isnan(r.get("p_t_epsilon", math.nan)) else None),
            "c_u_mean": (round(r["c_u_m_star"], 4) if not math.isnan(r.get("c_u_m_star", math.nan)) else None),
            "g_mean": (round(r["g_m_star"], 4) if not math.isnan(r.get("g_m_star", math.nan)) else None),
            "share_reached": r.get("share_reached"),
            "budget_mean": r.get("budget_m_star"),
            "budget_ci95_half": r.get("budget_epsilon"),
        } for r in sum_b]
        res["B-TABLE"] = _entry("ok", table, n=len(_ok_rows(rows_b)),
                                units="доли полноты; бюджет — число кадров (не пролётов)",
                                source_files=src("experiment_B_summary.csv"),
                                notes="greedy и softmax T=0.25 на одних и тех же сценариях "
                                      "и кандидатах; 3000 базовых сценариев (не умножать на k).")
    else:
        res["B-TABLE"] = _entry("missing", None)

    if sum_c:
        table = [{
            "sinuosity_target": r["sinuosity_target"],
            "sinuosity_actual_mean": round(r["sinuosity_actual_m_star"], 4),
            "sinuosity_actual_ci95_half": round(r["sinuosity_actual_epsilon"], 4),
            "nn_mean_m": round(r["nn_mean_m_m_star"], 1),
            "ce_r": round(r["ce_r_m_star"], 4),
            "dispersion_index": round(r["dispersion_index_m_star"], 3),
            "p_opt_mean": round(r["p_opt_m_star"], 4),
            "p_t_k50_mean": round(r["p_t_k50_m_star"], 4),
            "k95_mean": (round(r["k95_m_star"], 1) if not math.isnan(r["k95_m_star"]) else None),
            "k95_share_reached": round(r["k95_share_reached"], 3),
            "curve_length_km_mean": round(r["curve_length_m_m_star"] / 1000.0, 2)
            if not math.isnan(r.get("curve_length_m_m_star", math.nan)) else None,
            "n": r["n_ok"], "placement_failures": r["placement_failures"],
        } for r in sum_c]
        res["C-TABLE"] = _entry("ok", table, n=len(_ok_rows(rows_c)),
                                units="K_s безразмерный; длины в м; полноты — доли",
                                source_files=src("experiment_C_summary.csv"),
                                notes="Режим целевого K_s версии 2.7 (AR(2)-возмущённая "
                                      "направляющая модель, статистически отлична от "
                                      "свободного AR(2) амплитудного режима).")
    else:
        res["C-TABLE"] = _entry("missing", None)

    if sum_d:
        res["D-TABLE"] = _entry("ok", sum_d, n=len(_ok_rows(rows_d)),
                                units="спаренные разности долей полноты",
                                source_files=src("experiment_D_paired_comparison.csv"),
                                notes="Пары на одних объектах T и кадрах; бинарная маска "
                                      "калибрована p = фактическая P_hid площадной модели "
                                      "(сопоставление по скрытой площади).")
    else:
        res["D-TABLE"] = _entry("missing", None)

    if sum_e:
        res["E-TABLE"] = _entry("ok", sum_e, n=len(_ok_rows(rows_e)),
                                units="доли полноты; required_n — число испытаний",
                                source_files=src("experiment_E_convergence.csv"),
                                notes="M*(n), D̃(n) (n−1), σ̃(n), ε(0.95,n) по t-Стьюденту; "
                                      "required_n — пилотная нормальная оценка (z·σ̃/ε₀)².")
    else:
        res["E-TABLE"] = _entry("missing", None)

    res["F-FIELD"] = _entry(
        "missing", None,
        notes="Реальные осевые линии малых рек не получены (нет проверенного источника "
              "геоданных в среде выполнения). Требования к входу: GeoJSON (RFC 7946, "
              "WGS 84) с LineString/MultiLineString осевой линии реки длиной 20–100 км, "
              "указание источника и лицензии; импорт — load_curve_geojson().")

    for key, fig in (("FIG-A01", "fig_A01"), ("FIG-A02", "fig_A02"),
                     ("FIG-B03", "fig_B03"), ("FIG-B04", "fig_B04"),
                     ("FIG-C05", "fig_C05"), ("FIG-E06", "fig_E06")):
        res[key] = (_entry("ok", fig_paths[fig]["png"], source_files=[fig_paths[fig]["png"],
                                                                      fig_paths[fig]["svg"]])
                    if fig in fig_paths else _entry("missing", None))

    return res


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--series", default="A,B,C,D,E",
                        help="список серий через запятую (A,B,C,D,E)")
    parser.add_argument("--pilot", type=int, default=None,
                        help="пилотный режим: N испытаний на ячейку")
    parser.add_argument("--reps", type=int, default=None,
                        help="явное число испытаний на ячейку (перекрывает умолчания)")
    parser.add_argument("--resume", action="store_true",
                        help="продолжить: пропустить испытания, уже есть в CSV")
    parser.add_argument("--output", default=str(ROOT / "output" / "chapter2_article"))
    parser.add_argument("--seed-base", type=int, default=10_000_000)
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "run_log.md"

    def log(msg: str) -> None:
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    workers = args.workers or max(1, min(3, (os.cpu_count() or 2) - 1))
    series_list = [s.strip().upper() for s in args.series.split(",") if s.strip()]

    log(f"СТАРТ chapter2_joint_study: серии {series_list}, pilot={args.pilot}, "
        f"resume={args.resume}, workers={workers}, seed_base={args.seed_base}, "
        f"версия пакета {__version__}")

    runs_paths = {s: out / f"experiment_{s}_runs.csv" for s in "ABCE"}
    runs_paths["D"] = out / "experiment_D_paired_comparison.csv"
    curves_paths = {s: out / f"curves_{s}.jsonl" for s in "BCE"}

    all_rows: dict[str, list[dict]] = {s: [] for s in series_list}

    for series in series_list:
        cells = series_cells(series)
        if args.pilot is not None:
            n_reps = args.pilot
        elif args.reps is not None:
            n_reps = args.reps
        else:
            n_reps = E_N if series == "E" else N_REPS_FULL
        seed_base = args.seed_base + {"A": 0, "B": 5_000_000, "C": 10_000_000,
                                      "D": 15_000_000, "E": 20_000_000}[series]
        csv_path = runs_paths[series]
        done = load_done_keys(csv_path) if args.resume else set()
        if not args.resume and csv_path.exists():
            csv_path.unlink()
            if series in curves_paths and curves_paths[series].exists():
                curves_paths[series].unlink()
        fields = D_FIELDS if series == "D" else RUN_FIELDS
        t0 = time.time()
        # выполняем порциями по ячейкам, чтобы дозапись на диск была инкрементной
        for cell in cells:
            rows = _run_cell_tasks(series, [cell], n_reps, seed_base, workers, done, log)
            if rows:
                append_csv(csv_path, rows, fields)
                if series in curves_paths:
                    append_curves_jsonl(curves_paths[series], rows)
        log(f"серия {series}: шаг завершён за {time.time() - t0:.0f} с")

    # читаем накопленные CSV заново (актуальное состояние, включая resume)
    def read_rows(path: Path) -> list[dict]:
        if not path.exists():
            return []
        with path.open("r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        for r in rows:
            for k, v in r.items():
                if v in ("", None) or k in ("series", "law", "status", "invariant_notes",
                                            "error"):
                    continue
                try:
                    r[k] = float(v)
                except (TypeError, ValueError):
                    pass
        return rows

    def read_curves(path: Path) -> list[dict]:
        if not path.exists():
            return []
        with path.open("r", encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    rows = {s: read_rows(runs_paths[s]) for s in runs_paths if s in series_list}
    curves = {s: read_curves(curves_paths[s]) for s in curves_paths if s in series_list}

    # сводки
    sum_a = summarize_series_a(rows.get("A", [])) if "A" in rows else []
    sum_b = summarize_series_b(rows.get("B", [])) if "B" in rows else []
    sum_c = summarize_series_c(rows.get("C", [])) if "C" in rows else []
    sum_d = summarize_series_d(rows.get("D", [])) if "D" in rows else []
    sum_e = summarize_series_e(rows.get("E", [])) if "E" in rows else []
    if sum_a:
        write_summary_csv(out / "experiment_A_summary.csv", sum_a)
    if sum_b:
        write_summary_csv(out / "experiment_B_summary.csv", sum_b)
    if sum_c:
        write_summary_csv(out / "experiment_C_summary.csv", sum_c)
    if sum_d:
        write_summary_csv(out / "experiment_D_summary.csv", sum_d)
    if sum_e:
        write_summary_csv(out / "experiment_E_convergence.csv", sum_e)
    log("сводные CSV записаны")

    # пример совместной модели для FIG-A01 (детерминированный, seed_base)
    example_joint = None
    if "A" in rows:
        try:
            from sro_generator.joint_model import generate_joint_model
            district, _ = research_district()
            example_joint = generate_joint_model(
                target_params_for("curved"), obstacle_params_for(8), district,
                target_seed=args.seed_base + 42, obstacle_seed=args.seed_base + 43)
        except PlacementError:
            example_joint = None

    fig_paths = render_figures(out, rows.get("A", []), rows.get("B", []),
                               rows.get("C", []), rows.get("E", []),
                               curves.get("B", []), curves.get("E", []),
                               example_joint=example_joint)
    log(f"графики: {sorted(fig_paths)}")

    # manifest
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                             cwd=ROOT).stdout.strip()
    except Exception:
        sha = "unknown"
    manifest = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_sha": sha,
        "package_version": __version__,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "protocol": {
            "district": "25×25 км, LocalCRS(55, 60)",
            "targets": vars(target_params_for("uniform")),
            "laws": LAWS,
            "clouds": {"area_m2": [CLOUD_AREA_MIN_M2, CLOUD_AREA_MAX_M2],
                       "model": "uniform, allow_overlap=True",
                       "calibration_tol_abs": CLOUD_TOL},
            "frames": {"size_km": FRAME_KM, "azimuths_deg": list(FRAME_AZIMUTHS),
                       "per_object": True, "n_candidates": 240},
            "algorithms": {"greedy": "lazy greedy, комбинированная цель "
                                     "0.5·(район + скрытая область U)",
                           "softmax": f"рандомизированный жадный, T={SOFTMAX_T}"},
            "k_budget": K_BUDGET, "k_control": list(K_CONTROL),
            "thresholds_p_t": list(THRESHOLDS_PT), "beta": BETA,
            "salts": {"targets": _TARGET_SALT, "obstacles": _OBSTACLE_SALT,
                      "algorithm": _ALGO_SALT, "binary_mask_D": _BINARY_SALT},
            "seed_base": args.seed_base,
            "series": {s: {"cells": len(series_cells(s))} for s in series_list},
        },
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2,
                                                  default=str), encoding="utf-8")

    # article_results.json
    results = build_article_results(out, sum_a, sum_b, sum_c, sum_d, sum_e,
                                    rows.get("A", []), rows.get("B", []),
                                    rows.get("C", []), rows.get("D", []),
                                    rows.get("E", []), fig_paths)
    (out / "article_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    log("manifest.json и article_results.json записаны")

    # итоговая проверка инвариантов по всем строкам
    bad = [r for s in rows.values() for r in s
           if str(r.get("invariants_ok")) not in ("True", "true", "")]
    log(f"ИТОГ: испытаний {sum(len(v) for v in rows.values())}, "
        f"нарушений инвариантов: {len(bad)}")


if __name__ == "__main__":
    main()
