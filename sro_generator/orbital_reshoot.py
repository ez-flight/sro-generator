"""Связующий конвейер: совместная модель района ДЗЗ → орбитально достижимая
РСА-досъёмка скрытой области.

Единая последовательность расчёта (глава 3):

1. Совместная модель (`joint_model.generate_joint_model`): объекты T,
   препятствия B, скрытая область U = T ∩ B — в локальной метрической СК.
2. Потенциальные геометрические кадры РСА: регулярная сетка кадров
   ``frame_km × frame_km`` над районом для каждого азимута пролёта
   (геометрическая модель второй главы, без орбитальных ограничений).
3. Орбитальная модель plane_sar (``sro_generator.orbital.sarplan``):
   группировка КА (синтетические TLE, SGP4), пролёты над районом, окна
   видимости и допустимости (углы визирования, отклонения луча, бюджет
   времени пролёта), планировщик кадров за пролёт.
4. Орбитально допустимые кадры: подмножество потенциальных кадров, реально
   назначенных планировщиком на пролёты горизонта (с временами съёмки).
5. Полнота досъёмки: жадный отбор k кадров (точный учёт перекрытий,
   объединения GEOS — двойной счёт площадей исключён) отдельно по всем
   потенциальным кадрам (``C_U_pot``) и по орбитально допустимым
   (``C_U_orb``); итоговая геометрическая полнота района G(k) =
   0.5·(покрытие района + покрытие U) — как во второй главе.

Различие потенциального и орбитально достижимого покрытия — ключевая
величина: ``reachable_pot`` (потолок по всем потенциальным кадрам) против
``reachable_orb`` (потолок по орбитально допустимым кадрам).

Воспроизводимость: геометрия детерминирована seed совместной модели;
орбитальная часть детерминирована (эпоха, элементы орбит, алгоритм
планировщика детерминирован). Чистые функции, без глобального состояния.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Sequence

import numpy as np
from shapely.affinity import rotate
from shapely.geometry import GeometryCollection, Polygon, box
from shapely.geometry.base import BaseGeometry

from .geometry import LocalCRS
from .joint_model import JointModelResult
from .monte_carlo import safe_intersection, safe_union
from .orbital.sarplan.config import PRESETS, SensorParams
from .orbital.sarplan.constellation import PassCache, build_constellation, constellation_passes
from .orbital.sarplan.criterion import CoverageModel, Element, Frame
from .orbital.sarplan.planner import PlanParams, plan_pass, plan_to_rows

__all__ = [
    "OrbitalParams",
    "GeometricFrameParams",
    "CandidateFrame",
    "OrbitalReshootResult",
    "build_candidate_frames",
    "run_orbital_reshoot",
    "greedy_coverage_curve",
]

_MIN_COVER = 1e-9  # доля скрытой области объекта в кадре ниже — связь не учитывается


@dataclass(frozen=True)
class OrbitalParams:
    """Параметры орбитальной модели plane_sar.

    - ``sensor_preset`` — пресет КА/РСА из ``orbital.sarplan.config.PRESETS``
      («iceye», «obzor-r», «kondor-fka», «aist-st», «aist-st-spot»);
    - ``n_planes`` / ``per_plane`` — группировка: плоскости (МВВУ 10:30,
      14:30, 6:00, 18:00) × КА в плоскости;
    - ``epoch`` — эпоха синтетических TLE и начало горизонта планирования;
    - ``horizon_h`` — горизонт планирования, ч;
    - ``method`` — метод планировщика за пролёт (см. ``sarplan.planner``);
    - ``budget_s`` — переопределение бюджета времени съёмки за пролёт
      (None — из пресета сенсора);
    - ``beta_um_min`` / ``beta_um_max`` — переопределение сектора углов
      визирования, ° (None — из пресета сенсора).
    """

    sensor_preset: str = "iceye"
    n_planes: int = 1
    per_plane: int = 1
    epoch: datetime = datetime(2026, 6, 1)
    horizon_h: float = 24.0
    method: str = "proposed_cluster"
    budget_s: float | None = None
    beta_um_min: float | None = None
    beta_um_max: float | None = None

    def __post_init__(self) -> None:
        if self.sensor_preset not in PRESETS:
            raise ValueError(
                f"orbital.sensor_preset: допустимые значения {sorted(PRESETS)}.")
        if self.n_planes < 1 or self.n_planes > 4:
            raise ValueError("orbital.n_planes: число плоскостей от 1 до 4.")
        if self.per_plane < 1:
            raise ValueError("orbital.per_plane: число КА в плоскости не меньше 1.")
        if self.horizon_h <= 0.0:
            raise ValueError("orbital.horizon_h: горизонт должен быть положительным.")

    @property
    def sensor(self) -> SensorParams:
        s = PRESETS[self.sensor_preset]
        kw = {}
        if self.beta_um_min is not None:
            kw["beta_um_min"] = float(self.beta_um_min)
        if self.beta_um_max is not None:
            kw["beta_um_max"] = float(self.beta_um_max)
        if kw:
            lo = kw.get("beta_um_min", s.beta_um_min)
            hi = kw.get("beta_um_max", s.beta_um_max)
            if not (0.0 < lo < hi):
                raise ValueError("orbital: сектор углов визирования должен быть 0 < min < max.")
            s = s.with_(**kw)
        return s

    @property
    def n_satellites(self) -> int:
        return self.n_planes * self.per_plane


@dataclass(frozen=True)
class GeometricFrameParams:
    """Потенциальные геометрические кадры РСА (модель второй главы)."""

    frame_km: float = 5.0
    azimuths_deg: tuple[float, ...] = (30.0, 120.0, 210.0, 300.0)

    def __post_init__(self) -> None:
        if self.frame_km <= 0.0:
            raise ValueError("frames.frame_km: размер кадра должен быть положительным.")
        if not self.azimuths_deg:
            raise ValueError("frames.azimuths_deg: нужен хотя бы один азимут.")


@dataclass
class CandidateFrame:
    """Потенциальный геометрический кадр: геометрия (локальные м) + центр WGS 84."""

    frame_id: str
    azimuth_deg: float
    geometry: Polygon            # локальные метры
    center_lat: float
    center_lon: float
    area_u_m2: float             # S(кадр ∩ U)
    area_district_m2: float      # S(кадр ∩ район)
    geom_u: BaseGeometry = field(repr=False, default=None)        # кадр ∩ U
    geom_d: BaseGeometry = field(repr=False, default=None)        # кадр ∩ район
    feasible: bool = False       # назначен орбитальным планировщиком
    first_start_utc: str | None = None
    first_sat: str | None = None
    n_assignments: int = 0


@dataclass
class OrbitalReshootResult:
    """Результат полного цикла: потенциальные и орбитально допустимые кадры."""

    joint: JointModelResult
    frames: list[CandidateFrame]
    orbital: OrbitalParams
    frames_cfg: GeometricFrameParams
    n_passes: int
    pass_summaries: list[dict]
    plan_rows: list[dict]
    k_checkpoints: tuple[int, ...]
    curve_pot: list[dict]        # жадная кривая C_U(k), G(k) по всем кадрам
    curve_orb: list[dict]        # то же по орбитально допустимым кадрам
    reachable_pot: float         # потолок C_U по всем потенциальным кадрам
    reachable_orb: float         # потолок C_U по орбитально допустимым
    area_u_m2: float
    district_area_m2: float
    visible_union: BaseGeometry = field(repr=False, default=None)
    frame_union_pot: BaseGeometry = field(repr=False, default=None)
    frame_union_orb: BaseGeometry = field(repr=False, default=None)

    def summary(self) -> dict:
        n_feasible = sum(1 for f in self.frames if f.feasible)
        return {
            "mode": "orbital_reshoot",
            "sensor_preset": self.orbital.sensor_preset,
            "sensor_name": self.orbital.sensor.name,
            "n_satellites": self.orbital.n_satellites,
            "n_planes": self.orbital.n_planes,
            "per_plane": self.orbital.per_plane,
            "epoch": self.orbital.epoch.isoformat(),
            "horizon_h": self.orbital.horizon_h,
            "method": self.orbital.method,
            "n_passes": self.n_passes,
            "n_candidate_frames": len(self.frames),
            "n_feasible_frames": n_feasible,
            "area_u_m2": self.area_u_m2,
            "p_skr": self.joint.geometry.p_skr,
            "p_opt": self.joint.geometry.p_opt,
            "reachable_pot": self.reachable_pot,
            "reachable_orb": self.reachable_orb,
            "orbit_gap": self.reachable_pot - self.reachable_orb,
            "curve_pot": self.curve_pot,
            "curve_orb": self.curve_orb,
        }


# ---------------------------------------------------------------------------
# Потенциальные геометрические кадры
# ---------------------------------------------------------------------------

def build_candidate_frames(
    district: Polygon,
    local: LocalCRS,
    reshoot_union: BaseGeometry,
    cfg: GeometricFrameParams,
) -> list[CandidateFrame]:
    """Сетка кадров ``frame_km × frame_km`` над районом для каждого азимута.

    Кадр включается, если пересекает район. Площади S(кадр ∩ район) и
    S(кадр ∩ U) считаются точными операциями GEOS (без двойного счёта —
    перекрытия учитываются только через объединения на этапе отбора).
    """
    size = cfg.frame_km * 1000.0
    h = size / 2.0
    # Шаг сетки size/√2: повёрнутый на любой азимут квадрат со стороной size
    # гарантированно перекрывает соседей (вписанная окружность диаметром size),
    # поэтому объединение кадров одного азимута покрывает район без просветов,
    # и потенциальный потолок достижимости C_U = 1 по построению.
    step = size / math.sqrt(2.0)
    minx, miny, maxx, maxy = district.bounds
    frames: list[CandidateFrame] = []
    for az in cfg.azimuths_deg:
        nx = int(math.ceil((maxx - minx) / step)) + 2
        ny = int(math.ceil((maxy - miny) / step)) + 2
        x0 = minx + (maxx - minx) / 2.0 - nx * step / 2.0 + step / 2.0
        y0 = miny + (maxy - miny) / 2.0 - ny * step / 2.0 + step / 2.0
        base = box(-h, -h, h, h)
        for i in range(nx):
            for j in range(ny):
                cx, cy = x0 + i * step, y0 + j * step
                geom = rotate(base, az, origin=(0.0, 0.0), use_radians=False)
                geom = Polygon([(x + cx, y + cy) for x, y in geom.exterior.coords[:-1]])
                inter_d = safe_intersection(geom, district)
                if inter_d.area <= 0.0:
                    continue
                inter_u_geom = (safe_intersection(geom, reshoot_union)
                                if not reshoot_union.is_empty else GeometryCollection())
                lon, lat = local.to_lonlat(cx, cy)
                frames.append(CandidateFrame(
                    frame_id=f"GEO-{len(frames) + 1:04d}",
                    azimuth_deg=float(az),
                    geometry=geom,
                    center_lat=float(lat),
                    center_lon=float(lon),
                    area_u_m2=float(inter_u_geom.area),
                    area_district_m2=float(inter_d.area),
                    geom_u=inter_u_geom,
                    geom_d=inter_d,
                ))
    return frames


# ---------------------------------------------------------------------------
# Жадная кривая покрытия (точный учёт перекрытий через объединения GEOS)
# ---------------------------------------------------------------------------

def greedy_coverage_curve(
    cand_u: Sequence[BaseGeometry],
    cand_d: Sequence[BaseGeometry],
    area_u_m2: float,
    district_area_m2: float,
    visible_union: BaseGeometry,
    k_max: int | None = None,
) -> list[dict]:
    """Жадный отбор кадров по комбинированной цели 0.5·(район + U).

    Возвращает кривую [{k, c_u, g}] для k = 0..k_max: C_U(k) — доля скрытой
    области U, покрытая объединением выбранных кадров; G(k) — итоговая
    геометрическая полнота района 0.5·(покрытие района ∪ кадров + C_U(k)).
    Перекрытия кадров не считаются дважды (только объединения).
    """
    n = len(cand_u)
    k_max = n if k_max is None else min(k_max, n)
    u_total = max(area_u_m2, 1e-12)
    d_total = max(district_area_m2, 1e-12)
    area_u = [g.area for g in cand_u]
    area_d = [g.area for g in cand_d]

    union_u: BaseGeometry = GeometryCollection()
    union_d: BaseGeometry = GeometryCollection()
    remaining = list(range(n))
    curve = [_point(0, union_u, union_d, visible_union, u_total, d_total)]
    while remaining and len(curve) <= k_max:
        best_i, best_gain = None, 0.0
        for i in remaining:
            inter_u = safe_intersection(cand_u[i], union_u).area if not union_u.is_empty else 0.0
            inter_d = safe_intersection(cand_d[i], union_d).area if not union_d.is_empty else 0.0
            gain = 0.5 * ((area_u[i] - inter_u) / u_total + (area_d[i] - inter_d) / d_total)
            if gain > best_gain + 1e-15:
                best_i, best_gain = i, gain
        if best_i is None:
            break
        union_u = cand_u[best_i] if union_u.is_empty else safe_union(union_u, cand_u[best_i])
        union_d = cand_d[best_i] if union_d.is_empty else safe_union(union_d, cand_d[best_i])
        remaining.remove(best_i)
        curve.append(_point(len(curve), union_u, union_d, visible_union, u_total, d_total))
    return curve


def _point(k, union_u, union_d, visible_union, u_total, d_total) -> dict:
    c_u = min(max((union_u.area if not union_u.is_empty else 0.0) / u_total, 0.0), 1.0)
    if visible_union is None or visible_union.is_empty:
        covered_d = 0.0
    elif union_d.is_empty:
        covered_d = visible_union.area
    else:
        covered_d = safe_union(visible_union, union_d).area
    g = min(max(0.5 * (covered_d / d_total + c_u), 0.0), 1.0)
    return {"k": k, "c_u": c_u, "g": g}


# ---------------------------------------------------------------------------
# Полный цикл
# ---------------------------------------------------------------------------

def _build_elements_frames(
    joint: JointModelResult,
    frames: list[CandidateFrame],
) -> tuple[list[Element], list[Frame]]:
    """Элементы СРО = объекты со скрытой частью; связи c_{i,k} = S(кадр ∩ obj ∩ B)/S(obj ∩ B)."""
    reshoot = joint.geometry.reshoot_union
    elements: list[Element] = []
    hidden_geoms: dict[str, BaseGeometry] = {}
    for row in joint.geometry.per_object:
        if row["hidden_area_m2"] <= 0.0:
            continue
        obj = next(o for o in joint.targets.objects if o.object_id == row["object_id"])
        hidden = safe_intersection(obj.geometry, reshoot)
        if hidden.area <= 0.0:
            continue
        elements.append(Element(row["object_id"], "area", 1.0))
        hidden_geoms[row["object_id"]] = hidden
    frames_out: list[Frame] = []
    for cf in frames:
        if cf.area_u_m2 <= 0.0:
            continue
        cover: dict[str, float] = {}
        for eid, hg in hidden_geoms.items():
            inter = safe_intersection(cf.geometry, hg).area
            frac = inter / hg.area
            if frac > _MIN_COVER:
                cover[eid] = float(min(frac, 1.0))
        if cover:
            frames_out.append(Frame(cf.frame_id, cf.center_lat, cf.center_lon, cover))
    return elements, frames_out


def run_orbital_reshoot(
    joint: JointModelResult,
    local: LocalCRS,
    orbital: OrbitalParams | None = None,
    frames_cfg: GeometricFrameParams | None = None,
    k_checkpoints: Sequence[int] = (0, 5, 10, 20, 30, 50, 70),
) -> OrbitalReshootResult:
    """Полный цикл: скрытая область → потенциальные кадры → орбитальная
    модель → орбитально допустимые кадры → полнота досъёмки.

    Все входные данные детерминированы (совместная модель — по seed,
    орбитальная часть — эпохой и элементами орбит); функция не использует
    глобальное состояние и воспроизводима.
    """
    orbital = orbital or OrbitalParams()
    frames_cfg = frames_cfg or GeometricFrameParams()
    district = joint.district
    district_area = float(district.area)
    reshoot = joint.geometry.reshoot_union
    area_u = float(joint.geometry.area_reshoot_m2)
    visible_union = joint.geometry.visible_union

    # 1–2. Потенциальные геометрические кадры
    frames = build_candidate_frames(district, local, reshoot, frames_cfg)

    # 3. Орбитальная модель plane_sar: группировка, пролёты, окна, планировщик
    elements, sar_frames = _build_elements_frames(joint, frames)
    center_lon, center_lat = local.to_lonlat(
        district.centroid.x, district.centroid.y)
    sensor = orbital.sensor
    sats = build_constellation(orbital.n_planes, orbital.per_plane,
                               orbital.epoch, sensor)
    t_end = np.datetime64(orbital.epoch) + np.timedelta64(int(orbital.horizon_h * 3600), "s")
    passes = constellation_passes(sats, (center_lat, center_lon),
                                  orbital.epoch, t_end, sensor)

    plan_rows: list[dict] = []
    pass_summaries: list[dict] = []
    assignments: dict[str, list[tuple[str, str]]] = {}
    if sar_frames:
        model = CoverageModel(elements, sar_frames)
        cache = PassCache(sar_frames, sensor, (center_lat, center_lon))
        acc = model.new_acc()
        params = PlanParams(budget_s=orbital.budget_s)
        remaining = set(range(len(sar_frames)))
        for p in passes:
            if not remaining:
                break
            g = cache.get(p)
            h = float((p.start - np.datetime64(orbital.epoch)) / np.timedelta64(1, "s")) / 3600.0
            plan = plan_pass(g, model, acc, h, sorted(remaining), orbital.method, params)
            for k, _s in plan.items:
                model.add(acc, k, h)
                remaining.discard(k)
                fid = sar_frames[k].fid
                assignments.setdefault(fid, []).append((p.sat_name, str(p.time_at(_s))))
            plan_rows.extend(plan_to_rows(plan, g))
            pass_summaries.append({
                "pass_index": p.index,
                "sat": p.sat_name,
                "start_utc": str(p.start),
                "n_frames": len(plan.items),
                "gain": plan.gain,
            })

    # 4. Орбитально допустимые кадры
    for cf in frames:
        got = assignments.get(cf.frame_id)
        if got:
            cf.feasible = True
            cf.n_assignments = len(got)
            cf.first_sat, cf.first_start_utc = got[0]

    # 5. Полнота: жадные кривые по потенциальным и по орбитально допустимым кадрам
    u_rel = [cf for cf in frames if cf.area_u_m2 > 0.0]
    cand_u_pot = [cf.geom_u for cf in u_rel]
    cand_d_pot = [cf.geom_d for cf in u_rel]
    feas = [cf for cf in u_rel if cf.feasible]
    cand_u_orb = [cf.geom_u for cf in feas]
    cand_d_orb = [cf.geom_d for cf in feas]
    k_max = max(k_checkpoints) if k_checkpoints else None

    curve_pot = greedy_coverage_curve(cand_u_pot, cand_d_pot, area_u, district_area,
                                      visible_union, k_max)
    curve_orb = greedy_coverage_curve(cand_u_orb, cand_d_orb, area_u, district_area,
                                      visible_union, k_max)
    union_pot: BaseGeometry = GeometryCollection()
    for g in cand_u_pot:
        union_pot = g if union_pot.is_empty else safe_union(union_pot, g)
    union_orb: BaseGeometry = GeometryCollection()
    for g in cand_u_orb:
        union_orb = g if union_orb.is_empty else safe_union(union_orb, g)

    # потолки достижимости — объединение ВСЕХ кадров соответствующего набора
    # (кривые выше ограничены k_max и для этого не подходят)
    u_total = max(area_u, 1e-12)
    reachable_pot = min(max(union_pot.area / u_total, 0.0), 1.0) if not union_pot.is_empty else 0.0
    reachable_orb = min(max(union_orb.area / u_total, 0.0), 1.0) if not union_orb.is_empty else 0.0
    if reachable_orb > reachable_pot + 1e-9:
        raise ValueError(
            "orbital_reshoot: орбитально достижимое покрытие превысило потенциальное — "
            "нарушение инварианта (допустимые кадры — подмножество потенциальных).")

    return OrbitalReshootResult(
        joint=joint,
        frames=frames,
        orbital=orbital,
        frames_cfg=frames_cfg,
        n_passes=len(passes),
        pass_summaries=pass_summaries,
        plan_rows=plan_rows,
        k_checkpoints=tuple(k_checkpoints),
        curve_pot=curve_pot,
        curve_orb=curve_orb,
        reachable_pot=float(reachable_pot),
        reachable_orb=float(reachable_orb),
        area_u_m2=area_u,
        district_area_m2=district_area,
        visible_union=visible_union,
        frame_union_pot=union_pot,
        frame_union_orb=union_orb,
    )
