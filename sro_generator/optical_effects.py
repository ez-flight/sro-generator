"""Оптические помехи ОЭС-съёмки и граница эффективности ОЭС/РСА.

Расширение модуля `repeat_optical` (версия 3.3.0). Помимо сплошной
облачности (существующая площадная модель Bᵢ, не изменена) вводятся четыре
физически осмысленных оптических эффекта, перемножаемых в непрерывное поле
качества наблюдения:

    Q_i(x) = Q_cloud(x) · Q_atm,i(x) · Q_cshadow,i(x) · Q_tshadow(x) · Q_glint(x),

все сомножители ∈ [0, 1]:

- **Q_cloud** — сплошная облачность (существующая бинарная маска Bᵢ:
  внутри поля облачности пропускание ``cloud_transmission`` = 0, вне — 1);
  модель не изменена, эффект лишь включается в произведение;
- **Q_atm = exp(−τ(x))** — тонкая облачность/туман/дым: толща τ(x) —
  сумма гауссовых пятен (n, амплитуды, масштабы — параметры) плюс фон;
  каждая съёмка — новое поле с вероятностью 1 − ρ_atm, с вероятностью
  ρ_atm повторяется поле первой съёмки (собственный параметр устойчивости,
  механика как у облачных масок, но независимый параметр);
- **Q_cshadow** — тени от облаков: тень поля облачности — полигон,
  смещённый против Солнца на d = h·tan(z), где h — высота облака,
  z — зенитное расстояние Солнца; внутри тени пропускание
  ``transmission`` (по умолчанию 0.1), снаружи — 1. Геометрия тени
  строго следует солнечной геометрии (азимут/высота) и существующим
  маскам Bᵢ — не независимая случайная маска;
- **Q_tshadow** — тени синтетического рельефа. Рельеф H(x, y) — сумма
  гауссовых форм (холмы/котловины) плюс общий уклон; генерируется один
  раз на сценарий по seed и сохраняется между повторными съёмками.
  Тени — трассировкой солнечного луча над поверхностью: точка p в тени,
  если ∃ t > 0: H(p + t·s) > H(p) + t·tan(e), где s — горизонтальное
  направление на Солнце, e — высота Солнца. DEM не требуется;
- **Q_glint = 1 − γ·exp(−θ²/(2σ²))** — солнечные блики на воде: θ —
  угол между направлением на КА (от поверхности) и зеркальным отражением
  направления на Солнце относительно горизонтали. Действует только над
  маской воды; без маски воды или без геометрии наблюдения эффект
  отключается с фиксацией причины.

Бинарная пригодность пикселя: A_i(x) = 1 при Q_i(x) ≥ Q_min, иначе 0.
Накопленная видимая область и полнота повторной оптики:

    V_m = T ∩ ⋃_{i=1..m} {x : Q_i(x) ≥ Q_min},   P_опт(m) = S(V_m)/S(T).

Поле Q анализируется отдельно (непрерывные статистики по T), бинарная
маска A — отдельно (доля пригодной площади), как требует постановка.

Реализация — на существующих механизмах: геометрия/координаты/seed
(`geometry`, `target_model`, `repeat_optical`), точные операции GEOS
(`monte_carlo.safe_*`), орбитальный конвейер (`orbital_reshoot`/plane_sar,
не изменён). Пространственные поля Q вычисляются на регулярной сетке
(по умолчанию 100 м); переход к полигонам — изолинией Q = Q_min
(контурная полигонизация), далее все площади и объединения — точными
операциями GEOS без двойного счёта. Отсутствие параметров (Солнце,
маска воды, геометрия наблюдения) отключает только соответствующий
эффект; причина фиксируется в результате.

Допущения (документируются в отчёте OPTICAL-EFFECTS.md):
- азимут Солнца/КА — по часовой стрелке от севера, локальная СК: x — восток,
  y — север;
- тень облака — цилиндрическая проекция поля на землю (поле на высоте h);
- рельеф и его тени статичны в пределах сценария (временная изменчивость
  рельефа не моделируется — он и есть «устойчивый» фактор);
- блик на воде — зеркальное отражение от горизонтальной поверхности,
  полуширина σ задаётся в градусах;
- сплошная облачность полностью непрозрачна (cloud_transmission = 0) —
  как в существующей бинарной модели.

Воспроизводимость: собственные соли SeedSequence для рельефа и атмосферы;
все функции чистые, без глобального состояния.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field, replace

import numpy as np
import shapely
from scipy.ndimage import map_coordinates
from shapely.errors import GEOSException
from shapely import contains_xy
from shapely.affinity import translate as shp_translate
from shapely.geometry import GeometryCollection, Point, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from .geometry import LocalCRS
from .joint_model import JointModelResult, compute_joint_geometry
from .monte_carlo import safe_intersection, safe_union
from .orbital_reshoot import (
    GeometricFrameParams,
    OrbitalParams,
    greedy_coverage_curve,
    run_orbital_reshoot,
)
from .placement import PlacementError
from .repeat_optical import (
    MaskSequence,
    RepeatOpticalParams,
    _CLOUD_SALT,
    _SEQ_SALT,
    _TARGET_SALT,
    _generate_with_retries,
    _rng,
    _THRESHOLDS,
    generate_mask_sequence,
    research_district,
    research_target_params,
    summarize_values,
    threshold_crossing,
)
from .target_model import SpatialModelParams, TargetModelResult, TargetObject, generate_target_objects

__all__ = [
    "SunGeometry",
    "ViewGeometry",
    "TerrainParams",
    "AtmosphereParams",
    "CloudShadowParams",
    "GlintParams",
    "EffectsConfig",
    "Terrain",
    "EffectGrid",
    "ShotQuality",
    "EffectsScenario",
    "generate_terrain",
    "atmosphere_tau_field",
    "cloud_shadow_union",
    "terrain_shadow_mask",
    "glint_quality",
    "mask_to_polygons",
    "build_effects_scenario",
    "scenario_to_joint",
    "run_scenario_effects",
    "render_effects_map",
    "export_effects_geojson",
    "synthetic_water_mask",
]

_TERRAIN_SALT = 20261204   # синтетический рельеф (один раз на сценарий)
_ATM_SALT = 20261205       # поля тонкой облачности/тумана/дыма

_MIN_ELEV_DEG = 1.0        # высоты Солнца ниже — тени вырождены (запрет)
_OVERLAY_GRID_SIZE = 1e-6  # сетка grid-snapping при сбое overlay GEOS (как monte_carlo)


def _safe_difference(a: BaseGeometry, b: BaseGeometry) -> BaseGeometry:
    """a \\ b с фолбэком на grid-snapping при сбое overlay GEOS."""
    try:
        return a.difference(b)
    except GEOSException:
        return shapely.difference(a, b, grid_size=_OVERLAY_GRID_SIZE)


# ---------------------------------------------------------------------------
# Параметры
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SunGeometry:
    """Положение Солнца: азимут (по часовой от севера) и высота над горизонтом."""

    azimuth_deg: float = 135.0
    elevation_deg: float = 35.0

    def __post_init__(self) -> None:
        if not (0.0 <= self.azimuth_deg < 360.0):
            raise ValueError("sun.azimuth_deg: азимут в [0, 360).")
        if not (_MIN_ELEV_DEG <= self.elevation_deg < 90.0):
            raise ValueError(
                f"sun.elevation_deg: высота Солнца в [{_MIN_ELEV_DEG}, 90).")

    @property
    def zenith_deg(self) -> float:
        return 90.0 - self.elevation_deg

    @property
    def horizontal_unit(self) -> tuple[float, float]:
        """Единичный горизонтальный вектор на Солнце (x — восток, y — север)."""
        a = math.radians(self.azimuth_deg)
        return math.sin(a), math.cos(a)


@dataclass(frozen=True)
class ViewGeometry:
    """Геометрия наблюдения: направление от поверхности на КА (для бликов)."""

    azimuth_deg: float = 315.0   # азимут направления на КА
    elevation_deg: float = 55.0  # угол места направления на КА

    def __post_init__(self) -> None:
        if not (0.0 <= self.azimuth_deg < 360.0):
            raise ValueError("view.azimuth_deg: азимут в [0, 360).")
        if not (0.0 < self.elevation_deg < 90.0):
            raise ValueError("view.elevation_deg: угол места в (0, 90).")

    def unit_vector(self) -> np.ndarray:
        a = math.radians(self.azimuth_deg)
        e = math.radians(self.elevation_deg)
        return np.array([math.cos(e) * math.sin(a), math.cos(e) * math.cos(a),
                         math.sin(e)])


@dataclass(frozen=True)
class TerrainParams:
    """Синтетический рельеф: сумма гауссовых форм + общий уклон.

    - ``n_forms`` — число гауссовых форм (холмы и котловины);
    - ``ampl_min_m``/``ampl_max_m`` — диапазон |амплитуды| форм, м;
    - ``negative_fraction`` — доля форм с отрицательной амплитудой (котловины);
    - ``sigma_min_m``/``sigma_max_m`` — диапазон масштабов форм, м;
    - ``slope_deg`` — общий уклон (наклон плоскости), °; 0 — без уклона;
    - ``slope_azimuth_deg`` — азимут направления подъёма уклона;
    - ``transmission`` — пропускание в тени рельефа (0..1);
    - ``max_shadow_m`` — предельная дальность трассировки тени, м
      (None — авто по амплитуде и высоте Солнца).
    """

    n_forms: int = 12
    ampl_min_m: float = 150.0
    ampl_max_m: float = 800.0
    negative_fraction: float = 0.4
    sigma_min_m: float = 1_000.0
    sigma_max_m: float = 4_000.0
    slope_deg: float = 0.0
    slope_azimuth_deg: float = 0.0
    transmission: float = 0.05
    max_shadow_m: float | None = None

    def __post_init__(self) -> None:
        if self.n_forms < 0:
            raise ValueError("terrain.n_forms: неотрицательное число форм.")
        if not (0.0 <= self.ampl_min_m <= self.ampl_max_m):
            raise ValueError("terrain: 0 ≤ ampl_min ≤ ampl_max.")
        if not (0.0 <= self.negative_fraction <= 1.0):
            raise ValueError("terrain.negative_fraction: в [0, 1].")
        if not (0.0 < self.sigma_min_m <= self.sigma_max_m):
            raise ValueError("terrain: 0 < sigma_min ≤ sigma_max.")
        if not (0.0 <= self.slope_deg < 45.0):
            raise ValueError("terrain.slope_deg: в [0, 45).")
        if not (0.0 <= self.transmission <= 1.0):
            raise ValueError("terrain.transmission: в [0, 1].")


@dataclass(frozen=True)
class AtmosphereParams:
    """Тонкая облачность/туман/дым: τ(x) — сумма гауссовых пятен + фон.

    - ``n_blobs`` — число пятен на съёмку;
    - ``tau_min``/``tau_max`` — диапазон амплитуд пятен (оптическая толща);
    - ``sigma_min_m``/``sigma_max_m`` — масштабы пятен;
    - ``tau_background`` — фоновая толща по всему району;
    - ``rho`` — устойчивость поля между съёмками (вероятность повтора поля
      первой съёмки, как у облачных масок, но независимый параметр);
    - ``tau_cap`` — верхний предел τ (защита от вырождения).
    """

    n_blobs: int = 6
    tau_min: float = 0.3
    tau_max: float = 1.5
    sigma_min_m: float = 2_000.0
    sigma_max_m: float = 6_000.0
    tau_background: float = 0.05
    rho: float = 0.0
    tau_cap: float = 3.0

    def __post_init__(self) -> None:
        if self.n_blobs < 0:
            raise ValueError("atmosphere.n_blobs: неотрицательное число.")
        if not (0.0 <= self.tau_min <= self.tau_max):
            raise ValueError("atmosphere: 0 ≤ tau_min ≤ tau_max.")
        if not (0.0 < self.sigma_min_m <= self.sigma_max_m):
            raise ValueError("atmosphere: 0 < sigma_min ≤ sigma_max.")
        if self.tau_background < 0.0 or self.tau_cap <= 0.0:
            raise ValueError("atmosphere: фон ≥ 0, предел > 0.")
        if not (0.0 <= self.rho <= 1.0):
            raise ValueError("atmosphere.rho: в [0, 1].")


@dataclass(frozen=True)
class CloudShadowParams:
    """Тени от облаков: смещение поля против Солнца на d = h·tan(z)."""

    height_m: float = 2_000.0       # высота облачного поля
    height_jitter: float = 0.3      # относительный разброс высоты полей
    transmission: float = 0.1       # пропускание в тени

    def __post_init__(self) -> None:
        if self.height_m <= 0.0:
            raise ValueError("cloud_shadow.height_m: положительная высота.")
        if not (0.0 <= self.height_jitter < 1.0):
            raise ValueError("cloud_shadow.height_jitter: в [0, 1).")
        if not (0.0 <= self.transmission <= 1.0):
            raise ValueError("cloud_shadow.transmission: в [0, 1].")


@dataclass(frozen=True)
class GlintParams:
    """Солнечные блики на воде: Q = 1 − γ·exp(−θ²/(2σ²)) над маской воды."""

    gamma: float = 0.6        # глубина блика (0 — нет эффекта)
    sigma_deg: float = 10.0   # полуширина бликовой области, градусы

    def __post_init__(self) -> None:
        if not (0.0 <= self.gamma <= 1.0):
            raise ValueError("glint.gamma: в [0, 1].")
        if self.sigma_deg <= 0.0:
            raise ValueError("glint.sigma_deg: положительная ширина.")


@dataclass(frozen=True)
class EffectsConfig:
    """Конфигурация оптических эффектов одного сценария.

    Каждый эффект включается отдельно; при выключенном эффекте его множитель
    тождественно 1. Отсутствие необходимых данных (Солнце, маска воды,
    геометрия наблюдения) отключает только зависящий от них эффект с
    фиксацией причины в ``disabled_reasons``.
    """

    q_min: float = 0.5            # порог бинарной пригодности A_i
    grid_m: float = 100.0         # шаг сетки полей качества
    cloud_transmission: float = 0.0  # пропускание сплошной облачности
    with_atmosphere: bool = False
    with_cloud_shadow: bool = False
    with_terrain_shadow: bool = False
    with_glint: bool = False
    atmosphere: AtmosphereParams = field(default_factory=AtmosphereParams)
    cloud_shadow: CloudShadowParams = field(default_factory=CloudShadowParams)
    terrain: TerrainParams = field(default_factory=TerrainParams)
    glint: GlintParams = field(default_factory=GlintParams)
    sun: SunGeometry | None = None
    view: ViewGeometry | None = None
    water: Polygon | None = None  # маска воды (локальные метры); None — нет данных

    def __post_init__(self) -> None:
        if not (0.0 < self.q_min <= 1.0):
            raise ValueError("effects.q_min: порог в (0, 1].")
        if self.grid_m <= 0.0:
            raise ValueError("effects.grid_m: шаг сетки положительный.")
        if not (0.0 <= self.cloud_transmission <= 1.0):
            raise ValueError("effects.cloud_transmission: в [0, 1].")

    @property
    def any_enabled(self) -> bool:
        return (self.with_atmosphere or self.with_cloud_shadow
                or self.with_terrain_shadow or self.with_glint)


# ---------------------------------------------------------------------------
# Сетка и рельеф
# ---------------------------------------------------------------------------

@dataclass
class EffectGrid:
    """Регулярная сетка района для полей качества (локальные метры)."""

    xs: np.ndarray          # (nx,) координаты центров ячеек, x (восток)
    ys: np.ndarray          # (ny,) координаты центров ячеек, y (север)
    cell_m: float

    @classmethod
    def over_district(cls, district: Polygon, cell_m: float) -> "EffectGrid":
        minx, miny, maxx, maxy = district.bounds
        nx = max(4, int(math.ceil((maxx - minx) / cell_m)))
        ny = max(4, int(math.ceil((maxy - miny) / cell_m)))
        xs = minx + (np.arange(nx) + 0.5) * (maxx - minx) / nx
        ys = miny + (np.arange(ny) + 0.5) * (maxy - miny) / ny
        return cls(xs=xs, ys=ys, cell_m=float(cell_m))

    @property
    def shape(self) -> tuple[int, int]:
        return (len(self.ys), len(self.xs))

    @property
    def cell_area_m2(self) -> float:
        return float(self.cell_m * self.cell_m)

    def mesh(self) -> tuple[np.ndarray, np.ndarray]:
        return np.meshgrid(self.xs, self.ys)

    def contains(self, geom: BaseGeometry) -> np.ndarray:
        """Булева маска ячеек, чьи центры попадают в геометрию (GEOS)."""
        X, Y = self.mesh()
        if geom is None or geom.is_empty:
            return np.zeros(self.shape, dtype=bool)
        return contains_xy(geom, X, Y)


@dataclass
class Terrain:
    """Синтетический рельеф сценария: высоты на сетке (генерируется один раз)."""

    grid: EffectGrid
    heights_m: np.ndarray          # (ny, nx)
    forms: list[dict]              # параметры гауссовых форм (для отчётов)
    slope_deg: float
    slope_azimuth_deg: float

    @property
    def h_min(self) -> float:
        return float(self.heights_m.min())

    @property
    def h_max(self) -> float:
        return float(self.heights_m.max())


def generate_terrain(params: TerrainParams, district: Polygon,
                     grid: EffectGrid, rng: np.random.Generator) -> Terrain:
    """Сгенерировать синтетический рельеф: Σ a_j·exp(−((x−x_j)²+(y−y_j)²)/(2σ_j²))
    + общий уклон. Один раз на сценарий (по seed), сохраняется между съёмками."""
    X, Y = grid.mesh()
    minx, miny, maxx, maxy = district.bounds
    H = np.zeros(grid.shape, dtype=float)
    forms: list[dict] = []
    for _ in range(params.n_forms):
        cx = float(rng.uniform(minx, maxx))
        cy = float(rng.uniform(miny, maxy))
        ampl = float(rng.uniform(params.ampl_min_m, params.ampl_max_m))
        if float(rng.random()) < params.negative_fraction:
            ampl = -ampl
        sigma = float(rng.uniform(params.sigma_min_m, params.sigma_max_m))
        H += ampl * np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / (2.0 * sigma ** 2))
        forms.append({"cx": cx, "cy": cy, "ampl_m": ampl, "sigma_m": sigma})
    if params.slope_deg > 0.0:
        a = math.radians(params.slope_azimuth_deg)
        grade = math.tan(math.radians(params.slope_deg))
        H = H + grade * (X * math.sin(a) + Y * math.cos(a))
    return Terrain(grid=grid, heights_m=H, forms=forms,
                   slope_deg=params.slope_deg,
                   slope_azimuth_deg=params.slope_azimuth_deg)


def terrain_shadow_mask(terrain: Terrain, sun: SunGeometry,
                        max_shadow_m: float | None = None) -> np.ndarray:
    """Трассировка солнечного луча над поверхностью: точка p в тени, если
    ∃ t > 0: H(p + t·s) > H(p) + t·tan(e). Возвращает булеву маску сетки."""
    H = terrain.heights_m
    grid = terrain.grid
    sx, sy = sun.horizontal_unit
    tan_e = math.tan(math.radians(sun.elevation_deg))
    h_span = terrain.h_max - terrain.h_min
    reach = max_shadow_m if max_shadow_m else h_span / tan_e
    reach = min(reach, math.hypot(grid.xs[-1] - grid.xs[0], grid.ys[-1] - grid.ys[0]))
    ds = grid.cell_m
    X, Y = grid.mesh()
    shadow = np.zeros(grid.shape, dtype=bool)
    n_steps = max(1, int(math.ceil(reach / ds)))
    rows = np.arange(grid.shape[0], dtype=float)
    cols = np.arange(grid.shape[1], dtype=float)
    for k in range(1, n_steps + 1):
        t = k * ds
        if t * tan_e > h_span + 1e-9:
            break
        # координаты точки p + t·s в индексах сетки
        col = cols[None, :] + (t * sx) / ds
        row = rows[:, None] + (t * sy) / ds
        hs = map_coordinates(H, [np.broadcast_to(row, grid.shape),
                                 np.broadcast_to(col, grid.shape)],
                             order=1, mode="constant", cval=-np.inf)
        shadow |= hs > H + t * tan_e
    return shadow


# ---------------------------------------------------------------------------
# Поля качества отдельных эффектов
# ---------------------------------------------------------------------------

def atmosphere_tau_field(params: AtmosphereParams, grid: EffectGrid,
                         district: Polygon, rng: np.random.Generator) -> np.ndarray:
    """Поле оптической толщи τ(x) одной съёмки: фон + сумма гауссовых пятен."""
    X, Y = grid.mesh()
    minx, miny, maxx, maxy = district.bounds
    tau = np.full(grid.shape, float(params.tau_background))
    for _ in range(params.n_blobs):
        cx = float(rng.uniform(minx, maxx))
        cy = float(rng.uniform(miny, maxy))
        a = float(rng.uniform(params.tau_min, params.tau_max))
        sigma = float(rng.uniform(params.sigma_min_m, params.sigma_max_m))
        tau += a * np.exp(-((X - cx) ** 2 + (Y - cy) ** 2) / (2.0 * sigma ** 2))
    return np.clip(tau, 0.0, params.tau_cap)


def cloud_shadow_union(mask_union: BaseGeometry, params: CloudShadowParams,
                       sun: SunGeometry, rng: np.random.Generator) -> BaseGeometry:
    """Объединение теней облачных полей: каждое поле смещается против Солнца
    на d = h·tan(z) (h — высота поля с разбросом height_jitter)."""
    if mask_union.is_empty:
        return GeometryCollection()
    z = math.radians(sun.zenith_deg)
    sx, sy = sun.horizontal_unit
    parts = [mask_union] if mask_union.geom_type == "Polygon" else [
        g for g in getattr(mask_union, "geoms", []) if g.geom_type == "Polygon"]
    shadows = []
    for p in parts:
        h = params.height_m * (1.0 + float(rng.uniform(-params.height_jitter,
                                                       params.height_jitter)))
        d = h * math.tan(z)
        shadows.append(shp_translate(p, xoff=-sx * d, yoff=-sy * d))
    return unary_union(shadows) if shadows else GeometryCollection()


def glint_quality(params: GlintParams, sun: SunGeometry,
                  view: ViewGeometry) -> tuple[float, float]:
    """Качество над водой: (Q_glint, θ_град). θ — угол между направлением на
    КА и зеркальным отражением направления на Солнце относительно горизонтали."""
    a = math.radians(sun.azimuth_deg)
    e = math.radians(sun.elevation_deg)
    # зеркальное отражение: горизонтальная составляющая против Солнца, z — к КА
    v_spec = np.array([-math.cos(e) * math.sin(a), -math.cos(e) * math.cos(a),
                       math.sin(e)])
    v = view.unit_vector()
    cos_t = float(np.clip(np.dot(v, v_spec), -1.0, 1.0))
    theta = math.degrees(math.acos(cos_t))
    sigma = math.radians(params.sigma_deg)
    q = 1.0 - params.gamma * math.exp(-(math.radians(theta) ** 2) / (2.0 * sigma ** 2))
    return float(min(max(q, 0.0), 1.0)), theta


# ---------------------------------------------------------------------------
# Полигонизация изолинии качества
# ---------------------------------------------------------------------------

def mask_to_polygons(q_field: np.ndarray, q_min: float,
                     grid: EffectGrid) -> BaseGeometry:
    """Полигон области {x : Q(x) ≥ q_min} по изолинии поля (контурная
    полигонизация matplotlib, включая дыры). Пустое поле → пустая геометрия."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    q_max = float(q_field.max())
    if q_max < q_min:
        return Polygon()
    top = max(q_max, q_min) + max(1e-6, 0.01 * (q_max - q_min + 1e-9))
    X, Y = grid.mesh()
    fig = plt.figure()
    try:
        ax = fig.add_subplot()
        cs = ax.contourf(X, Y, q_field, levels=[q_min, top])
        polys = []
        for path in cs.get_paths():
            parts = path.to_polygons()
            if not parts:
                continue
            ext = np.asarray(parts[0])
            if len(ext) < 4:
                continue
            holes = [np.asarray(h) for h in parts[1:] if len(h) >= 4]
            p = Polygon(ext[:, :2], [h[:, :2] for h in holes])
            if not p.is_valid:
                p = p.buffer(0)
            if not p.is_empty and p.area > 0.0:
                polys.append(p)
    finally:
        plt.close(fig)
    if not polys:
        return Polygon()
    return unary_union(polys)


# ---------------------------------------------------------------------------
# Сценарий с эффектами
# ---------------------------------------------------------------------------

@dataclass
class ShotQuality:
    """Поля качества одной оптической съёмки."""

    index: int                       # номер съёмки (1-based)
    layers: dict[str, np.ndarray]    # Q_cloud/Q_atm/Q_cshadow/Q_tshadow/Q_glint
    q_total: np.ndarray              # произведение слоёв
    a_mask: np.ndarray               # A_i = Q_total ≥ q_min
    visible_poly: BaseGeometry       # T ∩ {Q_i ≥ q_min} (GEOS-полигон)
    disabled: dict[str, str]         # эффект → причина отключения
    reused_atmosphere: bool = False
    q_mean_over_t: float = math.nan  # среднее Q по объектам T (анализ Q)
    q_p05_over_t: float = math.nan
    a_frac_over_t: float = math.nan  # доля T с A_i = 1 (анализ A)


@dataclass
class EffectsScenario:
    """Сценарий серии повторных оптических съёмок с оптическими эффектами."""

    district: Polygon
    local: LocalCRS
    targets: TargetModelResult
    target_union: BaseGeometry
    seq: MaskSequence                 # сплошная облачность (существующая модель)
    grid: EffectGrid
    terrain: Terrain | None
    shots: list[ShotQuality]
    v_unions: list[BaseGeometry]      # V_m накопленно, m = 1..M
    u_list: list[BaseGeometry]        # U_m = T \ V_m
    p_opt_m: list[float]              # P_опт(m) = S(V_m)/S(T)
    config: EffectsConfig
    seed: int = 0


def _disabled(cfg: EffectsConfig) -> dict[str, str]:
    """Причины отключения эффектов по отсутствию данных."""
    reasons: dict[str, str] = {}
    if cfg.with_cloud_shadow and cfg.sun is None:
        reasons["cloud_shadow"] = "нет параметров Солнца"
    if cfg.with_terrain_shadow and cfg.sun is None:
        reasons["terrain_shadow"] = "нет параметров Солнца"
    if cfg.with_glint:
        if cfg.water is None:
            reasons["glint"] = "нет маски воды"
        elif cfg.sun is None:
            reasons["glint"] = "нет параметров Солнца"
        elif cfg.view is None:
            reasons["glint"] = "нет геометрии наблюдения (КА)"
    return reasons


def build_effects_scenario(task: dict) -> EffectsScenario:
    """Построить сценарий серии съёмок с эффектами (без орбитальной части).

    task: law, seed, q, rho, m_max, effects (EffectsConfig),
    district_size_m (необязательно). Все слои Q и накопленная полнота
    P_опт(m) детерминированы seed.
    """
    law = task["law"]
    seed = int(task["seed"])
    cfg: EffectsConfig = task["effects"]
    m_max = int(task.get("m_max", 10))
    q_solid = float(task.get("q", 0.4))
    rho_cloud = float(task.get("rho", 0.0))

    district, local = research_district()
    targets, _ = _generate_with_retries(
        lambda retry: generate_target_objects(
            research_target_params(law), district, _rng(seed, retry, _TARGET_SALT)),
        seed)
    target_union = unary_union([o.geometry for o in targets.objects])
    s_t = float(target_union.area)

    seq, _ = _generate_with_retries(
        lambda retry: generate_mask_sequence(
            RepeatOpticalParams(q=q_solid, rho=rho_cloud, n_shots_max=m_max),
            district, _rng(seed, retry, _CLOUD_SALT + _SEQ_SALT)),
        seed)

    grid = EffectGrid.over_district(district, cfg.grid_m)
    t_mask = grid.contains(target_union)
    s_t_cells = float(t_mask.sum()) * grid.cell_area_m2

    terrain: Terrain | None = None
    if cfg.with_terrain_shadow and cfg.sun is not None:
        terrain, _ = _generate_with_retries(
            lambda retry: generate_terrain(
                cfg.terrain, district, grid, _rng(seed, retry, _TERRAIN_SALT)),
            seed)

    disabled = _disabled(cfg)
    atm_base: np.ndarray | None = None
    shots: list[ShotQuality] = []
    v_unions: list[BaseGeometry] = []
    u_list: list[BaseGeometry] = []
    p_opt_m: list[float] = []
    v_acc: BaseGeometry = Polygon()

    for i in range(m_max):
        layers: dict[str, np.ndarray] = {}
        # Q_cloud — существующая бинарная маска сплошной облачности
        cloud_cells = grid.contains(seq.mask_unions[i])
        layers["Q_cloud"] = np.where(cloud_cells, cfg.cloud_transmission, 1.0)

        # Q_atm — тонкая облачность/туман/дым (со своей устойчивостью ρ_atm)
        reused_atm = False
        if cfg.with_atmosphere:
            if atm_base is not None and float(
                    _rng(seed, i, _ATM_SALT).random()) < cfg.atmosphere.rho:
                tau = atm_base
                reused_atm = True
            else:
                tau = atmosphere_tau_field(cfg.atmosphere, grid, district,
                                           _rng(seed, i, _ATM_SALT + 1))
                if atm_base is None:
                    atm_base = tau
            layers["Q_atm"] = np.exp(-tau)

        # Q_cshadow — тени облаков (геометрия от масок Bᵢ и Солнца)
        if cfg.with_cloud_shadow and "cloud_shadow" not in disabled:
            sh_union = cloud_shadow_union(seq.mask_unions[i], cfg.cloud_shadow,
                                          cfg.sun, _rng(seed, i, _ATM_SALT + 2))
            sh_cells = grid.contains(sh_union)
            layers["Q_cshadow"] = np.where(sh_cells, cfg.cloud_shadow.transmission, 1.0)

        # Q_tshadow — тени рельефа (статичны в пределах сценария)
        if terrain is not None and "terrain_shadow" not in disabled:
            sh = terrain_shadow_mask(terrain, cfg.sun, cfg.terrain.max_shadow_m)
            layers["Q_tshadow"] = np.where(sh, cfg.terrain.transmission, 1.0)

        # Q_glint — блики на воде
        if cfg.with_glint and "glint" not in disabled:
            q_glint, _theta = glint_quality(cfg.glint, cfg.sun, cfg.view)
            water_cells = grid.contains(cfg.water)
            layers["Q_glint"] = np.where(water_cells, q_glint, 1.0)

        q_total = np.ones(grid.shape, dtype=float)
        for layer in layers.values():
            q_total = q_total * layer
        a_mask = q_total >= cfg.q_min

        vis = mask_to_polygons(np.where(a_mask, q_total, 0.0), cfg.q_min, grid)
        vis = safe_intersection(vis, target_union)
        v_acc = vis if v_acc.is_empty else safe_union(v_acc, vis)
        u_m = safe_intersection(target_union, _safe_difference(target_union, v_acc))
        v_unions.append(v_acc)
        u_list.append(u_m)
        p_opt_m.append(min(max(float(v_acc.area) / s_t, 0.0), 1.0))

        t_vals = q_total[t_mask]
        shots.append(ShotQuality(
            index=i + 1,
            layers=layers,
            q_total=q_total,
            a_mask=a_mask,
            visible_poly=vis,
            disabled=dict(disabled),
            reused_atmosphere=reused_atm,
            q_mean_over_t=float(t_vals.mean()) if t_vals.size else math.nan,
            q_p05_over_t=float(np.quantile(t_vals, 0.05)) if t_vals.size else math.nan,
            a_frac_over_t=(float(t_mask[a_mask].sum() * grid.cell_area_m2) / s_t_cells
                           if s_t_cells > 0 else math.nan),
        ))

    return EffectsScenario(
        district=district, local=local, targets=targets, target_union=target_union,
        seq=seq, grid=grid, terrain=terrain, shots=shots,
        v_unions=v_unions, u_list=u_list, p_opt_m=p_opt_m, config=cfg,
        seed=seed)


def scenario_to_joint(scn: EffectsScenario, m: int) -> JointModelResult:
    """Совместная модель с остаточной областью U_m как «препятствием».

    Позволяет переиспользовать конвейер `orbital_reshoot`/plane_sar без
    изменений: U_m передаётся как единственный полигон препятствий, тогда
    reshoot_union = T ∩ U_m = U_m, visible_union = T \\ U_m = V_m.
    """
    u_m = scn.u_list[m - 1]
    params = SpatialModelParams(model="uniform", count=1, area_min_m2=1.0,
                                area_max_m2=1.0, allow_overlap=True)

    def _parts(geom):
        if geom.is_empty:
            return []
        if geom.geom_type == "Polygon":
            return [geom]
        out = []
        for g in getattr(geom, "geoms", []):
            out.extend(_parts(g))
        return out

    objs = []
    for j, p in enumerate(_parts(u_m)):
        c = p.centroid
        objs.append(TargetObject(object_id=f"U_RESIDUAL_{j}", geometry=p,
                                 center=Point(c.x, c.y), area_m2=float(p.area),
                                 vertex_count=len(p.exterior.coords) - 1,
                                 rotation_deg=0.0))
    obstacles = (TargetModelResult(params=params, district=scn.district, objects=objs)
                 if objs else None)
    geometry = compute_joint_geometry(
        scn.targets.objects, obstacles.objects if obstacles else [])
    return JointModelResult(district=scn.district, targets=scn.targets,
                            obstacles=obstacles, geometry=geometry,
                            target_seed=0, obstacle_seed=0)


def run_scenario_effects(task: dict) -> dict:
    """Одно испытание: сценарий с оптическими эффектами + стратегии A/B/C.

    task: law, q, rho, seed, rep, m_max, m_checkpoints, k_checkpoints,
    with_orbital, orbital, frames_cfg, effects (EffectsConfig).
    Возвращает плоский dict (CSV/JSON), структура повторяет
    `repeat_optical.run_scenario` + колонки эффектов и анализа Q/A.
    """
    started = time.perf_counter()
    m_max = int(task.get("m_max", 10))
    k_checkpoints = tuple(int(k) for k in task.get("k_checkpoints", (0, 5, 10, 20, 30, 50, 70)))
    m_checkpoints = tuple(int(m) for m in task.get("m_checkpoints", (1, 2, 3, 5, 10)))
    with_orbital = bool(task.get("with_orbital", True))
    cfg: EffectsConfig = task["effects"]

    row: dict = {
        "law": task["law"], "q_target": float(task.get("q", 0.4)),
        "rho": float(task.get("rho", 0.0)), "rep": int(task.get("rep", 0)),
        "seed": int(task["seed"]), "status": "ok",
        "q_min": cfg.q_min, "invariants_ok": True, "invariant_notes": "",
    }
    try:
        scn = build_effects_scenario(task)
    except PlacementError as exc:
        row.update({"status": "placement_error", "error": str(exc)[:300],
                    "duration_s": round(time.perf_counter() - started, 3)})
        return row

    s_t = float(scn.target_union.area)
    p_opt_m = scn.p_opt_m
    row.update({
        "n_targets": len(scn.targets.objects),
        "area_targets_km2": round(s_t / 1e6, 6),
        "effects_enabled": "+".join(
            name for name, on in (("atmosphere", cfg.with_atmosphere),
                                  ("cloud_shadow", cfg.with_cloud_shadow),
                                  ("terrain_shadow", cfg.with_terrain_shadow),
                                  ("glint", cfg.with_glint)) if on) or "none",
        "effects_disabled": "; ".join(f"{k}: {v}" for k, v in scn.shots[0].disabled.items()),
        "q_actual_mean": float(np.mean(scn.seq.q_actual)),
        "jaccard_mean": scn.seq.jaccard_mean,
    })
    for m in m_checkpoints:
        if m <= m_max:
            row[f"p_opt_m{m}"] = p_opt_m[m - 1]
            row[f"area_u_m{m}_km2"] = float(scn.u_list[m - 1].area) / 1e6
            row[f"q_mean_m{m}"] = scn.shots[m - 1].q_mean_over_t
            row[f"a_frac_m{m}"] = scn.shots[m - 1].a_frac_over_t
    row["atmosphere_reused"] = sum(1 for s in scn.shots if s.reused_atmosphere)

    notes: list[str] = []
    if np.any(np.diff(p_opt_m) < -1e-12):
        notes.append("P_опт(m) убывает")
        row["invariants_ok"] = False
    if any(v < -1e-12 or v > 1 + 1e-9 for v in p_opt_m):
        notes.append("P_опт(m) вне [0, 1]")
        row["invariants_ok"] = False
    for s in scn.shots:
        for name, layer in s.layers.items():
            if layer.min() < -1e-12 or layer.max() > 1 + 1e-9:
                notes.append(f"слой {name} вне [0, 1]")
                row["invariants_ok"] = False
        if s.q_total.min() < -1e-12 or s.q_total.max() > 1 + 1e-9:
            notes.append("Q_total вне [0, 1]")
            row["invariants_ok"] = False

    for gamma in _THRESHOLDS:
        m_min = threshold_crossing(list(range(1, m_max + 1)), p_opt_m, gamma)
        row[f"A_m_{int(gamma * 100)}"] = m_min if m_min is not None else "not_reached"

    if with_orbital and s_t > 0.0:
        orbital = task.get("orbital") or OrbitalParams()
        frames_cfg = task.get("frames_cfg") or GeometricFrameParams()
        joint1 = scenario_to_joint(scn, 1)
        o_result = run_orbital_reshoot(joint1, scn.local, orbital, frames_cfg,
                                       k_checkpoints=k_checkpoints)
        row["n_candidate_frames"] = len(o_result.frames)
        row["n_feasible_frames"] = sum(1 for f in o_result.frames if f.feasible)
        row["reachable_pot"] = o_result.reachable_pot
        row["reachable_orb"] = o_result.reachable_orb

        feas = [f for f in o_result.frames if f.feasible and f.area_u_m2 > 0.0]
        s_u1 = float(scn.u_list[0].area)
        k_max = max(k_checkpoints)

        # B — одна ОЭС + РСА по U₁
        p_t_b = [p_opt_m[0] + c["c_u"] * s_u1 / s_t for c in o_result.curve_orb]
        c_u_b = [c["c_u"] for c in o_result.curve_orb]
        while len(p_t_b) <= k_max:
            p_t_b.append(p_t_b[-1])
            c_u_b.append(c_u_b[-1])
        ks = list(range(len(p_t_b)))
        row["B_curve"] = {"k": ks, "c_u": c_u_b, "p_t": p_t_b}
        for kc in k_checkpoints:
            if kc < len(p_t_b):
                row[f"B_p_t_k{kc}"] = p_t_b[kc]
        for gamma in _THRESHOLDS:
            kg = threshold_crossing(ks, p_t_b, gamma)
            row[f"B_k_{int(gamma * 100)}"] = kg if kg is not None else "not_reached"

        if feas and p_t_b:
            _, order = greedy_coverage_curve(
                [f.geom_u for f in feas], [f.geom_d for f in feas],
                s_u1, float(scn.district.area), None, k_max=k_max, return_order=True)
            epoch64 = np.datetime64(orbital.epoch)
            times_h = []
            for idx in order:
                ts = feas[idx].first_start_utc
                times_h.append(float((np.datetime64(ts) - epoch64)
                                     / np.timedelta64(1, "h")) if ts else math.nan)
            for gamma in _THRESHOLDS:
                kg = threshold_crossing(ks, p_t_b, gamma)
                if kg is not None and kg >= 1:
                    kg_eff = min(kg, len(times_h))
                    row[f"B_time_h_{int(gamma * 100)}"] = float(np.nanmax(times_h[:kg_eff]))
                else:
                    row[f"B_time_h_{int(gamma * 100)}"] = "not_reached"

        # C — m повторных ОЭС + РСА по Uₘ
        c_curves: dict[int, dict] = {}
        for m in m_checkpoints:
            if m > m_max:
                continue
            u_m = scn.u_list[m - 1]
            s_u_m = float(u_m.area)
            if s_u_m <= 0.0 or not feas:
                c_u_vals = [0.0] * (k_max + 1)
            else:
                cand_u = [safe_intersection(f.geometry, u_m) for f in feas]
                keep = [i for i, g in enumerate(cand_u) if g.area > 0.0]
                curve = greedy_coverage_curve(
                    [cand_u[i] for i in keep], [feas[i].geom_d for i in keep],
                    s_u_m, float(scn.district.area), None, k_max=k_max)
                c_u_vals = [pt["c_u"] for pt in curve]
                while len(c_u_vals) <= k_max:
                    c_u_vals.append(c_u_vals[-1])
            p_t_m = [min(p_opt_m[m - 1] + c * s_u_m / s_t, 1.0) for c in c_u_vals]
            c_curves[m] = {"k": list(range(k_max + 1)), "c_u": c_u_vals, "p_t": p_t_m}
            for kc in k_checkpoints:
                row[f"C{m}_p_t_k{kc}"] = p_t_m[kc]
            for gamma in _THRESHOLDS:
                kg = threshold_crossing(list(range(k_max + 1)), p_t_m, gamma)
                row[f"C{m}_k_{int(gamma * 100)}"] = kg if kg is not None else "not_reached"
        row["C_curves"] = c_curves

        arr_b = np.asarray(p_t_b)
        if np.any(np.diff(arr_b) < -1e-12) or np.any(arr_b > 1 + 1e-9):
            notes.append("B: P_итог(k) убывает или > 1")
            row["invariants_ok"] = False
        for m, cc in c_curves.items():
            arr_c = np.asarray(cc["p_t"])
            if np.any(np.diff(arr_c) < -1e-12) or np.any(arr_c > 1 + 1e-9):
                notes.append(f"C(m={m}): P_итог(k) убывает или > 1")
                row["invariants_ok"] = False

    row["invariant_notes"] = "; ".join(notes)
    row["duration_s"] = round(time.perf_counter() - started, 3)
    return row


# ---------------------------------------------------------------------------
# Визуализация и синтетическая вода (для стенда/UI; внешние геоданные не нужны)
# ---------------------------------------------------------------------------

def synthetic_water_mask(district: Polygon, rng: np.random.Generator,
                         n_lakes: int = 2, radius_m: tuple[float, float] = (1_500.0, 4_000.0)
                         ) -> Polygon | None:
    """Синтетическая маска воды: n_lakes выпуклых «озёр» внутри района.

    Используется в экспериментах, когда реальная маска воды не задана
    (внешние геоданные не требуются); документируется как допущение стенда.
    """
    from shapely.affinity import scale as shp_scale

    minx, miny, maxx, maxy = district.bounds
    lakes = []
    for _ in range(n_lakes):
        cx = float(rng.uniform(minx + 0.15 * (maxx - minx), maxx - 0.15 * (maxx - minx)))
        cy = float(rng.uniform(miny + 0.15 * (maxy - miny), maxy - 0.15 * (maxy - miny)))
        r = float(rng.uniform(*radius_m))
        angles = np.linspace(0.0, 2.0 * math.pi, 12, endpoint=False)
        radii = r * rng.uniform(0.7, 1.3, size=12)
        pts = [(cx + rr * math.cos(a), cy + rr * math.sin(a))
               for rr, a in zip(radii, angles)]
        p = Polygon(pts)
        if p.is_valid and not p.is_empty:
            lakes.append(p)
    if not lakes:
        return None
    u = unary_union(lakes)
    if u.geom_type != "Polygon":
        u = max((g for g in u.geoms if g.geom_type == "Polygon"), key=lambda g: g.area)
    return safe_intersection(u, district)


def export_effects_geojson(scn: EffectsScenario, path, n_shots: int = 3,
                           terrain_step: int = 10) -> dict:
    """GeoJSON-слои сценария эффектов (WGS 84, RFC 7946).

    Слои (одна FeatureCollection с полем ``role``): облачные маски Bᵢ,
    полигоны теней облаков и рельефа (съёмка 1), маска воды, видимая
    область V_m и остаток U_m, высоты рельефа (прореженная сетка точек,
    каждая ``terrain_step``-я ячейка). Возвращает сводку {role: count}.
    """
    from shapely.geometry import mapping

    def feat(geom, props):
        return {"type": "Feature",
                "geometry": mapping(scn.local.polygon_to_lonlat(geom))
                if geom.geom_type in ("Polygon", "MultiPolygon") else mapping(geom),
                "properties": props}

    def parts(geom):
        if geom.is_empty:
            return []
        if geom.geom_type == "Polygon":
            return [geom]
        out = []
        for g in getattr(geom, "geoms", []):
            out.extend(parts(g))
        return out

    cfg = scn.config
    feats: list[dict] = []
    counts: dict[str, int] = {}

    def add(role, geom, props):
        feats.append(feat(geom, {"role": role, **props}))
        counts[role] = counts.get(role, 0) + 1

    n = min(n_shots, len(scn.shots))
    for i in range(n):
        for o in scn.seq.masks[i].objects:
            add("cloud_mask", o.geometry, {"shot": i + 1})
    if cfg.with_cloud_shadow and cfg.sun is not None:
        sh = cloud_shadow_union(scn.seq.mask_unions[0], cfg.cloud_shadow,
                                cfg.sun, _rng(scn.seed, 0, _ATM_SALT + 2))
        for p in parts(sh):
            add("cloud_shadow", p, {"shot": 1})
    if cfg.with_glint and cfg.water is not None:
        add("water", cfg.water, {})
    if scn.terrain is not None:
        for p in parts(scn.shots[0].visible_poly):
            add("visible_v1", p, {"shot": 1})
        for p in parts(scn.u_list[0]):
            add("residual_u1", p, {"shot": 1})
        g = scn.grid
        for iy in range(0, len(g.ys), terrain_step):
            for ix in range(0, len(g.xs), terrain_step):
                lon, lat = scn.local.to_lonlat(float(g.xs[ix]), float(g.ys[iy]))
                feats.append({"type": "Feature",
                              "geometry": {"type": "Point",
                                           "coordinates": [lon, lat]},
                              "properties": {"role": "terrain_height",
                                             "h_m": round(float(
                                                 scn.terrain.heights_m[iy, ix]), 2)}})
        counts["terrain_height"] = sum(
            1 for f in feats if f["properties"]["role"] == "terrain_height")
        if "Q_tshadow" in scn.shots[0].layers:
            sh_mask = scn.grid.contains(scn.target_union) & (
                scn.shots[0].layers["Q_tshadow"] < 1.0)
            sh_geom = mask_to_polygons(
                np.where(sh_mask, 1.0, 0.0), 0.5, scn.grid)
            for p in parts(sh_geom):
                add("terrain_shadow", p, {"shot": 1})
    else:
        for p in parts(scn.shots[0].visible_poly):
            add("visible_v1", p, {"shot": 1})
        for p in parts(scn.u_list[0]):
            add("residual_u1", p, {"shot": 1})

    fc = {"type": "FeatureCollection", "features": feats}
    from pathlib import Path as _Path
    _Path(path).write_text(json.dumps(fc, ensure_ascii=False), encoding="utf-8")
    return counts


def render_effects_map(scn: EffectsScenario, path, shot_index: int = 1):
    """Карта эффектов сценария: Q-слои съёмки, рельеф с тенями, вода/блики.

    Возвращает путь к PNG. Иллюстративная визуализация (не для статистики).
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    i = shot_index - 1
    shot = scn.shots[i]
    X, Y = scn.grid.mesh()
    names = {"Q_cloud": "сплошная облачность", "Q_atm": "тонкая обл./туман/дым",
             "Q_cshadow": "тени облаков", "Q_tshadow": "тени рельефа",
             "Q_glint": "блики на воде"}
    layers = list(shot.layers.items())
    n_panels = 2 + len(layers)
    ncols = 3
    nrows = int(math.ceil(n_panels / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 4.6 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])

    ax = axes[0]
    im = ax.imshow(shot.q_total, origin="lower", extent=[scn.grid.xs[0], scn.grid.xs[-1],
                                                         scn.grid.ys[0], scn.grid.ys[-1]],
                   vmin=0.0, vmax=1.0, cmap="viridis")
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax.set_title(f"Q_total, съёмка {shot.index}")

    ax = axes[1]
    if scn.terrain is not None:
        im = ax.imshow(scn.terrain.heights_m, origin="lower",
                       extent=[scn.grid.xs[0], scn.grid.xs[-1],
                               scn.grid.ys[0], scn.grid.ys[-1]], cmap="terrain")
        fig.colorbar(im, ax=ax, fraction=0.046)
        ax.set_title("Синтетический рельеф H(x, y), м")
    else:
        ax.set_title("Рельеф отключён")

    for ax, (name, layer) in zip(axes[2:], layers):
        im = ax.imshow(layer, origin="lower", extent=[scn.grid.xs[0], scn.grid.xs[-1],
                                                      scn.grid.ys[0], scn.grid.ys[-1]],
                       vmin=0.0, vmax=1.0, cmap="cividis")
        fig.colorbar(im, ax=ax, fraction=0.046)
        ax.set_title(names.get(name, name), fontsize=10)
    for ax in axes[n_panels:]:
        ax.axis("off")
    dis = "; ".join(f"{k}: {v}" for k, v in shot.disabled.items())
    fig.suptitle(f"Оптические эффекты (съёмка {shot.index}; Q_min = {scn.config.q_min:g})"
                 + (f"\nОтключено: {dis}" if dis else ""), fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path
