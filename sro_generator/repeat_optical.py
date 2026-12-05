"""Сравнение стратегий досъёмки: повторная оптическая съёмка (ОЭС) против
комбинированной системы ОЭС + РСА при временно изменчивой облачности.

Постановка. Каждая оптическая съёмка формирует облачную маску Bᵢ (площадные
поля облачности — те же генераторы, что в совместной модели района ДЗЗ,
`joint_model`). После m повторных съёмок остаточная скрытая область

    Uₘ = T ∩ B₁ ∩ B₂ ∩ … ∩ Bₘ,

полнота оптической информации  P_опт(m) = 1 − S(Uₘ)/S(T).
P_опт(m) не убывает по m по построению (Uₘ₊₁ ⊆ Uₘ).

Временная изменчивость облачности (параметр корреляции ρ ∈ [0, 1]):
каждая съёмка i ≥ 2 с вероятностью ρ **повторяет устойчивое облачное поле**
(та же реализация полей, что и в первой съёмке), с вероятностью 1 − ρ —
новое независимое поле с той же фактической облачностью q. Маргинальная
облачность каждой маски сохраняется (калибровка числа полей, допуск
``cloud_tol``), а корреляция реализуется именно повторным использованием
полей, а не независимой генерацией «похожих» масок:

- ρ = 0   — независимые облачные поля (все съёмки независимы);
- 0<ρ<1   — частично коррелированные поля;
- ρ = 1   — устойчивые поля (все маски идентичны, повторная оптика бесполезна).

Фактическая доля облачности каждой маски и попарное перекрытие масок
(индекс Жаккара последовательных съёмок) измеряются геометрически и
возвращаются в ``MaskSequence`` — временная корреляция контролируется,
а не предполагается.

Стратегии (сравнение парное — на одних сценариях и seed):
- **A — только ОЭС**: P_опт(m) для m повторных съёмок;
- **B — ОЭС + РСА**: одна оптическая съёмка, затем РСА-досъёмка U₁
  (полный конвейер `orbital_reshoot.run_orbital_reshoot`: потенциальные
  геометрические кадры + орбитально допустимые кадры планировщика plane_sar);
- **C — комбинированная**: m повторных оптических съёмок, затем РСА для
  остаточной области Uₘ среди орбитально допустимых кадров (допустимость
  определяется планировщиком plane_sar один раз на сценарий по полной
  области U₁ — надмножестве всех Uₘ; это задокументированное допущение
  статистического стенда).

Для остаточной области Uₘ и объединения кадров Fₖ (точные объединения GEOS,
без двойного счёта перекрытий):

    C_Uₘ(k)     = S(Uₘ ∩ Fₖ) / S(Uₘ),
    P_итог(m,k) = 1 − S(Uₘ \\ Fₖ)/S(T) = P_опт(m) + C_Uₘ(k)·S(Uₘ)/S(T).

Статистика — классическая школа испытаний: M*(n), D̃(n) (n−1), σ̃(n),
ε(β,n) = t(β,n−1)·σ̃/√n, ДИ Стьюдента (функции `monte_carlo.classical_series`,
`summarize_values` ниже).

Воспроизводимость: все потоки — SeedSequence([seed, retry, соль]); соли
объектов и облачности совпадают с `joint_model`, соль последовательности
масок собственная. Чистые функции, без глобального состояния.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, replace

import numpy as np
from shapely.geometry import Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from .geometry import LocalCRS, build_district_polygon
from .joint_model import JointModelResult, compute_joint_geometry
from .monte_carlo import safe_intersection, safe_union, t_crit
from .orbital_reshoot import (
    GeometricFrameParams,
    OrbitalParams,
    greedy_coverage_curve,
    run_orbital_reshoot,
)
from .placement import PlacementError
from .target_model import SpatialModelParams, TargetModelResult, generate_target_objects

__all__ = [
    "MODE_INDEPENDENT",
    "MODE_CORRELATED",
    "MODE_PERSISTENT",
    "TEMPORAL_MODES",
    "mode_for_rho",
    "RepeatOpticalParams",
    "MaskSequence",
    "research_district",
    "research_target_params",
    "generate_mask_sequence",
    "residual_unions",
    "optical_completeness",
    "summarize_values",
    "run_scenario",
    "threshold_crossing",
    "render_mask_evolution",
]

MODE_INDEPENDENT = "independent"   # ρ = 0: независимые облачные поля
MODE_CORRELATED = "correlated"     # 0 < ρ < 1: частично коррелированные
MODE_PERSISTENT = "persistent"     # ρ = 1: устойчивые поля
TEMPORAL_MODES = (MODE_INDEPENDENT, MODE_CORRELATED, MODE_PERSISTENT)

_TARGET_SALT = 20261126   # как в joint_model — реализации объектов T
_CLOUD_SALT = 20261201    # как в joint_model — облачные поля
_SEQ_SALT = 20261203      # выбор «повторить устойчивое поле / новое поле»
_ALGO_SALT = 97           # алгоритм отбора (как в monte_carlo)

_CLOUD_AREA_MIN_M2 = 20e6   # поля облаков 20–60 км² (протокол главы 2)
_CLOUD_AREA_MAX_M2 = 60e6

_THRESHOLDS = (0.90, 0.95)


def mode_for_rho(rho: float) -> str:
    """Режим временной изменчивости по параметру корреляции ρ."""
    if rho <= 0.0:
        return MODE_INDEPENDENT
    if rho >= 1.0:
        return MODE_PERSISTENT
    return MODE_CORRELATED


@dataclass(frozen=True)
class RepeatOpticalParams:
    """Параметры серии повторных оптических съёмок.

    - ``q`` — целевая доля облачности каждой маски (калибруется по площади);
    - ``rho`` — временная корреляция облачности ρ ∈ [0, 1] (вероятность того,
      что съёмка i ≥ 2 повторяет устойчивое облачное поле первой съёмки);
    - ``n_shots_max`` — максимальное число повторных съёмок;
    - ``m_checkpoints`` — контрольные числа съёмок для стратегии C;
    - ``cloud_tol`` — допуск калибровки фактической облачности (абс.).
    """

    q: float = 0.4
    rho: float = 0.0
    n_shots_max: int = 10
    m_checkpoints: tuple[int, ...] | None = None
    cloud_tol: float = 0.03

    def __post_init__(self) -> None:
        if not (0.0 < self.q < 1.0):
            raise ValueError("repeat_optical.q: облачность должна быть в (0, 1).")
        if not (0.0 <= self.rho <= 1.0):
            raise ValueError("repeat_optical.rho: корреляция должна быть в [0, 1].")
        if self.n_shots_max < 1:
            raise ValueError("repeat_optical.n_shots_max: не меньше 1.")
        if self.m_checkpoints is None:
            base = (1, 2, 3, 5, 10)
            object.__setattr__(self, "m_checkpoints",
                               tuple(m for m in base if m <= self.n_shots_max)
                               or (self.n_shots_max,))
        bad = [m for m in self.m_checkpoints if not (1 <= m <= self.n_shots_max)]
        if bad:
            raise ValueError(
                f"repeat_optical.m_checkpoints: контрольные точки {bad} вне 1..{self.n_shots_max}.")
        if self.cloud_tol <= 0.0:
            raise ValueError("repeat_optical.cloud_tol: допуск должен быть положительным.")

    @property
    def mode(self) -> str:
        return mode_for_rho(self.rho)


@dataclass
class MaskSequence:
    """Последовательность облачных масок B₁…Bₘ с измеренными характеристиками."""

    masks: list[TargetModelResult]       # маски по съёмкам (каждая откалибрована на q)
    mask_unions: list[BaseGeometry]      # объединения полей каждой маски
    reused: list[bool]                   # съёмка i повторила устойчивое поле (i ≥ 2)
    q_actual: list[float]                # фактическая облачность каждой маски
    jaccard_consecutive: list[float]     # Жаккар(Bᵢ, Bᵢ₊₁) — перекрытие масок
    rho: float
    mode: str

    @property
    def n_shots(self) -> int:
        return len(self.masks)

    @property
    def n_reused(self) -> int:
        return int(sum(self.reused))

    @property
    def jaccard_mean(self) -> float:
        return float(np.mean(self.jaccard_consecutive)) if self.jaccard_consecutive else math.nan


def research_district() -> tuple[Polygon, LocalCRS]:
    """Исследовательский район 25×25 км (как в прежних стендах проекта)."""
    local = LocalCRS(55.0, 60.0)
    return build_district_polygon(local, 25_000.0, 25_000.0, 0.0), local


def research_target_params(law: str, sinuosity: float | None = None) -> SpatialModelParams:
    """Параметры закона объектов T — исследовательский масштаб 2.1.0/2.7.0
    (идентичен протоколу серий A–E главы 2)."""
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


def _rng(seed: int, retry: int, salt: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([int(seed), int(retry), int(salt)]))


def _generate_with_retries(make, seed: int, max_retries: int = 100):
    """Детерминированная перегенерация при PlacementError (retry = 0,1,2,…).

    Возвращает (результат, число_повторов); потоки — SeedSequence([seed,
    retry, соль]), поэтому воспроизводимость по seed сохраняется (как в
    стендах главы 2)."""
    for retry in range(max_retries):
        try:
            return make(retry), retry
        except PlacementError:
            continue
    raise PlacementError(
        f"repeat_optical: не удалось построить реализацию за {max_retries} повторов "
        f"(стартовое число {seed}).")


def _cloud_params(count: int) -> SpatialModelParams:
    """Поля облачности: равномерные сливающиеся полигоны 20–60 км²."""
    return SpatialModelParams(
        model="uniform",
        count=int(count),
        vertices_min=6,
        vertices_max=10,
        area_min_m2=_CLOUD_AREA_MIN_M2,
        area_max_m2=_CLOUD_AREA_MAX_M2,
        irregularity=0.5,
        max_aspect_ratio=2.0,
        boundary_margin_m=0.0,
        min_distance_m=0.0,
        allow_overlap=True,
    )


def calibrate_cloud_fields(
    q_target: float,
    district: Polygon,
    rng: np.random.Generator,
    tol: float = 0.03,
    max_adjust: int = 12,
) -> tuple[TargetModelResult, float]:
    """Одна облачная маска с фактической долей q ≈ q_target.

    Число полей калибруется итеративно: старт — формула покрытия Пуассона
    n₀ = ⌈−ln(1−q)·S/Ā⌉, далее n ← n·ln(1−q)/ln(1−q̂) по измеренному q̂.
    Возвращает (TargetModelResult, q_факт); при несходимости — PlacementError.
    """
    s_d = float(district.area)
    mean_area = 0.5 * (_CLOUD_AREA_MIN_M2 + _CLOUD_AREA_MAX_M2)
    n = max(1, math.ceil(-math.log(1.0 - q_target) * s_d / mean_area))
    best: tuple[TargetModelResult, float] | None = None
    for _ in range(max_adjust):
        obstacles = generate_target_objects(_cloud_params(n), district, rng)
        union = unary_union([o.geometry for o in obstacles.objects])
        q_meas = float(safe_intersection(union, district).area) / s_d
        if best is None or abs(q_meas - q_target) < abs(best[1] - q_target):
            best = (obstacles, q_meas)
        if abs(q_meas - q_target) <= tol:
            return obstacles, q_meas
        ratio = math.log(1.0 - q_target) / math.log(max(1.0 - q_meas, 1e-9))
        n = max(1, int(round(n * min(max(ratio, 0.25), 4.0))))
    obstacles, q_meas = best
    if abs(q_meas - q_target) <= max(tol, 0.05):
        return obstacles, q_meas
    raise PlacementError(
        f"repeat_optical: калибровка облачности не сошлась: q̂={q_meas:.3f} при q={q_target}.")


def generate_mask_sequence(
    params: RepeatOpticalParams,
    district: Polygon,
    rng: np.random.Generator,
    n_shots: int | None = None,
) -> MaskSequence:
    """Последовательность облачных масок B₁…Bₘ с временной корреляцией ρ.

    Маска B₁ — устойчивое поле (откалибровано на q). Каждая следующая съёмка
    с вероятностью ρ повторяет то же поле (маска идентична B₁), с вероятностью
    1 − ρ — новое независимое откалиброванное поле. Фактические облачности и
    попарные перекрытия (Жаккар) измеряются геометрически.
    """
    n_shots = params.n_shots_max if n_shots is None else int(n_shots)
    if n_shots < 1:
        raise ValueError("generate_mask_sequence: нужна хотя бы одна съёмка.")
    s_d = float(district.area)

    base, q_base = calibrate_cloud_fields(params.q, district, rng, tol=params.cloud_tol)
    masks = [base]
    unions = [unary_union([o.geometry for o in base.objects])]
    q_actual = [q_base]
    reused = [False]
    jaccard: list[float] = []

    for _i in range(2, n_shots + 1):
        if params.rho > 0.0 and float(rng.random()) < params.rho:
            masks.append(base)
            unions.append(unions[0])
            q_actual.append(q_base)
            reused.append(True)
        else:
            fresh, q_fresh = calibrate_cloud_fields(
                params.q, district, rng, tol=params.cloud_tol)
            masks.append(fresh)
            unions.append(unary_union([o.geometry for o in fresh.objects]))
            q_actual.append(q_fresh)
            reused.append(False)
        inter = float(safe_intersection(unions[-2], unions[-1]).area)
        union_area = float(safe_union(unions[-2], unions[-1]).area)
        jaccard.append(inter / union_area if union_area > 0.0 else math.nan)

    return MaskSequence(
        masks=masks,
        mask_unions=unions,
        reused=reused,
        q_actual=q_actual,
        jaccard_consecutive=jaccard,
        rho=float(params.rho),
        mode=params.mode,
    )


def residual_unions(
    target_union: BaseGeometry,
    mask_unions: list[BaseGeometry],
) -> list[BaseGeometry]:
    """Остаточные скрытые области Uₘ = T ∩ B₁ ∩ … ∩ Bₘ, m = 1…M."""
    out: list[BaseGeometry] = []
    acc: BaseGeometry | None = None
    for mu in mask_unions:
        acc = mu if acc is None else safe_intersection(acc, mu)
        out.append(safe_intersection(target_union, acc))
    return out


def optical_completeness(
    target_union: BaseGeometry,
    mask_unions: list[BaseGeometry],
) -> list[float]:
    """Полнота оптической информации P_опт(m) = 1 − S(Uₘ)/S(T), m = 1…M."""
    s_t = float(target_union.area)
    if s_t <= 0.0:
        raise ValueError("optical_completeness: площадь объектов должна быть положительной.")
    return [1.0 - float(u.area) / s_t for u in residual_unions(target_union, mask_unions)]


def summarize_values(values, beta: float = 0.95) -> dict:
    """Классическая сводка: n, M*, D̃ (n−1), σ̃, ε(β,n), ДИ, квантили, асимметрия."""
    arr = np.asarray(
        [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))],
        dtype=float)
    n = int(arr.size)
    if n < 2:
        return {"n": n, "m_star": math.nan, "d_tilde": math.nan, "sigma_tilde": math.nan,
                "epsilon": math.nan, "ci_low": math.nan, "ci_high": math.nan,
                "min": math.nan, "max": math.nan, "q05": math.nan, "q50": math.nan,
                "q95": math.nan}
    m = float(arr.mean())
    d = float(((arr - m) ** 2).sum() / (n - 1))
    s = math.sqrt(d)
    eps = t_crit(beta, n - 1) * s / math.sqrt(n)
    return {"n": n, "m_star": m, "d_tilde": d, "sigma_tilde": s, "epsilon": eps,
            "ci_low": m - eps, "ci_high": m + eps,
            "min": float(arr.min()), "max": float(arr.max()),
            "q05": float(np.quantile(arr, 0.05)), "q50": float(np.quantile(arr, 0.50)),
            "q95": float(np.quantile(arr, 0.95))}


def threshold_crossing(curve_ks: list[int], curve_vals: list[float], gamma: float) -> int | None:
    """Первое k (или m) с значением ≥ γ; None — порог не достигнут."""
    for k, v in zip(curve_ks, curve_vals):
        if v is not None and not math.isnan(v) and v >= gamma:
            return int(k)
    return None


# ---------------------------------------------------------------------------
# Одно независимое испытание: сценарий + три стратегии (парное сравнение)
# ---------------------------------------------------------------------------

def run_scenario(task: dict) -> dict:
    """Одно испытание: объекты T, последовательность масок, стратегии A/B/C.

    task: law, q, rho, seed, rep, m_max, m_checkpoints, k_checkpoints,
    with_orbital (bool), orbital (OrbitalParams | None), frames_cfg
    (GeometricFrameParams | None), district_size_m (необязательно).
    Возвращает dict с метриками и кривыми (plain-данные, пригодные для CSV/JSON).
    """
    started = time.perf_counter()
    law = task["law"]
    seed = int(task["seed"])
    params = RepeatOpticalParams(
        q=float(task["q"]), rho=float(task["rho"]),
        n_shots_max=int(task.get("m_max", 10)),
        m_checkpoints=tuple(task.get("m_checkpoints", (1, 2, 3, 5, 10))))
    m_max = params.n_shots_max
    k_checkpoints = tuple(int(k) for k in task.get("k_checkpoints", (0, 5, 10, 20, 30, 50, 70)))
    with_orbital = bool(task.get("with_orbital", True))

    row: dict = {
        "law": law, "q_target": params.q, "rho": params.rho, "mode": params.mode,
        "rep": int(task.get("rep", 0)), "seed": seed, "status": "ok",
        "invariants_ok": True, "invariant_notes": "",
    }
    district, local = research_district()
    s_d = float(district.area)

    try:
        targets, t_retries = _generate_with_retries(
            lambda retry: generate_target_objects(
                research_target_params(law), district, _rng(seed, retry, _TARGET_SALT)),
            seed)
    except PlacementError as exc:
        row.update({"status": "placement_error", "error": str(exc)[:300],
                    "duration_s": round(time.perf_counter() - started, 3)})
        return row

    target_union = unary_union([o.geometry for o in targets.objects])
    s_t = float(target_union.area)

    try:
        seq, s_retries = _generate_with_retries(
            lambda retry: generate_mask_sequence(
                params, district, _rng(seed, retry, _CLOUD_SALT + _SEQ_SALT)),
            seed)
    except PlacementError as exc:
        row.update({"status": "placement_error", "error": str(exc)[:300],
                    "duration_s": round(time.perf_counter() - started, 3)})
        return row
    row["target_retries"] = t_retries
    row["mask_retries"] = s_retries
    row.update({
        "n_targets": len(targets.objects),
        "area_targets_km2": round(s_t / 1e6, 6),
        "q_actual_mean": float(np.mean(seq.q_actual)),
        "q_actual_max_dev": float(max(abs(q - params.q) for q in seq.q_actual)),
        "n_masks_reused": seq.n_reused,
        "jaccard_mean": seq.jaccard_mean,
    })

    u_list = residual_unions(target_union, seq.mask_unions)
    p_opt_m = [1.0 - float(u.area) / s_t for u in u_list]
    p_hid_m = [1.0 - v for v in p_opt_m]
    for m in params.m_checkpoints:
        row[f"p_opt_m{m}"] = p_opt_m[m - 1]
        row[f"area_u_m{m}_km2"] = float(u_list[m - 1].area) / 1e6

    notes: list[str] = []
    diffs = np.diff(p_opt_m)
    if np.any(diffs < -1e-12):
        notes.append("P_опт(m) убывает")
        row["invariants_ok"] = False
    if abs(p_opt_m[0] + p_hid_m[0] - 1.0) > 1e-9:
        notes.append("P_опт(1)+P_скр(1) != 1")
        row["invariants_ok"] = False
    if row["q_actual_max_dev"] > max(params.cloud_tol, 0.05) + 1e-12:
        notes.append(f"q факт отклоняется на {row['q_actual_max_dev']:.3f}")
    if params.rho >= 1.0 and seq.n_reused != m_max - 1:
        notes.append("ρ=1, но не все маски повторяют устойчивое поле")
        row["invariants_ok"] = False

    # Стратегия A — только ОЭС: минимальное m для порогов
    for gamma in _THRESHOLDS:
        m_min = threshold_crossing(list(range(1, m_max + 1)), p_opt_m, gamma)
        row[f"A_m_{int(gamma * 100)}"] = m_min if m_min is not None else "not_reached"

    if with_orbital and s_t > 0.0:
        # Совместная модель первой съёмки (U₁) — вход конвейера plane_sar
        joint1 = JointModelResult(
            district=district,
            targets=targets,
            obstacles=seq.masks[0],
            geometry=compute_joint_geometry(targets.objects, seq.masks[0].objects),
            target_seed=seed,
            obstacle_seed=seed,
        )
        orbital = task.get("orbital") or OrbitalParams()
        frames_cfg = task.get("frames_cfg") or GeometricFrameParams()
        o_result = run_orbital_reshoot(
            joint1, local, orbital, frames_cfg,
            k_checkpoints=k_checkpoints)
        row["n_candidate_frames"] = len(o_result.frames)
        row["n_feasible_frames"] = sum(1 for f in o_result.frames if f.feasible)
        row["reachable_pot"] = o_result.reachable_pot
        row["reachable_orb"] = o_result.reachable_orb

        feas = [f for f in o_result.frames if f.feasible and f.area_u_m2 > 0.0]
        s_u1 = float(u_list[0].area)
        k_max = max(k_checkpoints)

        # Стратегия B — ОЭС(1) + РСА: орбитально достижимая кривая по U₁
        p_t_b = [p_opt_m[0] + c["c_u"] * s_u1 / s_t for c in o_result.curve_orb]
        c_u_b = [c["c_u"] for c in o_result.curve_orb]
        p_t_b_pot = [p_opt_m[0] + c["c_u"] * s_u1 / s_t for c in o_result.curve_pot]
        # если орбитально допустимых кадров меньше k_max, кривая далее плоская
        # (больше кадров нет) — дополняем последним значением для сравнения при равном k
        while len(p_t_b) <= k_max:
            p_t_b.append(p_t_b[-1])
            c_u_b.append(c_u_b[-1])
            p_t_b_pot.append(p_t_b_pot[-1] if p_t_b_pot else p_t_b[-1])
        ks = list(range(len(p_t_b)))
        row["B_curve"] = {"k": ks, "c_u": c_u_b, "p_t": p_t_b, "p_t_pot": p_t_b_pot}
        for kc in k_checkpoints:
            if kc < len(p_t_b):
                row[f"B_p_t_k{kc}"] = p_t_b[kc]
                row[f"B_c_u_k{kc}"] = c_u_b[kc]
        for gamma in _THRESHOLDS:
            kg = threshold_crossing(ks, p_t_b, gamma)
            row[f"B_k_{int(gamma * 100)}"] = kg if kg is not None else "not_reached"

        # Время достижения порога по реальному расписанию plane_sar
        if feas and p_t_b:
            _, order = greedy_coverage_curve(
                [f.geom_u for f in feas], [f.geom_d for f in feas],
                s_u1, s_d, None, k_max=k_max, return_order=True)
            epoch64 = np.datetime64(orbital.epoch)
            times_h = []
            for idx in order:
                ts = feas[idx].first_start_utc
                times_h.append(float((np.datetime64(ts) - epoch64)
                                     / np.timedelta64(1, "h")) if ts else math.nan)
            for gamma in _THRESHOLDS:
                kg = threshold_crossing(ks, p_t_b, gamma)
                if kg is not None and kg >= 1:
                    # кривая плоская после последнего допустимого кадра
                    kg_eff = min(kg, len(times_h))
                    row[f"B_time_h_{int(gamma * 100)}"] = float(np.nanmax(times_h[:kg_eff]))
                else:
                    row[f"B_time_h_{int(gamma * 100)}"] = "not_reached"

        # Стратегия C — m повторных оптических съёмок + РСА по Uₘ
        c_curves: dict[int, dict] = {}
        for m in params.m_checkpoints:
            u_m = u_list[m - 1]
            s_u_m = float(u_m.area)
            if s_u_m <= 0.0 or not feas:
                c_u_vals = [0.0] * (k_max + 1)
            else:
                cand_u = [safe_intersection(f.geometry, u_m) for f in feas]
                keep = [i for i, g in enumerate(cand_u) if g.area > 0.0]
                curve = greedy_coverage_curve(
                    [cand_u[i] for i in keep], [feas[i].geom_d for i in keep],
                    s_u_m, s_d, None, k_max=k_max)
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

        # инварианты кривых
        arr_b = np.asarray(p_t_b)
        if np.any(np.diff(arr_b) < -1e-12) or np.any(arr_b > 1 + 1e-9):
            notes.append("B: P_итог(k) убывает или > 1")
            row["invariants_ok"] = False
        for m, cc in c_curves.items():
            arr_c = np.asarray(cc["p_t"])
            if np.any(np.diff(arr_c) < -1e-12) or np.any(arr_c > 1 + 1e-9):
                notes.append(f"C(m={m}): P_итог(k) убывает или > 1")
                row["invariants_ok"] = False
        # Диагностика (не инвариант): жадный отбор под Uₘ — эвристика, поэтому на
        # отдельных промежуточных k отбор под U₁ может покрыть Uₘ чуть лучше.
        # Фиксируем максимальный дефицит C относительно B как метрику.
        max_deficit = 0.0
        for m, cc in c_curves.items():
            arr_c = np.asarray(cc["p_t"])
            if len(arr_b) == len(arr_c):
                max_deficit = max(max_deficit, float(np.max(arr_b - arr_c)))
        row["c_below_b_max"] = max_deficit
        if max_deficit > 1e-6:
            notes.append(f"C ниже B максимум на {max_deficit:.2e} (эвристика greedy)")

        # преимущество комбинированной стратегии над одной оптической съёмкой
        row["advantage_C_over_B_k30"] = (
            c_curves[params.m_checkpoints[-1]]["p_t"][min(30, k_max)] - p_t_b[min(30, k_max)]
            if len(p_t_b) > min(30, k_max) else math.nan)
        row["advantage_B_over_optical_k30"] = (
            p_t_b[min(30, k_max)] - p_opt_m[0] if len(p_t_b) > min(30, k_max) else math.nan)

    row["invariant_notes"] = "; ".join(notes)
    row["duration_s"] = round(time.perf_counter() - started, 3)
    return row


def render_mask_evolution(
    seq: MaskSequence,
    district: Polygon,
    target_union: BaseGeometry,
    path,
    max_panels: int = 6,
):
    """Визуализация изменения облачных масок и остаточной скрытой области.

    Панели: маски B₁…Bₘ (до ``max_panels``) и накопленная остаточная область
    Uₘ = T ∩ B₁ ∩ … ∩ Bₘ после каждой съёмки. Возвращает путь к PNG.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon as MplPolygon

    n = min(seq.n_shots, max_panels)
    u_list = residual_unions(target_union, seq.mask_unions)
    fig, axes = plt.subplots(2, n, figsize=(3.4 * n, 7.2))
    if n == 1:
        axes = np.array([[axes[0]], [axes[1]]])
    dx, dy = district.exterior.xy
    tx, ty = (target_union.exterior.xy if target_union.geom_type == "Polygon"
              else (None, None))
    for i in range(n):
        for ax in (axes[0][i], axes[1][i]):
            ax.plot(dx, dy, "k-", linewidth=1.0)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
        for o in seq.masks[i].objects:
            x, y = o.geometry.exterior.xy
            axes[0][i].add_patch(MplPolygon(list(zip(x, y)), closed=True,
                                            facecolor="0.65", edgecolor="0.4",
                                            linewidth=0.5, alpha=0.6))
        tag = "устойчивое поле" if (i == 0 or seq.reused[i]) else "новое поле"
        axes[0][i].set_title(f"B_{i + 1} (q = {seq.q_actual[i]:.2f}, {tag})", fontsize=9)
        if tx is not None:
            axes[1][i].plot(tx, ty, color="black", linewidth=0.6)
        parts = u_list[i]
        geoms = [parts] if parts.geom_type == "Polygon" else list(getattr(parts, "geoms", []))
        for p in geoms:
            if p.geom_type != "Polygon":
                continue
            x, y = p.exterior.xy
            axes[1][i].add_patch(MplPolygon(list(zip(x, y)), closed=True,
                                            facecolor="#d62728", edgecolor="#8b0000",
                                            linewidth=0.5, hatch="///", alpha=0.8))
        s_t = float(target_union.area)
        axes[1][i].set_title(f"U_{i + 1}: скрыто {float(u_list[i].area) / s_t:.3f} площади T",
                             fontsize=9)
    axes[0][0].set_ylabel("маски Bᵢ", fontsize=10)
    axes[1][0].set_ylabel("остаток Uₘ", fontsize=10)
    fig.suptitle(f"Временная изменчивость облачности: режим {seq.mode}, ρ = {seq.rho:g}",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path
