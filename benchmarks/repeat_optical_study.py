"""Статистический стенд сравнения стратегий досъёмки: повторная оптическая
съёмка (ОЭС) против комбинированной системы ОЭС + РСА при временно
изменчивой облачности.

Серия R (парные испытания — все стратегии на одних сценариях и seed):
- законы размещения объектов T: uniform, cluster, regular, linear, curved;
- облачность q = 0.2, 0.4, 0.6, 0.8 (калиброванная площадная, допуск ±0.03);
- временная корреляция облачности ρ = 0.0 (независимые поля), 0.5
  (частично коррелированные), 1.0 (устойчивые поля);
- повторные оптические съёмки m = 1…10 (контрольные m ∈ {1,2,3,5,10});
- бюджет РСА k ∈ {0,5,10,20,30,50,70} (орбитально допустимые кадры
  планировщика plane_sar — модуль orbital_reshoot без изменений);
- пороги полноты 0.90 и 0.95; статистика классической школы
  (M*, D̃ (n−1), σ̃, ε(0.95,n), ДИ Стьюдента).

Сценарий: район 25×25 км, 60 объектов 0,05–0,5 км² (исследовательский
масштаб 2.1.0/2.7.0), поля облачности 20–60 км² (как в совместной модели),
кадры РСА 5×5 км × азимуты {30,120,210,300}°, КА — пресет iceye, 1 КА,
горизонт 24 ч, планировщик proposed_cluster.

Запуск:
    .venv/bin/python benchmarks/repeat_optical_study.py --pilot 3
    .venv/bin/python benchmarks/repeat_optical_study.py --reps 50 --resume \
        --workers 3 --output output/repeat_optical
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
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from sro_generator import __version__  # noqa: E402
from sro_generator.monte_carlo import classical_series  # noqa: E402
from sro_generator.repeat_optical import (  # noqa: E402
    RepeatOpticalParams,
    render_mask_evolution,
    research_district,
    residual_unions,
    run_scenario,
    summarize_values,
    _rng,
    _CLOUD_SALT,
    _SEQ_SALT,
    _TARGET_SALT,
    generate_mask_sequence,
    research_target_params,
)
from sro_generator.target_model import TARGET_MODELS, generate_target_objects  # noqa: E402
from shapely.ops import unary_union  # noqa: E402

LAWS = list(TARGET_MODELS)
Q_LEVELS = (0.2, 0.4, 0.6, 0.8)
RHO_LEVELS = (0.0, 0.5, 1.0)
M_CHECKPOINTS = (1, 2, 3, 5, 10)
K_CHECKPOINTS = (0, 5, 10, 20, 30, 50, 70)
THRESHOLDS = (0.90, 0.95)
N_REPS_FULL = 50
BETA = 0.95
N_CLASSIC_CHECKPOINTS = (10, 25, 50)
SEED_BASE = 30_000_000


def series_cells() -> list[dict]:
    cells = []
    i = 0
    for law in LAWS:
        for q in Q_LEVELS:
            for rho in RHO_LEVELS:
                cells.append({"law": law, "q": q, "rho": rho, "cell_index": i})
                i += 1
    return cells


def cell_seed(seed_base: int, cell_index: int, rep: int) -> int:
    return seed_base + cell_index * 100_000 + rep


def key_of(law: str, q: float, rho: float, rep: int):
    return (law, float(q), float(rho), int(rep))


def _flatten(row: dict) -> dict:
    return {k: v for k, v in row.items() if not k.endswith("_curve") and k != "C_curves"}


def append_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    if not rows:
        return
    exists = path.exists()
    if exists:
        # дозапись строго в порядке существующего заголовка (урок 3.1.0:
        # новые колонки без перезаписи заголовка сдвигают строки)
        with path.open("r", encoding="utf-8") as f:
            fieldnames = next(csv.reader(f))
    with path.open("a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        if not exists:
            w.writeheader()
        for r in rows:
            w.writerow(_flatten(r))


def append_curves_jsonl(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("a", encoding="utf-8") as f:
        for r in rows:
            if "B_curve" in r:
                f.write(json.dumps({
                    "law": r["law"], "q_target": r["q_target"], "rho": r["rho"],
                    "rep": r["rep"], "seed": r["seed"],
                    "B_curve": r["B_curve"], "C_curves": r.get("C_curves", {}),
                }, ensure_ascii=False) + "\n")


def load_done_keys(path: Path) -> set:
    if not path.exists():
        return set()
    keys = set()
    with path.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            keys.add(key_of(r["law"], r["q_target"], r["rho"], r["rep"]))
    return keys


def read_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            if v in ("", None) or k in ("law", "mode", "status", "invariant_notes", "error"):
                continue
            try:
                r[k] = float(v)
            except (TypeError, ValueError):
                pass
    return rows


def _ok(rows):
    return [r for r in rows if r.get("status") == "ok"]


def _num(v):
    return isinstance(v, (int, float)) and not (isinstance(v, float) and math.isnan(v))


def summarize_cells(rows: list[dict]) -> list[dict]:
    """Сводка по ячейкам (закон × q × ρ): полноты, ресурсы, вероятности порогов."""
    out = []
    ok = _ok(rows)
    for law in LAWS:
        for q in Q_LEVELS:
            for rho in RHO_LEVELS:
                cell = [r for r in ok if r["law"] == law
                        and float(r["q_target"]) == q and float(r["rho"]) == rho]
                if not cell:
                    continue
                row = {"law": law, "q_target": q, "rho": rho, "n_ok": len(cell),
                       "jaccard_mean": float(np.mean([r["jaccard_mean"] for r in cell])),
                       "n_reused_mean": float(np.mean([r["n_masks_reused"] for r in cell]))}
                for m in M_CHECKPOINTS:
                    s = summarize_values([r[f"p_opt_m{m}"] for r in cell])
                    row[f"p_opt_m{m}_mean"] = s["m_star"]
                    row[f"p_opt_m{m}_eps95"] = s["epsilon"]
                for gamma in THRESHOLDS:
                    g = int(gamma * 100)
                    for strat, col in (("A", f"A_m_{g}"), ("B", f"B_k_{g}"),
                                       *[(f"C{m}", f"C{m}_k_{g}") for m in M_CHECKPOINTS]):
                        vals = [r[col] for r in cell if _num(r.get(col))]
                        row[f"{strat}_p_{g}"] = len(vals) / len(cell)
                        s = summarize_values(vals)
                        row[f"{strat}_res_{g}_mean"] = s["m_star"]
                        row[f"{strat}_res_{g}_eps95"] = s["epsilon"]
                    if f"B_time_h_{g}" in cell[0]:
                        vals = [r[f"B_time_h_{g}"] for r in cell if _num(r.get(f"B_time_h_{g}"))]
                        s = summarize_values(vals)
                        row[f"B_time_h_{g}_mean"] = s["m_star"]
                        row[f"B_time_h_{g}_eps95"] = s["epsilon"]
                for k in K_CHECKPOINTS:
                    s = summarize_values([r[f"B_p_t_k{k}"] for r in cell if _num(r.get(f"B_p_t_k{k}"))])
                    row[f"B_p_t_k{k}_mean"] = s["m_star"]
                    row[f"B_p_t_k{k}_eps95"] = s["epsilon"]
                    for m in M_CHECKPOINTS:
                        s = summarize_values([r[f"C{m}_p_t_k{k}"] for r in cell
                                              if _num(r.get(f"C{m}_p_t_k{k}"))])
                        row[f"C{m}_p_t_k{k}_mean"] = s["m_star"]
                        row[f"C{m}_p_t_k{k}_eps95"] = s["epsilon"]
                s = summarize_values([r["advantage_B_over_optical_k30"] for r in cell
                                      if _num(r.get("advantage_B_over_optical_k30"))])
                row["adv_B_opt_k30_mean"] = s["m_star"]
                row["adv_B_opt_k30_eps95"] = s["epsilon"]
                out.append(row)
    return out


def classical_convergence(rows: list[dict]) -> list[dict]:
    """M*(n), D̃(n), σ̃(n), ε(β,n) на контрольных объёмах для ключевых метрик."""
    out = []
    ok = _ok(rows)
    for law in LAWS:
        for q in Q_LEVELS:
            for rho in RHO_LEVELS:
                cell = sorted([r for r in ok if r["law"] == law
                               and float(r["q_target"]) == q and float(r["rho"]) == rho],
                              key=lambda r: r["rep"])
                if len(cell) < 10:
                    continue
                metrics = {
                    "p_opt_m10": [r["p_opt_m10"] for r in cell],
                    "B_p_t_k30": [r["B_p_t_k30"] for r in cell if _num(r.get("B_p_t_k30"))],
                    "C10_p_t_k30": [r["C10_p_t_k30"] for r in cell if _num(r.get("C10_p_t_k30"))],
                }
                for name, vals in metrics.items():
                    if len(vals) < 10:
                        continue
                    series = classical_series(vals, beta=BETA)
                    by_n = {r["n"]: r for r in series}
                    for n in N_CLASSIC_CHECKPOINTS:
                        if n > len(vals):
                            continue
                        r = by_n[n]
                        out.append({"law": law, "q_target": q, "rho": rho, "metric": name,
                                    "n": n, "m_star": r["m_star"], "d_tilde": r["d_tilde"],
                                    "sigma_tilde": r["sigma_tilde"], "epsilon": r["epsilon"],
                                    "ci_low": r["ci_low"], "ci_high": r["ci_high"]})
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
# Графики
# ---------------------------------------------------------------------------

def _save(fig, out: Path, name: str) -> dict:
    import matplotlib.pyplot as plt
    png = out / f"{name}.png"
    svg = out / f"{name}.svg"
    fig.savefig(png, dpi=300)
    fig.savefig(svg)
    plt.close(fig)
    return {"png": str(png), "svg": str(svg)}


def render_figures(out: Path, rows: list[dict], sum_cells: list[dict]) -> dict:
    """Графики серии R. Каждый график строится из явной таблицы данных
    (``table_fig_*.csv`` в каталоге результатов) — значения на графиках
    побитово совпадают с таблицами, пригодными для перестроения в других
    программах."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paths = {}
    rho_style = {0.0: ("-", "независимые (ρ=0)"), 0.5: ("--", "частично корр. (ρ=0.5)"),
                 1.0: (":", "устойчивые (ρ=1)")}

    # Таблица FIG-1: P_опт(m) для uniform, q = 0.4, по режимам корреляции
    t1 = []
    for rho in RHO_LEVELS:
        for m in M_CHECKPOINTS:
            cell = [r[f"p_opt_m{m}"] for r in _ok(rows)
                    if r["law"] == "uniform" and float(r["q_target"]) == 0.4
                    and float(r["rho"]) == rho]
            if not cell:
                continue
            s = summarize_values(cell)
            t1.append({"law": "uniform", "q_target": 0.4, "rho": rho, "m": m,
                       "p_opt_mean": s["m_star"], "p_opt_eps95": s["epsilon"],
                       "p_opt_ci_low": s["ci_low"], "p_opt_ci_high": s["ci_high"],
                       "n": s["n"]})
    write_summary_csv(out / "table_fig_1_optical_by_m.csv", t1)

    fig, ax = plt.subplots(figsize=(8, 5.5))
    for rho, (ls, lab) in rho_style.items():
        sel = [r for r in t1 if r["rho"] == rho]
        if sel:
            ax.errorbar([r["m"] for r in sel], [r["p_opt_mean"] for r in sel],
                        yerr=[r["p_opt_eps95"] for r in sel], marker="o", capsize=3,
                        linestyle=ls, linewidth=1.6, label=lab)
    ax.set_xlabel("число повторных оптических съёмок m")
    ax.set_ylabel("P_опт(m) = 1 − S(Uₘ)/S(T)")
    ax.set_title("Стратегия A: полнота повторной оптической съёмки (uniform, q = 0.4, 95%-й ДИ)")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    paths["fig_1_optical_by_m"] = _save(fig, out, "fig_1_optical_by_m")

    # Таблица FIG-2: P_итог(k) стратегий B и C(m) при разной корреляции (uniform, q=0.4)
    t2 = []
    for rho in RHO_LEVELS:
        cell = [r for r in _ok(rows) if r["law"] == "uniform"
                and float(r["q_target"]) == 0.4 and float(r["rho"]) == rho]
        for m in (1, 3, 10):
            for k in K_CHECKPOINTS:
                if not cell:
                    continue
                s = summarize_values([r[f"C{m}_p_t_k{k}"] for r in cell])
                t2.append({"law": "uniform", "q_target": 0.4, "rho": rho,
                           "strategy": "B" if m == 1 else f"C{m}", "m": m, "k": k,
                           "p_t_mean": s["m_star"], "p_t_eps95": s["epsilon"],
                           "p_t_ci_low": s["ci_low"], "p_t_ci_high": s["ci_high"],
                           "n": s["n"]})
    write_summary_csv(out / "table_fig_2_strategies_vs_k.csv", t2)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), sharey=True)
    for ax, rho in zip(axes, RHO_LEVELS):
        for m, color in ((1, "#1f77b4"), (3, "#ff7f0e"), (10, "#2ca02c")):
            sel = [r for r in t2 if r["rho"] == rho and r["m"] == m]
            if not sel:
                continue
            lab = "B: ОЭС(1) + РСА" if m == 1 else f"C: ОЭС({m}) + РСА"
            ax.errorbar([r["k"] for r in sel], [r["p_t_mean"] for r in sel],
                        yerr=[r["p_t_eps95"] for r in sel], marker="s", capsize=2,
                        linewidth=1.4, color=color, label=lab)
        ax.set_title(f"ρ = {rho:g}")
        ax.set_xlabel("бюджет РСА k (кадры)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("P_итог(m, k)")
    fig.suptitle("Стратегии B и C: итоговая полнота против бюджета РСА (uniform, q = 0.4)")
    fig.tight_layout()
    paths["fig_2_strategies_vs_k"] = _save(fig, out, "fig_2_strategies_vs_k")

    # Таблица FIG-3: минимальный ресурс для порогов 90/95 (uniform)
    t3 = []
    for q in Q_LEVELS:
        for rho in RHO_LEVELS:
            row = next((r for r in sum_cells if r["law"] == "uniform"
                        and float(r["q_target"]) == q and float(r["rho"]) == rho), None)
            if row is None:
                continue
            for gamma in THRESHOLDS:
                g = int(gamma * 100)
                t3.append({"law": "uniform", "q_target": q, "rho": rho, "threshold": gamma,
                           "A_m_mean": row.get(f"A_res_{g}_mean", math.nan),
                           "A_m_eps95": row.get(f"A_res_{g}_eps95", math.nan),
                           "A_p_reached": row.get(f"A_p_{g}", math.nan),
                           "B_k_mean": row.get(f"B_res_{g}_mean", math.nan),
                           "B_k_eps95": row.get(f"B_res_{g}_eps95", math.nan),
                           "B_p_reached": row.get(f"B_p_{g}", math.nan),
                           "B_time_h_mean": row.get(f"B_time_h_{g}_mean", math.nan),
                           "C10_k_mean": row.get(f"C10_res_{g}_mean", math.nan),
                           "C10_k_eps95": row.get(f"C10_res_{g}_eps95", math.nan),
                           "C10_p_reached": row.get(f"C10_p_{g}", math.nan)})
    write_summary_csv(out / "table_fig_3_min_resource.csv", t3)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for ax, gamma in zip(axes, THRESHOLDS):
        g = int(gamma * 100)
        sel = [r for r in t3 if r["threshold"] == gamma]
        labels = [f"q={r['q_target']}\nρ={r['rho']:g}" for r in sel]
        x = np.arange(len(sel))
        ax.bar(x - 0.25, [r["A_m_mean"] for r in sel], 0.22, label="A: число опт. съёмок m")
        ax.bar(x, [r["B_k_mean"] for r in sel], 0.22, label="B: кадры РСА k (после 1 опт.)")
        ax.bar(x + 0.25, [r["C10_k_mean"] for r in sel], 0.22,
               label="C: кадры РСА k (после 10 опт.)")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7)
        ax.set_ylabel("минимальный ресурс")
        ax.set_title(f"Порог полноты {gamma:.2f}")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3, axis="y")
    fig.suptitle("Минимальный ресурс для достижения порога (uniform; NaN — порог недостижим)")
    fig.tight_layout()
    paths["fig_3_min_resource"] = _save(fig, out, "fig_3_min_resource")

    # Таблица FIG-4: декомпозиция преимуществ (k = 30)
    t4 = []
    for law in ("uniform", "curved"):
        for q in Q_LEVELS:
            for rho in RHO_LEVELS:
                cell = [r for r in _ok(rows) if r["law"] == law
                        and float(r["q_target"]) == q and float(r["rho"]) == rho]
                if not cell:
                    continue
                sb = summarize_values([r["advantage_B_over_optical_k30"] for r in cell
                                       if _num(r.get("advantage_B_over_optical_k30"))])
                sc = summarize_values([r["C10_p_t_k30"] - r["B_p_t_k30"] for r in cell
                                       if _num(r.get("C10_p_t_k30"))
                                       and _num(r.get("B_p_t_k30"))])
                t4.append({"law": law, "q_target": q, "rho": rho, "k": 30,
                           "adv_B_minus_opt_mean": sb["m_star"],
                           "adv_B_minus_opt_eps95": sb["epsilon"],
                           "adv_C_minus_B_mean": sc["m_star"],
                           "adv_C_minus_B_eps95": sc["epsilon"],
                           "n": sb["n"]})
    write_summary_csv(out / "table_fig_4_advantage.csv", t4)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=False)
    width = 0.25
    for ax, law in zip(axes, ("uniform", "curved")):
        sel = [r for r in t4 if r["law"] == law]
        labels = [f"q={r['q_target']}\nρ={r['rho']:g}" for r in sel]
        x = np.arange(len(sel))
        ax.bar(x - width / 2, [r["adv_B_minus_opt_mean"] for r in sel], width,
               label="B − ОЭС(1): вклад РСА")
        ax.bar(x + width / 2, [r["adv_C_minus_B_mean"] for r in sel], width,
               label="C(10) − B: вклад повторной оптики")
        ax.axhline(0.0, color="k", linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7)
        ax.set_ylabel("прирост полноты при k = 30")
        ax.set_title(law)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3, axis="y")
    fig.suptitle("Декомпозиция преимущества комбинированной системы (k = 30)")
    fig.tight_layout()
    paths["fig_4_advantage"] = _save(fig, out, "fig_4_advantage")

    # FIG-5: эволюция облачных масок (пример, uniform, q=0.4, ρ=0.5).
    # Геометрия примера выгружается в GeoJSON (WGS 84) — табличный эквивалент
    # карты для воспроизведения в ГИС.
    try:
        district, local = research_district()
        targets = generate_target_objects(research_target_params("uniform"), district,
                                          _rng(SEED_BASE + 42, 0, _TARGET_SALT))
        tu = unary_union([o.geometry for o in targets.objects])
        seq = generate_mask_sequence(RepeatOpticalParams(q=0.4, rho=0.5, n_shots_max=6),
                                     district, _rng(SEED_BASE + 42, 0, _CLOUD_SALT + _SEQ_SALT))
        png = out / "fig_5_mask_evolution.png"
        render_mask_evolution(seq, district, tu, png, max_panels=6)
        from shapely.geometry import mapping
        feats = [{"type": "Feature",
                  "geometry": mapping(local.polygon_to_lonlat(o.geometry)),
                  "properties": {"shot": i + 1, "reused_persistent": bool(seq.reused[i]),
                                 "q_actual": round(seq.q_actual[i], 6),
                                 "obstacle_id": o.object_id}}
                 for i in range(seq.n_shots) for o in seq.masks[i].objects]
        u_list = residual_unions(tu, seq.mask_unions)  # noqa: F841 (контрольная величина)
        parts = [tu] if tu.geom_type == "Polygon" else list(tu.geoms)
        for p in parts:
            feats.append({"type": "Feature",
                          "geometry": mapping(local.polygon_to_lonlat(p)),
                          "properties": {"role": "targets_union_part"}})
        (out / "fig_5_mask_evolution.geojson").write_text(
            json.dumps({"type": "FeatureCollection", "features": feats},
                       ensure_ascii=False), encoding="utf-8")
        paths["fig_5_mask_evolution"] = {"png": str(png),
                                         "svg": str(out / "fig_5_mask_evolution.geojson")}
    except Exception as exc:  # пример иллюстративный, не должен ронять стенд
        print(f"fig_5 пропущен: {exc}")
    return paths


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pilot", type=int, default=None,
                        help="пилотный режим: N испытаний на ячейку")
    parser.add_argument("--reps", type=int, default=None,
                        help="число испытаний на ячейку (по умолчанию 50)")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output", default=str(ROOT / "output" / "repeat_optical"))
    parser.add_argument("--seed-base", type=int, default=SEED_BASE)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--figures-only", action="store_true",
                        help="не выполнять испытания: пересчитать сводки, таблицы "
                             "графиков и графики по существующему experiment_R_runs.csv")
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
    n_reps = args.pilot if args.pilot is not None else (args.reps or N_REPS_FULL)
    cells = series_cells()
    csv_path = out / "experiment_R_runs.csv"
    curves_path = out / "curves_R.jsonl"

    log(f"СТАРТ repeat_optical_study: ячеек {len(cells)}, испытаний/ячейку {n_reps}, "
        f"resume={args.resume}, workers={workers}, figures_only={args.figures_only}, "
        f"версия пакета {__version__}")

    if args.figures_only:
        rows = read_rows(csv_path)
        if not rows:
            log("figures-only: experiment_R_runs.csv пуст или отсутствует — нечего делать")
            return
        bad = [r for r in rows if str(r.get("invariants_ok")) not in ("True", "true", "")]
        log(f"figures-only: испытаний {len(rows)}, нарушений инвариантов: {len(bad)}")
        sum_cells = summarize_cells(rows)
        write_summary_csv(out / "experiment_R_summary.csv", sum_cells)
        conv = classical_convergence(rows)
        write_summary_csv(out / "experiment_R_convergence.csv", conv)
        fig_paths = render_figures(out, rows, sum_cells)
        log(f"figures-only: сводки, таблицы графиков и графики пересчитаны: {sorted(fig_paths)}")
        return

    done = load_done_keys(csv_path) if args.resume else set()
    if not args.resume and csv_path.exists():
        csv_path.unlink()
        curves_path.unlink(missing_ok=True)

    tasks = []
    for cell in cells:
        for rep in range(n_reps):
            if key_of(cell["law"], cell["q"], cell["rho"], rep) in done:
                continue
            tasks.append({"law": cell["law"], "q": cell["q"], "rho": cell["rho"],
                          "rep": rep,
                          "seed": cell_seed(args.seed_base, cell["cell_index"], rep),
                          "m_max": max(M_CHECKPOINTS), "m_checkpoints": M_CHECKPOINTS,
                          "k_checkpoints": K_CHECKPOINTS, "with_orbital": True})
    log(f"к выполнению {len(tasks)} испытаний (уже было {len(done)})")

    t0 = time.time()
    new_rows: list[dict] = []
    fields: list[str] = []
    if workers <= 1:
        iterator = map(run_scenario, tasks)
    else:
        pool = ProcessPoolExecutor(max_workers=workers)
        futs = [pool.submit(run_scenario, t) for t in tasks]
        iterator = (f.result() for f in as_completed(futs))
    try:
        for row in iterator:
            new_rows.append(row)
            for k in _flatten(row):
                if k not in fields:
                    fields.append(k)
            if len(new_rows) % 25 == 0:
                log(f"  {len(new_rows)}/{len(tasks)}, {time.time() - t0:.0f} с")
    finally:
        if workers > 1:
            pool.shutdown()
    log(f"выполнено {len(new_rows)} испытаний за {time.time() - t0:.0f} с")

    # дозапись порциями: чтобы не потерять при сбое, пишем всё сразу после цикла,
    # но поля собраны по всем строкам
    append_csv(csv_path, new_rows, fields)
    append_curves_jsonl(curves_path, new_rows)

    rows = read_rows(csv_path)
    bad = [r for r in rows if str(r.get("invariants_ok")) not in ("True", "true", "")]
    log(f"нарушений инвариантов: {len(bad)} из {len(rows)}")

    sum_cells = summarize_cells(rows)
    write_summary_csv(out / "experiment_R_summary.csv", sum_cells)
    conv = classical_convergence(rows)
    write_summary_csv(out / "experiment_R_convergence.csv", conv)
    log("сводные CSV записаны")

    fig_paths = render_figures(out, rows, sum_cells)
    log(f"графики: {sorted(fig_paths)}")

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
            "laws": LAWS, "q_levels": list(Q_LEVELS), "rho_levels": list(RHO_LEVELS),
            "m_checkpoints": list(M_CHECKPOINTS), "k_checkpoints": list(K_CHECKPOINTS),
            "thresholds": list(THRESHOLDS), "beta": BETA,
            "clouds": {"area_m2": [20e6, 60e6], "model": "uniform, allow_overlap=True",
                       "calibration_tol_abs": 0.03,
                       "temporal_model": "съёмка i≥2 повторяет устойчивое поле с вероятностью ρ"},
            "frames": {"size_km": 5.0, "azimuths_deg": [30, 120, 210, 300]},
            "orbital": {"sensor_preset": "iceye", "n_satellites": 1, "horizon_h": 24.0,
                        "method": "proposed_cluster",
                        "assumption": "орбитальная допустимость кадров вычисляется планировщиком "
                                      "plane_sar один раз на сценарий по U₁ ⊇ Uₘ"},
            "seed_base": args.seed_base, "reps_per_cell": n_reps,
        },
        "n_trials": len(rows), "n_invariant_violations": len(bad),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
    results = {"summary": sum_cells, "convergence": conv,
               "figures": {k: v["png"] for k, v in fig_paths.items()}}
    (out / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2,
                                                 default=str), encoding="utf-8")
    log("manifest.json и results.json записаны; ИТОГ")


if __name__ == "__main__":
    main()
