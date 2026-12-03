"""Стенд экспериментов по оптическим помехам: изолированное влияние факторов
(Э1) и граница эффективности ОЭС/РСА (Э2).

Два направления (совместные сочетания факторов намеренно не прогоняются —
код это допускает, сочетания оставлены на будущее):

- **Э1 — изолированное влияние факторов.** Каждый фактор отдельно при
  одинаковых исходных условиях (закон uniform, q = 0.4 для облачных факторов)
  и парных seed: (1) сплошная облачность (существующая модель), (2) тонкая
  облачность/туман/дым, (3) тени от облаков, (4) тени рельефа, (5) блики.
  Для каждого: изменение оптической полноты P_опт(m), зависимость от
  интенсивности помехи, влияние временной изменчивости, число повторных
  съёмок до порогов 0.90/0.95. Только стратегия A (без орбиты) — быстрый
  прогон.

- **Э2 — граница эффективности ОЭС/РСА.** Для каждого фактора — развёртка
  интенсивности с полным конвейером plane_sar: P_опт(m) стратегии A против
  P_SAR(k) (стратегия B: одна ОЭС + РСА) и комбинированной P_итог(m, k)
  (стратегия C). Критерий — минимальный ресурс достижения полноты 0.95:
  число оптических съёмок m, число кадров РСА k и фактическое время ожидания
  по расписанию plane_sar (часы). По итогам каждая ячейка относится к зоне:
  достаточности повторной ОЭС / предпочтительности РСА / эффективности
  комбинированной системы.

Сценарий: район 25×25 км, 60 объектов 0,05–0,5 км² (uniform), поля
облачности 20–60 км², кадры РСА 5×5 км × азимуты {30,120,210,300}°, КА —
пресет iceye, 1 КА, горизонт 24 ч, планировщик proposed_cluster. Маска воды
для бликов — синтетическая (2 озера, детерминированно по seed сценария;
внешние геоданные не используются — задокументированное допущение).

Запуск:
    .venv/bin/python benchmarks/optical_effects_study.py --pilot 2
    .venv/bin/python benchmarks/optical_effects_study.py --reps 30 --reps-e2 20 \
        --workers 3 --resume --output output/optical_effects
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

from sro_generator import __version__  # noqa: E402
from sro_generator import optical_effects as oe  # noqa: E402
from sro_generator.repeat_optical import research_district, summarize_values  # noqa: E402

M_CHECKPOINTS = (1, 2, 3, 5, 10)
K_CHECKPOINTS = (0, 5, 10, 20, 30, 50, 70)
THRESHOLDS = (0.90, 0.95)
N_REPS_E1 = 30
N_REPS_E2 = 20
SEED_BASE = 40_000_000
_Q_SOLID = 0.4          # облачность для факторов, зависящих от масок
_LAW = "uniform"
_SUN_AZ = 135.0
_WATER_SALT = 20261206

FACTORS = ("solid", "atmosphere", "cloud_shadow", "terrain_shadow", "glint")


# ---------------------------------------------------------------------------
# Определение ячеек
# ---------------------------------------------------------------------------

def e1_cells() -> list[dict]:
    """Ячейки Э1: фактор × уровни интенсивности × временная изменчивость."""
    cells = [{"factor": "baseline", "level": "off", "intensity": 0.0,
              "temporal": "none", "cell_index": 0}]
    i = 1
    for q in (0.2, 0.4, 0.6, 0.8):
        for rho in (0.0, 1.0):
            cells.append({"factor": "solid", "level": f"q={q},ρ={rho:g}",
                          "intensity": q, "temporal": f"rho={rho:g}",
                          "q": q, "rho": rho, "cell_index": i})
            i += 1
    for scale in (0.5, 1.0, 2.0, 3.0):
        for rho_a in (0.0, 1.0):
            cells.append({"factor": "atmosphere", "level": f"τ×{scale:g},ρ={rho_a:g}",
                          "intensity": scale, "temporal": f"rho={rho_a:g}",
                          "tau_scale": scale, "rho_atm": rho_a, "cell_index": i})
            i += 1
    for elev in (20.0, 35.0, 55.0):
        for rho in (0.0, 1.0):
            cells.append({"factor": "cloud_shadow", "level": f"e={elev:g}°,ρ={rho:g}",
                          "intensity": elev, "temporal": f"rho={rho:g}",
                          "sun_elev": elev, "rho": rho, "cell_index": i})
            i += 1
    for ampl in (400.0, 800.0, 1600.0):
        for elev in (20.0, 40.0):
            cells.append({"factor": "terrain_shadow", "level": f"A={ampl:g}м,e={elev:g}°",
                          "intensity": ampl, "temporal": f"elev={elev:g}",
                          "ampl_max": ampl, "sun_elev": elev, "cell_index": i})
            i += 1
    for gamma in (0.3, 0.6, 0.9):
        cells.append({"factor": "glint", "level": f"γ={gamma:g}",
                      "intensity": gamma, "temporal": "static",
                      "gamma": gamma, "cell_index": i})
        i += 1
    return cells


def e2_cells() -> list[dict]:
    """Ячейки Э2: развёртка интенсивности каждого фактора с орбитальной частью."""
    cells = []
    i = 100
    for q in (0.4, 0.6, 0.8):
        cells.append({"factor": "solid", "level": f"q={q}", "intensity": q,
                      "q": q, "rho": 0.0, "cell_index": i})
        i += 1
    for scale in (1.0, 2.0, 3.0):
        cells.append({"factor": "atmosphere", "level": f"τ×{scale:g}",
                      "intensity": scale, "tau_scale": scale, "rho_atm": 0.0,
                      "cell_index": i})
        i += 1
    for elev in (20.0, 35.0, 55.0):
        cells.append({"factor": "cloud_shadow", "level": f"e={elev:g}°",
                      "intensity": elev, "sun_elev": elev, "rho": 0.0,
                      "cell_index": i})
        i += 1
    for ampl in (800.0, 1600.0):
        cells.append({"factor": "terrain_shadow", "level": f"A={ampl:g}м,e=20°",
                      "intensity": ampl, "ampl_max": ampl, "sun_elev": 20.0,
                      "cell_index": i})
        i += 1
    for gamma in (0.6, 0.9):
        cells.append({"factor": "glint", "level": f"γ={gamma:g}",
                      "intensity": gamma, "gamma": gamma, "cell_index": i})
        i += 1
    return cells


def effects_for_cell(cell: dict, seed: int) -> oe.EffectsConfig:
    """EffectsConfig ячейки: включён только фактор ячейки (изоляция, Э1/Э2).

    Маска воды для бликов — синтетическая, детерминированная seed сценария
    (допущение стенда: внешние геоданные не используются).
    """
    sun = oe.SunGeometry(_SUN_AZ, float(cell.get("sun_elev", 35.0)))
    factor = cell["factor"]
    if factor == "baseline":
        return oe.EffectsConfig(q_min=0.5)
    if factor == "solid":
        return oe.EffectsConfig(q_min=0.5)
    if factor == "atmosphere":
        s = float(cell["tau_scale"])
        return oe.EffectsConfig(
            q_min=0.5, with_atmosphere=True,
            atmosphere=oe.AtmosphereParams(tau_min=0.3 * s, tau_max=1.5 * s,
                                           rho=float(cell.get("rho_atm", 0.0))))
    if factor == "cloud_shadow":
        return oe.EffectsConfig(q_min=0.5, with_cloud_shadow=True, sun=sun)
    if factor == "terrain_shadow":
        return oe.EffectsConfig(
            q_min=0.5, with_terrain_shadow=True, sun=sun,
            terrain=oe.TerrainParams(ampl_min_m=0.3 * float(cell["ampl_max"]),
                                     ampl_max_m=float(cell["ampl_max"])))
    if factor == "glint":
        district, _ = research_district()
        water = oe.synthetic_water_mask(
            district, np.random.default_rng(np.random.SeedSequence([seed, _WATER_SALT])))
        return oe.EffectsConfig(
            q_min=0.5, with_glint=True, sun=sun,
            view=oe.ViewGeometry(azimuth_deg=(_SUN_AZ + 180.0) % 360.0,
                                 elevation_deg=35.0),
            glint=oe.GlintParams(gamma=float(cell["gamma"]), sigma_deg=15.0),
            water=water)
    raise ValueError(f"неизвестный фактор {factor}")


def task_for(cell: dict, rep: int, seed_base: int, with_orbital: bool) -> dict:
    seed = seed_base + int(cell["cell_index"]) * 100_000 + rep
    return {"law": _LAW, "q": float(cell.get("q", _Q_SOLID)),
            "rho": float(cell.get("rho", 0.0)), "seed": seed, "rep": rep,
            "m_max": max(M_CHECKPOINTS), "m_checkpoints": M_CHECKPOINTS,
            "k_checkpoints": K_CHECKPOINTS, "with_orbital": with_orbital,
            "effects": effects_for_cell(cell, seed),
            "_factor": cell["factor"], "_level": cell["level"],
            "_intensity": cell["intensity"], "_temporal": cell.get("temporal", "")}


def run_cell_task(task: dict) -> dict:
    """Обёртка исполнения ячейки (метаданные фактора добавляются в строку)."""
    factor = task.pop("_factor")
    level = task.pop("_level")
    intensity = task.pop("_intensity")
    temporal = task.pop("_temporal")
    row = oe.run_scenario_effects(task)
    row.update({"factor": factor, "level": level, "intensity": intensity,
                "temporal": temporal})
    return row


# ---------------------------------------------------------------------------
# CSV / сводки
# ---------------------------------------------------------------------------

def _flatten(row: dict) -> dict:
    return {k: v for k, v in row.items() if not k.endswith("_curve") and k != "C_curves"}


def append_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    if not rows:
        return
    exists = path.exists()
    if exists:
        with path.open("r", encoding="utf-8") as f:
            fieldnames = next(csv.reader(f))
    with path.open("a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        if not exists:
            w.writeheader()
        for r in rows:
            w.writerow(_flatten(r))


def load_done_keys(path: Path) -> set:
    if not path.exists():
        return set()
    keys = set()
    with path.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            keys.add((r["factor"], r["level"], int(float(r["rep"]))))
    return keys


def read_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            if v in ("", None) or k in ("factor", "level", "temporal", "law", "status",
                                        "invariant_notes", "error", "effects_enabled",
                                        "effects_disabled"):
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


def summarize_e1(rows: list[dict], cells: list[dict]) -> list[dict]:
    out = []
    ok = _ok(rows)
    for cell in cells:
        sel = [r for r in ok if r["factor"] == cell["factor"] and r["level"] == cell["level"]]
        if not sel:
            continue
        row = {"factor": cell["factor"], "level": cell["level"],
               "intensity": cell["intensity"], "temporal": cell.get("temporal", ""),
               "n_ok": len(sel)}
        for m in M_CHECKPOINTS:
            col = f"p_opt_m{m}"
            if col in sel[0]:
                s = summarize_values([r[col] for r in sel])
                row[f"p_opt_m{m}_mean"] = s["m_star"]
                row[f"p_opt_m{m}_eps95"] = s["epsilon"]
        s = summarize_values([r["q_mean_m1"] for r in sel if _num(r.get("q_mean_m1"))])
        row["q_mean_m1_mean"] = s["m_star"]
        s = summarize_values([r["a_frac_m1"] for r in sel if _num(r.get("a_frac_m1"))])
        row["a_frac_m1_mean"] = s["m_star"]
        for gamma in THRESHOLDS:
            g = int(gamma * 100)
            vals = [r[f"A_m_{g}"] for r in sel if _num(r.get(f"A_m_{g}"))]
            row[f"A_p_{g}"] = len(vals) / len(sel)
            s = summarize_values(vals)
            row[f"A_m_{g}_mean"] = s["m_star"]
            row[f"A_m_{g}_eps95"] = s["epsilon"]
        out.append(row)
    return out


def summarize_e2(rows: list[dict], cells: list[dict]) -> list[dict]:
    """Сводка Э2 + классификация зоны эффективности по каждой ячейке.

    Зоны (по порогу 0.95): ``optical_sufficient`` — повторная ОЭС достигает
    порога в ≥ 90 % сценариев за m ≤ 10; ``sar_preferred`` — ОЭС достигает
    в < 50 % сценариев, а РСА (B) достигает в ≥ 90 %; ``combined`` — иначе
    (комбинированная система C даёт наибольший прирост).
    """
    out = []
    ok = _ok(rows)
    for cell in cells:
        sel = [r for r in ok if r["factor"] == cell["factor"] and r["level"] == cell["level"]]
        if not sel:
            continue
        row = {"factor": cell["factor"], "level": cell["level"],
               "intensity": cell["intensity"], "n_ok": len(sel)}
        for m in M_CHECKPOINTS:
            s = summarize_values([r[f"p_opt_m{m}"] for r in sel])
            row[f"p_opt_m{m}_mean"] = s["m_star"]
            row[f"p_opt_m{m}_eps95"] = s["epsilon"]
        for k in K_CHECKPOINTS:
            s = summarize_values([r[f"B_p_t_k{k}"] for r in sel if _num(r.get(f"B_p_t_k{k}"))])
            row[f"B_p_t_k{k}_mean"] = s["m_star"]
            row[f"B_p_t_k{k}_eps95"] = s["epsilon"]
        for gamma in THRESHOLDS:
            g = int(gamma * 100)
            for strat, col in (("A", f"A_m_{g}"), ("B", f"B_k_{g}"),
                               ("C10", f"C{max(M_CHECKPOINTS)}_k_{g}")):
                if col not in sel[0]:
                    continue
                vals = [r[col] for r in sel if _num(r.get(col))]
                row[f"{strat}_p_{g}"] = len(vals) / len(sel)
                s = summarize_values(vals)
                row[f"{strat}_res_{g}_mean"] = s["m_star"]
                row[f"{strat}_res_{g}_eps95"] = s["epsilon"]
            vals = [r[f"B_time_h_{g}"] for r in sel if _num(r.get(f"B_time_h_{g}"))]
            s = summarize_values(vals)
            row[f"B_time_h_{g}_mean"] = s["m_star"]
            row[f"B_time_h_{g}_eps95"] = s["epsilon"]
        # прирост РСА над оптикой при k = 30 (количественный выигрыш)
        s = summarize_values([r["B_p_t_k30"] - r["p_opt_m1"] for r in sel
                              if _num(r.get("B_p_t_k30"))])
        row["sar_gain_k30_mean"] = s["m_star"]
        row["sar_gain_k30_eps95"] = s["epsilon"]
        s = summarize_values([r[f"C{max(M_CHECKPOINTS)}_p_t_k30"] - r["B_p_t_k30"]
                              for r in sel if _num(r.get(f"C{max(M_CHECKPOINTS)}_p_t_k30"))
                              and _num(r.get("B_p_t_k30"))])
        row["combined_gain_k30_mean"] = s["m_star"]
        row["combined_gain_k30_eps95"] = s["epsilon"]
        # классификация зоны
        p_a = row.get("A_p_95", 0.0)
        p_b = row.get("B_p_95", 0.0)
        if p_a >= 0.9:
            zone = "optical_sufficient"
        elif p_a < 0.5 and p_b >= 0.9:
            zone = "sar_preferred"
        else:
            zone = "combined"
        row["zone"] = zone
        out.append(row)
    return out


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


_FACTOR_TITLES = {
    "baseline": "без помех (только сплошная облачность q=0.4)",
    "solid": "сплошная облачность",
    "atmosphere": "тонкая облачность/туман/дым",
    "cloud_shadow": "тени от облаков",
    "terrain_shadow": "тени рельефа",
    "glint": "блики на воде",
}


def render_figures(out: Path, rows_e1: list[dict], sum_e1: list[dict],
                   rows_e2: list[dict], sum_e2: list[dict]) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paths = {}

    # Э1: P_опт(m) по уровням каждого фактора
    for factor in FACTORS:
        sel = [r for r in sum_e1 if r["factor"] == factor]
        if not sel:
            continue
        t = []
        for r in sel:
            for m in M_CHECKPOINTS:
                if f"p_opt_m{m}_mean" in r:
                    t.append({"factor": factor, "level": r["level"], "m": m,
                              "p_opt_mean": r[f"p_opt_m{m}_mean"],
                              "p_opt_eps95": r[f"p_opt_m{m}_eps95"],
                              "n": r["n_ok"]})
        write_summary_csv(out / f"table_fig_e1_{factor}.csv", t)
        fig, ax = plt.subplots(figsize=(8, 5.5))
        for r in sel:
            ys = [r.get(f"p_opt_m{m}_mean") for m in M_CHECKPOINTS]
            es = [r.get(f"p_opt_m{m}_eps95") for m in M_CHECKPOINTS]
            if all(v is None or (isinstance(v, float) and math.isnan(v)) for v in ys):
                continue
            ax.errorbar(list(M_CHECKPOINTS), ys, yerr=es, marker="o", capsize=3,
                        linewidth=1.4, label=r["level"])
        ax.set_xlabel("число повторных оптических съёмок m")
        ax.set_ylabel("P_опт(m)")
        ax.set_title(f"Э1: {_FACTOR_TITLES[factor]} (95%-й ДИ)")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        paths[f"fig_e1_{factor}"] = _save(fig, out, f"fig_e1_{factor}")

    # Э2: минимальный ресурс до 95 % против интенсивности (A: m, B: k, B: часы)
    fig, axes = plt.subplots(1, len(FACTORS), figsize=(4.6 * len(FACTORS), 5.0),
                             sharey=False)
    for ax, factor in zip(axes, FACTORS):
        sel = sorted([r for r in sum_e2 if r["factor"] == factor],
                     key=lambda r: r["intensity"])
        if not sel:
            ax.axis("off")
            continue
        x = np.arange(len(sel))
        ax.bar(x - 0.2, [r.get("A_res_95_mean", math.nan) for r in sel], 0.18,
               label="A: съёмки m")
        ax.bar(x, [r.get("B_res_95_mean", math.nan) for r in sel], 0.18,
               label="B: кадры k")
        ax.bar(x + 0.2, [r.get("C10_res_95_mean", math.nan) for r in sel], 0.18,
               label="C(10): кадры k")
        ax.set_xticks(x)
        ax.set_xticklabels([r["level"] for r in sel], fontsize=7, rotation=20)
        ax.set_title(_FACTOR_TITLES[factor], fontsize=9)
        ax.grid(True, alpha=0.3, axis="y")
        if factor == FACTORS[0]:
            ax.set_ylabel("минимальный ресурс до 95 %")
            ax.legend(fontsize=8)
    fig.suptitle("Э2: минимальный ресурс достижения полноты 95 % (NaN/0 — недостижимо)")
    fig.tight_layout()
    paths["fig_e2_min_resource"] = _save(fig, out, "fig_e2_min_resource")
    t2 = []
    for r in sum_e2:
        t2.append({"factor": r["factor"], "level": r["level"], "intensity": r["intensity"],
                   "zone": r["zone"], "A_p_95": r.get("A_p_95"),
                   "A_res_95_mean": r.get("A_res_95_mean"),
                   "B_p_95": r.get("B_p_95"), "B_res_95_mean": r.get("B_res_95_mean"),
                   "B_time_h_95_mean": r.get("B_time_h_95_mean"),
                   "C10_p_95": r.get("C10_p_95"), "C10_res_95_mean": r.get("C10_res_95_mean"),
                   "sar_gain_k30_mean": r.get("sar_gain_k30_mean"),
                   "combined_gain_k30_mean": r.get("combined_gain_k30_mean")})
    write_summary_csv(out / "table_fig_e2_zones.csv", t2)
    return paths


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pilot", type=int, default=None,
                        help="пилотный режим: N испытаний на ячейку (Э1 и Э2)")
    parser.add_argument("--reps", type=int, default=None,
                        help="испытаний на ячейку Э1 (по умолчанию 30)")
    parser.add_argument("--reps-e2", type=int, default=None,
                        help="испытаний на ячейку Э2 (по умолчанию 20)")
    parser.add_argument("--series", default="E1,E2", help="список серий через запятую")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output", default=str(ROOT / "output" / "optical_effects"))
    parser.add_argument("--seed-base", type=int, default=SEED_BASE)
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
    reps_e1 = args.pilot if args.pilot is not None else (args.reps or N_REPS_E1)
    reps_e2 = args.pilot if args.pilot is not None else (args.reps_e2 or N_REPS_E2)
    series = {s.strip() for s in args.series.split(",")}
    log(f"СТАРТ optical_effects_study: серии {sorted(series)}, Э1 {reps_e1}/ячейку, "
        f"Э2 {reps_e2}/ячейку, resume={args.resume}, workers={workers}, "
        f"версия пакета {__version__}")

    all_sum_e1: list[dict] = []
    all_sum_e2: list[dict] = []
    n_bad_total = 0

    for name, cells, reps, with_orbital in (
            ("E1", e1_cells(), reps_e1, False),
            ("E2", e2_cells(), reps_e2, True)):
        if name not in series:
            continue
        csv_path = out / f"experiment_{name}_runs.csv"
        done = load_done_keys(csv_path) if args.resume else set()
        if not args.resume and csv_path.exists():
            csv_path.unlink()
        tasks = []
        for cell in cells:
            for rep in range(reps):
                if (cell["factor"], cell["level"], rep) in done:
                    continue
                tasks.append(task_for(cell, rep, args.seed_base, with_orbital))
        log(f"серия {name}: ячеек {len(cells)}, к выполнению {len(tasks)} "
            f"(уже было {len(done)}), орбита={with_orbital}")
        t0 = time.time()
        new_rows: list[dict] = []
        fields: list[str] = []
        if workers <= 1:
            iterator = map(run_cell_task, tasks)
        else:
            pool = ProcessPoolExecutor(max_workers=workers)
            futs = [pool.submit(run_cell_task, t) for t in tasks]
            iterator = (f.result() for f in as_completed(futs))
        try:
            for row in iterator:
                new_rows.append(row)
                for k in _flatten(row):
                    if k not in fields:
                        fields.append(k)
                if len(new_rows) % 25 == 0:
                    log(f"  {name}: {len(new_rows)}/{len(tasks)}, {time.time() - t0:.0f} с")
        finally:
            if workers > 1:
                pool.shutdown()
        log(f"серия {name}: выполнено {len(new_rows)} испытаний за {time.time() - t0:.0f} с")
        append_csv(csv_path, new_rows, fields)
        rows = read_rows(csv_path)
        bad = [r for r in rows if str(r.get("invariants_ok")) not in ("True", "true", "")]
        n_bad_total += len(bad)
        log(f"серия {name}: нарушений инвариантов {len(bad)} из {len(rows)}")
        if name == "E1":
            all_sum_e1 = summarize_e1(rows, cells)
            write_summary_csv(out / "experiment_E1_summary.csv", all_sum_e1)
        else:
            all_sum_e2 = summarize_e2(rows, cells)
            write_summary_csv(out / "experiment_E2_summary.csv", all_sum_e2)

    if all_sum_e1 or all_sum_e2:
        rows_e1 = read_rows(out / "experiment_E1_runs.csv")
        rows_e2 = read_rows(out / "experiment_E2_runs.csv")
        fig_paths = render_figures(out, rows_e1, all_sum_e1, rows_e2, all_sum_e2)
        log(f"графики: {sorted(fig_paths)}")
    else:
        fig_paths = {}

    # Демонстрационный GeoJSON: сценарий со всеми эффектами (маски, тени,
    # рельеф, вода, V₁/U₁) — геометрическое подкрепление графиков.
    try:
        seed_demo = args.seed_base + 999
        district, _ = research_district()
        water = oe.synthetic_water_mask(
            district, np.random.default_rng(np.random.SeedSequence([seed_demo, _WATER_SALT])))
        cfg_demo = oe.EffectsConfig(
            q_min=0.5, with_atmosphere=True, with_cloud_shadow=True,
            with_terrain_shadow=True, with_glint=True,
            sun=oe.SunGeometry(_SUN_AZ, 35.0),
            view=oe.ViewGeometry((_SUN_AZ + 180.0) % 360.0, 35.0), water=water)
        scn_demo = oe.build_effects_scenario({
            "law": _LAW, "q": _Q_SOLID, "rho": 0.0, "seed": seed_demo,
            "m_max": 3, "effects": cfg_demo})
        counts = oe.export_effects_geojson(scn_demo, out / "demo_effects.geojson")
        log(f"GeoJSON демо-сценария demo_effects.geojson: {counts}")
    except Exception as exc:
        log(f"GeoJSON экспорт пропущен: {exc}")

    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                             cwd=ROOT).stdout.strip()
    except Exception:
        sha = "unknown"
    manifest = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_sha": sha, "package_version": __version__,
        "python": sys.version.split()[0], "platform": platform.platform(),
        "protocol": {
            "district": "25×25 км, LocalCRS(55, 60)", "law": _LAW,
            "q_solid_default": _Q_SOLID, "q_min": 0.5, "grid_m": 100.0,
            "m_checkpoints": list(M_CHECKPOINTS), "k_checkpoints": list(K_CHECKPOINTS),
            "thresholds": list(THRESHOLDS),
            "sun_azimuth_deg": _SUN_AZ,
            "frames": {"size_km": 5.0, "azimuths_deg": [30, 120, 210, 300]},
            "orbital": {"sensor_preset": "iceye", "n_satellites": 1, "horizon_h": 24.0,
                        "method": "proposed_cluster"},
            "water": "синтетическая (2 озера, seed сценария; внешние геоданные не используются)",
            "isolation": "в Э1/Э2 включён ровно один фактор на ячейку; сочетания факторов "
                         "поддержаны кодом, но не прогоняются (бэклог)",
            "seed_base": args.seed_base, "reps_e1": reps_e1, "reps_e2": reps_e2,
        },
        "n_invariant_violations": n_bad_total,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
    results = {"summary_e1": all_sum_e1, "summary_e2": all_sum_e2,
               "figures": {k: v["png"] for k, v in fig_paths.items()}}
    (out / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2,
                                                 default=str), encoding="utf-8")
    log("manifest.json и results.json записаны; ИТОГ")


if __name__ == "__main__":
    main()
