"""Стенд статистических экспериментов главы 3: орбитально достижимая полнота
РСА-досъёмки скрытой области (интеграция SRO Generator × plane_sar).

Каждое испытание — независимый сценарий (объекты T по закону размещения +
калиброванная площадная облачность B, q = 0,4) → совместная модель →
потенциальные геометрические кадры → орбитальная модель plane_sar
(группировка, SGP4, пролёты, окна допустимости, планировщик) → метрики:

- ``reachable_pot`` — потенциальный потолок полноты досъёмки C_U (все
  геометрические кадры, без орбитальных ограничений; = 1 по построению
  сетки);
- ``reachable_orb`` — орбитально достижимый потолок C_U (только кадры,
  назначенные планировщиком на реальные пролёты горизонта);
- ``orbit_gap`` — разрыв потенциал/орбита;
- ``c_u_orb_k`` / ``c_u_pot_k`` — полнота при бюджете k кадров
  (k ∈ {10, 30, 70}), жадный отбор с точным учётом перекрытий.

Серии (влияние факторов):
- A: закон размещения объектов T (5 законов), номинальная орбита;
- B: число КА группировки (1, 3, 6, 12);
- C: временные окна и углы наблюдения (C1: горизонт 12/24/48 ч;
  C2: сектор углов визирования 30–45 / 20–55 / 15–60°);
- D: ширина радиолокационного кадра (2,5 / 5 / 10 км);
- E: число доступных кадров (азимуты: 1 / 2 / 4 направления);
- F: извилистость речного русла (curved, K = 1,05 / 1,5 / 2,0 / 2,5);
- G: цена целостности — цель досъёмки «объекты целиком»
  (``target_mode="whole_objects"``, θ = 0,95) по 5 законам; ячейки спарены
  по seed с серией A (та же геометрия, другая цель);
- H: размер кадра (2,5 / 5 / 10 км) при целых объектах; спарено с серией D.

Режим ``whole_objects`` (см. ``orbital_reshoot``): объект, скрытый облаком
хотя бы частично, — цель досъёмки целиком; целевая область
U* = ∪{obj: скрыта часть} ⊇ U; дополнительная метрика — объектная
полнота C_obj(k): доля целевых объектов, покрытых кадрами не менее чем
на θ (объект — неделимая единица интерпретации; мозаика «оптика+РСА по
шву» информационно неполноценна).

Статистика — классическая школа статистических испытаний: M*(n), D̃(n)
(исправленная, n−1), σ̃(n), ε(β=0,95; n), потребный объём испытаний
(`monte_carlo.classical_series` / `required_trials`).

Воспроизводимость: seed сценария = seed_base + cell_index·100000 + rep;
геометрия (соли главы 2) и орбитальная часть (фиксированная эпоха)
детерминированы. Возобновление: --resume пропускает готовые (series, cell,
rep) по CSV.

Запуск:
    .venv/bin/python benchmarks/chapter3_orbital_study.py --quick
    .venv/bin/python benchmarks/chapter3_orbital_study.py --series all --reps 50 --workers 3
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from chapter2_joint_study import (  # noqa: E402
    calibrate_clouds,
    cell_seed,
    generate_targets,
    research_district,
)
from sro_generator.joint_model import JointModelResult, compute_joint_geometry  # noqa: E402
from sro_generator.monte_carlo import classical_series, required_trials  # noqa: E402
from sro_generator.orbital_reshoot import (  # noqa: E402
    GeometricFrameParams,
    OrbitalParams,
    run_orbital_reshoot,
)
from sro_generator.placement import PlacementError  # noqa: E402

SEED_BASE = 20261202
Q_TARGET = 0.4
BETA = 0.95
EPOCH = datetime(2026, 6, 1)
K_METRICS = (10, 30, 70)

LAWS = ("uniform", "cluster", "regular", "linear", "curved")
AZIMUTHS = (30.0, 120.0, 210.0, 300.0)

# (n_planes, per_plane) → 1, 3, 6, 12 КА
CONSTELLATIONS = ((1, 1), (1, 3), (2, 3), (3, 4))
HORIZONS_H = (12.0, 24.0, 48.0)
LOOK_SECTORS = ((30.0, 45.0), (20.0, 55.0), (15.0, 60.0))
FRAME_KMS = (2.5, 5.0, 10.0)
AZ_COUNTS = (1, 2, 4)
SINUOSITIES = (1.05, 1.5, 2.0, 2.5)


def series_cells(series: str) -> list[dict]:
    """Ячейки серии: каждая — конфигурация фактора (остальное — номинал)."""
    nominal = {"law": "uniform", "sinuosity": None, "q": Q_TARGET,
               "n_planes": 1, "per_plane": 1, "horizon_h": 24.0,
               "beta_um": None, "frame_km": 5.0, "n_az": 4,
               "target_mode": "hidden_area", "theta": 0.95}
    cells: list[dict] = []
    if series == "A":
        for law in LAWS:
            cells.append({**nominal, "law": law,
                          "sinuosity": 1.2 if law == "curved" else None,
                          "label": f"law={law}"})
    elif series == "B":
        for np_, pp in CONSTELLATIONS:
            cells.append({**nominal, "n_planes": np_, "per_plane": pp,
                          "label": f"sats={np_ * pp}"})
    elif series == "C":
        for h in HORIZONS_H:
            cells.append({**nominal, "horizon_h": h, "label": f"horizon={h:g}h"})
        for lo, hi in LOOK_SECTORS:
            cells.append({**nominal, "beta_um": (lo, hi),
                          "label": f"look={lo:g}-{hi:g}deg"})
    elif series == "D":
        for f in FRAME_KMS:
            cells.append({**nominal, "frame_km": f, "label": f"frame={f:g}km"})
    elif series == "E":
        for n_az in AZ_COUNTS:
            cells.append({**nominal, "n_az": n_az, "label": f"azimuths={n_az}"})
    elif series == "F":
        for s in SINUOSITIES:
            cells.append({**nominal, "law": "curved", "sinuosity": s,
                          "label": f"K={s:g}"})
    elif series == "G":
        # цена целостности: те же сценарии, что в серии A (спаренные seed),
        # но цель — объекты целиком (whole_objects, θ = 0,95)
        for law in LAWS:
            cells.append({**nominal, "law": law,
                          "sinuosity": 1.2 if law == "curved" else None,
                          "target_mode": "whole_objects",
                          "label": f"whole:{law}"})
    elif series == "H":
        # размер кадра при целых объектах: те же сценарии, что в серии D
        for f in FRAME_KMS:
            cells.append({**nominal, "frame_km": f,
                          "target_mode": "whole_objects",
                          "label": f"whole:frame={f:g}km"})
    else:
        raise ValueError(f"Неизвестная серия: {series}")
    return cells


def _curve_at(curve: list[dict], k: int, key: str = "c_u") -> float:
    """Значение метрики кривой при k (последняя точка с k' ≤ k)."""
    val = 0.0
    for row in curve:
        if row["k"] > k:
            break
        val = row.get(key, 0.0)
    return val


def run_scenario(task: dict) -> dict:
    """Одно испытание: сценарий → совместная модель → орбитальный цикл."""
    started = time.perf_counter()
    cell = task["cell"]
    seed = task["seed"]
    district, local = research_district()

    targets, _ = generate_targets(cell["law"], district, seed, cell.get("sinuosity"))
    obstacles, q_actual, n_clouds, _adj, _ret = calibrate_clouds(
        cell["q"], district, seed + 7777)
    geom = compute_joint_geometry(targets.objects, obstacles.objects)
    joint = JointModelResult(district=district, targets=targets, obstacles=obstacles,
                             geometry=geom, target_seed=seed, obstacle_seed=seed + 7777)

    beta_um = cell.get("beta_um")
    orbital = OrbitalParams(
        n_planes=int(cell["n_planes"]), per_plane=int(cell["per_plane"]),
        epoch=EPOCH, horizon_h=float(cell["horizon_h"]),
        beta_um_min=(beta_um[0] if beta_um else None),
        beta_um_max=(beta_um[1] if beta_um else None))
    frames_cfg = GeometricFrameParams(
        frame_km=float(cell["frame_km"]),
        azimuths_deg=AZIMUTHS[: int(cell["n_az"])])
    res = run_orbital_reshoot(joint, local, orbital, frames_cfg,
                              k_checkpoints=K_METRICS,
                              target_mode=cell.get("target_mode", "hidden_area"),
                              theta=float(cell.get("theta", 0.95)))

    row = {
        "series": task["series"], "cell": task["cell_index"], "rep": task["rep"],
        "seed": seed, "label": cell["label"], "law": cell["law"],
        "sinuosity": cell.get("sinuosity") or "", "q_target": cell["q"],
        "q_actual": round(q_actual, 4), "n_clouds": n_clouds,
        "n_satellites": int(cell["n_planes"]) * int(cell["per_plane"]),
        "horizon_h": cell["horizon_h"],
        "beta_um": (f"{beta_um[0]:g}-{beta_um[1]:g}" if beta_um else "20-55"),
        "frame_km": cell["frame_km"], "n_az": cell["n_az"],
        "target_mode": cell.get("target_mode", "hidden_area"),
        "theta": cell.get("theta", 0.95),
        "n_target_objects": res.n_target_objects,
        "p_skr": round(geom.p_skr, 6),
        "area_u_m2": round(res.area_u_m2, 1),
        "n_passes": res.n_passes,
        "n_candidate_frames": sum(1 for f in res.frames if f.area_u_m2 > 0),
        "n_feasible_frames": sum(1 for f in res.frames if f.feasible),
        "reachable_pot": round(res.reachable_pot, 6),
        "reachable_orb": round(res.reachable_orb, 6),
        "orbit_gap": round(res.reachable_pot - res.reachable_orb, 6),
        "duration_s": round(time.perf_counter() - started, 2),
    }
    for k in K_METRICS:
        row[f"c_u_pot_k{k}"] = round(_curve_at(res.curve_pot, k), 6)
        row[f"c_u_orb_k{k}"] = round(_curve_at(res.curve_orb, k), 6)
        row[f"c_obj_orb_k{k}"] = round(_curve_at(res.curve_orb, k, "c_obj"), 6) \
            if res.curve_orb and "c_obj" in res.curve_orb[0] else ""
        row[f"c_obj_pot_k{k}"] = round(_curve_at(res.curve_pot, k, "c_obj"), 6) \
            if res.curve_pot and "c_obj" in res.curve_pot[0] else ""
    if geom.area_reshoot_m2 <= 0.0:
        # S(U) = 0: полнота досъёмки неприменима (как not_applicable главы 2),
        # а не 0 — иначе редкие «облако мимо объектов» сценарии смещают среднее
        for key in ("reachable_pot", "reachable_orb", "orbit_gap"):
            row[key] = ""
        for k in K_METRICS:
            row[f"c_u_pot_k{k}"] = ""
            row[f"c_u_orb_k{k}"] = ""
            row[f"c_obj_orb_k{k}"] = ""
            row[f"c_obj_pot_k{k}"] = ""
    return row


# ---------------------------------------------------------------------------
# Сводная статистика (классическая школа)
# ---------------------------------------------------------------------------

def summarize_series(rows: list[dict]) -> list[dict]:
    """По каждой ячейке: M*(n), D̃(n), σ̃(n), ε(0.95, n) для reachable_orb и orbit_gap."""
    out = []
    by_cell: dict[tuple, list[dict]] = {}
    for r in rows:
        by_cell.setdefault((r["series"], r["cell"], r["label"]), []).append(r)
    for (series, cell, label), rs in sorted(by_cell.items(), key=lambda x: (x[0][0], int(x[0][1]))):
        row = {"series": series, "cell": cell, "label": label, "n": len(rs)}
        for metric in ("reachable_orb", "orbit_gap", "c_u_orb_k30", "c_obj_orb_k30",
                       "reachable_pot", "n_feasible_frames", "n_passes"):
            vals = [float(r[metric]) for r in rs if str(r[metric]) not in ("", "nan")]
            if not vals:
                for suf in ("mean", "sigma", "eps", "ci_lo", "ci_hi"):
                    row[f"{metric}_{suf}"] = ""
                continue
            arr = np.asarray(vals, float)
            row[f"{metric}_mean"] = round(float(arr.mean()), 6)
            if len(arr) >= 3:
                cs = classical_series(vals, BETA)
                last = cs[-1]
                row[f"{metric}_sigma"] = round(last["sigma_tilde"], 6)
                row[f"{metric}_eps"] = round(last["epsilon"], 6)
                row[f"{metric}_ci_lo"] = round(last["ci_low"], 6)
                row[f"{metric}_ci_hi"] = round(last["ci_high"], 6)
            else:
                row[f"{metric}_sigma"] = row[f"{metric}_eps"] = ""
                row[f"{metric}_ci_lo"] = row[f"{metric}_ci_hi"] = ""
        sig = row.get("reachable_orb_sigma")
        if isinstance(sig, float) and sig > 0:
            req = required_trials(sig, 0.01, BETA)
            row["required_n_eps0.01"] = req["n_required"]
        else:
            row["required_n_eps0.01"] = ""
        out.append(row)
    return out


FIELDNAMES = [
    "series", "cell", "rep", "seed", "label", "law", "sinuosity", "q_target",
    "q_actual", "n_clouds", "n_satellites", "horizon_h", "beta_um", "frame_km",
    "n_az", "target_mode", "theta", "n_target_objects", "p_skr", "area_u_m2",
    "n_passes", "n_candidate_frames",
    "n_feasible_frames", "reachable_pot", "reachable_orb", "orbit_gap",
] + [f"{m}_k{k}" for k in K_METRICS
     for m in ("c_u_pot", "c_u_orb", "c_obj_pot", "c_obj_orb")] + ["duration_s"]


def load_done(path: Path) -> set:
    if not path.exists():
        return set()
    with open(path, newline="", encoding="utf-8") as f:
        return {(r["series"], r["cell"], r["rep"]) for r in csv.DictReader(f)}


def append_rows(path: Path, rows: list[dict]) -> None:
    exists = path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDNAMES, extrasaction="ignore")
        if not exists:
            w.writeheader()
        w.writerows(rows)


def _worker(task):
    try:
        return run_scenario(task), None
    except (PlacementError, ValueError) as exc:
        return None, f"{task['series']}/{task['cell_index']}/rep{task['rep']}: {exc}"


def render_summary_figures(out: Path, summary: list[dict]) -> dict:
    """Итоговые графики по сериям: орбитальная полнота и разрыв (M* ± ε)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paths = {}
    by_series: dict[str, list[dict]] = {}
    for r in summary:
        by_series.setdefault(r["series"], []).append(r)
    titles = {"A": "A: закон размещения объектов", "B": "B: число КА группировки",
              "C": "C: временные окна и углы наблюдения", "D": "D: размер РСА-кадра",
              "E": "E: число доступных кадров (азимуты)", "F": "F: извилистость русла",
              "G": "G: цель — объекты целиком (θ = 0,95)",
              "H": "H: размер кадра при целых объектах"}
    for s, rows in sorted(by_series.items()):
        rows = sorted(rows, key=lambda r: int(r["cell"]))
        labels = [r["label"] for r in rows]
        x = np.arange(len(rows))
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        for ax, metric, name in (
                (axes[0], "reachable_orb", "Орбитально достижимая полнота C_U"),
                (axes[1], "orbit_gap", "Разрыв потенциал/орбита")):
            m = [float(r[f"{metric}_mean"]) for r in rows]
            e = [float(r[f"{metric}_eps"]) if r[f"{metric}_eps"] != "" else 0.0
                 for r in rows]
            ax.bar(x, m, yerr=e, capsize=4, color="tab:blue", alpha=0.75)
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
            ax.set_title(name, fontsize=10)
            ax.grid(axis="y", alpha=0.3)
        fig.suptitle(f"Серия {titles.get(s, s)} (M* ± ε, β = 0,95)", fontsize=11)
        fig.tight_layout()
        for ext in ("png", "svg"):
            p = out / f"fig_series_{s}.{ext}"
            fig.savefig(p, dpi=300 if ext == "png" else None)
            paths[f"fig_series_{s}_{ext}"] = str(p)
        plt.close(fig)
    return paths


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--series", default="all",
                    help="A|B|C|D|E|F или all (через запятую тоже можно)")
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--quick", action="store_true", help="дымовой прогон: reps=3")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--seed-base", type=int, default=SEED_BASE)
    ap.add_argument("--output", default="output/chapter3_orbital")
    args = ap.parse_args()

    reps = 3 if args.quick else args.reps
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    runs_csv = out / "experiment_runs.csv"
    log_path = out / "run_log.md"

    series_list = (["A", "B", "C", "D", "E", "F", "G", "H"] if args.series == "all"
                   else [s.strip().upper() for s in args.series.split(",")])

    done = load_done(runs_csv) if args.resume else set()
    tasks = []
    for s in series_list:
        for ci, cell in enumerate(series_cells(s)):
            for rep in range(reps):
                if (s, str(ci), str(rep)) in done:
                    continue
                tasks.append({"series": s, "cell_index": ci, "cell": cell,
                              "rep": rep, "seed": cell_seed(args.seed_base, ci, rep)})

    t0 = time.time()
    errors: list[str] = []
    all_rows: list[dict] = []
    print(f"chapter3: серий {len(series_list)}, испытаний к запуску {len(tasks)} "
          f"(reps={reps}, workers={args.workers})")
    if args.workers > 1:
        import multiprocessing as mp
        with mp.Pool(args.workers) as pool:
            for i, (row, err) in enumerate(pool.imap_unordered(_worker, tasks, chunksize=1)):
                if err:
                    errors.append(err)
                else:
                    all_rows.append(row)
                    append_rows(runs_csv, [row])
                if (i + 1) % 25 == 0:
                    print(f"  {i + 1}/{len(tasks)} ({time.time() - t0:.0f} с)")
    else:
        for i, task in enumerate(tasks):
            row, err = _worker(task)
            if err:
                errors.append(err)
            else:
                all_rows.append(row)
                append_rows(runs_csv, [row])
            if (i + 1) % 10 == 0:
                print(f"  {i + 1}/{len(tasks)} ({time.time() - t0:.0f} с)")

    # сводка — по полному CSV (учитывает resume)
    with open(runs_csv, newline="", encoding="utf-8") as f:
        full_rows = list(csv.DictReader(f))
    summary = summarize_series(full_rows)
    if summary:
        sum_path = out / "summary_cells.csv"
        with open(sum_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
            w.writeheader()
            w.writerows(summary)
    (out / "summary_cells.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    if summary:
        try:
            render_summary_figures(out, summary)
        except Exception as exc:  # графики не должны терять численные результаты
            errors.append(f"figures: {exc}")

    with open(log_path, "a", encoding="utf-8") as f:
        f.write(f"\n## {datetime.now().isoformat(timespec='seconds')}\n\n")
        f.write(f"- серии: {','.join(series_list)}, reps={reps}, испытаний: {len(tasks)}, "
                f"ошибок: {len(errors)}, время: {time.time() - t0:.0f} с\n")
        for e in errors[:50]:
            f.write(f"- ОШИБКА: {e}\n")
    print(f"chapter3: готово за {time.time() - t0:.0f} с, ошибок {len(errors)}; "
          f"артефакты в {out}")


if __name__ == "__main__":
    main()
