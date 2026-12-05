"""Графический интерфейс SRO Generator (Streamlit).

Шесть вкладок:
1. «Генерация СРО» — настройка района и объектов, воспроизводимая генерация
   (seed), визуализация района, объектов, облачности и кадров досъёмки РСА,
   расчёт геометрической полноты покрытия (G — район, C — скрытые объекты).
2. «Статистическое исследование» — оценивание математического ожидания и
   дисперсии геометрической полноты покрытия района методом статистических
   испытаний (M*(n), D̃(n), σ̃(n), ε(β,n), пять обязательных графиков).
3. «Модель объектов съёмки» — четыре закона пространственного размещения
   целевых объектов (равномерно-случайное, групповое, регулярное, линейное),
   визуализация, геометрические характеристики, экспорт GeoJSON/JSON
   (sro_generator/target_model.py).
4. «Статистическое исследование объектов съёмки» — проверка законов
   размещения: n независимых реализаций каждого закона, F*(r) с имитационным
   эталоном и кривой Рэлея, сравнение по R/I/R_b, сходимость M*(n), D̃(n),
   ε(β,n), две таблицы, шесть обязательных графиков (PNG/SVG).
5. «Совместная модель района ДЗЗ» — объекты T и препятствия оптической
   съёмке B на одном районе с независимыми seed; U = T ∩ B, P_опт, P_скр,
   классификация видимости, карта слоёв и экспорт GeoJSON/JSON
   (sro_generator/joint_model.py).
6. «Орбитальная модель РСА-досъёмки» — полный цикл: скрытая область
   U = T ∩ B совместной модели → потенциальные геометрические кадры РСА →
   орбитальная модель plane_sar (группировка КА, SGP4, пролёты, окна
   допустимости, планировщик) → орбитально допустимые кадры → полнота
   досъёмки C_U(k): потенциальная против орбитально достижимой
   (sro_generator/orbital_reshoot.py, sro_generator/orbital/).

Исследовательские стенды — в benchmarks/ (convergence_analysis.py,
monte_carlo_convergence.py, cloud_coverage_analysis.py); вычислительные
функции сохранены в sro_generator/convergence.py, sro_generator/monte_carlo.py
и sro_generator/target_model.py.

Запуск: streamlit run app.py
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from sro_generator.config import ConfigError, ScenarioConfig
from sro_generator.generator import generate_scenario
from sro_generator.geometry import LocalCRS, build_district_polygon
from sro_generator.monte_carlo import (
    classical_series,
    k_sweep,
    render_classical_charts,
    required_trials,
    run_monte_carlo_experiment,
    MonteCarloParams,
)
from sro_generator.placement import PlacementError
from sro_generator.orbital_reshoot import (
    GeometricFrameParams,
    OrbitalParams,
    run_orbital_reshoot,
)
from sro_generator.joint_model import (
    export_joint_geojson,
    generate_joint_model,
    joint_summary,
    render_joint_map,
)
from sro_generator.target_model import (
    MODEL_TITLES_RU,
    MODELS,
    TARGET_MODELS,
    SpatialModelParams,
    collect_nn_samples,
    export_target_geojson,
    generate_target_objects,
    load_curve_geojson,
    realization_metrics,
    render_statistics_charts,
    run_curved_line_study,
    run_target_model_study,
    sample_skewness,
    write_curved_line_csv,
    write_curved_line_json,
)

st.set_page_config(page_title="SRO Generator 2.5", layout="wide")
st.title("SRO Generator 2.5 — генерация СРО, пространственные модели и досъёмка РСА")

with st.sidebar:
    st.header("Район")
    name = st.text_input("Имя сценария", "random_district_demo")
    center_lat = st.number_input("Центр: широта", value=55.0, format="%.6f")
    center_lon = st.number_input("Центр: долгота", value=60.0, format="%.6f")
    width_unit = st.selectbox("Единицы размера", ["км", "м"])
    factor = 1.0 if width_unit == "км" else 0.001
    width = st.number_input(f"Ширина района, {width_unit}", value=100.0, min_value=0.001) * factor
    height = st.number_input(f"Высота района, {width_unit}", value=90.0, min_value=0.001) * factor
    rotation = st.number_input("Азимут поворота района, град", value=0.0)

    st.header("Объекты")
    count = st.number_input("Число объектов", value=25, min_value=1, step=1)
    col1, col2 = st.columns(2)
    vertices_min = col1.number_input("Вершин мин", value=3, min_value=3, max_value=10, step=1)
    vertices_max = col2.number_input("Вершин макс", value=10, min_value=3, max_value=10, step=1)
    area_unit = st.selectbox("Единицы площади", ["км²", "га", "м²"])
    area_factor = {"км²": 1e6, "га": 1e4, "м²": 1.0}[area_unit]
    area_min = st.number_input(f"Площадь мин, {area_unit}", value=0.5, min_value=0.000001) * area_factor
    area_max = st.number_input(f"Площадь макс, {area_unit}", value=5.0, min_value=0.000001) * area_factor
    irregularity = st.slider("Нерегулярность формы (0–1)", 0.0, 1.0, 0.35)
    rot_min = st.number_input("Поворот объекта мин, град", value=0.0)
    rot_max = st.number_input("Поворот объекта макс, град", value=360.0)
    max_aspect = st.number_input("Предельное отношение сторон", value=2.5, min_value=1.01)

    st.header("Размещение")
    dist_unit = st.selectbox("Единицы расстояний", ["м", "км"])
    dist_factor = 1.0 if dist_unit == "м" else 1000.0
    min_distance = st.number_input(f"Мин. расстояние между объектами, {dist_unit}", value=500.0) * dist_factor
    boundary_margin = st.number_input(f"Отступ от границы, {dist_unit}", value=100.0) * dist_factor
    allow_overlap = st.checkbox("Разрешить пересечения", value=False)
    max_overlap = st.slider("Макс. доля перекрытия", 0.0, 1.0, 0.0, disabled=not allow_overlap)
    max_attempts = st.number_input("Макс. попыток на объект", value=10000, min_value=1, step=1000)

    st.header("Атрибуты")
    class_labels = st.multiselect("Категории объектов", ["warehouse", "industrial", "transport", "energy", "agro"],
                                  default=["warehouse", "industrial", "transport"])
    pr_min = st.number_input("Приоритет мин", value=1, min_value=1, step=1)
    pr_max = st.number_input("Приоритет макс", value=5, min_value=1, step=1)
    deadline_choices = st.multiselect("Директивные сроки, ч", [12, 24, 30, 48, 72], default=[30, 48])
    resolution_choices = st.multiselect("Разрешение, м", [0.3, 0.5, 1.0, 2.0, 5.0], default=[0.5, 1.0])

    st.header("Кадры РСА")
    frames_enabled = st.checkbox("Строить кадры-кандидаты", value=True)
    along_km = st.number_input("Размер вдоль трассы, км", value=5.0, min_value=0.1)
    cross_km = st.number_input("Размер поперёк трассы, км", value=5.0, min_value=0.1)
    azimuths = st.text_input("Азимуты пролёта, град (через запятую)", "194.0, 346.0")

    st.header("Облачность и досъёмка")
    cloud_fraction = st.slider("Доля объектов, недоступных оптике (облачность)", 0.0, 1.0, 0.4)

    st.header("Воспроизводимость")
    seed = st.number_input("Стартовое число генератора случайных чисел (базовое, целое ≥ 0)", value=42, min_value=0, step=1)

    st.header("Вычисления")
    workers = st.number_input(
        "Параллельных потоков",
        value=min(4, os.cpu_count() or 1),
        min_value=1, max_value=32, step=1,
    )


def parse_float_list(text: str, name: str) -> list[float]:
    """Разобрать список вещественных чисел через запятую/пробел."""
    parts = [p for p in text.replace(",", " ").split() if p]
    if not parts:
        raise ValueError(f"{name}: список не должен быть пустым.")
    try:
        return [float(p) for p in parts]
    except ValueError as exc:
        raise ValueError(f"{name}: все элементы должны быть числами.") from exc


def parse_manual_centers(df) -> tuple[list[dict], list[str]]:
    """Разобрать таблицу ручных центров; вернуть (центры, ошибки)."""
    manual_centers, errors, seen = [], [], set()
    for idx, row in df.iterrows():
        oid = str(row.get("object_id") or "").strip()
        lat, lon = row.get("latitude"), row.get("longitude")
        if not oid and pd.isna(lat) and pd.isna(lon):
            continue
        if not oid:
            errors.append(f"Строка {idx + 1}: заполните object_id.")
            continue
        if oid in seen:
            errors.append(f"Строка {idx + 1}: дублирующийся object_id «{oid}».")
            continue
        seen.add(oid)
        try:
            manual_centers.append({"object_id": oid, "latitude": float(lat), "longitude": float(lon)})
        except (TypeError, ValueError):
            errors.append(f"Строка {idx + 1}: latitude/longitude должны быть числами.")
    return manual_centers, errors


def build_config(manual_centers: list[dict]) -> dict:
    """Собрать конфигурацию из параметров сайдбара."""
    return {
        "name": name,
        "seed": int(seed),
        "district": {
            "center_lat": center_lat,
            "center_lon": center_lon,
            "width_km": width,
            "height_km": height,
            "rotation_deg": rotation,
        },
        "objects": {
            "count": int(count),
            "vertices_min": int(vertices_min),
            "vertices_max": int(vertices_max),
            "area_min_m2": area_min,
            "area_max_m2": area_max,
            "irregularity": irregularity,
            "rotation_min_deg": rot_min,
            "rotation_max_deg": rot_max,
            "max_aspect_ratio": max_aspect,
        },
        "placement": {
            "mode": "random",
            "min_distance_m": min_distance,
            "boundary_margin_m": boundary_margin,
            "allow_overlap": allow_overlap,
            "max_overlap_fraction": max_overlap if allow_overlap else 0.0,
            "max_attempts_per_object": int(max_attempts),
            "manual_centers": manual_centers,
        },
        "attributes": {
            "class_labels": class_labels,
            "priority_min": int(pr_min),
            "priority_max": int(pr_max),
            "deadline_choices_h": [float(d) for d in deadline_choices] or [30.0],
            "resolution_choices_m": [float(r) for r in resolution_choices] or [1.0],
        },
        "frames": {
            "enabled": frames_enabled,
            "along_track_km": along_km,
            "cross_track_km": cross_km,
            "pass_azimuths_deg": [float(a) for a in azimuths.split(",") if a.strip()] if frames_enabled else [],
        },
    }


def render_preview_cloud(scenario, hidden_flags, frames_selected, path, show_frames=True, labels=True):
    """Район, объекты (скрытые от оптики — серым со штриховкой), кадры досъёмки."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon as MplPolygon

    fig, ax = plt.subplots(figsize=(10, 10))
    dx, dy = scenario.district_local.exterior.xy
    ax.plot(dx, dy, "k-", linewidth=1.5, label="Район")
    colors = plt.cm.tab20.colors
    sel_ids = set(frames_selected)
    for i, o in enumerate(scenario.objects):
        x, y = o.geometry.exterior.xy
        if hidden_flags[i]:
            patch = MplPolygon(list(zip(x, y)), closed=True, facecolor="0.75",
                               edgecolor="0.3", hatch="///", alpha=0.85,
                               label="объект недоступен оптике" if i == int(np.argmax(hidden_flags)) else None)
        else:
            patch = MplPolygon(list(zip(x, y)), closed=True, facecolor=colors[i % len(colors)],
                               edgecolor="black", linewidth=0.6, alpha=0.8,
                               label="объект доступен оптике" if not any(hidden_flags[:i]) else None)
        ax.add_patch(patch)
        if labels:
            cx, cy = o.center.x, o.center.y
            ax.annotate(o.object_id, (cx, cy), fontsize=7, ha="center", va="center")
    if show_frames:
        for f in scenario.frames:
            x, y = f.geometry.exterior.xy
            selected = f.frame_id in sel_ids
            ax.plot(x, y, color="#d62728" if selected else "#1f77b4",
                    linewidth=1.8 if selected else 0.7,
                    linestyle="-" if selected else "--",
                    alpha=0.95 if selected else 0.35,
                    label="кадр досъёмки (план)" if selected and f.frame_id == frames_selected[0] else
                          ("кадр-кандидат" if f.frame_id == scenario.frames[0].frame_id else None))
    ax.set_aspect("equal")
    ax.autoscale_view()
    ax.set_xlabel("x, м (локальная СК)")
    ax.set_ylabel("y, м (локальная СК)")
    ax.set_title(f"Район «{scenario.config.name}», стартовое число {scenario.config.seed}")
    ax.grid(True, alpha=0.3)
    handles, lbls = ax.get_legend_handles_labels()
    by_label = dict(zip(lbls, handles))
    if by_label:
        ax.legend(by_label.values(), by_label.keys(), fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


tab_gen, tab_stat, tab_model, tab_model_stat, tab_joint, tab_orb, tab_cmp = st.tabs(
    ["Генерация СРО", "Статистическое исследование", "Модель объектов съёмки",
     "Статистическое исследование объектов съёмки", "Совместная модель района ДЗЗ",
     "Орбитальная модель РСА-досъёмки", "Сравнение стратегий досъёмки"])

# ---------------------------------------------------------------------------
# Вкладка 1. Генерация СРО
# ---------------------------------------------------------------------------
with tab_gen:
    st.subheader("Генерация района со случайными объектами (СРО)")
    st.caption(
        "Один прогон: детерминированная генерация из стартового числа. Облачность — независимая "
        "бинарная маска «объект недоступен оптике»; кадры РСА — план досъёмки "
        "(запланированные наблюдения, не выполненные съёмки). Красным выделены "
        "кадры плана, серым со штриховкой — объекты под облачностью."
    )
    centers_df = st.data_editor(
        pd.DataFrame(columns=["object_id", "latitude", "longitude"]),
        num_rows="dynamic",
        key="manual_centers",
    )
    gen_k, gen_sel = 30, "greedy"
    show_frames = st.checkbox("Показывать кадры на рисунке", value=True) if frames_enabled else False
    show_labels = st.checkbox("Подписи object_id", value=True)

    if st.button("Сгенерировать", type="primary"):
        manual_centers, errors = parse_manual_centers(centers_df)
        if errors:
            for e in errors:
                st.error(e)
            st.stop()
        config_dict = build_config(manual_centers)
        try:
            config = ScenarioConfig.model_validate(config_dict)
        except ConfigError as exc:
            st.error(f"Ошибка конфигурации: {exc}")
            st.stop()

        with st.spinner("Генерация и расчёт полноты…"):
            try:
                scenario = generate_scenario(config)
            except PlacementError as exc:
                st.error(f"Ошибка размещения: {exc}")
                st.stop()
            if frames_enabled:
                params = MonteCarloParams(
                    experiments=2, iterations=int(gen_k), checkpoints=(2,),
                    cloud_fraction=float(cloud_fraction), selection=gen_sel,
                )
                exp = run_monte_carlo_experiment(config, params, int(seed))
                scenario2 = generate_scenario(
                    ScenarioConfig.model_validate({**config_dict, "seed": exp["seed"]})
                )
                mask_rng = np.random.default_rng(np.random.SeedSequence([exp["seed"], 20261126]))
                hidden = list(mask_rng.random(len(scenario2.objects)) < cloud_fraction)
                preview = render_preview_cloud(scenario2, hidden, exp["frames_selected"],
                                               "/tmp/sro_preview.png", show_frames, show_labels)
                g_val, c_val = exp["final_geometric_completeness"], exp["hidden_objects_coverage"]
                optical = exp["optical_district_coverage"]
            else:
                hidden = [False] * len(scenario.objects)
                preview = render_preview_cloud(scenario, hidden, [],
                                               "/tmp/sro_preview.png", False, show_labels)
                g_val = c_val = optical = None

        col_l, col_r = st.columns([3, 2])
        with col_l:
            st.image(str(preview), caption=f"Район «{config.name}», стартовое число {config.seed}")
        areas = [o.area_m2 for o in scenario.objects]
        with col_r:
            st.subheader("Сводка")
            st.metric("Число объектов", len(scenario.objects))
            st.metric("Кадров-кандидатов", len(scenario.frames))
            st.metric("Площадь объектов, м²", f"{min(areas):,.0f} – {max(areas):,.0f}")
            st.metric("Вершин (мин–макс)", f"{min(o.vertex_count for o in scenario.objects)} – "
                                            f"{max(o.vertex_count for o in scenario.objects)}")
            st.metric("Под облачностью", f"{sum(hidden)} из {len(hidden)}")
            if g_val is not None:
                st.metric("Оптическое покрытие района", f"{optical:.4f}")
                st.metric("Полнота досъёмки скрытых C", f"{c_val:.4f}")
                st.metric("Итоговая полнота района G", f"{g_val:.4f}")
            st.metric("Доля ручных центров",
                      f"{sum(1 for o in scenario.objects if o.coordinate_fixed) / len(scenario.objects):.0%}")
            for w in scenario.warnings:
                st.warning(w)

        st.subheader("Атрибуты объектов")
        st.dataframe(pd.DataFrame([
            {
                "object_id": o.object_id,
                "class_label": o.class_label,
                "area_m2": round(o.area_m2, 1),
                "vertex_count": o.vertex_count,
                "priority": o.priority,
                "deadline_h": o.deadline_h,
                "resolution_m": o.resolution_m,
                "placement_mode": o.placement_mode,
                "coordinate_fixed": o.coordinate_fixed,
                "center_lat": round(scenario.local.to_lonlat(o.center.x, o.center.y)[1], 6),
                "center_lon": round(scenario.local.to_lonlat(o.center.x, o.center.y)[0], 6),
            }
            for o in scenario.objects
        ]))

        buf = io.BytesIO()
        with open(preview, "rb") as f:
            buf.write(f.read())
        st.download_button("Скачать preview.png", buf.getvalue(), file_name="preview.png",
                           mime="image/png")

# ---------------------------------------------------------------------------
# Вкладка 2. Статистическое исследование
# ---------------------------------------------------------------------------
with tab_stat:
    st.subheader("Оценивание математического ожидания и дисперсии геометрической "
                 "полноты покрытия района при досъёмке средствами РСА ДЗЗ "
                 "методом статистических испытаний")
    st.caption(
        "Каждое испытание — новая случайная конфигурация объектов СРО со своим стартовым числом; "
        "облачность скрывает часть объектов от оптики, алгоритм досъёмки РСА строит "
        "план из K кадров. Реализация случайной величины xᵢ — геометрическая полнота "
        "покрытия G итогового плана. Графики 1–4 — сходимость статистических оценок "
        "при росте объёма испытаний n (фиксированный K); график 5 — сходимость "
        "алгоритма планирования при росте числа итераций K (фиксированный n). "
        "K — число итераций алгоритма, не число пролётов КА."
    )

    sc1, sc2, sc3 = st.columns(3)
    n_trials = sc1.number_input("Число статистических испытаний n", value=200, min_value=3,
                                max_value=5000, step=50)
    beta = sc2.selectbox("Надёжность β", [0.90, 0.95, 0.99], index=1)
    epsilon0 = sc3.number_input("Заданная точность ε₀", value=0.01, min_value=0.0001,
                                format="%.4f")
    sc4, sc5, sc6 = st.columns(3)
    k_fixed = sc4.number_input("Число итераций алгоритма K", value=70, min_value=1, max_value=300, step=5)
    selection = sc5.selectbox("Алгоритм досъёмки", ["greedy", "softmax"], key="stat_sel")
    k_grid = sc6.multiselect("Сетка K для графика 5", [5, 10, 20, 30, 50, 70],
                             default=[5, 10, 20, 30, 50, 70])
    if not k_grid:
        st.error("Выберите хотя бы одно значение K для сетки.")
        st.stop()
    k_values = tuple(sorted({int(k) for k in k_grid} | {int(k_fixed)}))

    if st.button("Провести статистические испытания", type="primary"):
        config_dict = build_config([])
        try:
            config = ScenarioConfig.model_validate(config_dict)
        except ConfigError as exc:
            st.error(f"Ошибка конфигурации: {exc}")
            st.stop()
        if not config.frames.enabled:
            st.error("Включите кадры РСА (панель «Кадры РСА» слева).")
            st.stop()

        progress = st.progress(0.0, text="Статистические испытания…")
        sweep = k_sweep(
            config,
            cloud_fraction=float(cloud_fraction),
            k_values=k_values,
            selection=selection,
            experiments=int(n_trials),
            seed_start=0,
            beta=float(beta),
            workers=int(workers),
            keep_runs=True,
            progress=lambda done, total: progress.progress(
                done / total, text=f"Испытаний завершено: {done}/{total}"),
        )
        progress.empty()
        st.session_state["stat_sweep"] = sweep
        st.session_state["stat_k_fixed"] = int(k_fixed)
        st.session_state["stat_beta"] = float(beta)
        st.session_state["stat_eps0"] = float(epsilon0)

    sweep = st.session_state.get("stat_sweep")
    if sweep:
        k_fixed = st.session_state["stat_k_fixed"]
        beta = st.session_state["stat_beta"]
        epsilon0 = st.session_state["stat_eps0"]
        if k_fixed not in sweep:
            st.error(f"K = {k_fixed} отсутствует в сетке исследования.")
            st.stop()
        g_values = [r["final_geometric_completeness"] for r in sweep[k_fixed]["runs"]]
        series = classical_series(g_values, beta=beta)
        n_req = required_trials(series[-1]["sigma_tilde"], epsilon0, beta)

        out_dir = tempfile.mkdtemp(prefix="sro_stat_")
        chart_paths = render_classical_charts(series, sweep, beta, epsilon0, out_dir)

        st.markdown("**Итоговые оценки** "
                    f"(n = {series[-1]['n']}, β = {beta:.2f}, K = {k_fixed}, "
                    f"облачность {cloud_fraction:.0%}, алгоритм {selection})")
        final = series[-1]
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("M*(n)", f"{final['m_star']:.4f}")
        m2.metric("D̃(n)", f"{final['d_tilde']:.3g}")
        m3.metric("σ̃(n)", f"{final['sigma_tilde']:.4f}")
        m4.metric("ε(β,n)", f"{final['epsilon']:.4f}")
        m5.metric("n для ε₀", f"≥ {n_req['n_required']}")
        st.caption(
            f"Доверительный интервал математического ожидания: "
            f"I(β={beta:.2f}, n) = [{final['ci_low']:.4f}; {final['ci_high']:.4f}]. "
            f"Потребный объём испытаний (пилотная нормальная оценка): "
            f"n ≥ (z·σ̃/ε₀)² = {n_req['n_required']}. {n_req['note']}"
        )

        _chart_captions = {
            "stat_m_star.png": (
                "График 1. Средняя полнота покрытия M*(n) по мере накопления испытаний. "
                "Каждое испытание — новый случайный сценарий; линия M*(n) стабилизируется, "
                "пунктирная зона — 95 %-й доверительный интервал: чем она уже, тем точнее оценка."),
            "stat_d_tilde.png": (
                "График 2. Дисперсия D̃(n) — насколько сильно различается полнота между "
                "случайными сценариями. Стабилизация линии означает, что числа испытаний "
                "уже достаточно для устойчивой оценки разброса."),
            "stat_sigma_tilde.png": (
                "График 3. СКО σ̃(n) = √D̃(n) — типичное отклонение полноты одного "
                "испытания от среднего, в тех же единицах, что и полнота G."),
            "stat_epsilon.png": (
                "График 4. Погрешность оценки среднего ε(β,n) — на сколько может "
                "ошибаться M* при доверии β. Убывает примерно как 1/√n; пересечение "
                "с заданной ε₀ даёт потребный объём испытаний."),
            "stat_convergence_k.png": (
                "График 5. Рост полноты с числом кадров досъёмки K (число испытаний "
                "фиксировано). Насыщение кривой показывает, сколько кадров достаточно; "
                "K — число кадров плана, а не число пролётов КА."),
        }
        for p in chart_paths.values():
            st.image(str(p), caption=_chart_captions.get(p.name))

        st.subheader("Таблица оценок")
        step = max(1, len(series) // 20)
        st.dataframe(pd.DataFrame([
            {
                "n": r["n"],
                "M*(n)": round(r["m_star"], 6),
                "D̃(n)": round(r["d_tilde"], 8),
                "σ̃(n)": round(r["sigma_tilde"], 6),
                "ε(β,n)": round(r["epsilon"], 6),
                "I нижн.": round(r["ci_low"], 6),
                "I верхн.": round(r["ci_high"], 6),
            }
            for r in series[::step] + [series[-1]]
        ]))
        st.caption(
            "M*(n) — статистическое математическое ожидание; D̃(n) — исправленная "
            "выборочная дисперсия (деление на n−1); σ̃(n) = √D̃; "
            "ε(β,n) = t(β,n−1)·σ̃(n)/√n; I = [M*−ε; M*+ε]. Данные не сглаживаются."
        )

# ---------------------------------------------------------------------------
# Вкладка 3. Модель объектов съёмки
# ---------------------------------------------------------------------------

def render_target_preview(result, path):
    """Район, объекты модели и структура закона (центры групп / линейные хорды)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon as MplPolygon

    fig, ax = plt.subplots(figsize=(10, 10))
    dx, dy = result.district.exterior.xy
    ax.plot(dx, dy, "k-", linewidth=1.5, label="Район")
    structure_label = ("криволинейная структура" if result.params.model == "curved"
                       else "линейная структура")
    for chord in result.line_chords:
        cx, cy = chord.xy
        ax.plot(cx, cy, color="0.4", linestyle="--", linewidth=1.2,
                label=structure_label if chord is result.line_chords[0] else None)
    for i, c in enumerate(result.cluster_centers):
        ax.plot(c.x, c.y, marker="x", color="red", markersize=10, markeredgewidth=2.2,
                label="центр группы" if i == 0 else None)
    colors = plt.cm.tab20.colors
    for i, o in enumerate(result.objects):
        x, y = o.geometry.exterior.xy
        face = colors[o.group_id % len(colors)] if o.group_id is not None else colors[i % len(colors)]
        ax.add_patch(MplPolygon(list(zip(x, y)), closed=True, facecolor=face,
                                edgecolor="black", linewidth=0.6, alpha=0.75,
                                label="объект съёмки" if i == 0 else None))
        ax.plot(o.center.x, o.center.y, "k+", markersize=5)
    ax.set_aspect("equal")
    ax.autoscale_view()
    ax.set_xlabel("x, м (локальная СК)")
    ax.set_ylabel("y, м (локальная СК)")
    ax.set_title(f"{MODEL_TITLES_RU[result.params.model]} размещение, "
                 f"{len(result.objects)} объектов")
    ax.grid(True, alpha=0.3)
    handles, lbls = ax.get_legend_handles_labels()
    by_label = dict(zip(lbls, handles))
    if by_label:
        ax.legend(by_label.values(), by_label.keys(), fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


with tab_model:
    st.subheader("Модель объектов съёмки: законы пространственного размещения")
    st.caption(
        "Математическая модель пространственного распределения целевых объектов ДЗЗ "
        "в районе (панель «Район» и «Объекты» слева). Четыре базовых закона: "
        "равномерно-случайное, групповое (кластерное), регулярное (решётка с дрожанием) "
        "и линейное (вдоль прямых структур), а также криволинейное расширение линейного "
        "закона — вдоль случайной или импортированной из GeoJSON плавной кривой. Объекты "
        "имеют геометрию, размеры, площадь и координаты; соблюдаются границы района с "
        "отступом и минимальное расстояние; реализация воспроизводима по стартовому числу."
    )

    law_labels = {m: MODEL_TITLES_RU[m] for m in TARGET_MODELS}
    tm_model = st.selectbox(
        "Закон пространственного распределения", list(TARGET_MODELS),
        format_func=lambda m: law_labels[m], key="tm_model")
    tc1, tc2, tc3 = st.columns(3)
    tm_n_clusters = tc1.number_input("Число групп (кластерное)", value=5, min_value=1, step=1,
                                     disabled=tm_model != "cluster")
    tm_cluster_sigma = tc2.number_input("СКО группы, м (кластерное)", value=1500.0, min_value=1.0,
                                        disabled=tm_model != "cluster")
    tm_jitter = tc3.slider("Дрожание решётки (регулярное)", 0.0, 1.0, 0.6,
                           disabled=tm_model != "regular")
    tc4, tc5, tc6 = st.columns(3)
    tm_n_lines = tc4.number_input("Число прямых структур", value=4, min_value=1, step=1,
                                  disabled=tm_model != "linear")
    tm_line_sigma = tc5.number_input("СКО поперечного отклонения, м (линейное)", value=400.0,
                                     min_value=0.0, disabled=tm_model != "linear")
    tm_curve_bend = tc6.number_input("Извилистость кривой, м", value=4000.0, min_value=0.0,
                                     disabled=tm_model != "curved")
    tc7, tc8, tc9, tc10 = st.columns(4)
    tm_curve_width = tc7.number_input("Ширина коридора, м (криволинейное)", value=1000.0,
                                      min_value=0.0, disabled=tm_model != "curved")
    tm_curve_corr = tc8.number_input("Расстояние корреляции кривизны, м", value=8000.0,
                                     min_value=1.0, disabled=tm_model != "curved")
    tm_curve_sin = tc9.number_input("Коэффициент извилистости K (0 — режим амплитуды)",
                                    value=1.2, min_value=0.0, max_value=2.6, step=0.1,
                                    disabled=tm_model != "curved")
    tm_curve_file = st.file_uploader(
        "Импорт кривой из GeoJSON (LineString/MultiLineString, WGS 84)",
        type=["geojson", "json"], disabled=tm_model != "curved", key="tm_curve_file")
    if tm_model == "curved":
        st.caption("Если файл не загружен, кривая строится случайно (AR(2)-процесс кривизны "
                   "с заданным расстоянием корреляции) от хорды района. "
                   "Объекты выбираются равномерно по длине кривой в пределах коридора.")

    tm_curve_bytes = tm_curve_file.getvalue() if tm_curve_file is not None else None
    tm_curve_hash = (hashlib.sha256(tm_curve_bytes).hexdigest()
                     if tm_curve_bytes is not None else None)
    tm_controls = (
        float(center_lat), float(center_lon), float(width), float(height), float(rotation),
        int(count), int(vertices_min), int(vertices_max), float(area_min), float(area_max),
        float(irregularity), float(rot_min), float(rot_max), float(max_aspect),
        float(min_distance), float(boundary_margin), int(max_attempts), int(seed),
        str(tm_model), int(tm_n_clusters), float(tm_cluster_sigma), float(tm_jitter),
        int(tm_n_lines), float(tm_line_sigma), float(tm_curve_bend), float(tm_curve_width),
        float(tm_curve_corr), float(tm_curve_sin), tm_curve_hash,
    )
    if st.session_state.get("tm_controls") != tm_controls:
        if st.session_state.get("tm_result") is not None:
            st.info("Параметры модели объектов изменились. Нажмите «Разместить объекты».")
        st.session_state["tm_result"] = None
        st.session_state["tm_metrics"] = None
        st.session_state["tm_preview"] = None
        st.session_state["tm_local"] = None
        st.session_state["tm_controls"] = tm_controls

    if st.button("Разместить объекты", type="primary", key="tm_run"):
        # Не оставляем прежний результат при ошибке параметров/размещения/импорта.
        st.session_state["tm_result"] = None
        st.session_state["tm_metrics"] = None
        st.session_state["tm_preview"] = None
        st.session_state["tm_local"] = None
        local = LocalCRS(center_lat, center_lon)
        district = build_district_polygon(local, width * 1000.0, height * 1000.0, rotation)
        tm_curve_line = None
        if tm_curve_bytes is not None:
            try:
                tm_curve_line = load_curve_geojson(json.loads(tm_curve_bytes.decode("utf-8-sig")), local)
            except (UnicodeDecodeError, ValueError) as exc:
                st.error(f"Ошибка импорта кривой: {exc}")
                st.stop()
        try:
            tm_params = SpatialModelParams(
                model=tm_model,
                count=int(count),
                vertices_min=int(vertices_min),
                vertices_max=int(vertices_max),
                area_min_m2=float(area_min),
                area_max_m2=float(area_max),
                irregularity=float(irregularity),
                max_aspect_ratio=float(max_aspect),
                rotation_min_deg=float(rot_min),
                rotation_max_deg=float(rot_max),
                boundary_margin_m=float(boundary_margin),
                min_distance_m=float(min_distance),
                max_attempts_per_object=int(max_attempts),
                n_clusters=int(tm_n_clusters),
                cluster_sigma_m=float(tm_cluster_sigma),
                jitter_fraction=float(tm_jitter),
                n_lines=int(tm_n_lines),
                line_sigma_m=float(tm_line_sigma),
                curve_bend_m=float(tm_curve_bend),
                curve_width_m=float(tm_curve_width),
                curve_correlation_m=float(tm_curve_corr),
                curve_sinuosity=float(tm_curve_sin),
            )
        except ValueError as exc:
            st.error(f"Ошибка параметров: {exc}")
            st.stop()
        with st.spinner("Размещение объектов…"):
            try:
                tm_result = generate_target_objects(
                    tm_params, district, np.random.default_rng(int(seed)), curve=tm_curve_line)
            except PlacementError as exc:
                st.error(f"Ошибка размещения: {exc}")
                st.stop()
            tm_metrics = realization_metrics(tm_result)
            tm_preview = render_target_preview(tm_result, "/tmp/sro_target_preview.png")
        st.session_state["tm_result"] = tm_result
        st.session_state["tm_metrics"] = tm_metrics
        st.session_state["tm_preview"] = tm_preview
        st.session_state["tm_local"] = local
        st.session_state["tm_curve_source"] = "импортированная линия" if tm_curve_line is not None else "случайная кривая"

    tm_result = st.session_state.get("tm_result")
    if tm_result is not None:
        tm_metrics = st.session_state["tm_metrics"]
        col_l, col_r = st.columns([3, 2])
        with col_l:
            st.image(st.session_state["tm_preview"],
                     caption=f"{MODEL_TITLES_RU[tm_result.params.model]} размещение")
        with col_r:
            st.subheader("Сводка")
            st.metric("Число объектов", tm_metrics["n_objects"])
            if tm_result.params.model == "curved":
                st.metric("Источник кривой", st.session_state.get("tm_curve_source", "случайная кривая"))
                cd = tm_result.curve_diagnostics
                if cd:
                    tgt = cd.get("sinuosity_target")
                    st.metric("K извилистости (факт)",
                              f"{cd['sinuosity_actual']:.3f}"
                              + (f" при цели {tgt:.2f}" if tgt else ""))
                    st.metric("Длина русла, км", f"{cd['river_length_m'] / 1000.0:.1f}")
                    st.metric("СКО отклонения от хорды, м", f"{cd['rms_deviation_m']:,.0f}")
                    st.metric("Траекторий отвергнуто", f"{cd['rejected']} из {cd['attempts']}")
                    if cd.get("amplitude_fraction") is not None:
                        st.metric("Использованная амплитуда",
                                  f"{100.0 * cd['amplitude_fraction']:.0f} % от предельной")
            st.metric("Плотность, объектов/км²", f"{tm_metrics['density_per_km2']:.3f}")
            st.metric("Доля площади района", f"{tm_metrics['objects_area_fraction']:.4f}")
            st.metric("Средняя площадь объекта, м²", f"{tm_metrics['objects_area_mean_m2']:,.0f}")
            st.metric("Среднее расстояние до ближайшего соседа, м",
                      f"{tm_metrics['nn_mean_m']:,.0f}")
            st.metric("Индекс Кларка–Эванса R", f"{tm_metrics['ce_r']:.3f}")
            st.metric("Индекс дисперсии квадрантов I", f"{tm_metrics['dispersion_index']:.3f}")
            st.caption(
                f"Диагностика реализации: R < 1 — группирование, R ≈ 1 — случайное, "
                f"R > 1 — регулярное; I — то же по квадрантному счёту. "
                f"χ²-критерий CSR: {'отвергается' if tm_metrics['quad_csr_rejected'] else 'не отвергается'} "
                f"(χ² = {tm_metrics['quad_chi2']:.1f}, критические "
                f"{tm_metrics['quad_chi2_low_crit']:.1f}…{tm_metrics['quad_chi2_high_crit']:.1f})."
            )

        st.subheader("Геометрические характеристики объектов")
        st.dataframe(pd.DataFrame([
            {
                "object_id": o.object_id,
                "group_id": o.group_id,
                "area_m2": round(o.area_m2, 1),
                "vertex_count": o.vertex_count,
                "rotation_deg": round(o.rotation_deg, 2),
                "center_x_m": round(o.center.x, 1),
                "center_y_m": round(o.center.y, 1),
            }
            for o in tm_result.objects
        ]))

        import json as _json

        fc = export_target_geojson(tm_result, st.session_state["tm_local"])
        dc1, dc2, _ = st.columns(3)
        dc1.download_button(
            "Скачать objects.geojson",
            _json.dumps(fc, ensure_ascii=False),
            file_name="target_objects.geojson",
            mime="application/geo+json",
        )
        dc2.download_button(
            "Скачать параметры модели (JSON)",
            _json.dumps({
                "model": tm_result.params.model,
                "model_title_ru": MODEL_TITLES_RU[tm_result.params.model],
                "params": {k: v for k, v in vars(tm_result.params).items()},
                "seed": int(seed),
                "district": {
                    "center_lat": center_lat, "center_lon": center_lon,
                    "width_km": width, "height_km": height, "rotation_deg": rotation,
                },
                "metrics": {k: v for k, v in tm_metrics.items()
                            if isinstance(v, (int, float, bool, str))},
            }, ensure_ascii=False, indent=2),
            file_name="target_model_params.json",
            mime="application/json",
        )

# ---------------------------------------------------------------------------
# Вкладка 4. Статистическое исследование объектов съёмки
# ---------------------------------------------------------------------------
with tab_model_stat:
    st.subheader("Статистическое исследование объектов съёмки: проверка законов "
                 "пространственного распределения и сходимость оценок")
    st.caption(
        "Одно статистическое испытание — одна независимая реализация пространственного "
        "распределения объектов (модель — вкладка «Модель объектов съёмки», район и объекты — "
        "панель слева). Исследование: n независимых реализаций каждого из пяти законов "
        "(четыре базовых и криволинейное); классические оценки M*(n), D̃(n), σ̃(n), "
        "ε(β,n) и доверительные интервалы. График 2 сопоставляет эмпирическую F*(r) "
        "расстояний до ближайшего соседа с независимым имитационным эталоном (другие стартовые числа) "
        "и аналитической кривой Рэлея для CSR. Для криволинейного закона дополнительно "
        "проверяются равномерность по длине кривой и поперечное отклонение; ниже — "
        "сравнение извилистостей. Ограничения размещения учитываются: проверки характеризуют "
        "фактические реализуемые конфигурации."
    )

    ts1, ts2, ts3, ts4 = st.columns(4)
    ts_n = ts1.number_input("Число испытаний n (реализаций на закон)", value=200, min_value=20,
                            max_value=1000, step=20, key="ts_n")
    ts_beta = ts2.selectbox("Надёжность β", [0.90, 0.95, 0.99], index=1, key="ts_beta")
    ts_eps0 = ts3.number_input("Заданная точность ε₀, м", value=5.0, min_value=0.01,
                               format="%.2f", key="ts_eps0")
    ts_seed = ts4.number_input("Стартовое число генератора случайных чисел для испытаний (целое ≥ 0)", value=0, min_value=0, step=1, key="ts_seed")

    ts5, ts6, ts7, ts8 = st.columns(4)
    ts_model = ts5.selectbox("Закон для графиков 4–6", list(TARGET_MODELS),
                             format_func=lambda m: MODEL_TITLES_RU[m], key="ts_model")
    ts_metric = ts6.selectbox(
        "Пространственная характеристика",
        ["nn_mean_m", "ce_r", "dispersion_index", "nn_bearing_r", "objects_area_fraction"],
        format_func=lambda k: {
            "nn_mean_m": "Среднее расстояние до ближайшего соседа, м",
            "ce_r": "Индекс Кларка–Эванса R",
            "dispersion_index": "Индекс квадрантной дисперсии I",
            "nn_bearing_r": "Направленность R_b",
            "objects_area_fraction": "Доля площади района",
        }[k], key="ts_metric")
    ts_clusters = ts7.number_input("Групп (кластерный закон)", value=5, min_value=1, step=1,
                                   key="ts_clusters")
    ts_sigma = ts8.number_input("СКО группы, м", value=1500.0, min_value=1.0, key="ts_sigma")
    ts9, ts10, ts11, ts12 = st.columns(4)
    ts_jitter = ts9.slider("Дрожание решётки (регулярный)", 0.0, 1.0, 0.6, key="ts_jitter")
    ts_lines = ts10.number_input("Линейных структур", value=4, min_value=1, step=1, key="ts_lines")
    ts_curve_bend = ts11.number_input("Извилистость кривой, м", value=4000.0, min_value=0.0,
                                      key="ts_curve_bend")
    ts_curve_width = ts12.number_input("Ширина коридора кривой, м", value=1000.0,
                                       min_value=0.0, key="ts_curve_width")
    ts13, ts14, _, _ = st.columns(4)
    ts_bend_values = ts13.text_input("Сравнение извилистостей, м (через запятую)",
                                     "0, 1500, 3000", key="ts_bend_values")
    ts_bend_n = ts14.number_input("n на извилистость", value=100, min_value=20,
                                  max_value=1000, step=20, key="ts_bend_n")

    if st.button("Провести исследование", type="primary", key="ts_run"):
        local = LocalCRS(center_lat, center_lon)
        district = build_district_polygon(local, width * 1000.0, height * 1000.0, rotation)
        try:
            bend_values = parse_float_list(ts_bend_values, "Сравнение извилистостей")
            if any(v < 0.0 for v in bend_values):
                raise ValueError("Сравнение извилистостей: значения должны быть неотрицательными.")
            ts_params = SpatialModelParams(
                model=ts_model, count=int(count),
                vertices_min=int(vertices_min), vertices_max=int(vertices_max),
                area_min_m2=float(area_min), area_max_m2=float(area_max),
                irregularity=float(irregularity), max_aspect_ratio=float(max_aspect),
                rotation_min_deg=float(rot_min), rotation_max_deg=float(rot_max),
                boundary_margin_m=float(boundary_margin), min_distance_m=float(min_distance),
                max_attempts_per_object=int(max_attempts),
                n_clusters=int(ts_clusters), cluster_sigma_m=float(ts_sigma),
                jitter_fraction=float(ts_jitter), n_lines=int(ts_lines),
                line_sigma_m=400.0,
                curve_bend_m=float(ts_curve_bend), curve_width_m=float(ts_curve_width),
                curve_sinuosity=0.0,  # серия извилистостей исследуется в режиме амплитуды
            )
        except ValueError as exc:
            st.error(f"Ошибка параметров: {exc}")
            st.stop()

        progress = st.progress(0.0, text="Статистические испытания…")
        study = run_target_model_study(
            ts_params, district, realizations=int(ts_n), seed_start=int(ts_seed),
            beta=float(ts_beta), grid=5, models=TARGET_MODELS,
            progress=lambda d, t: progress.progress(0.45 * d / t,
                                                    text=f"Испытания: {d}/{t}"),
        )
        nn_emp = collect_nn_samples(
            ts_params, district, models=TARGET_MODELS, realizations=int(ts_n),
            seed_start=int(ts_seed),
            progress=lambda d, t: progress.progress(0.45 + 0.15 * d / t,
                                                    text=f"Выборки F*(r): {d}/{t}"),
        )
        nn_ref = collect_nn_samples(
            ts_params, district, models=TARGET_MODELS, realizations=int(ts_n),
            seed_start=int(ts_seed) + 100_000,
            progress=lambda d, t: progress.progress(0.60 + 0.15 * d / t,
                                                    text=f"Имитационный эталон: {d}/{t}"),
        )
        curve_study = run_curved_line_study(
            ts_params, district, bend_values=bend_values, realizations=int(ts_bend_n),
            seed_start=int(ts_seed) + 200_000, beta=0.95, bins=10, grid=5,
            progress=lambda d, t: progress.progress(0.75 + 0.25 * d / t,
                                                    text=f"Сравнение извилистостей: {d}/{t}"),
        )
        progress.empty()

        examples = {}
        for m in TARGET_MODELS:
            p = SpatialModelParams(**study["per_model"][m]["params"])
            examples[m] = generate_target_objects(
                p, district, np.random.default_rng(np.random.SeedSequence([int(ts_seed), 20261126, len(m)])))

        out_dir = tempfile.mkdtemp(prefix="sro_target_stat_")
        charts = render_statistics_charts(
            study, examples, nn_emp, nn_ref,
            selected_model=ts_model, metric=ts_metric,
            beta=float(ts_beta), epsilon0=float(ts_eps0),
            out_dir=out_dir, formats=("png", "svg"),
        )
        st.session_state["ts_study"] = study
        st.session_state["ts_charts"] = charts
        st.session_state["ts_curve_study"] = curve_study
        st.session_state["ts_settings"] = {
            "n": int(ts_n), "beta": float(ts_beta), "eps0": float(ts_eps0),
            "seed": int(ts_seed), "model": ts_model, "metric": ts_metric,
            "params": ts_params, "bend_values": bend_values, "bend_n": int(ts_bend_n),
        }

    ts_study = st.session_state.get("ts_study")
    if ts_study is not None:
        ts_settings = st.session_state["ts_settings"]
        ts_charts = st.session_state["ts_charts"]
        p_used: SpatialModelParams = ts_settings["params"]

        st.markdown("**Таблица 1. Исходные параметры математического моделирования**")
        st.dataframe(pd.DataFrame([
            {"Параметр": "Размер района, км", "Значение": f"{width:.1f} × {height:.1f}"},
            {"Параметр": "Количество объектов", "Значение": p_used.count},
            {"Параметр": "Площади объектов, м²", "Значение": f"{p_used.area_min_m2:,.0f} – {p_used.area_max_m2:,.0f}"},
            {"Параметр": "Вершин контура", "Значение": f"{p_used.vertices_min} – {p_used.vertices_max}"},
            {"Параметр": "Законы распределения", "Значение": "равномерно-случайный, кластерный, регулярный, прямолинейный, криволинейный"},
            {"Параметр": "Параметры кластерного закона", "Значение": f"K = {p_used.n_clusters}, σ = {p_used.cluster_sigma_m:,.0f} м"},
            {"Параметр": "Параметр регулярного закона", "Значение": f"дрожание j = {p_used.jitter_fraction:.2f}"},
            {"Параметр": "Параметры прямолинейного закона", "Значение": f"L = {p_used.n_lines}, σ_l = {p_used.line_sigma_m:,.0f} м"},
            {"Параметр": "Параметры криволинейного закона", "Значение": f"извилистость {p_used.curve_bend_m:,.0f} м; коридор {p_used.curve_width_m:,.0f} м"},
            {"Параметр": "Сравнение извилистостей", "Значение": f"{', '.join(f'{v:g}' for v in ts_settings['bend_values'])} м; n = {ts_settings['bend_n']} на значение; β = 0,95"},
            {"Параметр": "Ограничения размещения", "Значение": f"отступ {p_used.boundary_margin_m:,.0f} м; мин. расстояние {p_used.min_distance_m:,.0f} м; пересечения запрещены"},
            {"Параметр": "Объём испытаний n", "Значение": ts_settings["n"]},
            {"Параметр": "Доверительная вероятность β", "Значение": ts_settings["beta"]},
            {"Параметр": "Заданная точность ε₀, м", "Значение": ts_settings["eps0"]},
            {"Параметр": "Стартовое число", "Значение": ts_settings["seed"]},
        ]))

        metric_t = ts_settings["metric"]
        st.markdown(f"**Таблица 2. Результаты статистического оценивания** "
                    f"(характеристика: {ts_study['metric_titles_ru'][metric_t]}, "
                    f"n = {ts_settings['n']}, β = {ts_settings['beta']:.2f})")
        rows = []
        for m in ts_study["models"]:
            pm = ts_study["per_model"][m]
            last = pm["classical"][metric_t][-1]
            skew = sample_skewness([r[metric_t] for r in pm["runs"]])
            rows.append({
                "Закон": MODEL_TITLES_RU[m],
                "M*(n)": round(last["m_star"], 4),
                "D̃(n)": round(last["d_tilde"], 6),
                "σ̃(n)": round(last["sigma_tilde"], 4),
                "ε(β,n)": round(last["epsilon"], 4),
                "I нижн.": round(last["ci_low"], 4),
                "I верхн.": round(last["ci_high"], 4),
                "Асимметрия g₁": round(skew, 3),
                "Отклон. CSR (z)": pm["ce_z_reject_share"],
                "Отклон. CSR (χ²)": pm["csr_chi2_reject_share"],
            })
        st.dataframe(pd.DataFrame(rows))
        st.caption(
            "M*(n) = Σxᵢ/n; D̃(n) = Σ(xᵢ−M*)²/(n−1); σ̃ = √D̃; ε = t[(1+β)/2; n−1]·σ̃/√n; "
            "I = [M*−ε; M*+ε]. xᵢ — пространственная характеристика независимой реализации. "
            "Асимметрия g₁ — индикатор применимости t-интервалов: при |g₁| ≲ 0,5 и n ≥ 30 "
            "интервалы устойчивы; точные χ²-интервалы дисперсии без обоснования нормальности "
            "не применяются."
        )

        ts_curve_study = st.session_state.get("ts_curve_study")
        if ts_curve_study is not None:
            nominal_item = next(
                (item for item in ts_curve_study["per_bend"]
                 if abs(item["bend_m"] - float(p_used.curve_bend_m)) < 1e-9),
                ts_curve_study["per_bend"][0],
            )
            u = nominal_item["uniformity"]
            st.markdown(
                f"**Таблица 3. Проверка равномерности вдоль кривой и поперечного распределения** "
                f"(извилистость {nominal_item['bend_m']:g} м, n = {ts_curve_study['realizations']}, "
                f"β = {ts_curve_study['beta']:.2f})"
            )
            st.dataframe(pd.DataFrame([{
                "Средняя длина кривой, м": round(u["curve_length_mean_m"], 1),
                "KS вдоль: среднее D": round(u["along_ks_mean"], 4),
                "KS вдоль: max D": round(u["along_ks_max"], 4),
                "Доля отклон. вдоль (χ²)": round(u["along_chi2_reject_share"], 3),
                "Поперёк: среднее, м": round(u["lateral_mean_m"], 2),
                "Поперёк: σ, м": round(u["lateral_std_m"], 2),
                "Поперёк: теор. σ, м": round(u["lateral_std_theory_m"], 2),
                "Поперёк: среднее |x|, м": round(u["lateral_abs_mean_m"], 2),
                "Поперёк: теор. |x|, м": round(u["lateral_abs_mean_theory_m"], 2),
                "KS поперёк: среднее D": round(u["lateral_ks_mean"], 4),
                "Доля отклон. поперёк (χ²)": round(u["lateral_chi2_reject_share"], 3),
            }]))
            st.caption(
                "H₀ вдоль: s/L ~ U[0,1]; H₀ поперёк: x ~ U[−w/2, w/2]. KS D сравнивается с "
                "приближённым 5 %-м уровнем 1,358/√N; χ² — по 10 равным интервалам. "
                "Отклонения допустимы: ограничения размещения условно усекают коридор и "
                "изменяют исходное распределение кандидатов."
            )

            st.markdown("**Таблица 4. Влияние извилистости на расстояния и пространственные индексы** "
                        "(M* ± ε, β = 0,95)")
            bend_rows = []
            for item in ts_curve_study["per_bend"]:
                def _last(metric):
                    return item["classical"][metric][-1]
                bend_rows.append({
                    "Извилистость, м": item["bend_m"],
                    "d̄ до NND, м": f"{_last('nn_mean_m')['m_star']:.1f} ± {_last('nn_mean_m')['epsilon']:.1f}",
                    "Индекс R": f"{_last('ce_r')['m_star']:.3f} ± {_last('ce_r')['epsilon']:.3f}",
                    "Индекс I": f"{_last('dispersion_index')['m_star']:.3f} ± {_last('dispersion_index')['epsilon']:.3f}",
                    "Направленность R_b": f"{_last('nn_bearing_r')['m_star']:.3f} ± {_last('nn_bearing_r')['epsilon']:.3f}",
                    "KS вдоль, среднее D": f"{_last('along_ks')['m_star']:.4f} ± {_last('along_ks')['epsilon']:.4f}",
                    "Среднее |поперечное|, м": f"{_last('lateral_abs_mean_m')['m_star']:.1f} ± {_last('lateral_abs_mean_m')['epsilon']:.1f}",
                })
            st.dataframe(pd.DataFrame(bend_rows))
            st.caption(
                "Одинаковый набор стартовых чисел для всех извилистостей делает сравнение спаренным. "
                "Рост извилистости удлиняет ось кривой и может снижать концентрацию объектов; "
                "запрет пересечений и минимальные расстояния дополнительно регуляризуют "
                "точки, поэтому индексы отражают реализуемые конфигурации."
            )

        st.markdown("**Шесть обязательных научных графиков**")
        _ts_captions = {
            "stat_chart1_realizations": (
                "График 1. Как выглядит случайное размещение объектов для каждого "
                "закона: примеры реализаций (крестики — центры групп или осевые линии, "
                "если они предусмотрены законом)."),
            "stat_chart2_nn_cdf": (
                "График 2. Функция распределения расстояний до ближайшего соседа F*(r): "
                "эмпирика (по реализациям) против имитационного эталона и теоретической "
                "кривой Рэлея для случайного размещения. Совпадение эмпирики с эталоном — "
                "подтверждение заявленного закона."),
            "stat_chart3_indices": (
                "График 3. Индексы пространственного распределения по законам "
                "(M* ± ε, β = 0,95): R Кларка–Эванса (R < 1 — скученность, R ≈ 1 — "
                "случайность, R > 1 — равномерность), I квадрантов и R_b анизотропии."),
            "stat_chart4_mean": (
                "График 4. Сходимость среднего M*(n) выбранной характеристики при росте "
                "числа реализаций n: линия стабилизируется, зона — 95 %-й "
                "доверительный интервал."),
            "stat_chart5_variance": (
                "График 5. Сходимость разброса: исправленная дисперсия D̃(n) и СКО σ̃(n) "
                "при росте n — насколько различаются реализации между собой."),
            "stat_chart6_precision": (
                "График 6. Погрешность оценивания ε(β,n) при росте n: точка достижения "
                "заданной точности ε₀ определяет потребный объём испытаний."),
        }
        for name in sorted(ts_charts):
            png = next(p for p in ts_charts[name] if p.suffix == ".png")
            st.image(str(png), caption=_ts_captions.get(name))

        st.subheader("Экспорт графиков и проверок кривой")
        import zipfile

        buf_png = io.BytesIO()
        with zipfile.ZipFile(buf_png, "w", zipfile.ZIP_DEFLATED) as zf:
            for name, ps in ts_charts.items():
                for p in ps:
                    zf.write(p, arcname=p.name)
        exp1, exp2, exp3 = st.columns(3)
        exp1.download_button("Скачать все графики (PNG + SVG, zip)", buf_png.getvalue(),
                             file_name="target_statistics_charts.zip", mime="application/zip")
        ts_curve_study = st.session_state.get("ts_curve_study")
        if ts_curve_study is not None:
            curve_dir = Path(tempfile.mkdtemp(prefix="sro_curve_stat_"))
            curve_csv = write_curved_line_csv(ts_curve_study, curve_dir)
            curve_json = write_curved_line_json(ts_curve_study, curve_dir)
            exp2.download_button(
                "Скачать проверки кривой (JSON)",
                curve_json.read_bytes(),
                file_name="curved_line_statistics.json",
                mime="application/json",
            )
            buf_curve = io.BytesIO()
            with zipfile.ZipFile(buf_curve, "w", zipfile.ZIP_DEFLATED) as zf:
                for p in curve_csv.values():
                    zf.write(p, arcname=p.name)
            exp3.download_button(
                "Скачать таблицы кривой (CSV, zip)",
                buf_curve.getvalue(),
                file_name="curved_line_statistics.zip",
                mime="application/zip",
            )

# ---------------------------------------------------------------------------
# Вкладка 5. Совместная модель района ДЗЗ
# ---------------------------------------------------------------------------
with tab_joint:
    st.subheader("Совместная стохастическая модель района ДЗЗ: целевые объекты T "
                 "и препятствия оптической съёмке B")
    st.caption(
        "Объединение двух пространственных моделей на одном районе (панель «Район» слева) "
        "с независимыми стартовыми числами: объекты T — пять законов размещения (как во вкладке «Модель "
        "объектов съёмки», включая криволинейный вдоль случайной или импортированной из "
        "GeoJSON кривой), препятствия B — поля облачности тем же ядром (пересечения полей "
        "разрешены). Геометрия досъёмки: U = T ∩ B — участки, требующие РСА; "
        "P_опт = S(T \\ B)/S(T) — исходная полнота оптического покрытия; "
        "P_скр = S(T ∩ B)/S(T) — доля площади объектов, требующая досъёмки; "
        "инвариант S(U) + S(T \\ B) = S(T) контролируется."
    )

    jc1, jc2, jc3 = st.columns(3)
    j_law = jc1.selectbox("Закон объектов T", list(TARGET_MODELS),
                          format_func=lambda m: MODEL_TITLES_RU[m], key="j_law")
    j_seed_t = jc2.number_input("Стартовое число генератора случайных чисел для объектов (целое ≥ 0)", value=42, min_value=0, step=1, key="j_seed_t")
    j_seed_b = jc3.number_input("Стартовое число генератора случайных чисел для препятствий (целое ≥ 0)", value=7, min_value=0, step=1, key="j_seed_b")

    jc4, jc5, jc6 = st.columns(3)
    j_n_clusters = jc4.number_input("Групп (кластерный T)", value=5, min_value=1, step=1,
                                    disabled=j_law != "cluster", key="j_nc")
    j_sigma = jc5.number_input("СКО группы T, м", value=1500.0, min_value=1.0,
                               disabled=j_law != "cluster", key="j_sig")
    j_jitter = jc6.slider("Дрожание решётки T", 0.0, 1.0, 0.6,
                          disabled=j_law != "regular", key="j_jit")
    jc7, jc8, jc9 = st.columns(3)
    j_n_lines = jc7.number_input("Линейных структур T", value=4, min_value=1, step=1,
                                 disabled=j_law != "linear", key="j_nl")
    j_line_sigma = jc8.number_input("СКО поперечного отклонения T, м (линейное)", value=400.0,
                                    min_value=0.0, disabled=j_law != "linear", key="j_lsig")
    j_curve_bend = jc9.number_input("Извилистость кривой T, м", value=4000.0, min_value=0.0,
                                    disabled=j_law != "curved", key="j_cb")
    jc10, jc11, jc12, jc13 = st.columns(4)
    j_curve_width = jc10.number_input("Ширина коридора T, м (криволинейное)", value=1000.0,
                                      min_value=0.0, disabled=j_law != "curved", key="j_cw")
    j_curve_corr = jc11.number_input("Расстояние корреляции кривизны T, м", value=8000.0,
                                     min_value=1.0, disabled=j_law != "curved", key="j_cc")
    j_curve_sin = jc12.number_input("Коэффициент извилистости K (0 — режим амплитуды)",
                                    value=1.2, min_value=0.0, max_value=2.6, step=0.1,
                                    disabled=j_law != "curved", key="j_cs")
    j_curve_file = jc13.file_uploader(
        "Импорт кривой T из GeoJSON", type=["geojson", "json"],
        disabled=j_law != "curved", key="j_curve_file")
    if j_law == "curved":
        st.caption("Если файл не загружен, кривая строится случайно (AR(2)-процесс кривизны) "
                   "от хорды района; объекты T — равномерно по длине кривой в пределах коридора.")

    j_curve_bytes = j_curve_file.getvalue() if j_curve_file is not None else None
    j_curve_hash = (hashlib.sha256(j_curve_bytes).hexdigest()
                    if j_curve_bytes is not None else None)

    st.markdown("**Препятствия B (поля облачности)**")
    jb1, jb2, jb3, jb4 = st.columns(4)
    j_use_obstacles = jb1.checkbox("Моделировать препятствия", value=True, key="j_use_b")
    j_b_law = jb2.selectbox("Закон препятствий", list(MODELS), index=0,
                            format_func=lambda m: MODEL_TITLES_RU[m],
                            disabled=not j_use_obstacles, key="j_b_law")
    j_b_count = jb3.number_input("Число полей B", value=8, min_value=1, step=1,
                                 disabled=not j_use_obstacles, key="j_b_count")
    j_b_area_min = jb4.number_input("Площадь поля мин, км²", value=20.0, min_value=0.1,
                                    disabled=not j_use_obstacles, key="j_b_amin")
    j_b_area_max = st.number_input("Площадь поля макс, км²", value=60.0, min_value=0.1,
                                   disabled=not j_use_obstacles, key="j_b_amax")

    st.markdown("**Слои карты**")
    jl1, jl2, jl3, jl4, jl5 = st.columns(5)
    j_l_obst = jl1.checkbox("Препятствия", value=True, key="j_l_b")
    j_l_obj = jl2.checkbox("Контуры объектов", value=True, key="j_l_o")
    j_l_vis = jl3.checkbox("Видимая часть", value=True, key="j_l_v")
    j_l_resh = jl4.checkbox("Досъёмка U", value=True, key="j_l_r")
    j_l_dist = jl5.checkbox("Район", value=True, key="j_l_d")

    # Слои карты только меняют отрисовку. Изменение любого расчётного параметра
    # обязано инвалидировать прежний результат, чтобы не показывать чужую
    # геометрию (например, 25 объектов после смены count на 150).
    j_controls = (
        float(center_lat), float(center_lon), float(width), float(height), float(rotation),
        int(count), int(vertices_min), int(vertices_max), float(area_min), float(area_max),
        float(irregularity), float(rot_min), float(rot_max), float(max_aspect),
        float(min_distance), float(boundary_margin), int(max_attempts),
        str(j_law), int(j_seed_t), int(j_seed_b), int(j_n_clusters), float(j_sigma),
        float(j_jitter), int(j_n_lines), float(j_line_sigma), float(j_curve_bend),
        float(j_curve_width), float(j_curve_corr), float(j_curve_sin), j_curve_hash,
        bool(j_use_obstacles), str(j_b_law),
        int(j_b_count), float(j_b_area_min), float(j_b_area_max),
    )
    if st.session_state.get("j_controls") != j_controls:
        if st.session_state.get("j_result") is not None:
            st.info("Параметры совместной модели изменились. Нажмите «Построить совместную модель».")
        st.session_state["j_result"] = None
        st.session_state["j_summary"] = None
        st.session_state["j_local"] = None
        st.session_state["j_controls"] = j_controls

    if st.button("Построить совместную модель", type="primary", key="j_run"):
        # Не оставляем прежний результат при ошибке параметров/размещения.
        st.session_state["j_result"] = None
        st.session_state["j_summary"] = None
        st.session_state["j_local"] = None
        local = LocalCRS(center_lat, center_lon)
        district = build_district_polygon(local, width * 1000.0, height * 1000.0, rotation)
        j_curve_line = None
        if j_curve_bytes is not None:
            try:
                j_curve_line = load_curve_geojson(json.loads(j_curve_bytes.decode("utf-8-sig")), local)
            except (UnicodeDecodeError, ValueError) as exc:
                st.error(f"Ошибка импорта кривой: {exc}")
                st.stop()
        try:
            j_t_params = SpatialModelParams(
                model=j_law, count=int(count),
                vertices_min=int(vertices_min), vertices_max=int(vertices_max),
                area_min_m2=float(area_min), area_max_m2=float(area_max),
                irregularity=float(irregularity), max_aspect_ratio=float(max_aspect),
                rotation_min_deg=float(rot_min), rotation_max_deg=float(rot_max),
                boundary_margin_m=float(boundary_margin), min_distance_m=float(min_distance),
                max_attempts_per_object=int(max_attempts),
                n_clusters=int(j_n_clusters), cluster_sigma_m=float(j_sigma),
                jitter_fraction=float(j_jitter), n_lines=int(j_n_lines),
                line_sigma_m=float(j_line_sigma),
                curve_bend_m=float(j_curve_bend), curve_width_m=float(j_curve_width),
                curve_correlation_m=float(j_curve_corr),
                curve_sinuosity=float(j_curve_sin),
            )
            j_b_params = None
            if j_use_obstacles:
                if j_b_area_min > j_b_area_max:
                    st.error("Площадь поля мин не может превышать макс.")
                    st.stop()
                j_b_params = SpatialModelParams(
                    model=j_b_law, count=int(j_b_count),
                    vertices_min=6, vertices_max=10,
                    area_min_m2=float(j_b_area_min) * 1e6,
                    area_max_m2=float(j_b_area_max) * 1e6,
                    irregularity=0.5, max_aspect_ratio=2.5,
                    boundary_margin_m=0.0, allow_overlap=True,
                    n_clusters=min(3, int(j_b_count)), cluster_sigma_m=3000.0,
                    jitter_fraction=0.6, n_lines=3, line_sigma_m=1500.0,
                )
        except ValueError as exc:
            st.error(f"Ошибка параметров: {exc}")
            st.stop()
        with st.spinner("Генерация совместной модели и геометрическое пересечение…"):
            try:
                j_result = generate_joint_model(
                    j_t_params, j_b_params, district,
                    target_seed=int(j_seed_t), obstacle_seed=int(j_seed_b),
                    target_curve=j_curve_line)
            except PlacementError as exc:
                st.error(f"Ошибка размещения: {exc}")
                st.stop()
            j_summary = joint_summary(j_result)
        st.session_state["j_result"] = j_result
        st.session_state["j_summary"] = j_summary
        st.session_state["j_local"] = local

    j_result = st.session_state.get("j_result")
    if j_result is not None:
        j_summary = st.session_state["j_summary"]
        j_map = render_joint_map(
            j_result, "/tmp/sro_joint_map.png",
            layers={"district": j_l_dist, "obstacles": j_l_obst, "objects": j_l_obj,
                    "visible": j_l_vis, "reshoot": j_l_resh})
        col_l, col_r = st.columns([3, 2])
        with col_l:
            st.image(str(j_map), caption="Совместная модель района ДЗЗ")
        with col_r:
            st.subheader("Геометрическая полнота")
            st.metric("Сгенерировано объектов T", f"{j_summary['n_targets']}")
            cd = j_result.targets.curve_diagnostics
            if j_result.targets.params.model == "curved" and cd:
                tgt = cd.get("sinuosity_target")
                st.metric("K извилистости русла T (факт)",
                          f"{cd['sinuosity_actual']:.3f}"
                          + (f" при цели {tgt:.2f}" if tgt else ""))
                st.metric("Длина русла T, км", f"{cd['river_length_m'] / 1000.0:.1f}")
                st.metric("Траекторий отвергнуто", f"{cd['rejected']} из {cd['attempts']}")
            st.metric("P_опт — оптическое покрытие объектов", f"{j_summary['p_opt']:.4f}")
            st.metric("P_скр — доля, требующая досъёмки РСА", f"{j_summary['p_skr']:.4f}")
            st.metric("S(T), км²", f"{j_summary['area_targets_m2'] / 1e6:.2f}")
            st.metric("S(U) = S(T ∩ B), км²", f"{j_summary['area_reshoot_m2'] / 1e6:.2f}")
            st.metric("S(T \\ B), км²", f"{j_summary['area_visible_m2'] / 1e6:.2f}")
            c = j_summary["counts"]
            st.metric("Объекты: видимые / частичные / скрытые",
                      f"{c['visible']} / {c['partial']} / {c['hidden']}")
            st.caption(
                f"Инвариант P_опт + P_скр = 1: "
                f"{'выполнен' if j_summary['area_identity_ok'] else 'НАРУШЕН'}. "
                f"Препятствий B: {j_summary['n_obstacles']} "
                f"(стартовое число {j_summary['obstacle_seed']}); объекты T — стартовое число "
                f"{j_summary['target_seed']} (независимы)."
            )

        st.subheader("Геометрические характеристики объектов")
        st.dataframe(pd.DataFrame([
            {
                "object_id": r["object_id"],
                "area_m2": round(r["area_m2"], 1),
                "hidden_area_m2": round(r["hidden_area_m2"], 1),
                "hidden_fraction": round(r["hidden_fraction"], 4),
                "статус": {"visible": "видим", "partial": "частично скрыт",
                           "hidden": "скрыт"}[r["status"]],
            }
            for r in j_summary["per_object"]
        ]))

        import json as _json2

        j_layers = export_joint_geojson(j_result, st.session_state["j_local"])
        jd1, jd2, jd3 = st.columns(3)
        buf_j = io.BytesIO()
        import zipfile as _zipfile

        with _zipfile.ZipFile(buf_j, "w", _zipfile.ZIP_DEFLATED) as zf:
            for name, fc in j_layers.items():
                zf.writestr(f"joint_{name}.geojson",
                            _json2.dumps(fc, ensure_ascii=False))
        jd1.download_button("Скачать GeoJSON-слои (zip)", buf_j.getvalue(),
                            file_name="joint_model_geojson.zip", mime="application/zip")
        jd2.download_button("Скачать сводку (JSON)",
                            _json2.dumps({k: v for k, v in j_summary.items()},
                                         ensure_ascii=False, indent=2),
                            file_name="joint_model_summary.json", mime="application/json")
        with open(j_map, "rb") as f:
            jd3.download_button("Скачать карту (PNG)", f.read(),
                                file_name="joint_model_map.png", mime="image/png")
        st.caption(
            "GeoJSON (RFC 7946, WGS 84): слои district (граница района), objects "
            "(объекты T со статусом и долей скрытой площади), obstacles (препятствия B), "
            "reshoot (полигоны участков U = T ∩ B для планирования РСА-досъёмки в plane_sar), "
            "visible (видимая оптике часть T \\ B)."
        )


# ---------------------------------------------------------------------------
# Вкладка 6. Орбитальная модель РСА-досъёмки (интеграция plane_sar)
# ---------------------------------------------------------------------------

def render_orbital_map(res, path):
    """Карта: район, скрытая область U, потенциальные и орбитально допустимые кадры."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon as MplPolygon

    fig, ax = plt.subplots(figsize=(9, 9))

    def draw(geom, **kw):
        geoms = [geom] if geom.geom_type == "Polygon" else [
            g for g in getattr(geom, "geoms", []) if g.geom_type == "Polygon"]
        for g in geoms:
            ax.add_patch(MplPolygon(list(g.exterior.coords), closed=True, **kw))

    draw(res.joint.district, facecolor="none", edgecolor="black", lw=1.5)
    draw(res.joint.geometry.reshoot_union, facecolor="lightgrey",
         edgecolor="dimgrey", lw=0.5, alpha=0.7)
    for cf in res.frames:
        if cf.area_u_m2 <= 0.0:
            continue
        if cf.feasible:
            draw(cf.geometry, facecolor="none", edgecolor="tab:green", lw=1.2)
        else:
            draw(cf.geometry, facecolor="none", edgecolor="tab:red", lw=0.3, alpha=0.4)
    ax.autoscale_view()
    ax.set_aspect("equal")
    ax.set_title("Скрытая область U (серое), орбитально допустимые кадры (зелёные), "
                 "потенциальные вне плана (красные)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def render_orbital_curves(res, path):
    """Кривые полноты досъёмки C_U(k): потенциальная и орбитально достижимая."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))
    kp = [r["k"] for r in res.curve_pot]
    ax.plot(kp, [r["c_u"] for r in res.curve_pot], "o-", ms=3,
            label="потенциальная (все геометрические кадры)")
    ko = [r["k"] for r in res.curve_orb]
    ax.plot(ko, [r["c_u"] for r in res.curve_orb], "s-", ms=3,
            label="орбитально достижимая (допустимые кадры)")
    if res.curve_orb and "c_obj" in res.curve_orb[0]:
        ax.plot(ko, [r["c_obj"] for r in res.curve_orb], "^-", ms=3, color="tab:green",
                label=f"объектная C_obj (θ = {res.theta:g})")
    ax.axhline(res.reachable_pot, color="tab:blue", ls=":", lw=1,
               label=f"потолок потенциальный {res.reachable_pot:.3f}")
    ax.axhline(res.reachable_orb, color="tab:orange", ls=":", lw=1,
               label=f"потолок орбитальный {res.reachable_orb:.3f}")
    ax.set_xlabel("число кадров k")
    ax.set_ylabel("полнота досъёмки")
    ax.set_ylim(0.0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


with tab_orb:
    st.subheader("Орбитальная модель РСА-досъёмки скрытой области (plane_sar)")
    st.caption(
        "Полный цикл: совместная модель (вкладка «Совместная модель района ДЗЗ») → "
        "скрытая область U = T ∩ B → потенциальные геометрические кадры РСА (сетка над "
        "районом для каждого азимута) → орбитальная модель plane_sar: группировка КА в "
        "ССО (синтетические TLE, SGP4), пролёты над районом, окна видимости и "
        "допустимости (углы визирования, отклонения луча, бюджет времени пролёта), "
        "планировщик кадров за пролёт → орбитально допустимые кадры → полнота "
        "досъёмки C_U(k) с точным учётом перекрытий. Потенциальное покрытие — по всем "
        "геометрическим кадрам без орбитальных ограничений."
    )

    j_res = st.session_state.get("j_result")
    if j_res is None:
        st.info("Сначала постройте совместную модель во вкладке «Совместная модель "
                "района ДЗЗ» — орбитальный расчёт использует её скрытую область U.")
    else:
        from sro_generator.orbital.sarplan.config import PRESETS as _SAR_PRESETS

        oc1, oc2, oc3, oc4 = st.columns(4)
        o_preset = oc1.selectbox("КА / режим РСА", list(_SAR_PRESETS),
                                 format_func=lambda k: _SAR_PRESETS[k].name, key="o_preset")
        o_planes = oc2.number_input("Плоскостей группировки", value=1, min_value=1,
                                    max_value=4, step=1, key="o_planes")
        o_per_plane = oc3.number_input("КА в плоскости", value=1, min_value=1, step=1,
                                       key="o_per_plane")
        o_horizon = oc4.number_input("Горизонт планирования, ч", value=24.0, min_value=1.0,
                                     step=6.0, key="o_horizon")
        oc5, oc6, oc7, oc8 = st.columns(4)
        import datetime as _dt

        o_epoch = oc5.date_input("Эпоха (начало горизонта)", value=_dt.date(2026, 6, 1),
                                 key="o_epoch")
        o_method = oc6.selectbox("Метод планировщика",
                                 ["proposed_cluster", "proposed", "proposed_full",
                                  "greedy_priority", "seq_analog2", "dp_additive"],
                                 key="o_method")
        o_frame_km = oc7.number_input("Размер кадра, км", value=5.0, min_value=1.0,
                                      step=0.5, key="o_frame_km")
        o_azimuths = oc8.text_input("Азимуты пролётов, °", value="30, 120, 210, 300",
                                    key="o_azimuths")
        oc9, oc10 = st.columns(2)
        o_target = oc9.selectbox(
            "Цель досъёмки",
            ["hidden_area", "whole_objects"],
            format_func=lambda m: {"hidden_area": "Скрытая область U = T ∩ B",
                                   "whole_objects": "Объекты целиком (если скрыта "
                                                    "хотя бы часть)"}[m],
            key="o_target")
        o_theta = oc10.slider("Порог целостности объекта θ", 0.5, 1.0, 0.95, 0.05,
                              disabled=o_target != "whole_objects", key="o_theta")

        try:
            o_az_list = tuple(float(a) for a in o_azimuths.replace(";", ",").split(",")
                              if a.strip())
        except ValueError:
            st.error("Азимуты: список чисел через запятую.")
            st.stop()

        o_controls = (id(j_res), str(o_preset), int(o_planes), int(o_per_plane),
                      float(o_horizon), str(o_epoch), str(o_method), float(o_frame_km),
                      o_az_list, str(o_target), float(o_theta))
        if st.session_state.get("o_controls") != o_controls:
            if st.session_state.get("o_result") is not None:
                st.info("Параметры орбитального расчёта или совместная модель изменились. "
                        "Нажмите «Выполнить орбитальный расчёт».")
            st.session_state["o_result"] = None
            st.session_state["o_controls"] = o_controls

        if st.button("Выполнить орбитальный расчёт", type="primary", key="o_run"):
            st.session_state["o_result"] = None
            try:
                o_params = OrbitalParams(
                    sensor_preset=str(o_preset), n_planes=int(o_planes),
                    per_plane=int(o_per_plane),
                    epoch=_dt.datetime.combine(o_epoch, _dt.time()),
                    horizon_h=float(o_horizon), method=str(o_method))
                o_frames_cfg = GeometricFrameParams(frame_km=float(o_frame_km),
                                                    azimuths_deg=o_az_list)
            except ValueError as exc:
                st.error(f"Ошибка параметров: {exc}")
                st.stop()
            with st.spinner("Орбитальная модель: эфемериды SGP4, пролёты, окна "
                            "допустимости, планировщик…"):
                try:
                    o_result = run_orbital_reshoot(
                        j_res, st.session_state["j_local"], o_params, o_frames_cfg,
                        target_mode=str(o_target), theta=float(o_theta))
                except ValueError as exc:
                    st.error(f"Ошибка расчёта: {exc}")
                    st.stop()
            st.session_state["o_result"] = o_result

        o_result = st.session_state.get("o_result")
        if o_result is not None:
            o_sum = o_result.summary()
            om = render_orbital_map(o_result, "/tmp/sro_orbital_map.png")
            oc_l, oc_r = st.columns([3, 2])
            with oc_l:
                st.image(str(om), caption="Орбитально допустимые кадры над скрытой областью")
            with oc_r:
                st.subheader("Итоги орбитального расчёта")
                st.metric("КА в группировке", f"{o_sum['n_satellites']}")
                st.metric("Пролётов за горизонт", f"{o_sum['n_passes']}")
                st.metric("Кадров-кандидатов (с U)", f"{o_sum['n_candidate_frames']}")
                st.metric("Орбитально допустимых кадров", f"{o_sum['n_feasible_frames']}")
                if o_sum["target_mode"] == "whole_objects":
                    st.metric("Целевых объектов (скрыта часть)",
                              f"{o_sum['n_target_objects']}")
                    c_obj_last = next((p["c_obj"] for p in reversed(o_result.curve_orb)
                                       if "c_obj" in p), None)
                    if c_obj_last is not None:
                        st.metric(f"Объектная полнота C_obj (θ = {o_sum['theta']:g})",
                                  f"{c_obj_last:.4f}")
                st.metric("Потенциальный потолок C_U", f"{o_sum['reachable_pot']:.4f}")
                st.metric("Орбитальный потолок C_U", f"{o_sum['reachable_orb']:.4f}")
                st.metric("Разрыв потенциал/орбита", f"{o_sum['orbit_gap']:.4f}")
                st.metric("S(U), км²", f"{o_sum['area_u_m2'] / 1e6:.2f}")

            ocv = render_orbital_curves(o_result, "/tmp/sro_orbital_curves.png")
            st.image(str(ocv), caption="Полнота досъёмки C_U(k): потенциальная и "
                                       "орбитально достижимая")

            st.subheader("План съёмки (пролёт × кадр)")
            if o_result.plan_rows:
                st.dataframe(pd.DataFrame(o_result.plan_rows))
            else:
                st.warning("За горизонт не назначено ни одного кадра — увеличьте горизонт "
                           "или число КА.")

            import json as _json3

            od1, od2, od3 = st.columns(3)
            od1.download_button(
                "Скачать сводку (JSON)",
                _json3.dumps(o_sum, ensure_ascii=False, indent=2, default=str),
                file_name="orbital_reshoot_summary.json", mime="application/json")
            if o_result.plan_rows:
                od2.download_button(
                    "Скачать план (CSV)",
                    pd.DataFrame(o_result.plan_rows).to_csv(index=False).encode("utf-8"),
                    file_name="orbital_plan.csv", mime="text/csv")
            with open(ocv, "rb") as f:
                od3.download_button("Скачать график C_U(k) (PNG)", f.read(),
                                    file_name="orbital_curves.png", mime="image/png")
            st.caption(
                "Потенциальная полнота — жадный отбор среди всех геометрических кадров "
                "(без орбитальных ограничений); орбитально достижимая — только среди "
                "кадров, назначенных планировщиком plane_sar на реальные пролёты "
                "группировки (SGP4, окна допустимости). Перекрытия кадров учитываются "
                "объединениями GEOS — двойного счёта площадей нет."
            )


# ---------------------------------------------------------------------------
# Вкладка 7. Сравнение стратегий досъёмки
# ---------------------------------------------------------------------------
with tab_cmp:
    st.subheader("Сравнение стратегий досъёмки: повторная ОЭС против ОЭС + РСА")
    st.caption(
        "Каждая оптическая съёмка формирует облачную маску Bᵢ с заданной долей "
        "облачности q; после m повторных съёмок остаточная скрытая область "
        "Uₘ = T ∩ B₁ ∩ … ∩ Bₘ, полнота P_опт(m) = 1 − S(Uₘ)/S(T). Временная "
        "корреляция облачности ρ: съёмка i ≥ 2 с вероятностью ρ повторяет "
        "устойчивое облачное поле (ρ = 0 — независимые поля, ρ = 1 — устойчивые). "
        "Стратегии (парно, на одних сценариях): A — только повторная ОЭС; "
        "B — одна ОЭС + РСА-досъёмка U₁; C — m повторных ОЭС + РСА остатка Uₘ. "
        "РСА — орбитально допустимые кадры планировщика plane_sar (SGP4), "
        "перекрытия кадров учитываются объединениями GEOS без двойного счёта."
    )

    from sro_generator import repeat_optical as ro
    from sro_generator.target_model import TARGET_MODELS as _TM
    from shapely.ops import unary_union
    import math

    cc1, cc2, cc3, cc4 = st.columns(4)
    c_law = cc1.selectbox("Закон размещения объектов T", list(_TM),
                          format_func=lambda m: {"uniform": "Равномерно-случайное",
                                                 "cluster": "Групповое",
                                                 "regular": "Регулярное",
                                                 "linear": "Линейное",
                                                 "curved": "Криволинейное"}[m],
                          key="c_law")
    c_q = cc2.selectbox("Облачность q", [0.2, 0.4, 0.6, 0.8], index=1, key="c_q")
    c_rho = cc3.slider("Временная корреляция облачности ρ", 0.0, 1.0, 0.0, 0.1,
                       key="c_rho")
    c_seed = cc4.number_input("Стартовое число генератора случайных чисел (целое ≥ 0)", value=42, min_value=0, step=1, key="c_seed")
    cc5, cc6, cc7 = st.columns(3)
    c_mmax = cc5.number_input("Макс. число оптических съёмок m", value=10, min_value=1,
                              max_value=15, step=1, key="c_mmax")
    c_ntr = cc6.number_input("Число испытаний (сценариев)", value=10, min_value=1,
                             max_value=200, step=1, key="c_ntr")
    from sro_generator.orbital.sarplan.config import PRESETS as _CMP_PRESETS
    c_preset = cc7.selectbox("КА / режим РСА", list(_CMP_PRESETS),
                             format_func=lambda k: _CMP_PRESETS[k].name, key="c_preset")
    st.caption(f"Режим облачности: **{ro.mode_for_rho(float(c_rho))}** "
               f"(independent — независимые, correlated — частично коррелированные, "
               f"persistent — устойчивые поля). Кадры РСА 5×5 км, азимуты "
               f"{{30, 120, 210, 300}}°, 1 КА, горизонт 24 ч, k = 0…70.")

    c_controls = (str(c_law), float(c_q), float(c_rho), int(c_seed), int(c_mmax),
                  int(c_ntr), str(c_preset))
    if st.session_state.get("c_controls") != c_controls:
        if st.session_state.get("c_rows") is not None:
            st.info("Параметры изменились. Нажмите «Выполнить сравнение стратегий».")
        st.session_state["c_rows"] = None
        st.session_state["c_controls"] = c_controls

    if st.button("Выполнить сравнение стратегий", type="primary", key="c_run"):
        st.session_state["c_rows"] = None
        m_check = tuple(m for m in (1, 2, 3, 5, 10) if m <= int(c_mmax))
        rows = []
        prog = st.progress(0.0, text="Испытания…")
        try:
            for i in range(int(c_ntr)):
                rows.append(ro.run_scenario({
                    "law": str(c_law), "q": float(c_q), "rho": float(c_rho),
                    "seed": int(c_seed) * 1000 + i, "rep": i,
                    "m_max": int(c_mmax), "m_checkpoints": m_check,
                    "k_checkpoints": (0, 5, 10, 20, 30, 50, 70),
                    "with_orbital": True,
                    "orbital": OrbitalParams(sensor_preset=str(c_preset)),
                }))
                prog.progress((i + 1) / int(c_ntr),
                              text=f"Испытание {i + 1}/{int(c_ntr)}")
        except PlacementError as exc:
            st.error(f"Ошибка размещения: {exc}")
            st.stop()
        prog.empty()
        st.session_state["c_rows"] = rows

    c_rows = st.session_state.get("c_rows")
    if c_rows:
        ok_rows = [r for r in c_rows if r.get("status") == "ok"]
        n_bad = sum(1 for r in c_rows if not r.get("invariants_ok", True))
        m_check = tuple(m for m in (1, 2, 3, 5, 10) if m <= int(c_mmax))
        ks = (0, 5, 10, 20, 30, 50, 70)

        cm = st.columns(4)
        cm[0].metric("Испытаний (ok)", f"{len(ok_rows)}/{len(c_rows)}")
        cm[1].metric("P_опт(1), среднее",
                     f"{np.mean([r['p_opt_m1'] for r in ok_rows]):.4f}")
        cm[2].metric(f"P_опт({m_check[-1]}), среднее",
                     f"{np.mean([r[f'p_opt_m{m_check[-1]}'] for r in ok_rows]):.4f}")
        cm[3].metric("Нарушений инвариантов", f"{n_bad}")

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 2, figsize=(13, 9))

        # 1. P_опт(m)
        means = [ro.summarize_values([r[f"p_opt_m{m}"] for r in ok_rows])["m_star"]
                 for m in m_check]
        halves = [ro.summarize_values([r[f"p_opt_m{m}"] for r in ok_rows])["epsilon"]
                  for m in m_check]
        axes[0][0].errorbar(list(m_check), means, yerr=halves, marker="o", capsize=3)
        axes[0][0].set_xlabel("число оптических съёмок m")
        axes[0][0].set_ylabel("P_опт(m)")
        axes[0][0].set_title("Стратегия A: повторная ОЭС (95%-й ДИ)")
        axes[0][0].grid(True, alpha=0.3)

        # 2. P_итог(k): B и C(m)
        for m, color in zip(m_check, plt.cm.tab10.colors):
            vals = [ro.summarize_values([r[f"C{m}_p_t_k{k}"] for r in ok_rows])["m_star"]
                    for k in ks]
            lab = "B: ОЭС(1) + РСА" if m == 1 else f"C: ОЭС({m}) + РСА"
            axes[0][1].plot(ks, vals, marker="s", markersize=4, linewidth=1.4,
                            color=color, label=lab)
        axes[0][1].axhline(0.9, color="k", linestyle=":", linewidth=0.9)
        axes[0][1].axhline(0.95, color="k", linestyle="--", linewidth=0.9)
        axes[0][1].set_xlabel("бюджет РСА k (кадры)")
        axes[0][1].set_ylabel("P_итог(m, k)")
        axes[0][1].set_title("Стратегии B и C: полнота против бюджета РСА")
        axes[0][1].legend(fontsize=8)
        axes[0][1].grid(True, alpha=0.3)

        # 3. Остаточная скрытая область S(Uₘ)/S(T)
        hid = [ro.summarize_values([r[f"area_u_m{m}_km2"] for r in ok_rows])["m_star"]
               for m in m_check]
        hid_h = [ro.summarize_values([r[f"area_u_m{m}_km2"] for r in ok_rows])["epsilon"]
                 for m in m_check]
        axes[1][0].errorbar(list(m_check), hid, yerr=hid_h, marker="o", capsize=3,
                            color="#d62728")
        axes[1][0].set_xlabel("число оптических съёмок m")
        axes[1][0].set_ylabel("S(Uₘ), км²")
        axes[1][0].set_title("Остаточная скрытая область")
        axes[1][0].grid(True, alpha=0.3)

        # 4. Минимальный ресурс для порогов 90/95
        labels, a_v, b_v, c_v = [], [], [], []
        for gamma in (90, 95):
            labels.append(f"A: m ({gamma}%)")
            vals = [r[f"A_m_{gamma}"] for r in ok_rows if isinstance(r.get(f"A_m_{gamma}"), (int, float))]
            a_v.append(np.mean(vals) if vals else math.nan)
            labels.append(f"B: k ({gamma}%)")
            vals = [r[f"B_k_{gamma}"] for r in ok_rows if isinstance(r.get(f"B_k_{gamma}"), (int, float))]
            b_v.append(np.mean(vals) if vals else math.nan)
            labels.append(f"C({m_check[-1]}): k ({gamma}%)")
            vals = [r[f"C{m_check[-1]}_k_{gamma}"] for r in ok_rows
                    if isinstance(r.get(f"C{m_check[-1]}_k_{gamma}"), (int, float))]
            c_v.append(np.mean(vals) if vals else math.nan)
        xpos = np.arange(len(labels))
        axes[1][1].bar(xpos, [v if not math.isnan(v) else 0.0 for v in
                              [a_v[0], b_v[0], c_v[0], a_v[1], b_v[1], c_v[1]]],
                       color=["#1f77b4", "#ff7f0e", "#2ca02c"] * 2)
        axes[1][1].set_xticks(xpos)
        axes[1][1].set_xticklabels(labels, fontsize=8, rotation=20)
        axes[1][1].set_ylabel("средний минимальный ресурс")
        axes[1][1].set_title("Минимальный ресурс для порогов 90/95 %\n(0 — порог недостижим)")
        axes[1][1].grid(True, alpha=0.3, axis="y")

        fig.suptitle(f"{c_law}, q = {c_q}, ρ = {c_rho:g} ({ro.mode_for_rho(float(c_rho))}), "
                     f"{len(ok_rows)} испытаний")
        fig.tight_layout()
        fig_path = "/tmp/sro_compare_strategies.png"
        fig.savefig(fig_path, dpi=130)
        plt.close(fig)
        st.image(fig_path, caption="Сравнение стратегий досъёмки")

        # вероятности достижения порогов и преимущества
        st.subheader("Вероятности достижения порогов и ресурс")
        tbl = []
        for gamma in (90, 95):
            row_t = {"порог": f"{gamma}%"}
            vals = [r[f"A_m_{gamma}"] for r in ok_rows if isinstance(r.get(f"A_m_{gamma}"), (int, float))]
            row_t["A: P(достижения)"] = f"{len(vals) / len(ok_rows):.2f}"
            row_t["A: m среднее"] = f"{np.mean(vals):.1f}" if vals else "—"
            vals = [r[f"B_k_{gamma}"] for r in ok_rows if isinstance(r.get(f"B_k_{gamma}"), (int, float))]
            row_t["B: P(достижения)"] = f"{len(vals) / len(ok_rows):.2f}"
            row_t["B: k среднее"] = f"{np.mean(vals):.1f}" if vals else "—"
            vals = [r[f"B_time_h_{gamma}"] for r in ok_rows
                    if isinstance(r.get(f"B_time_h_{gamma}"), (int, float))]
            row_t["B: время, ч"] = f"{np.mean(vals):.1f}" if vals else "—"
            vals = [r[f"C{m_check[-1]}_k_{gamma}"] for r in ok_rows
                    if isinstance(r.get(f"C{m_check[-1]}_k_{gamma}"), (int, float))]
            row_t[f"C({m_check[-1]}): P(достижения)"] = f"{len(vals) / len(ok_rows):.2f}"
            row_t[f"C({m_check[-1]}): k среднее"] = f"{np.mean(vals):.1f}" if vals else "—"
            tbl.append(row_t)
        st.dataframe(pd.DataFrame(tbl))

        adv_b = ro.summarize_values([r["advantage_B_over_optical_k30"] for r in ok_rows
                                     if isinstance(r.get("advantage_B_over_optical_k30"), float)
                                     and not math.isnan(r["advantage_B_over_optical_k30"])])
        adv_c = ro.summarize_values(
            [r[f"C{m_check[-1]}_p_t_k30"] - r["B_p_t_k30"] for r in ok_rows])
        ca, cb = st.columns(2)
        ca.metric("Вклад РСА (B − ОЭС(1)) при k = 30",
                  f"{adv_b['m_star']:+.4f} ± {adv_b['epsilon']:.4f}")
        cb.metric(f"Вклад повторной оптики (C({m_check[-1]}) − B) при k = 30",
                  f"{adv_c['m_star']:+.4f} ± {adv_c['epsilon']:.4f}")

        # визуализация изменения облачных масок (первый сценарий, без орбиты)
        st.subheader("Изменение облачных масок между съёмками (сценарий 1)")
        try:
            district_c, _ = ro.research_district()
            targets_c = generate_target_objects(
                ro.research_target_params(str(c_law)), district_c,
                ro._rng(int(c_seed) * 1000, 0, ro._TARGET_SALT))
            tu_c = unary_union([o.geometry for o in targets_c.objects])
            seq_c = ro.generate_mask_sequence(
                ro.RepeatOpticalParams(q=float(c_q), rho=float(c_rho),
                                       n_shots_max=int(c_mmax)),
                district_c, ro._rng(int(c_seed) * 1000, 0, ro._CLOUD_SALT + ro._SEQ_SALT))
            mask_png = "/tmp/sro_mask_evolution.png"
            ro.render_mask_evolution(seq_c, district_c, tu_c, mask_png, max_panels=6)
            st.image(mask_png, caption=f"Маски Bᵢ и остаточная область Uₘ; "
                                       f"перекрытие масок (Жаккар) = {seq_c.jaccard_mean:.3f}, "
                                       f"повторов устойчивого поля: {seq_c.n_reused}")
        except Exception as exc:
            st.warning(f"Визуализация масок не построена: {exc}")

        cd1, cd2 = st.columns(2)
        cd1.download_button(
            "Скачать результаты испытаний (CSV)",
            pd.DataFrame([{k: v for k, v in r.items()
                           if not k.endswith("_curve") and k != "C_curves"}
                          for r in c_rows]).to_csv(index=False).encode("utf-8"),
            file_name="compare_strategies_runs.csv", mime="text/csv")
        cd2.download_button(
            "Скачать сводку (JSON)",
            json.dumps({"params": {"law": str(c_law), "q": float(c_q), "rho": float(c_rho),
                                   "n_trials": len(c_rows), "m_max": int(c_mmax)},
                        "thresholds": tbl},
                       ensure_ascii=False, indent=2),
            file_name="compare_strategies_summary.json", mime="application/json")
        st.caption(
            "Все стратегии сравниваются парно на одних сценариях (общие стартовые числа объектов, "
            "масок и кадров). Орбитальная допустимость кадров вычисляется планировщиком "
            "plane_sar один раз на сценарий по области U₁ ⊇ Uₘ. Численные значения — "
            "результаты моделирования, а не теоретические оценки."
        )

    # ------------------------------------------------------------------
    # Оптические помехи (версия 3.3.0): тонкая облачность/туман/дым, тени
    # облаков и синтетического рельефа, блики на воде. Сплошная облачность —
    # прежняя модель выше (не изменена).
    # ------------------------------------------------------------------
    from sro_generator import optical_effects as oe

    with st.expander("Оптические помехи: тонкая облачность, тени, блики (Q-модель)"):
        st.caption(
            "Качество наблюдения Q_i(x) = Q_cloud·Q_atm·Q_shadow·Q_glint ∈ [0, 1]; "
            "пиксель пригоден при Q_i ≥ Q_min. V_m = T ∩ ⋃{x: Q_i ≥ Q_min}, "
            "P_опт(m) = S(V_m)/S(T). Тени облаков — смещение полей против Солнца на "
            "d = h·tan(z); рельеф — синтетическая сумма гауссовых форм + уклон "
            "(генерируется один раз на сценарий по стартовому числу), тени — трассировкой "
            "солнечного луча; блики — зеркальное отражение Солнца, только над водой. "
            "Без параметров Солнца/воды/КА соответствующий эффект отключается "
            "(причина фиксируется в результатах)."
        )
        fx1, fx2, fx3, fx4 = st.columns(4)
        fx_atm = fx1.checkbox("Тонкая облачность/туман/дым", value=False, key="fx_atm")
        fx_csh = fx2.checkbox("Тени от облаков", value=False, key="fx_csh")
        fx_tsh = fx3.checkbox("Тени рельефа", value=False, key="fx_tsh")
        fx_glint = fx4.checkbox("Блики на воде", value=False, key="fx_glint")
        fx5, fx6, fx7, fx8 = st.columns(4)
        fx_qmin = fx5.slider("Порог пригодности Q_min", 0.1, 1.0, 0.5, 0.05, key="fx_qmin")
        fx_sun_az = fx6.slider("Азимут Солнца, °", 0.0, 359.0, 135.0, 5.0, key="fx_sun_az")
        fx_sun_el = fx7.slider("Высота Солнца, °", 5.0, 85.0, 35.0, 5.0, key="fx_sun_el")
        fx_tau = fx8.slider("Интенсивность атмосферы τ, ×", 0.5, 3.0, 1.0, 0.5,
                            key="fx_tau")
        fx9, fx10, fx11, fx12 = st.columns(4)
        fx_rho_atm = fx9.slider("Устойчивость атмосферы ρ_atm", 0.0, 1.0, 0.0, 0.1,
                                key="fx_rho_atm")
        fx_ampl = fx10.slider("Высота форм рельефа, м", 200, 2000, 800, 100,
                              key="fx_ampl")
        fx_gamma = fx11.slider("Глубина блика γ", 0.0, 1.0, 0.6, 0.1, key="fx_gamma")
        fx_water_mode = fx12.selectbox("Маска воды", ["синтетическая", "GeoJSON-файл",
                                                      "нет (блики выкл.)"], key="fx_water")
        fx_water_file = None
        if fx_water_mode == "GeoJSON-файл":
            fx_water_file = st.file_uploader("Маска воды (GeoJSON, WGS 84, Polygon)",
                                             type=["geojson", "json"], key="fx_water_file")
        need_sun = fx_csh or fx_tsh or fx_glint
        fx_controls = (fx_atm, fx_csh, fx_tsh, fx_glint, float(fx_qmin),
                       float(fx_sun_az), float(fx_sun_el), float(fx_tau),
                       float(fx_rho_atm), int(fx_ampl), float(fx_gamma),
                       str(fx_water_mode),
                       fx_water_file.getvalue() if fx_water_file is not None else None)
        if st.session_state.get("fx_controls") != fx_controls:
            if st.session_state.get("fx_rows") is not None:
                st.info("Параметры помех изменились. Нажмите «Выполнить с помехами».")
            st.session_state["fx_rows"] = None
            st.session_state["fx_controls"] = fx_controls

        if st.button("Выполнить с помехами", type="primary", key="fx_run"):
            st.session_state["fx_rows"] = None
            st.session_state["fx_scn"] = None
            district_fx, local_fx = ro.research_district()
            sun_fx = oe.SunGeometry(float(fx_sun_az), float(fx_sun_el)) if need_sun else None
            water_fx = None
            if fx_glint:
                if fx_water_mode == "GeoJSON-файл" and fx_water_file is not None:
                    from shapely.geometry import Polygon as _ShpPolygon
                    from shapely.geometry import shape as _shape
                    gj = json.loads(fx_water_file.getvalue().decode("utf-8"))
                    feats = gj.get("features", [gj])
                    polys = []
                    for ft in feats:
                        g = _shape(ft["geometry"] if ft.get("type") == "Feature" else ft)
                        parts = [g] if g.geom_type == "Polygon" else list(g.geoms)
                        for p in parts:
                            xs, ys = zip(*[local_fx.to_xy(x, y) for x, y in p.exterior.coords])
                            polys.append(_ShpPolygon(zip(xs, ys)))
                    if polys:
                        water_fx = unary_union(polys)
                        if water_fx.geom_type != "Polygon":
                            water_fx = max((g for g in water_fx.geoms
                                            if g.geom_type == "Polygon"),
                                           key=lambda g: g.area)
                elif fx_water_mode == "синтетическая":
                    water_fx = oe.synthetic_water_mask(
                        district_fx, np.random.default_rng(int(c_seed) * 1000))
            cfg_fx = oe.EffectsConfig(
                q_min=float(fx_qmin),
                with_atmosphere=bool(fx_atm),
                with_cloud_shadow=bool(fx_csh),
                with_terrain_shadow=bool(fx_tsh),
                with_glint=bool(fx_glint),
                atmosphere=oe.AtmosphereParams(tau_min=0.3 * float(fx_tau),
                                               tau_max=1.5 * float(fx_tau),
                                               rho=float(fx_rho_atm)),
                cloud_shadow=oe.CloudShadowParams(),
                terrain=oe.TerrainParams(ampl_min_m=0.3 * int(fx_ampl),
                                         ampl_max_m=float(fx_ampl)),
                glint=oe.GlintParams(gamma=float(fx_gamma)),
                sun=sun_fx,
                view=(oe.ViewGeometry(azimuth_deg=(float(fx_sun_az) + 180.0) % 360.0,
                                      elevation_deg=float(fx_sun_el))
                      if fx_glint else None),
                water=water_fx)
            m_check = tuple(m for m in (1, 2, 3, 5, 10) if m <= int(c_mmax))
            fx_rows = []
            prog = st.progress(0.0, text="Испытания с помехами…")
            try:
                for i in range(int(c_ntr)):
                    fx_rows.append(oe.run_scenario_effects({
                        "law": str(c_law), "q": float(c_q), "rho": float(c_rho),
                        "seed": int(c_seed) * 1000 + i, "rep": i,
                        "m_max": int(c_mmax), "m_checkpoints": m_check,
                        "k_checkpoints": (0, 5, 10, 20, 30, 50, 70),
                        "with_orbital": True,
                        "orbital": OrbitalParams(sensor_preset=str(c_preset)),
                        "effects": cfg_fx,
                    }))
                    prog.progress((i + 1) / int(c_ntr),
                                  text=f"Испытание с помехами {i + 1}/{int(c_ntr)}")
            except PlacementError as exc:
                st.error(f"Ошибка размещения: {exc}")
                st.stop()
            prog.empty()
            st.session_state["fx_rows"] = fx_rows
            try:
                st.session_state["fx_scn"] = oe.build_effects_scenario({
                    "law": str(c_law), "q": float(c_q), "rho": float(c_rho),
                    "seed": int(c_seed) * 1000, "m_max": min(6, int(c_mmax)),
                    "effects": cfg_fx})
            except Exception as exc:
                st.session_state["fx_scn"] = None
                st.warning(f"Карта эффектов не построена: {exc}")

        fx_rows = st.session_state.get("fx_rows")
        if fx_rows:
            ok_fx = [r for r in fx_rows if r.get("status") == "ok"]
            m_check = tuple(m for m in (1, 2, 3, 5, 10) if m <= int(c_mmax))
            dis = next((r["effects_disabled"] for r in ok_fx if r.get("effects_disabled")), "")
            fm = st.columns(4)
            fm[0].metric("Испытаний (ok)", f"{len(ok_fx)}/{len(fx_rows)}")
            fm[1].metric("P_опт(1) с помехами",
                         f"{np.mean([r['p_opt_m1'] for r in ok_fx]):.4f}")
            fm[2].metric(f"P_опт({m_check[-1]}) с помехами",
                         f"{np.mean([r[f'p_opt_m{m_check[-1]}'] for r in ok_fx]):.4f}")
            fm[3].metric("Отключённые эффекты", dis if dis else "нет")
            if c_rows:
                ok_base = [r for r in c_rows if r.get("status") == "ok"]
                if ok_base:
                    st.caption(
                        f"Контроль: без новых помех P_опт(1) = "
                        f"{np.mean([r['p_opt_m1'] for r in ok_base]):.4f}, "
                        f"P_опт({m_check[-1]}) = "
                        f"{np.mean([r[f'p_opt_m{m_check[-1]}'] for r in ok_base]):.4f} "
                        f"(те же стартовые числа и параметры облачности).")

            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            fig_fx, axes_fx = plt.subplots(1, 2, figsize=(13, 5))
            means = [ro.summarize_values([r[f"p_opt_m{m}"] for r in ok_fx])["m_star"]
                     for m in m_check]
            halves = [ro.summarize_values([r[f"p_opt_m{m}"] for r in ok_fx])["epsilon"]
                      for m in m_check]
            axes_fx[0].errorbar(list(m_check), means, yerr=halves, marker="o",
                                capsize=3, label="с помехами")
            if c_rows:
                ok_base = [r for r in c_rows if r.get("status") == "ok"]
                if ok_base:
                    bm = [ro.summarize_values([r[f"p_opt_m{m}"] for r in ok_base])["m_star"]
                          for m in m_check]
                    axes_fx[0].plot(list(m_check), bm, marker="s", linestyle="--",
                                    label="без новых помех (контроль)")
            axes_fx[0].set_xlabel("число оптических съёмок m")
            axes_fx[0].set_ylabel("P_опт(m)")
            axes_fx[0].set_title("Стратегия A с оптическими помехами (95%-й ДИ)")
            axes_fx[0].legend(fontsize=9)
            axes_fx[0].grid(True, alpha=0.3)

            ks_fx = (0, 5, 10, 20, 30, 50, 70)
            for m, color in zip(m_check, plt.cm.tab10.colors):
                vals = [ro.summarize_values([r[f"C{m}_p_t_k{k}"] for r in ok_fx
                                             if isinstance(r.get(f"C{m}_p_t_k{k}"), float)])["m_star"]
                        for k in ks_fx]
                lab = "B: ОЭС(1) + РСА" if m == 1 else f"C: ОЭС({m}) + РСА"
                axes_fx[1].plot(ks_fx, vals, marker="s", markersize=4, linewidth=1.4,
                                color=color, label=lab)
            axes_fx[1].axhline(0.95, color="k", linestyle="--", linewidth=0.9)
            axes_fx[1].set_xlabel("бюджет РСА k (кадры)")
            axes_fx[1].set_ylabel("P_итог(m, k)")
            axes_fx[1].set_title("Граница эффективности: ОЭС против ОЭС + РСА")
            axes_fx[1].legend(fontsize=8)
            axes_fx[1].grid(True, alpha=0.3)
            fig_fx.tight_layout()
            fx_png = "/tmp/sro_effects_strategies.png"
            fig_fx.savefig(fx_png, dpi=130)
            plt.close(fig_fx)
            st.image(fx_png, caption="Оптические помехи: полнота и граница ОЭС/РСА")

            scn_fx = st.session_state.get("fx_scn")
            if scn_fx is not None:
                try:
                    map_png = "/tmp/sro_effects_map.png"
                    oe.render_effects_map(scn_fx, map_png, shot_index=1)
                    st.image(map_png, caption="Слои качества Q первой съёмки и рельеф")
                except Exception as exc:
                    st.warning(f"Карта эффектов не построена: {exc}")

            fd1, fd2, fd3 = st.columns(3)
            fd1.download_button(
                "Скачать результаты с помехами (CSV)",
                pd.DataFrame([{k: v for k, v in r.items()
                               if not k.endswith("_curve") and k != "C_curves"}
                              for r in fx_rows]).to_csv(index=False).encode("utf-8"),
                file_name="effects_strategies_runs.csv", mime="text/csv")
            fd2.download_button(
                "Скачать сводку помех (JSON)",
                json.dumps({"params": {"law": str(c_law), "q": float(c_q),
                                       "q_min": float(fx_qmin),
                                       "effects": [e for e, on in
                                                   (("atmosphere", fx_atm),
                                                    ("cloud_shadow", fx_csh),
                                                    ("terrain_shadow", fx_tsh),
                                                    ("glint", fx_glint)) if on],
                                       "sun": [float(fx_sun_az), float(fx_sun_el)]
                                       if need_sun else None,
                                       "disabled": dis,
                                       "n_trials": len(fx_rows)},
                           "p_opt_m": {str(m): float(np.mean([r[f"p_opt_m{m}"] for r in ok_fx]))
                                       for m in m_check}},
                          ensure_ascii=False, indent=2),
                file_name="effects_summary.json", mime="application/json")
            if scn_fx is not None:
                try:
                    import tempfile as _tmp
                    _gj_path = _tmp.NamedTemporaryFile(
                        suffix=".geojson", delete=False).name
                    oe.export_effects_geojson(scn_fx, _gj_path)
                    with open(_gj_path, "rb") as _f:
                        fd3.download_button("Скачать слои (GeoJSON)", _f.read(),
                                            file_name="effects_layers.geojson",
                                            mime="application/geo+json")
                except Exception as exc:
                    st.caption(f"GeoJSON не собран: {exc}")
            st.caption(
                "Помехи моделируются физически осмысленной геометрией (смещение теней "
                "против Солнца, трассировка луча над синтетическим рельефом, зеркальный "
                "блик), а не независимыми случайными масками. Рельеф генерируется один "
                "раз на сценарий и сохраняется между повторными съёмками. Анализ "
                "непрерывного поля Q (q_mean_m*) и бинарной пригодности A (a_frac_m*) "
                "ведётся раздельно и выгружается в CSV."
            )
