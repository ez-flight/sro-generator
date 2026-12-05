"""Направление 6. Статистический анализ: испытания полноты покрытия и проверка законов.

Перенесено из классических вкладок без изменения логики (переходный вид;
вычисления — ядро sro_generator)."""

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



from ui_pages.styles import page_header


def render():
    page_header("Статистический анализ и сравнение")
    st.caption(
        'Метод статистических испытаний (M*(n), D̃(n), σ̃(n), ε(β,n)) для полноты покрытия района и проверки законов размещения объектов.')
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
        seed = st.number_input("Seed (базовый)", value=42, step=1)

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



    st.divider()

    st.subheader("Оценивание математического ожидания и дисперсии геометрической "
                 "полноты покрытия района при досъёмке средствами РСА ДЗЗ "
                 "методом статистических испытаний")
    st.caption(
        "Каждое испытание — новая случайная конфигурация объектов СРО со своим seed; "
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

        for p in chart_paths.values():
            st.image(str(p))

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


    st.divider()

    st.subheader("Статистическое исследование объектов съёмки: проверка законов "
                 "пространственного распределения и сходимость оценок")
    st.caption(
        "Одно статистическое испытание — одна независимая реализация пространственного "
        "распределения объектов (модель — вкладка «Модель объектов съёмки», район и объекты — "
        "панель слева). Исследование: n независимых реализаций каждого из пяти законов "
        "(четыре базовых и криволинейное); классические оценки M*(n), D̃(n), σ̃(n), "
        "ε(β,n) и доверительные интервалы. График 2 сопоставляет эмпирическую F*(r) "
        "расстояний до ближайшего соседа с независимым имитационным эталоном (другие seed) "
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
    ts_seed = ts4.number_input("Начальный seed испытаний", value=0, step=1, key="ts_seed")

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
            {"Параметр": "Начальный seed", "Значение": ts_settings["seed"]},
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
                "Одинаковый набор seed для всех извилистостей делает сравнение спаренным. "
                "Рост извилистости удлиняет ось кривой и может снижать концентрацию объектов; "
                "запрет пересечений и минимальные расстояния дополнительно регуляризуют "
                "точки, поэтому индексы отражают реализуемые конфигурации."
            )

        st.markdown("**Шесть обязательных научных графиков**")
        for name in sorted(ts_charts):
            png = next(p for p in ts_charts[name] if p.suffix == ".png")
            st.image(str(png))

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
# ---------------------------------------------------------------------------
# Вкладка 6. Орбитальная модель РСА-досъёмки (интеграция plane_sar)
# ---------------------------------------------------------------------------

