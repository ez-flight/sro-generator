"""Направление 1. Район и распределение объектов: генерация СРО и законы размещения.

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
    page_header("Район и распределение объектов")
    st.caption(
        'Генерация района со случайными объектами (СРО) и пять законов пространственного размещения объектов съёмки. Параметры — в левой панели.')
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
        ax.set_title(f"Район «{scenario.config.name}», seed={scenario.config.seed}")
        ax.grid(True, alpha=0.3)
        handles, lbls = ax.get_legend_handles_labels()
        by_label = dict(zip(lbls, handles))
        if by_label:
            ax.legend(by_label.values(), by_label.keys(), fontsize=8, loc="upper right")
        fig.tight_layout()
        fig.savefig(path, dpi=130)
        plt.close(fig)
        return path



    st.divider()

    st.subheader("Генерация района со случайными объектами (СРО)")
    st.caption(
        "Один прогон: детерминированная генерация из seed. Облачность — независимая "
        "бинарная маска «объект недоступен оптике»; кадры РСА — план досъёмки "
        "(запланированные наблюдения, не выполненные съёмки). Красным выделены "
        "кадры плана, серым со штриховкой — объекты под облачностью."
    )
    centers_df = st.data_editor(
        pd.DataFrame(columns=["object_id", "latitude", "longitude"]),
        num_rows="dynamic",
        key="manual_centers",
    )
    gen_k = st.number_input("Итераций досъёмки K", value=30, min_value=1, max_value=500, step=5,
                            key="gen_k")
    gen_sel = st.selectbox("Алгоритм досъёмки", ["greedy", "softmax"], key="gen_sel")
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
            st.image(str(preview), caption=f"Район «{config.name}», seed={config.seed}")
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


    st.divider()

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

    st.subheader("Модель объектов съёмки: законы пространственного размещения")
    st.caption(
        "Математическая модель пространственного распределения целевых объектов ДЗЗ "
        "в районе (панель «Район» и «Объекты» слева). Четыре базовых закона: "
        "равномерно-случайное, групповое (кластерное), регулярное (решётка с дрожанием) "
        "и линейное (вдоль прямых структур), а также криволинейное расширение линейного "
        "закона — вдоль случайной или импортированной из GeoJSON плавной кривой. Объекты "
        "имеют геометрию, размеры, площадь и координаты; соблюдаются границы района с "
        "отступом и минимальное расстояние; реализация воспроизводима по seed."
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

