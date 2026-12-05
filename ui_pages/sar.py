"""Направление 4. Радиолокационная досъёмка: орбитальная модель plane_sar.

Перенесено из классической вкладки без изменения логики (переходный вид;
вычисления — ядро sro_generator/orbital). Использует результат направления 2
(скрытую область U совместной модели из session_state)."""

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
    page_header("Радиолокационная досъёмка (орбитальная модель РСА)")
    st.caption(
        'Орбитально-геометрическая модель досъёмки скрытой области: потенциальные кадры, пролёты группировки КА, окна допустимости, план съёмки. Использует скрытую область U из направления «2. Влияние облачности».')
    with st.sidebar:
        st.header("Сценарий")
        name = st.text_input("Имя сценария", "random_district_demo")
        rotation = st.number_input("Азимут поворота района, град", value=0.0)
        seed = st.number_input("Seed (базовый)", value=42, step=1)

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
        st.info("Сначала выполните расчёт в направлении «2. Влияние облачности» — "
                "орбитальный расчёт использует скрытую область U совместной модели.")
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

