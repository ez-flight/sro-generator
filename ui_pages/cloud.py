"""Направление 2. Влияние облачности на полноту оптической съёмки.

Новая страница интерфейса 4.0 (совместная модель района ДЗЗ): параметры —
в левой панели, результаты — KPI-карточки, карта, таблица, экспорт.
Вычисления — только ядро sro_generator/joint_model.py (не дублируются).
"""

from __future__ import annotations

import hashlib
import io
import json
import zipfile

import pandas as pd
import streamlit as st

from sro_generator.geometry import LocalCRS, build_district_polygon
from sro_generator.joint_model import (
    export_joint_geojson,
    generate_joint_model,
    joint_summary,
    render_joint_map,
)
from sro_generator.placement import PlacementError
from sro_generator.target_model import (
    MODEL_TITLES_RU,
    MODELS,
    TARGET_MODELS,
    SpatialModelParams,
    load_curve_geojson,
)

from ui_pages.styles import card_title, kpi_row, status_done


def _sidebar_params() -> dict:
    """Панель параметров эксперимента (левая колонка)."""
    p: dict = {}
    with st.sidebar:
        st.header("Район")
        p["center_lat"] = st.number_input("Центр: широта", value=55.0,
                                          format="%.6f", key="jm_lat")
        p["center_lon"] = st.number_input("Центр: долгота", value=60.0,
                                          format="%.6f", key="jm_lon")
        p["width"] = st.number_input("Ширина района, км", value=25.0,
                                     min_value=0.001, key="jm_w")
        p["height"] = st.number_input("Высота района, км", value=25.0,
                                      min_value=0.001, key="jm_h")
        p["rotation"] = st.number_input("Азимут поворота района, град",
                                        value=0.0, key="jm_rot")

        st.header("Объекты T")
        p["law"] = st.selectbox("Закон размещения", list(TARGET_MODELS),
                                format_func=lambda m: MODEL_TITLES_RU[m],
                                key="j_law")
        p["count"] = st.number_input("Число объектов", value=60, min_value=1,
                                     step=1, key="jm_count")
        c1, c2 = st.columns(2)
        p["area_min"] = c1.number_input("Площадь мин, км²", value=0.05,
                                        min_value=0.000001, key="jm_amin") * 1e6
        p["area_max"] = c2.number_input("Площадь макс, км²", value=0.5,
                                        min_value=0.000001, key="jm_amax") * 1e6
        with st.expander("Форма и размещение объектов"):
            c1, c2 = st.columns(2)
            p["vertices_min"] = c1.number_input("Вершин мин", value=3, min_value=3,
                                                max_value=10, step=1, key="jm_vmin")
            p["vertices_max"] = c2.number_input("Вершин макс", value=10,
                                                min_value=3, max_value=10, step=1,
                                                key="jm_vmax")
            p["irregularity"] = st.slider("Нерегулярность формы (0–1)", 0.0, 1.0,
                                          0.35, key="jm_irr")
            p["max_aspect"] = st.number_input("Предельное отношение сторон",
                                              value=2.5, min_value=1.01,
                                              key="jm_aspect")
            c1, c2 = st.columns(2)
            p["rot_min"] = c1.number_input("Поворот мин, град", value=0.0,
                                           key="jm_rmin")
            p["rot_max"] = c2.number_input("Поворот макс, град", value=360.0,
                                           key="jm_rmax")
            p["min_distance"] = st.number_input("Мин. расстояние, м", value=100.0,
                                                min_value=0.0, key="jm_mind")
            p["boundary_margin"] = st.number_input("Отступ от границы, м",
                                                   value=100.0, min_value=0.0,
                                                   key="jm_bm")
            p["max_attempts"] = st.number_input("Макс. попыток на объект",
                                                value=10000, min_value=1,
                                                step=1000, key="jm_att")

        law = p["law"]
        p["n_clusters"] = st.number_input("Групп (кластерный закон)", value=5,
                                          min_value=1, step=1,
                                          disabled=law != "cluster", key="j_nc")
        p["sigma"] = st.number_input("СКО группы, м", value=1500.0, min_value=1.0,
                                     disabled=law != "cluster", key="j_sig")
        p["jitter"] = st.slider("Дрожание решётки", 0.0, 1.0, 0.6,
                                disabled=law != "regular", key="j_jit")
        p["n_lines"] = st.number_input("Линейных структур", value=4, min_value=1,
                                       step=1, disabled=law != "linear",
                                       key="j_nl")
        p["line_sigma"] = st.number_input("СКО поперечного отклонения, м (линейное)",
                                          value=400.0, min_value=0.0,
                                          disabled=law != "linear", key="j_lsig")
        p["curve_bend"] = st.number_input("Извилистость кривой, м", value=4000.0,
                                          min_value=0.0, disabled=law != "curved",
                                          key="j_cb")
        p["curve_width"] = st.number_input("Ширина коридора, м (криволинейное)",
                                           value=1000.0, min_value=0.0,
                                           disabled=law != "curved", key="j_cw")
        p["curve_corr"] = st.number_input("Расстояние корреляции кривизны, м",
                                          value=8000.0, min_value=1.0,
                                          disabled=law != "curved", key="j_cc")
        p["curve_sin"] = st.number_input(
            "Коэффициент извилистости K (0 — режим амплитуды)",
            value=1.2, min_value=0.0, max_value=2.6, step=0.1,
            disabled=law != "curved", key="j_cs")
        curve_file = st.file_uploader("Импорт кривой T из GeoJSON",
                                      type=["geojson", "json"],
                                      disabled=law != "curved",
                                      key="j_curve_file")
        if law == "curved":
            st.caption("Без файла кривая строится случайно (AR(2)-процесс "
                       "кривизны); объекты — равномерно по длине в коридоре.")
        p["curve_bytes"] = curve_file.getvalue() if curve_file is not None else None
        p["curve_hash"] = (hashlib.sha256(p["curve_bytes"]).hexdigest()
                           if p["curve_bytes"] is not None else None)

        st.header("Облачные поля B")
        p["use_obstacles"] = st.checkbox("Моделировать облачность", value=True,
                                         key="j_use_b")
        p["b_law"] = st.selectbox("Закон полей", list(MODELS), index=0,
                                  format_func=lambda m: MODEL_TITLES_RU[m],
                                  disabled=not p["use_obstacles"], key="j_b_law")
        c1, c2 = st.columns(2)
        p["b_count"] = c1.number_input("Число полей", value=8, min_value=1, step=1,
                                       disabled=not p["use_obstacles"],
                                       key="j_b_count")
        p["b_area_min"] = c2.number_input("Площадь мин, км²", value=20.0,
                                          min_value=0.1,
                                          disabled=not p["use_obstacles"],
                                          key="j_b_amin")
        p["b_area_max"] = st.number_input("Площадь макс, км²", value=60.0,
                                          min_value=0.1,
                                          disabled=not p["use_obstacles"],
                                          key="j_b_amax")

        st.header("Воспроизводимость")
        c1, c2 = st.columns(2)
        p["seed_t"] = c1.number_input("Seed объектов", value=42, step=1,
                                      key="j_seed_t")
        p["seed_b"] = c2.number_input("Seed облачности", value=7, step=1,
                                      key="j_seed_b")

        st.header("Слои карты")
        p["layers"] = {
            "district": st.checkbox("Район", value=True, key="j_l_d"),
            "obstacles": st.checkbox("Облачные поля", value=True, key="j_l_b"),
            "objects": st.checkbox("Контуры объектов", value=True, key="j_l_o"),
            "visible": st.checkbox("Видимая часть", value=True, key="j_l_v"),
            "reshoot": st.checkbox("Скрытая область U", value=True, key="j_l_r"),
        }
        st.button("Выполнить расчёт", type="primary", key="jm_run")
    return p


def _controls_key(p: dict) -> tuple:
    """Ключ инвалидации: изменение любого расчётного параметра сбрасывает
    прежний результат (слои карты не входят — они меняют только отрисовку)."""
    return (
        p["center_lat"], p["center_lon"], p["width"], p["height"], p["rotation"],
        p["law"], p["count"], p["vertices_min"], p["vertices_max"],
        p["area_min"], p["area_max"], p["irregularity"], p["max_aspect"],
        p["rot_min"], p["rot_max"], p["min_distance"], p["boundary_margin"],
        p["max_attempts"], p["n_clusters"], p["sigma"], p["jitter"],
        p["n_lines"], p["line_sigma"], p["curve_bend"], p["curve_width"],
        p["curve_corr"], p["curve_sin"], p["curve_hash"],
        p["use_obstacles"], p["b_law"], p["b_count"], p["b_area_min"],
        p["b_area_max"], p["seed_t"], p["seed_b"],
    )


def _run(p: dict) -> None:
    """Выполнить расчёт совместной модели (ядро joint_model)."""
    st.session_state["j_result"] = None
    st.session_state["j_summary"] = None
    st.session_state["j_local"] = None
    local = LocalCRS(p["center_lat"], p["center_lon"])
    district = build_district_polygon(local, p["width"] * 1000.0,
                                      p["height"] * 1000.0, p["rotation"])
    curve_line = None
    if p["curve_bytes"] is not None:
        try:
            curve_line = load_curve_geojson(
                json.loads(p["curve_bytes"].decode("utf-8-sig")), local)
        except (UnicodeDecodeError, ValueError) as exc:
            st.error(f"Ошибка импорта кривой: {exc}")
            return
    try:
        t_params = SpatialModelParams(
            model=p["law"], count=int(p["count"]),
            vertices_min=int(p["vertices_min"]), vertices_max=int(p["vertices_max"]),
            area_min_m2=float(p["area_min"]), area_max_m2=float(p["area_max"]),
            irregularity=float(p["irregularity"]),
            max_aspect_ratio=float(p["max_aspect"]),
            rotation_min_deg=float(p["rot_min"]),
            rotation_max_deg=float(p["rot_max"]),
            boundary_margin_m=float(p["boundary_margin"]),
            min_distance_m=float(p["min_distance"]),
            max_attempts_per_object=int(p["max_attempts"]),
            n_clusters=int(p["n_clusters"]), cluster_sigma_m=float(p["sigma"]),
            jitter_fraction=float(p["jitter"]), n_lines=int(p["n_lines"]),
            line_sigma_m=float(p["line_sigma"]),
            curve_bend_m=float(p["curve_bend"]),
            curve_width_m=float(p["curve_width"]),
            curve_correlation_m=float(p["curve_corr"]),
            curve_sinuosity=float(p["curve_sin"]),
        )
        b_params = None
        if p["use_obstacles"]:
            if p["b_area_min"] > p["b_area_max"]:
                st.error("Площадь поля мин не может превышать макс.")
                return
            b_params = SpatialModelParams(
                model=p["b_law"], count=int(p["b_count"]),
                vertices_min=6, vertices_max=10,
                area_min_m2=float(p["b_area_min"]) * 1e6,
                area_max_m2=float(p["b_area_max"]) * 1e6,
                irregularity=0.5, max_aspect_ratio=2.5,
                boundary_margin_m=0.0, allow_overlap=True,
                n_clusters=min(3, int(p["b_count"])), cluster_sigma_m=3000.0,
                jitter_fraction=0.6, n_lines=3, line_sigma_m=1500.0,
            )
    except ValueError as exc:
        st.error(f"Ошибка параметров: {exc}")
        return
    with st.spinner("Генерация совместной модели и геометрическое пересечение…"):
        try:
            result = generate_joint_model(
                t_params, b_params, district,
                target_seed=int(p["seed_t"]), obstacle_seed=int(p["seed_b"]),
                target_curve=curve_line)
        except PlacementError as exc:
            st.error(f"Ошибка размещения: {exc}")
            return
        st.session_state["j_result"] = result
        st.session_state["j_summary"] = joint_summary(result)
        st.session_state["j_local"] = local


def _show_results(p: dict) -> None:
    result = st.session_state.get("j_result")
    if result is None:
        return
    summary = st.session_state["j_summary"]
    status_done()
    c = summary["counts"]
    kpi_row([
        {"title": "Полнота оптики P_опт", "value": f"{summary['p_opt']:.3f}",
         "badge": "✓ инвариант выполнен" if summary["area_identity_ok"]
                  else "инвариант нарушен",
         "warn": not summary["area_identity_ok"]},
        {"title": "Скрытая доля P_скр", "value": f"{summary['p_skr']:.3f}",
         "badge": "✓ U = T ∩ B"},
        {"title": "Площадь объектов S(T)", "value": f"{summary['area_targets_m2'] / 1e6:.2f}",
         "unit": "км²", "badge": "✓ точные GEOS"},
        {"title": "Скрытая область S(U)", "value": f"{summary['area_reshoot_m2'] / 1e6:.2f}",
         "unit": "км²", "badge": f"препятствий B: {summary['n_obstacles']}"},
        {"title": "Объекты: видимы / частично / скрыты",
         "value": f"{c['visible']} / {c['partial']} / {c['hidden']}",
         "badge": f"✓ всего {summary['n_targets']}"},
    ])
    cd = result.targets.curve_diagnostics
    if result.targets.params.model == "curved" and cd:
        tgt = cd.get("sinuosity_target")
        st.caption(
            f"Криволинейный закон: K извилистости факт {cd['sinuosity_actual']:.3f}"
            + (f" при цели {tgt:.2f}" if tgt else "")
            + f"; длина русла {cd['river_length_m'] / 1000.0:.1f} км; "
              f"отвергнуто траекторий {cd['rejected']} из {cd['attempts']}.")

    map_path = render_joint_map(
        result, "/tmp/sro_joint_map.png",
        layers={"district": p["layers"]["district"],
                "obstacles": p["layers"]["obstacles"],
                "objects": p["layers"]["objects"],
                "visible": p["layers"]["visible"],
                "reshoot": p["layers"]["reshoot"]})
    col_l, col_r = st.columns([3, 2])
    with col_l:
        card_title("Карта совместной модели — объекты T и облачные поля B")
        st.image(str(map_path))
        st.caption(f"Район {p['width']:g} × {p['height']:g} км, локальная СК · "
                   f"seed T = {summary['target_seed']}, "
                   f"seed B = {summary['obstacle_seed']} (независимы) · "
                   "S(U) + S(T \\ B) = S(T), допуск 10⁻⁹")
    with col_r:
        card_title("Показатели эксперимента")
        st.dataframe(pd.DataFrame([
            {"показатель": "P_опт — оптическое покрытие объектов",
             "значение": round(summary["p_opt"], 4)},
            {"показатель": "P_скр — доля, требующая досъёмки РСА",
             "значение": round(summary["p_skr"], 4)},
            {"показатель": "S(T), км²",
             "значение": round(summary["area_targets_m2"] / 1e6, 2)},
            {"показатель": "S(U) = S(T ∩ B), км²",
             "значение": round(summary["area_reshoot_m2"] / 1e6, 2)},
            {"показатель": "S(T \\ B), км²",
             "значение": round(summary["area_visible_m2"] / 1e6, 2)},
        ]), hide_index=True, use_container_width=True)

    card_title("Геометрические характеристики объектов")
    st.dataframe(pd.DataFrame([
        {
            "object_id": r["object_id"],
            "area_m2": round(r["area_m2"], 1),
            "hidden_area_m2": round(r["hidden_area_m2"], 1),
            "hidden_fraction": round(r["hidden_fraction"], 4),
            "статус": {"visible": "видим", "partial": "частично скрыт",
                       "hidden": "скрыт"}[r["status"]],
        }
        for r in summary["per_object"]
    ]), hide_index=True, use_container_width=True)

    card_title("Экспорт")
    layers = export_joint_geojson(result, st.session_state["j_local"])
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, fc in layers.items():
            zf.writestr(f"joint_{name}.geojson",
                        json.dumps(fc, ensure_ascii=False))
    d1, d2, d3 = st.columns(3)
    d1.download_button("Скачать GeoJSON-слои (zip)", buf.getvalue(),
                       file_name="joint_model_geojson.zip",
                       mime="application/zip")
    d2.download_button("Скачать сводку (JSON)",
                       json.dumps(dict(summary), ensure_ascii=False, indent=2),
                       file_name="joint_model_summary.json",
                       mime="application/json")
    with open(map_path, "rb") as f:
        d3.download_button("Скачать карту (PNG)", f.read(),
                           file_name="joint_model_map.png", mime="image/png")
    st.caption(
        "GeoJSON (RFC 7946, WGS 84): слои district, objects (объекты T со "
        "статусом и долей скрытой площади), obstacles (облачные поля B), "
        "reshoot (полигоны U = T ∩ B для планирования РСА-досъёмки), "
        "visible (видимая оптике часть T \\ B).")


def render() -> None:
    st.markdown("## Влияние облачности на полноту оптической съёмки")
    st.caption(
        "Совместная стохастическая модель района ДЗЗ: целевые объекты T "
        "(пять законов размещения) и облачные поля B с независимыми seed. "
        "U = T ∩ B — участки, требующие РСА-досъёмки; "
        "P_опт = S(T \\ B)/S(T); P_скр = S(T ∩ B)/S(T); "
        "инвариант S(U) + S(T \\ B) = S(T) контролируется.")
    p = _sidebar_params()

    key = _controls_key(p)
    if st.session_state.get("j_controls") != key:
        if st.session_state.get("j_result") is not None:
            st.info("Параметры изменились. Нажмите «Выполнить расчёт».")
        st.session_state["j_result"] = None
        st.session_state["j_summary"] = None
        st.session_state["j_local"] = None
        st.session_state["j_controls"] = key
    if st.session_state.get("jm_run"):
        _run(p)
    _show_results(p)
