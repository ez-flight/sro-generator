"""Направление 2. Влияние облачности на полноту оптической съёмки.

Страница интерфейса 4.0 по утверждённому прототипу docs/ui4/index.html:
левая панель параметров с крупной кнопкой запуска; шапка со статусом;
ряд KPI-карточек; сетка белых карточек (карта, распределение P_скр по seed,
сходимость M*(n), классификация объектов, таблица показателей); строка
экспорта. Вычисления — только ядро sro_generator (joint_model, monte_carlo).
"""

from __future__ import annotations

import hashlib
import io
import json
import tempfile
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from sro_generator.geometry import LocalCRS, build_district_polygon
from sro_generator.joint_model import (
    JointModelResult,
    export_joint_geojson,
    generate_joint_model,
    joint_summary,
    render_joint_map,
)
from sro_generator.monte_carlo import classical_series
from sro_generator.placement import PlacementError
from sro_generator.target_model import (
    MODEL_TITLES_RU,
    MODELS,
    TARGET_MODELS,
    SpatialModelParams,
    load_curve_geojson,
)

from ui_pages.styles import (
    bars,
    card_footer,
    card_header,
    kpi_row,
    page_header,
    table,
)

_TMP = Path(tempfile.gettempdir())


def _sidebar_params() -> dict:
    """Левая панель параметров эксперимента (прототип: секции + кнопка)."""
    p: dict = {}
    with st.sidebar:
        st.header("Район")
        p["center_lat"] = st.number_input("Центр: широта", value=55.0,
                                          format="%.6f", key="jm_lat")
        p["center_lon"] = st.number_input("Центр: долгота", value=60.0,
                                          format="%.6f", key="jm_lon")
        c1, c2 = st.columns(2)
        p["width"] = c1.number_input("Ширина, км", value=25.0,
                                     min_value=0.001, key="jm_w")
        p["height"] = c2.number_input("Высота, км", value=25.0,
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
            p["vertices_min"] = c1.number_input("Вершин мин", value=3,
                                                min_value=3, max_value=10,
                                                step=1, key="jm_vmin")
            p["vertices_max"] = c2.number_input("Вершин макс", value=10,
                                                min_value=3, max_value=10,
                                                step=1, key="jm_vmax")
            p["irregularity"] = st.slider("Нерегулярность формы (0–1)", 0.0,
                                          1.0, 0.35, key="jm_irr")
            p["max_aspect"] = st.number_input("Предельное отношение сторон",
                                              value=2.5, min_value=1.01,
                                              key="jm_aspect")
            c1, c2 = st.columns(2)
            p["rot_min"] = c1.number_input("Поворот мин, град", value=0.0,
                                           key="jm_rmin")
            p["rot_max"] = c2.number_input("Поворот макс, град", value=360.0,
                                           key="jm_rmax")
            p["min_distance"] = st.number_input("Мин. расстояние, м",
                                                value=100.0, min_value=0.0,
                                                key="jm_mind")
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
        p["sigma"] = st.number_input("СКО группы, м", value=1500.0,
                                     min_value=1.0, disabled=law != "cluster",
                                     key="j_sig")
        p["jitter"] = st.slider("Дрожание решётки", 0.0, 1.0, 0.6,
                                disabled=law != "regular", key="j_jit")
        p["n_lines"] = st.number_input("Линейных структур", value=4,
                                       min_value=1, step=1,
                                       disabled=law != "linear", key="j_nl")
        p["line_sigma"] = st.number_input(
            "СКО поперечного отклонения, м (линейное)", value=400.0,
            min_value=0.0, disabled=law != "linear", key="j_lsig")
        p["curve_bend"] = st.number_input("Извилистость кривой, м",
                                          value=4000.0, min_value=0.0,
                                          disabled=law != "curved", key="j_cb")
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
        p["curve_bytes"] = (curve_file.getvalue()
                            if curve_file is not None else None)
        p["curve_hash"] = (hashlib.sha256(p["curve_bytes"]).hexdigest()
                           if p["curve_bytes"] is not None else None)

        st.header("Облачные поля B")
        p["use_obstacles"] = st.checkbox("Моделировать облачность", value=True,
                                         key="j_use_b")
        p["b_law"] = st.selectbox("Закон полей", list(MODELS), index=0,
                                  format_func=lambda m: MODEL_TITLES_RU[m],
                                  disabled=not p["use_obstacles"],
                                  key="j_b_law")
        c1, c2 = st.columns(2)
        p["b_count"] = c1.number_input("Число полей", value=8, min_value=1,
                                       step=1, disabled=not p["use_obstacles"],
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

        st.header("Статистическая серия")
        p["series_n"] = st.number_input(
            "Реализаций по seed облачности (0 — без серии)", value=30,
            min_value=0, max_value=500, step=5, key="jm_series")
        st.caption("Серия повторяет расчёт с seed B+1 … B+n при неизменных "
                   "объектах T — для гистограммы P_скр и сходимости M*(n).")

        st.header("Слои карты")
        p["layers"] = {
            "district": st.checkbox("Район", value=True, key="j_l_d"),
            "obstacles": st.checkbox("Облачные поля", value=True, key="j_l_b"),
            "objects": st.checkbox("Контуры объектов", value=True, key="j_l_o"),
            "visible": st.checkbox("Видимая часть", value=True, key="j_l_v"),
            "reshoot": st.checkbox("Скрытая область U", value=True, key="j_l_r"),
        }
        st.button("▶ Выполнить расчёт", type="primary", key="jm_run",
                  use_container_width=True)
    return p


def _controls_key(p: dict) -> tuple:
    """Изменение любого расчётного параметра сбрасывает прежний результат
    (слои карты не входят — они меняют только отрисовку)."""
    return (
        p["center_lat"], p["center_lon"], p["width"], p["height"],
        p["rotation"], p["law"], p["count"], p["vertices_min"],
        p["vertices_max"], p["area_min"], p["area_max"], p["irregularity"],
        p["max_aspect"], p["rot_min"], p["rot_max"], p["min_distance"],
        p["boundary_margin"], p["max_attempts"], p["n_clusters"], p["sigma"],
        p["jitter"], p["n_lines"], p["line_sigma"], p["curve_bend"],
        p["curve_width"], p["curve_corr"], p["curve_sin"], p["curve_hash"],
        p["use_obstacles"], p["b_law"], p["b_count"], p["b_area_min"],
        p["b_area_max"], p["seed_t"], p["seed_b"], p["series_n"],
    )


def _build_params(p: dict) -> tuple[SpatialModelParams, SpatialModelParams | None]:
    t_params = SpatialModelParams(
        model=p["law"], count=int(p["count"]),
        vertices_min=int(p["vertices_min"]),
        vertices_max=int(p["vertices_max"]),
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
            raise ValueError("Площадь поля мин не может превышать макс.")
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
    return t_params, b_params


def _run(p: dict) -> None:
    """Основной расчёт и статистическая серия (ядро joint_model)."""
    for key in ("j_result", "j_summary", "j_local", "j_series"):
        st.session_state[key] = None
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
        t_params, b_params = _build_params(p)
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
        summary = joint_summary(result)
        series = None
        n = int(p["series_n"])
        if n > 0 and b_params is not None:
            p_skr, hidden_frac = [], []
            for i in range(n):
                r_i = generate_joint_model(
                    t_params, b_params, district,
                    target_seed=int(p["seed_t"]),
                    obstacle_seed=int(p["seed_b"]) + 1 + i,
                    target_curve=curve_line)
                s_i = joint_summary(r_i)
                p_skr.append(s_i["p_skr"])
                c_i = s_i["counts"]
                hidden_frac.append(
                    (c_i["hidden"] + 0.5 * c_i["partial"])
                    / max(s_i["n_targets"], 1))
            series = {"p_skr": p_skr, "hidden_frac": hidden_frac,
                      "classical": classical_series(p_skr, beta=0.95)}
    st.session_state["j_result"] = result
    st.session_state["j_summary"] = summary
    st.session_state["j_local"] = local
    st.session_state["j_series"] = series
    st.session_state["j_when"] = datetime.now().strftime("%Y-%m-%d %H:%M")


def _render_histogram(p_skr: list[float], path: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    arr = np.asarray(p_skr, dtype=float)
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    ax.hist(arr, bins=min(12, max(5, len(arr) // 3)), color="#3b82f6",
            alpha=0.85, edgecolor="white")
    ax.axvline(arr.mean(), color="#dc2626", ls="--", lw=1.6,
               label=f"M* = {arr.mean():.3f}")
    ax.set_xlabel("P_скр")
    ax.set_ylabel("число реализаций")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def _render_convergence(classical: list[dict], path: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ns = [r["n"] for r in classical]
    mean = [r["m_star"] for r in classical]
    lo = [r["ci_low"] for r in classical]
    hi = [r["ci_high"] for r in classical]
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    ax.fill_between(ns, lo, hi, color="#93c5fd", alpha=0.45,
                    label="95 % ДИ (t, β = 0,95)")
    ax.plot(ns, mean, color="#1d4ed8", lw=2.2, label="M*(n)")
    ax.set_xlabel("объём серии n")
    ax.set_ylabel("P_скр")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def _show_results(p: dict) -> None:
    result: JointModelResult | None = st.session_state.get("j_result")
    if result is None:
        return
    summary = st.session_state["j_summary"]
    series = st.session_state.get("j_series")
    page_header("Влияние облачности на полноту оптической съёмки — результаты",
                done=True, when=st.session_state.get("j_when", ""))

    c = summary["counts"]
    kpi_row([
        {"title": "Полнота оптики P_опт", "value": f"{summary['p_opt']:.3f}",
         "badge": "✓ инвариант выполнен" if summary["area_identity_ok"]
                  else "инвариант нарушен",
         "warn": not summary["area_identity_ok"]},
        {"title": "Скрытая доля P_скр", "value": f"{summary['p_skr']:.3f}",
         "badge": "✓ U = T ∩ B"},
        {"title": "Площадь объектов S(T)",
         "value": f"{summary['area_targets_m2'] / 1e6:.2f}", "unit": "км²",
         "badge": "✓ точные GEOS"},
        {"title": "Скрытая область S(U)",
         "value": f"{summary['area_reshoot_m2'] / 1e6:.2f}", "unit": "км²",
         "badge": f"препятствий B: {summary['n_obstacles']}"},
        {"title": "Объекты: видимы / частично / скрыты",
         "value": f"{c['visible']} / {c['partial']} / {c['hidden']}",
         "badge": f"✓ всего {summary['n_targets']}"},
    ])
    cd = result.targets.curve_diagnostics
    if result.targets.params.model == "curved" and cd:
        tgt = cd.get("sinuosity_target")
        st.caption(
            f"Криволинейный закон: K извилистости факт "
            f"{cd['sinuosity_actual']:.3f}"
            + (f" при цели {tgt:.2f}" if tgt else "")
            + f"; длина русла {cd['river_length_m'] / 1000.0:.1f} км; "
              f"отвергнуто траекторий {cd['rejected']} из {cd['attempts']}.")

    map_path = render_joint_map(
        result, str(_TMP / "sro_joint_map.png"),
        layers={"district": p["layers"]["district"],
                "obstacles": p["layers"]["obstacles"],
                "objects": p["layers"]["objects"],
                "visible": p["layers"]["visible"],
                "reshoot": p["layers"]["reshoot"]})

    col_l, col_r = st.columns([7, 5])
    with col_l:
        with st.container(border=True):
            card_header("Карта совместной модели — объекты T и облачные поля B")
            st.image(str(map_path), use_container_width=True)
            card_footer([
                f"Район {p['width']:g} × {p['height']:g} км, локальная СК",
                f"seed T = {summary['target_seed']}, "
                f"seed B = {summary['obstacle_seed']} (независимы)",
                "S(U) + S(T \\ B) = S(T), допуск 10⁻⁹"])
    with col_r:
        with st.container(border=True):
            card_header("Распределение P_скр по seed облачности")
            if series is not None:
                hist = _render_histogram(series["p_skr"],
                                         _TMP / "sro_joint_hist.png")
                st.image(str(hist), use_container_width=True)
                arr = np.asarray(series["p_skr"])
                card_footer([f"σ̃ = {arr.std(ddof=1):.3f}",
                             f"n = {len(arr)} реализаций",
                             f"разброс {arr.min():.3f}…{arr.max():.3f}"])
            else:
                st.info("Серия отключена (0 реализаций). Задайте число "
                        "реализаций в разделе «Статистическая серия».")

    col_a, col_b, col_c = st.columns([4, 4, 4])
    with col_a:
        with st.container(border=True):
            card_header("Сходимость оценки M*(n) по серии")
            if series is not None and len(series["p_skr"]) >= 2:
                conv = _render_convergence(series["classical"],
                                           _TMP / "sro_joint_conv.png")
                st.image(str(conv), use_container_width=True)
                last = series["classical"][-1]
                card_footer([
                    f"M* = {last['m_star']:.3f}",
                    f"95 % ДИ [{last['ci_low']:.3f}; {last['ci_high']:.3f}]",
                    f"ε = {last['epsilon']:.3f}"])
            else:
                st.info("Нужна серия ≥ 2 реализаций.")
    with col_b:
        with st.container(border=True):
            card_header("Классификация объектов по видимости")
            n_t = max(summary["n_targets"], 1)
            bars([
                {"label": "Видимы полностью", "value": c["visible"],
                 "max": n_t, "color": "#3b82f6"},
                {"label": "Видимы частично", "value": c["partial"],
                 "max": n_t, "color": "#f59e0b"},
                {"label": "Скрыты полностью", "value": c["hidden"],
                 "max": n_t, "color": "#94a3b8"},
            ])
            card_footer(["Критерий: доля скрытой площади объекта"])
    with col_c:
        with st.container(border=True):
            card_header("Показатели эксперимента")
            ci_opt, ci_skr, ci_hid = "—", "—", "—"
            if series is not None and len(series["p_skr"]) >= 2:
                last = series["classical"][-1]
                ci_skr = f"[{last['ci_low']:.3f}; {last['ci_high']:.3f}]"
                ci_opt = f"[{1 - last['ci_high']:.3f}; {1 - last['ci_low']:.3f}]"
                hf = np.asarray(series["hidden_frac"])
                ci_hid = f"σ̃ = {hf.std(ddof=1):.3f}"
            table(
                ["Показатель", "Оценка", "Серия (95 %)"],
                [
                    ["P_опт", f"{summary['p_opt']:.3f}", ci_opt],
                    ["P_скр", f"{summary['p_skr']:.3f}", ci_skr],
                    ["Доля скрытых объектов",
                     f"{(c['hidden'] + 0.5 * c['partial']) / n_t:.3f}", ci_hid],
                    ["Инвариант площадей",
                     "0" if summary["area_identity_ok"] else "нарушен",
                     '<span class="sro-pill ok">норма</span>'
                     if summary["area_identity_ok"] else
                     '<span class="sro-pill mid">проверить</span>'],
                ],
                num_cols=(1, 2))

    with st.container(border=True):
        card_header("Экспорт")
        layers = export_joint_geojson(result, st.session_state["j_local"])
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for name, fc in layers.items():
                zf.writestr(f"joint_{name}.geojson",
                            json.dumps(fc, ensure_ascii=False))
        d1, d2, d3, d4 = st.columns(4)
        d1.download_button("Скачать GeoJSON-слои (zip)", buf.getvalue(),
                           file_name="joint_model_geojson.zip",
                           mime="application/zip",
                           use_container_width=True)
        d2.download_button(
            "Скачать сводку (JSON)",
            json.dumps(dict(summary), ensure_ascii=False, indent=2),
            file_name="joint_model_summary.json", mime="application/json",
            use_container_width=True)
        with open(map_path, "rb") as f:
            d3.download_button("Скачать карту (PNG)", f.read(),
                               file_name="joint_model_map.png",
                               mime="image/png", use_container_width=True)
        per_obj = pd.DataFrame([
            {"object_id": r["object_id"], "area_m2": round(r["area_m2"], 1),
             "hidden_area_m2": round(r["hidden_area_m2"], 1),
             "hidden_fraction": round(r["hidden_fraction"], 4),
             "статус": {"visible": "видим", "partial": "частично скрыт",
                        "hidden": "скрыт"}[r["status"]]}
            for r in summary["per_object"]])
        d4.download_button("Скачать объекты (CSV)",
                           per_obj.to_csv(index=False).encode("utf-8"),
                           file_name="joint_model_objects.csv",
                           mime="text/csv", use_container_width=True)
        with st.expander("Геометрические характеристики объектов (таблица)"):
            st.dataframe(per_obj, hide_index=True, use_container_width=True)


def render() -> None:
    p = _sidebar_params()

    key = _controls_key(p)
    if st.session_state.get("j_controls") != key:
        if st.session_state.get("j_result") is not None:
            st.info("Параметры изменились. Нажмите «Выполнить расчёт».")
        for k in ("j_result", "j_summary", "j_local", "j_series"):
            st.session_state[k] = None
        st.session_state["j_controls"] = key
    if st.session_state.get("jm_run"):
        _run(p)

    if st.session_state.get("j_result") is None:
        page_header("Влияние облачности на полноту оптической съёмки")
        st.markdown(
            "Совместная стохастическая модель района ДЗЗ: целевые объекты T "
            "(пять законов размещения) и облачные поля B с независимыми seed. "
            "U = T ∩ B — участки, требующие РСА-досъёмки; "
            "P_опт = S(T \\ B)/S(T); P_скр = S(T ∩ B)/S(T); инвариант "
            "S(U) + S(T \\ B) = S(T) контролируется.")
        st.info("Задайте параметры в левой панели и нажмите "
                "«▶ Выполнить расчёт».")
        return
    _show_results(p)
