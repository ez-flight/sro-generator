"""Направления 3 и 5. Повторные оптические наблюдения и комплексная съёмка ОЭС + РСА.

Перенесено из классической вкладки «Сравнение стратегий досъёмки» без изменения
логики (переходный вид; вычисления — ядро sro_generator)."""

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
    page_header("Повторные наблюдения и комплексная съёмка ОЭС + РСА")
    st.caption(
        'Сравнение стратегий на одних сценариях: повторная оптическая съёмка (стратегия A) против ОЭС + РСА (B, C) с учётом корреляции облачности и оптических помех.')
    with st.sidebar:
        st.header("Сценарий")
        name = st.text_input("Имя сценария", "random_district_demo")
        rotation = st.number_input("Азимут поворота района, град", value=0.0)
        seed = st.number_input("Seed (базовый)", value=42, step=1)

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
    c_seed = cc4.number_input("Seed", value=42, step=1, key="c_seed")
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
            "Все стратегии сравниваются парно на одних сценариях (общие seed объектов, "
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
            "(генерируется один раз на сценарий по seed), тени — трассировкой "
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
                        f"(те же seed и параметры облачности).")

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

