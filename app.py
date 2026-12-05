"""Графический интерфейс SRO Generator 4.0 (Streamlit).

Навигация построена вокруг направлений исследований (не вокруг модулей):
главная страница и шесть направлений. Направление 2 «Влияние облачности» —
в полностью новом виде (прототип docs/ui4); направления 1, 3–6 перенесены
из прежних вкладок без изменения логики (переходный вид, дорабатываются
по образцу направления 2).

Вычислительное ядро — пакет sro_generator (не изменяется). Исследовательские
стенды — в benchmarks/.

Запуск: streamlit run app.py
"""

from __future__ import annotations

import streamlit as st

from ui_pages import cloud, compare, district, home, sar, stats_page
from ui_pages.styles import inject_css, sidebar_brand

st.set_page_config(page_title="SRO Generator 4.0", layout="wide",
                   initial_sidebar_state="expanded")
inject_css()

page = st.navigation(
    {
        "SRO Generator 4.0": [
            st.Page(home.render, title="Главная", icon=":material/home:",
                    url_path="home", default=True),
        ],
        "Направления исследований": [
            st.Page(district.render, title="1. Район и объекты",
                    icon=":material/map:", url_path="district"),
            st.Page(cloud.render, title="2. Влияние облачности",
                    icon=":material/cloud:", url_path="cloud"),
            st.Page(compare.render, title="3 и 5. ОЭС, РСА и стратегии",
                    icon=":material/balance:", url_path="strategies"),
            st.Page(sar.render, title="4. Радиолокационная досъёмка",
                    icon=":material/satellite_alt:", url_path="sar"),
            st.Page(stats_page.render, title="6. Статистический анализ",
                    icon=":material/monitoring:", url_path="stats"),
        ],
    }
)
sidebar_brand()
page.run()
