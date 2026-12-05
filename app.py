"""Графический интерфейс SRO Generator 4.0 (Streamlit).

Навигация построена вокруг направлений исследований (не вокруг модулей):
главная страница, направления 1–6 и временная страница «Классические
разделы» (прежние вкладки, переносятся по одному без изменения ядра).

Этап 1 (текущий): каркас навигации, фирменный стиль (ui_pages/styles.py),
главная страница, направление 2 «Влияние облачности» — в новом интерфейсе;
остальные разделы работают в прежнем виде на странице «Классические
разделы» (ui_pages/legacy.py).

Вычислительное ядро — пакет sro_generator (не изменяется). Исследовательские
стенды — в benchmarks/.

Запуск: streamlit run app.py
"""

from __future__ import annotations

import streamlit as st

from ui_pages import cloud, home, legacy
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
            st.Page(cloud.render, title="2. Влияние облачности",
                    icon=":material/cloud:", url_path="cloud"),
        ],
        "Переходный период": [
            st.Page(legacy.render, title="Классические разделы",
                    icon=":material/inventory_2:", url_path="legacy"),
        ],
    }
)
sidebar_brand()
page.run()
