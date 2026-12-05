"""Единый визуальный стиль SRO Generator 4.0 (по утверждённому прототипу docs/ui4).

CSS поверх Streamlit: фирменные KPI-карточки, акцентные кнопки, секции
параметров в сайдбаре. Вычислительной логики здесь нет.
"""

from __future__ import annotations

import streamlit as st

_ACCENT = "#1d4ed8"

_CSS = """
<style>
  :root{
    --sro-accent:#1d4ed8; --sro-ink:#1b2430; --sro-muted:#6b7684;
    --sro-line:#e4e8ee; --sro-ok:#16a34a; --sro-ok-bg:#e8f7ee;
  }
  /* KPI-карточки результатов */
  .sro-kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));
    gap:12px;margin:6px 0 14px}
  .sro-kpi{background:#fff;border:1px solid var(--sro-line);border-radius:13px;
    padding:13px 16px;box-shadow:0 1px 3px rgba(16,24,40,.06)}
  .sro-kpi .t{font-size:12px;color:var(--sro-muted);margin-bottom:5px;line-height:1.3}
  .sro-kpi .v{font-size:24px;font-weight:750;line-height:1.15;color:var(--sro-ink)}
  .sro-kpi .v small{font-size:13px;font-weight:600;color:var(--sro-muted);margin-left:3px}
  .sro-kpi .b{display:inline-flex;align-items:center;gap:4px;margin-top:7px;
    font-size:11px;font-weight:600;color:var(--sro-ok);background:var(--sro-ok-bg);
    border-radius:999px;padding:2px 9px}
  .sro-kpi .b.warn{color:#b45309;background:#fef3de}

  /* Карточка-обёртка для заголовков разделов результатов */
  .sro-card-title{font-size:15px;font-weight:650;color:var(--sro-ink);
    border-left:4px solid var(--sro-accent);padding-left:10px;margin:18px 0 8px}

  /* Статус расчёта */
  .sro-status{display:flex;align-items:center;gap:7px;font-size:13px;
    font-weight:600;color:var(--sro-ok)}
  .sro-status .dot{width:9px;height:9px;border-radius:50%;background:var(--sro-ok)}

  /* Акцентная кнопка запуска */
  .stButton > button[kind="primary"]{
    background:var(--sro-accent);border-color:var(--sro-accent);
    border-radius:11px;font-weight:650}
  .stButton > button[kind="primary"]:hover{
    background:#1e40af;border-color:#1e40af}

  /* Секции параметров в сайдбаре */
  section[data-testid="stSidebar"] .stMarkdown h2,
  section[data-testid="stSidebar"] .stMarkdown h3{
    font-size:12px;font-weight:700;letter-spacing:.6px;text-transform:uppercase;
    color:var(--sro-muted)}

  /* Карточки направлений на главной */
  .sro-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(330px,1fr));
    gap:14px;margin:10px 0 18px}
  .sro-dir{background:#fff;border:1px solid var(--sro-line);border-radius:14px;
    padding:16px 18px;box-shadow:0 1px 3px rgba(16,24,40,.05)}
  .sro-dir .num{font-size:11.5px;font-weight:700;color:var(--sro-accent);
    letter-spacing:.6px;text-transform:uppercase}
  .sro-dir h3{font-size:16px;font-weight:650;margin:4px 0 6px;color:var(--sro-ink)}
  .sro-dir p{font-size:13px;color:var(--sro-muted);margin:0}
  .sro-dir .st{font-size:11px;font-weight:700;border-radius:999px;
    padding:2px 10px;display:inline-block;margin-top:9px}
  .sro-dir .st.new{background:var(--sro-ok-bg);color:var(--sro-ok)}
  .sro-dir .st.legacy{background:#eef1f5;color:var(--sro-muted)}

  /* Компактная таблица Streamlit */
  [data-testid="stDataFrame"]{border:1px solid var(--sro-line);border-radius:12px}
</style>
"""


def inject_css() -> None:
    """Применить фирменный стиль 4.0 (вызывается один раз из app.py)."""
    st.markdown(_CSS, unsafe_allow_html=True)


def kpi_row(items: list[dict]) -> None:
    """Ряд KPI-карточек.

    items: [{"title": str, "value": str, "unit": str = "", "badge": str = "",
             "warn": bool = False}, ...]
    """
    cards = []
    for it in items:
        unit = f"<small>{it['unit']}</small>" if it.get("unit") else ""
        badge = ""
        if it.get("badge"):
            cls = "b warn" if it.get("warn") else "b"
            badge = f'<span class="{cls}">{it["badge"]}</span>'
        cards.append(
            f'<div class="sro-kpi"><div class="t">{it["title"]}</div>'
            f'<div class="v">{it["value"]}{unit}</div>{badge}</div>')
    st.markdown(f'<div class="sro-kpis">{"".join(cards)}</div>',
                unsafe_allow_html=True)


def card_title(text: str) -> None:
    """Заголовок карточки результатов."""
    st.markdown(f'<div class="sro-card-title">{text}</div>',
                unsafe_allow_html=True)


def status_done(text: str = "Расчёт завершён") -> None:
    """Индикатор завершённого расчёта."""
    st.markdown(
        f'<div class="sro-status"><span class="dot"></span>{text}</div>',
        unsafe_allow_html=True)
