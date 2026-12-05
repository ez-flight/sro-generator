"""Единый визуальный стиль SRO Generator 4.0.

Реализация утверждённого прототипа docs/ui4/index.html поверх Streamlit:
бренд-блок и крупная кнопка запуска в левой панели, шапка результатов со
статусом, ряд KPI-карточек, белые карточки-графики, строка экспорта.
Вычислительной логики здесь нет.
"""

from __future__ import annotations

import streamlit as st

_CSS = """
<style>
  :root{
    --sro-bg:#f2f4f8; --sro-card:#ffffff; --sro-ink:#1b2430;
    --sro-muted:#6b7684; --sro-line:#e4e8ee; --sro-accent:#1d4ed8;
    --sro-accent-h:#1e40af; --sro-ok:#16a34a; --sro-ok-bg:#e8f7ee;
    --sro-shadow:0 1px 3px rgba(16,24,40,.06),0 1px 2px rgba(16,24,40,.04);
  }

  /* ===== Общий фон ===== */
  [data-testid="stAppViewContainer"]{background:var(--sro-bg)}
  [data-testid="stHeader"]{background:var(--sro-bg)}

  /* ===== Левая панель (прототип: белая, 300px, секции upper-case) ===== */
  section[data-testid="stSidebar"]{
    background:var(--sro-card);border-right:1px solid var(--sro-line);
    min-width:300px;max-width:300px}
  section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3{
    font-size:11.5px !important;font-weight:700 !important;
    letter-spacing:.6px;text-transform:uppercase;
    color:var(--sro-muted) !important;padding-bottom:2px}
  section[data-testid="stSidebar"] label{font-size:12.5px;
    color:var(--sro-muted)}
  section[data-testid="stSidebar"] [data-testid="stSidebarContent"]{
    padding-top:14px}
  /* Числовые поля без степперов (прототип: плоские поля) */
  section[data-testid="stSidebar"] [data-testid="stNumberInput"]
    button{display:none}
  section[data-testid="stSidebar"] [data-testid="stNumberInput"] input{
    padding-right:11px}

  /* Бренд-блок */
  .sro-brand{display:flex;align-items:center;gap:10px;
    padding-bottom:14px;border-bottom:1px solid var(--sro-line);
    margin-bottom:6px}
  .sro-brand .logo{width:36px;height:36px;border-radius:10px;
    background:var(--sro-accent);display:flex;align-items:center;
    justify-content:center;flex:0 0 36px}
  .sro-brand .logo svg{stroke:#fff}
  .sro-brand .name{font-size:15px;font-weight:700;line-height:1.25;
    color:var(--sro-ink)}
  .sro-brand .name small{display:block;font-size:11.5px;font-weight:500;
    color:var(--sro-muted)}

  /* Акцентные кнопки запуска (везде, не только в сайдбаре) */
  .stButton > button[kind="primary"]{
    background:var(--sro-accent);border:1px solid var(--sro-accent);
    border-radius:11px;font-weight:650;color:#fff}
  .stButton > button[kind="primary"]:hover{
    background:var(--sro-accent-h);border-color:var(--sro-accent-h)}
  section[data-testid="stSidebar"] .stButton > button[kind="primary"]{
    width:100%;padding:12px 10px;font-size:15px}

  /* ===== Шапка результатов: заголовок + статус + дата ===== */
  .sro-head{display:flex;align-items:center;gap:14px;flex-wrap:wrap;
    margin:2px 0 16px}
  .sro-head h1{font-size:21px;font-weight:700;color:var(--sro-ink);
    margin:0;line-height:1.25}
  .sro-head .right{margin-left:auto;display:flex;align-items:center;
    gap:12px}
  .sro-status{display:flex;align-items:center;gap:7px;font-size:13px;
    font-weight:600;color:var(--sro-ok)}
  .sro-status .dot{width:9px;height:9px;border-radius:50%;
    background:var(--sro-ok)}
  .sro-date{font-size:13px;color:var(--sro-muted)}

  /* ===== KPI-карточки ===== */
  .sro-kpis{display:grid;
    grid-template-columns:repeat(auto-fit,minmax(175px,1fr));
    gap:14px;margin:0 0 16px}
  .sro-kpi{background:var(--sro-card);border:1px solid var(--sro-line);
    border-radius:14px;padding:15px 17px;box-shadow:var(--sro-shadow)}
  .sro-kpi .t{font-size:12px;color:var(--sro-muted);margin-bottom:6px;
    line-height:1.3;min-height:2.6em}
  .sro-kpi .v{font-size:26px;font-weight:750;line-height:1.1;
    color:var(--sro-ink)}
  .sro-kpi .v small{font-size:13px;font-weight:600;
    color:var(--sro-muted);margin-left:4px}
  .sro-kpi .b{display:inline-flex;align-items:center;gap:5px;margin-top:8px;
    font-size:11.5px;font-weight:600;color:var(--sro-ok);
    background:var(--sro-ok-bg);border-radius:999px;padding:2px 9px}
  .sro-kpi .b.warn{color:#b45309;background:#fef3de}

  /* ===== Белые карточки-контейнеры Streamlit ===== */
  [data-testid="stVerticalBlockBorderWrapper"]{
    background:var(--sro-card);border:1px solid var(--sro-line) !important;
    border-radius:14px;box-shadow:var(--sro-shadow)}
  /* …но корневой блок страницы (Streamlit 1.40 использует тот же testid)
     остаётся прозрачным — карточки лежат прямо на сером холсте */
  [data-testid="stMainBlockContainer"]
    > [data-testid="stVerticalBlockBorderWrapper"]{
    background:transparent;border:none !important;box-shadow:none;
    border-radius:0}
  .sro-card-h{font-size:14.5px;font-weight:650;color:var(--sro-ink);
    margin:0 0 10px}
  .sro-card-foot{font-size:12px;color:var(--sro-muted);margin-top:10px;
    display:flex;gap:18px;flex-wrap:wrap}

  /* Горизонтальные полосы классификации (карточка-график) */
  .sro-bars .row{margin:10px 0}
  .sro-bars .lbl{font-size:12px;color:var(--sro-ink);margin-bottom:4px}
  .sro-bars .track{display:flex;align-items:center;gap:8px}
  .sro-bars .bar{height:22px;border-radius:5px;min-width:4px}
  .sro-bars .n{font-size:12.5px;font-weight:700;color:var(--sro-ink)}

  /* Таблица показателей (HTML, как в прототипе) */
  table.sro-table{width:100%;border-collapse:collapse;font-size:13px}
  table.sro-table th{text-align:left;font-size:11.5px;
    text-transform:uppercase;letter-spacing:.5px;color:var(--sro-muted);
    font-weight:650;padding:7px 8px;border-bottom:1px solid var(--sro-line)}
  table.sro-table td{padding:8px;border-bottom:1px solid #f0f3f7;
    color:var(--sro-ink)}
  table.sro-table tr:last-child td{border-bottom:none}
  table.sro-table td.num{font-variant-numeric:tabular-nums;
    font-weight:600}
  .sro-pill{display:inline-block;font-size:11px;font-weight:700;
    border-radius:999px;padding:2px 9px}
  .sro-pill.ok{background:var(--sro-ok-bg);color:var(--sro-ok)}
  .sro-pill.mid{background:#fef3de;color:#b45309}

  /* Кнопки экспорта — вторичные, как в прототипе */
  .stDownloadButton > button{border:1px solid var(--sro-line);
    background:#fff;border-radius:9px;font-size:13px;font-weight:600;
    color:var(--sro-ink)}
  .stDownloadButton > button:hover{border-color:var(--sro-accent);
    color:var(--sro-accent)}

  /* Карточки направлений на главной */
  .sro-grid{display:grid;
    grid-template-columns:repeat(auto-fill,minmax(330px,1fr));
    gap:14px;margin:10px 0 18px}
  .sro-dir{background:var(--sro-card);border:1px solid var(--sro-line);
    border-radius:14px;padding:16px 18px;box-shadow:var(--sro-shadow)}
  .sro-dir .num{font-size:11.5px;font-weight:700;
    color:var(--sro-accent);letter-spacing:.6px;text-transform:uppercase}
  .sro-dir h3{font-size:16px;font-weight:650;margin:4px 0 6px;
    color:var(--sro-ink)}
  .sro-dir p{font-size:13px;color:var(--sro-muted);margin:0}
  .sro-dir .st{font-size:11px;font-weight:700;border-radius:999px;
    padding:2px 10px;display:inline-block;margin-top:9px}
  .sro-dir .st.new{background:var(--sro-ok-bg);color:var(--sro-ok)}
  .sro-dir .st.moved{background:#eaf1fb;color:var(--sro-accent)}
  .sro-dir .st.legacy{background:#eef1f5;color:var(--sro-muted)}
</style>
"""

_BRAND = """
<div class="sro-brand">
  <div class="logo"><svg width="18" height="18" viewBox="0 0 24 24" fill="none"
    stroke-width="2.2"><path d="M3 12h4l3-8 4 16 3-8h4"/></svg></div>
  <div class="name">SRO Generator<small>Версия 4.0 · ядро 3.3.0</small></div>
</div>
"""


def inject_css() -> None:
    """Применить фирменный стиль 4.0 (вызывается один раз из app.py)."""
    st.markdown(_CSS, unsafe_allow_html=True)


def sidebar_brand() -> None:
    """Бренд-блок вверху левой панели (на всех страницах)."""
    st.sidebar.markdown(_BRAND, unsafe_allow_html=True)


def page_header(title: str, done: bool = False, when: str = "") -> None:
    """Шапка страницы результатов: заголовок, статус, дата (прототип)."""
    right = ""
    if done:
        right = (
            '<div class="right"><span class="sro-status">'
            '<span class="dot"></span>Расчёт завершён</span>'
            f'<span class="sro-date">{when}</span></div>')
    st.markdown(f'<div class="sro-head"><h1>{title}</h1>{right}</div>',
                unsafe_allow_html=True)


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


def card_header(text: str) -> None:
    """Заголовок внутри карточки-контейнера."""
    st.markdown(f'<div class="sro-card-h">{text}</div>',
                unsafe_allow_html=True)


def card_footer(items: list[str]) -> None:
    """Подпись внизу карточки (мелкие серые факты через разделитель)."""
    st.markdown(
        f'<div class="sro-card-foot">{"".join(f"<span>{i}</span>" for i in items)}</div>',
        unsafe_allow_html=True)


def bars(rows: list[dict]) -> None:
    """Горизонтальные полосы (классификация): rows = [{label, value, max, color}]."""
    out = ['<div class="sro-bars">']
    for r in rows:
        width = 100.0 * r["value"] / max(r["max"], 1e-9)
        out.append(
            f'<div class="row"><div class="lbl">{r["label"]}</div>'
            f'<div class="track"><div class="bar" style="width:{width:.1f}%;'
            f'background:{r["color"]}"></div>'
            f'<span class="n">{r["value"]}</span></div></div>')
    out.append("</div>")
    st.markdown("".join(out), unsafe_allow_html=True)


def table(headers: list[str], rows: list[list[str]],
          num_cols: tuple[int, ...] = ()) -> None:
    """HTML-таблица показателей в стиле прототипа."""
    th = "".join(f"<th>{h}</th>" for h in headers)
    body = []
    for row in rows:
        tds = "".join(
            f'<td class="num">{c}</td>' if i in num_cols else f"<td>{c}</td>"
            for i, c in enumerate(row))
        body.append(f"<tr>{tds}</tr>")
    st.markdown(
        f'<table class="sro-table"><tr>{th}</tr>{"".join(body)}</table>',
        unsafe_allow_html=True)
