"""Corporate dashboard styling and common components."""
from __future__ import annotations

import html
import streamlit as st

TEAL = "#087F78"
NAVY = "#24486A"
BLUE = "#3978A8"
AMBER = "#D18B40"
PLUM = "#74639C"
MUTED = "#66788D"
SLATE = "#52687B"
RED = "#B85B54"
COLORS = [TEAL, NAVY, AMBER, PLUM, BLUE, SLATE]
CSS = """
<style>
:root { --rm-ink:#14283e; --rm-muted:#65788d; --rm-teal:#087f78; --rm-border:#dce5ee; }
.stApp { background:#f3f6fa; }
[data-testid="stMainBlockContainer"] { max-width:1500px; padding:1.8rem 2.4rem 3rem; }
[data-testid="stHeader"] { background:#f3f6fa; }
[data-testid="stToolbar"] { display:none; }
[data-testid="stSidebar"] { background:#12283a; border-right:1px solid #20394b; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] span,
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
[data-testid="stSidebar"] label { color:#dfebf1 !important; }
[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] { gap:5px; }
[data-testid="stSidebar"] [data-testid="stRadio"] label { padding:10px 9px; border-radius:7px; margin:0; }
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
  background:#24475b; box-shadow:inset 3px 0 #4bccbc;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover { background:#1d3c50; }
[data-testid="stSidebar"] [data-testid="stRadio"] label p { font-size:14px; font-weight:500; }
.rm-brand { color:#f8fbfc; font-size:28px; font-weight:750; letter-spacing:-1.4px; margin:3px 0 3px; }
.rm-brand strong { color:#53cdbf; }
.rm-sidebar-sub { color:#b2c8d4; font-size:12px; margin-bottom:22px; }
.rm-sidebar-info { color:#b2c8d4; line-height:1.58; font-size:12px; border-top:1px solid #314c5e; padding-top:15px; margin-top:18px; }
.rm-sidebar-info strong { color:#e4eef4; font-size:12px; }
.rm-header { margin:4px 0 18px; }
.rm-header h1 { color:var(--rm-ink); font-size:34px; font-weight:730; line-height:1.15; letter-spacing:-1.15px; margin:0 0 8px; padding:0; }
.rm-header p { color:var(--rm-muted); font-size:14px; margin:0; line-height:1.55; }
div[data-testid="stMetric"] { background:#fff; border:1px solid var(--rm-border); border-radius:10px; padding:15px 17px; min-height:101px; box-shadow:0 2px 6px rgba(20,40,62,.025); }
[data-testid="stMetricLabel"] p { color:#5c7084; font-size:13px; font-weight:600; }
[data-testid="stMetricValue"] div { color:#14283e; font-size:29px; line-height:1.1; letter-spacing:-.65px; font-weight:700; }
[data-testid="stVerticalBlockBorderWrapper"] { border-color:var(--rm-border) !important; background:#fff; }
div[data-testid="stVerticalBlock"] > div[data-testid="stElementContainer"] { margin:0; }
h2, h3 { color:var(--rm-ink); letter-spacing:-.33px; font-weight:650; }
h2 { font-size:22px !important; }
h3 { font-size:18px !important; }
.rm-finding { border-left:3px solid var(--rm-teal); background:#fff; padding:13px 16px; border-radius:7px; border-top:1px solid #e0e8ef; border-right:1px solid #e0e8ef; border-bottom:1px solid #e0e8ef; min-height:112px; }
.rm-finding-title { color:#566b80; font-size:12px; font-weight:650; text-transform:uppercase; letter-spacing:.35px; margin-bottom:9px; }
.rm-finding-value { color:#132f46; font-size:24px; line-height:1.1; font-weight:730; letter-spacing:-.5px; margin-bottom:6px; }
.rm-finding-text { color:#607489; font-size:13px; line-height:1.4; }
.rm-note { color:#66788d; font-size:12px; line-height:1.45; }
div[data-testid="stDataFrame"] { border:1px solid #e4ebf1; border-radius:7px; }
@media(max-width:850px) {
 [data-testid="stMainBlockContainer"] { padding:1.2rem 1rem 2rem; }
 .rm-header h1 { font-size:28px; }
}
</style>
"""


def apply_style() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def heading(title: str, subtitle: str) -> None:
    st.markdown(f'<div class="rm-header"><h1>{html.escape(title)}</h1><p>{html.escape(subtitle)}</p></div>', unsafe_allow_html=True)


def finding(label: str, value: str, text: str) -> None:
    st.markdown(
        f'<div class="rm-finding"><div class="rm-finding-title">{html.escape(label)}</div>'
        f'<div class="rm-finding-value">{html.escape(value)}</div><div class="rm-finding-text">{html.escape(text)}</div></div>',
        unsafe_allow_html=True,
    )


def compact_money(value: float) -> str:
    if abs(value) >= 1_000_000:
        return f"£{value / 1_000_000:,.2f}M"
    if abs(value) >= 1_000:
        return f"£{value / 1_000:,.2f}K"
    return f"£{value:,.2f}"


def money(value: float) -> str:
    return f"£{value:,.2f}"

