"""Shared Plotly presentation theme."""
from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from retailmind.dashboard.style import COLORS


def chart(fig: go.Figure, key: str, height: int = 310, legend: bool | None = None) -> None:
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=16, r=18, t=12, b=28),
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(family="Arial, sans-serif", size=12, color="#42576A"),
        colorway=COLORS,
        hoverlabel=dict(bgcolor="#12283A", font_color="white", font_size=12),
        legend=dict(orientation="h", x=0, y=1.10, xanchor="left", yanchor="bottom", font_size=11),
        showlegend=legend if legend is not None else fig.layout.showlegend,
    )
    if legend:
        fig.update_layout(margin=dict(l=16, r=18, t=42, b=28))
    fig.update_xaxes(gridcolor="#E8EEF3", zerolinecolor="#DDE6EE", linecolor="#DCE5EE", automargin=True, title_font_size=12)
    fig.update_yaxes(gridcolor="#E8EEF3", zerolinecolor="#DDE6EE", linecolor="#DCE5EE", automargin=True, title_font_size=12)
    st.plotly_chart(fig, key=key, theme=None, width="stretch", config={"displaylogo": False, "scrollZoom": False, "displayModeBar": "hover"})

