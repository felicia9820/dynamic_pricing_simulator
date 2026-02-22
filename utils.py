"""
utils.py — Plotly Visualization Utilities for the Dynamic Pricing Simulator

Provides four figure-generating functions:
    make_occupancy_figure   — leasing curves (historical + current season)
    make_price_path_figure  — price decisions over time per model
    make_unit_grid_figure   — apartment unit occupancy grid
    make_revenue_figure     — cumulative revenue over time per model
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from policies import POLICY_COLORS

# ---------------------------------------------------------------------------
# Shared style constants
# ---------------------------------------------------------------------------

DARK_TEMPLATE = "plotly_dark"
HISTORICAL_LINE_COLOR = "rgba(200,200,200,0.25)"  # faint gray for historical curves
HISTORICAL_AVG_COLOR = "rgba(255,160,50,0.9)"     # dashed orange for historical average
VACANT_COLOR = "#87CEEB"   # light blue
LEASED_COLOR = "#228B22"   # dark green


# ---------------------------------------------------------------------------
# Occupancy figure
# ---------------------------------------------------------------------------

def make_occupancy_figure(
    historical: List[dict],
    model_states: dict,
    N: int,
    T: int,
    current_t: int,
) -> go.Figure:
    """
    Create a cumulative occupancy % figure.

    Layers:
    1. Historical seasons — thin faint gray lines (opacity 0.25).
    2. Historical average — dashed orange line.
    3. Current season model curves — solid lines with POLICY_COLORS, with a
       light fill to the x-axis.
    4. Vertical dashed line at current_t.

    Parameters
    ----------
    historical : list of dict
        Output of generate_historical_seasons().
    model_states : dict
        Keyed by model name; each value has 'cum_leased' list.
    N : int
        Total number of units (for converting to %).
    T : int
        Season length in weeks.
    current_t : int
        Current week (for the vertical cursor line).

    Returns
    -------
    go.Figure
    """
    fig = go.Figure()
    weeks = list(range(T + 1))

    # ------------------------------------------------------------------
    # Historical season curves
    # ------------------------------------------------------------------
    for i, season in enumerate(historical):
        cum = season.get("cum_leased", [])
        if not cum:
            continue
        # Prepend a 0 at week 0 so the curve starts at the origin
        y_vals = [0.0] + [100.0 * v / max(N, 1) for v in cum]
        x_vals = list(range(len(y_vals)))

        fig.add_trace(go.Scatter(
            x=x_vals,
            y=y_vals,
            mode="lines",
            line=dict(color=HISTORICAL_LINE_COLOR, width=1),
            showlegend=(i == 0),  # only one entry for historical group
            name="Historical",
            legendgroup="historical",
            hovertemplate=f"Season {i + 1}<br>Week %{{x}}: %{{y:.1f}}%<extra></extra>",
        ))

    # ------------------------------------------------------------------
    # Historical average curve
    # ------------------------------------------------------------------
    if historical:
        # Compute average from cum_leased arrays
        valid = [s["cum_leased"] for s in historical if s.get("cum_leased")]
        if valid:
            min_len = min(len(c) for c in valid)
            arr = np.array([c[:min_len] for c in valid], dtype=float)
            avg = arr.mean(axis=0)
            y_avg = [0.0] + [100.0 * v / max(N, 1) for v in avg]
            x_avg = list(range(len(y_avg)))
            fig.add_trace(go.Scatter(
                x=x_avg,
                y=y_avg,
                mode="lines",
                line=dict(color=HISTORICAL_AVG_COLOR, width=2.5, dash="dash"),
                name="Hist. Average",
                legendgroup="hist_avg",
                hovertemplate="Avg<br>Week %{x}: %{y:.1f}%<extra></extra>",
            ))

    # ------------------------------------------------------------------
    # Current season model curves
    # ------------------------------------------------------------------
    for model_name, state in model_states.items():
        cum = state.get("cum_leased", [])
        if not cum:
            continue

        color = POLICY_COLORS.get(model_name, "#888888")

        y_vals = [0.0] + [100.0 * v / max(N, 1) for v in cum]
        x_vals = list(range(len(y_vals)))

        # Solid line
        fig.add_trace(go.Scatter(
            x=x_vals,
            y=y_vals,
            mode="lines",
            line=dict(color=color, width=2.5),
            name=model_name,
            legendgroup=model_name,
            fill="tozeroy",
            fillcolor=_hex_to_rgba(color, alpha=0.07),
            hovertemplate=f"{model_name}<br>Week %{{x}}: %{{y:.1f}}%<extra></extra>",
        ))

    # ------------------------------------------------------------------
    # Vertical cursor at current_t
    # ------------------------------------------------------------------
    if current_t > 0:
        fig.add_vline(
            x=current_t,
            line=dict(color="rgba(255,255,255,0.4)", width=1.5, dash="dot"),
            annotation_text=f"Week {current_t}",
            annotation_position="top right",
            annotation=dict(font_color="rgba(255,255,255,0.7)", font_size=11),
        )

    fig.update_layout(
        template=DARK_TEMPLATE,
        xaxis=dict(title="Week", range=[0, T], dtick=max(1, T // 10)),
        yaxis=dict(title="Cumulative Occupancy (%)", range=[0, 105]),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
        ),
        margin=dict(l=50, r=20, t=40, b=40),
        height=380,
        hovermode="x unified",
    )

    return fig


# ---------------------------------------------------------------------------
# Price path figure
# ---------------------------------------------------------------------------

def make_price_path_figure(
    model_states: dict,
    T: int,
    current_t: int,
    price_min: float,
    price_max: float,
) -> go.Figure:
    """
    Create a line chart of price vs. week for each active model.

    Parameters
    ----------
    model_states : dict
        Keyed by model name; each value has 'prices' list.
    T : int
        Season length.
    current_t : int
        Current week index.
    price_min : float
        Minimum price (for y-axis floor).
    price_max : float
        Maximum price (for y-axis ceiling).

    Returns
    -------
    go.Figure
    """
    fig = go.Figure()

    for model_name, state in model_states.items():
        prices = state.get("prices", [])
        if not prices:
            continue

        color = POLICY_COLORS.get(model_name, "#888888")
        x_vals = list(range(1, len(prices) + 1))  # weeks are 1-indexed in display

        fig.add_trace(go.Scatter(
            x=x_vals,
            y=prices,
            mode="lines+markers",
            line=dict(color=color, width=2),
            marker=dict(size=4, color=color),
            name=model_name,
            hovertemplate=f"{model_name}<br>Week %{{x}}: $%{{y:,.0f}}<extra></extra>",
        ))

    # Vertical cursor
    if current_t > 0:
        fig.add_vline(
            x=current_t,
            line=dict(color="rgba(255,255,255,0.4)", width=1.5, dash="dot"),
            annotation_text=f"Week {current_t}",
            annotation_position="top right",
            annotation=dict(font_color="rgba(255,255,255,0.7)", font_size=11),
        )

    # Determine y-axis range with some padding
    y_lo = max(0.0, price_min * 0.9)
    y_hi = price_max * 1.05

    fig.update_layout(
        template=DARK_TEMPLATE,
        xaxis=dict(title="Week", range=[0, T + 1], dtick=max(1, T // 10)),
        yaxis=dict(title="Price ($)", range=[y_lo, y_hi], tickprefix="$"),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
        ),
        margin=dict(l=60, r=20, t=40, b=40),
        height=340,
        hovermode="x unified",
    )

    return fig


# ---------------------------------------------------------------------------
# Unit grid figure
# ---------------------------------------------------------------------------

def make_unit_grid_figure(
    vacant_array: np.ndarray,
    N: int,
    model_name: str,
) -> go.Figure:
    """
    Visualise apartment unit occupancy as a coloured scatter grid.

    Each unit is a dot arranged in a roughly square grid:
    - Light blue (#87CEEB) = vacant
    - Dark green (#228B22) = leased

    Parameters
    ----------
    vacant_array : np.ndarray shape (N,) bool
        True = vacant, False = leased.
    N : int
        Total number of units.
    model_name : str
        Used in the title.

    Returns
    -------
    go.Figure
    """
    n_cols = math.ceil(math.sqrt(N))
    n_rows = math.ceil(N / n_cols)

    # Assign grid coordinates
    xs = []
    ys = []
    colors = []
    hover_texts = []

    for idx in range(N):
        col = idx % n_cols
        row = idx // n_cols
        xs.append(col)
        ys.append(n_rows - row - 1)  # flip so row 0 is at top

        is_vacant = bool(vacant_array[idx]) if idx < len(vacant_array) else True
        colors.append(VACANT_COLOR if is_vacant else LEASED_COLOR)
        status = "Vacant" if is_vacant else "Leased"
        hover_texts.append(f"Unit {idx + 1}: {status}")

    n_leased_now = int((~vacant_array).sum()) if len(vacant_array) == N else 0
    occupancy_pct = 100.0 * n_leased_now / max(N, 1)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=xs,
        y=ys,
        mode="markers",
        marker=dict(
            color=colors,
            size=max(4, min(14, int(120 / max(n_cols, 1)))),
            symbol="square",
            line=dict(width=0.3, color="rgba(0,0,0,0.3)"),
        ),
        text=hover_texts,
        hovertemplate="%{text}<extra></extra>",
        showlegend=False,
    ))

    # Add dummy traces for legend
    fig.add_trace(go.Scatter(
        x=[None], y=[None],
        mode="markers",
        marker=dict(color=LEASED_COLOR, size=10, symbol="square"),
        name=f"Leased ({n_leased_now})",
    ))
    fig.add_trace(go.Scatter(
        x=[None], y=[None],
        mode="markers",
        marker=dict(color=VACANT_COLOR, size=10, symbol="square"),
        name=f"Vacant ({N - n_leased_now})",
    ))

    fig.update_layout(
        template=DARK_TEMPLATE,
        title=dict(
            text=f"{model_name} — Occupancy {occupancy_pct:.1f}% ({n_leased_now}/{N} units leased)",
            font_size=13,
        ),
        xaxis=dict(visible=False, showgrid=False, zeroline=False),
        yaxis=dict(visible=False, showgrid=False, zeroline=False),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="right",
            x=1,
        ),
        margin=dict(l=10, r=10, t=60, b=10),
        height=max(250, min(500, n_rows * 18 + 80)),
        plot_bgcolor="rgba(0,0,0,0)",
    )

    return fig


# ---------------------------------------------------------------------------
# Revenue figure
# ---------------------------------------------------------------------------

def make_revenue_figure(
    model_states: dict,
    T: int,
    current_t: int,
) -> go.Figure:
    """
    Create a cumulative revenue over time line chart.

    Parameters
    ----------
    model_states : dict
        Keyed by model name; each value has 'cum_revenue' list.
    T : int
        Season length.
    current_t : int
        Current week index.

    Returns
    -------
    go.Figure
    """
    fig = go.Figure()

    max_rev = 0.0

    for model_name, state in model_states.items():
        cum_rev = state.get("cum_revenue", [])
        if not cum_rev:
            continue

        color = POLICY_COLORS.get(model_name, "#888888")

        # Prepend 0 at week 0
        y_vals = [0.0] + list(cum_rev)
        x_vals = list(range(len(y_vals)))

        fig.add_trace(go.Scatter(
            x=x_vals,
            y=y_vals,
            mode="lines",
            line=dict(color=color, width=2.5),
            name=model_name,
            fill="tozeroy",
            fillcolor=_hex_to_rgba(color, alpha=0.06),
            hovertemplate=f"{model_name}<br>Week %{{x}}: $%{{y:,.0f}}<extra></extra>",
        ))

        if y_vals:
            max_rev = max(max_rev, max(y_vals))

    # Vertical cursor
    if current_t > 0:
        fig.add_vline(
            x=current_t,
            line=dict(color="rgba(255,255,255,0.4)", width=1.5, dash="dot"),
            annotation_text=f"Week {current_t}",
            annotation_position="top right",
            annotation=dict(font_color="rgba(255,255,255,0.7)", font_size=11),
        )

    y_max = max_rev * 1.10 if max_rev > 0 else 1.0

    fig.update_layout(
        template=DARK_TEMPLATE,
        xaxis=dict(title="Week", range=[0, T], dtick=max(1, T // 10)),
        yaxis=dict(
            title="Cumulative Revenue ($)",
            range=[0, y_max],
            tickprefix="$",
            tickformat=",",
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
        ),
        margin=dict(l=70, r=20, t=40, b=40),
        height=340,
        hovermode="x unified",
    )

    return fig


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _hex_to_rgba(hex_color: str, alpha: float = 1.0) -> str:
    """
    Convert a CSS hex colour string to an rgba() string.

    Parameters
    ----------
    hex_color : str
        E.g. '#636EFA' or '636EFA'.
    alpha : float
        Opacity value in [0, 1].

    Returns
    -------
    str like 'rgba(99,110,250,0.1)'
    """
    hex_color = hex_color.lstrip("#")
    if len(hex_color) == 3:
        hex_color = "".join(c * 2 for c in hex_color)
    try:
        r = int(hex_color[0:2], 16)
        g = int(hex_color[2:4], 16)
        b = int(hex_color[4:6], 16)
    except (ValueError, IndexError):
        r, g, b = 128, 128, 128
    return f"rgba({r},{g},{b},{alpha})"
