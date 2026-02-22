"""
Dynamic Pricing Simulator - Streamlit App

Main entry point. Run with: streamlit run app.py

Simulates and compares four apartment leasing pricing strategies:
- Static            : Fixed price all season
- Occupancy Heuristic: Proportional controller tracking a target curve
- Greedy Elasticity : Logistic regression model + greedy revenue maximisation
- Thompson Sampling : Bootstrap logistic regression with exploration
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from sim_engine import (
    SimulationEnvironment,
    generate_environment_params,
    generate_historical_seasons,
)
from policies import POLICY_REGISTRY, POLICY_COLORS
from metrics import compute_hindsight_best_revenue, compute_leaderboard_df, compute_target_curve
from utils import (
    make_occupancy_figure,
    make_price_path_figure,
    make_unit_grid_figure,
    make_revenue_figure,
)

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Dynamic Pricing Simulator",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
div[data-testid="metric-container"] {
    background: #1e1e2e;
    border-radius: 8px;
    padding: 8px 12px;
    border: 1px solid rgba(255,255,255,0.08);
}
div[data-testid="metric-container"] > div {
    width: fit-content;
}
div[data-testid="stMetricDelta"] svg {
    display: none;
}
.block-container {
    padding-top: 1.5rem;
}
</style>
""", unsafe_allow_html=True)


# ── Session state init ────────────────────────────────────────────────────────

def _init():
    """Initialise all session state keys with safe defaults."""
    defaults = dict(
        env_params=None,
        historical=None,
        model_states={},
        current_t=0,
        season_complete=False,
        active_models=list(POLICY_REGISTRY.keys()),
        hindsight_best=None,
        target_curve=None,
    )
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


_init()


# ── Helper functions ──────────────────────────────────────────────────────────

def _create_model_states(
    env_params: dict,
    active_models: list,
    price_min: float,
    price_max: float,
) -> dict:
    """
    Instantiate a fresh environment clone and policy for each active model.

    All environments share the same CRN array (env_params["U"]) so that
    differences in outcomes are attributable to pricing decisions alone.

    Parameters
    ----------
    env_params : dict
        Output of generate_environment_params().
    active_models : list of str
        Names of models to instantiate.
    price_min : float
        Minimum allowed price.
    price_max : float
        Maximum allowed price.

    Returns
    -------
    dict keyed by model name, each value is a state dict.
    """
    model_states = {}
    base_price = (price_min + price_max) / 2.0

    for name in active_models:
        cls = POLICY_REGISTRY[name]
        policy = cls(
            price_min=price_min,
            price_max=price_max,
            N=env_params["N"],
            T=env_params["T"],
            base_price=base_price,
        )

        # Each model gets its own clone of the environment (same U for CRN)
        env = SimulationEnvironment(
            N=env_params["N"],
            T=env_params["T"],
            a_i=env_params["a_i"],
            b_i=env_params["b_i"],
            seasonal_signal=env_params["seasonal_signal"],
            U=env_params["U"],
            demand_shock=0.0,
            price_ref=env_params.get("price_ref", 1300.0),
        )

        model_states[name] = dict(
            policy=policy,
            env=env,
            cum_leased=[],
            leased_per_step=[],
            prices=[],
            revenue_per_step=[],
            cum_revenue=[],
        )

    return model_states


def _run_steps(n_steps: int, price_min: float, price_max: float) -> None:
    """
    Advance all active models by up to n_steps weeks.

    For each week t:
    1. Each policy selects a price based on current state.
    2. The environment steps forward and reports n_leased and revenue.
    3. The policy records the observation.
    4. State trackers are updated.

    Parameters
    ----------
    n_steps : int
        Maximum number of weeks to advance.
    price_min : float
        Price lower bound (for clipping).
    price_max : float
        Price upper bound (for clipping).
    """
    ep = st.session_state.env_params
    if ep is None:
        st.warning("Generate historical seasons first.")
        return

    T = ep["T"]
    N = ep["N"]
    target_curve = st.session_state.target_curve

    for _ in range(n_steps):
        t = st.session_state.current_t
        if t >= T:
            st.session_state.season_complete = True
            break

        for name, state in st.session_state.model_states.items():
            env = state["env"]
            policy = state["policy"]

            n_vacant_before = env.n_vacant
            cum_leased_now = state["cum_leased"][-1] if state["cum_leased"] else 0

            # Policy selects price
            price = policy.select_price(
                t=t,
                cum_leased=cum_leased_now,
                target_curve=target_curve,
                n_vacant=n_vacant_before,
                price_min=price_min,
                price_max=price_max,
            )
            price = float(np.clip(price, price_min, price_max))

            # Step environment
            n_leased, revenue, _ = env.step(t, price)

            # Record observation
            policy.update(t, price, n_leased, n_vacant_before)

            # Update state trackers
            new_cum = cum_leased_now + n_leased
            prev_rev = state["cum_revenue"][-1] if state["cum_revenue"] else 0.0

            state["cum_leased"].append(new_cum)
            state["leased_per_step"].append(n_leased)
            state["prices"].append(price)
            state["revenue_per_step"].append(revenue)
            state["cum_revenue"].append(prev_rev + revenue)

        st.session_state.current_t += 1

    if st.session_state.current_t >= T:
        st.session_state.season_complete = True
        # Compute hindsight best (lazy — only computed once at season end)
        if st.session_state.hindsight_best is None:
            price_grid = np.linspace(price_min, price_max, 40)
            best_p, best_r, _ = compute_hindsight_best_revenue(ep, price_grid)
            st.session_state.hindsight_best = {"price": best_p, "revenue": best_r}


# ── UI ────────────────────────────────────────────────────────────────────────

st.title("Dynamic Pricing Simulator")
st.caption(
    "Apartment leasing · Seasonal demand · Common random numbers · 4 pricing strategies"
)

tab1, tab2, tab3 = st.tabs(["Simulation Controls", "Live Market", "Leaderboard"])


# ── TAB 1: Controls ───────────────────────────────────────────────────────────
with tab1:
    col_params, col_controls = st.columns([1, 1])

    with col_params:
        st.subheader("Environment Parameters")

        N = st.slider("Number of units (N)", 50, 500, 200, 10)
        T = st.slider("Season length (weeks)", 12, 104, 52, 4)
        seed = st.number_input("Random seed", 0, 9999, 42, 1)

        st.markdown("**Demand parameters**")
        desirability_std = st.slider(
            "Unit desirability heterogeneity (σ_a)", 0.1, 3.0, 1.0, 0.1
        )
        sensitivity_mean = st.slider(
            "Price sensitivity mean (μ_b)", 0.5, 4.0, 1.5, 0.1
        )
        sensitivity_std = st.slider(
            "Price sensitivity std (σ_b)", 0.05, 1.0, 0.3, 0.05
        )
        seasonality_amplitude = st.slider(
            "Seasonality amplitude", 0.0, 3.0, 1.5, 0.1
        )
        peak_week = st.slider(
            "Peak demand week", 1, int(T), min(12, int(T) - 1), 1
        )
        season_shock_std = st.slider(
            "Season-to-season shock std", 0.0, 1.0, 0.4, 0.05
        )

        st.markdown("**Price bounds**")
        price_min = st.number_input("Price minimum ($)", 100, 2000, 800, 50)
        price_max = st.number_input("Price maximum ($)", 500, 5000, 2500, 50)
        base_price = st.number_input(
            "Baseline / midpoint price ($)", 500, 4000, 1300, 50
        )

        # Validate price bounds
        if float(price_min) >= float(price_max):
            st.error("Price minimum must be less than price maximum.")

        st.markdown("**Active models**")
        active_models = []
        for name in POLICY_REGISTRY:
            color = POLICY_COLORS[name]
            # Streamlit colored text uses :color[text] syntax
            label = f":{color[1:]}[{name}]"
            checked = st.checkbox(label, value=True, key=f"chk_{name}")
            if checked:
                active_models.append(name)
        st.session_state.active_models = active_models

    with col_controls:
        st.subheader("Season Controls")

        ep = st.session_state.env_params
        hist = st.session_state.historical

        # ── Status indicators ──────────────────────────────────────────────
        if ep is not None:
            t_now = st.session_state.current_t
            T_total = ep["T"]
            progress = min(t_now / max(T_total, 1), 1.0)
            st.progress(
                progress,
                text=f"Current season: Week {t_now} / {T_total}",
            )
            if st.session_state.season_complete:
                st.success("Season complete! Reset to run again.")
        else:
            st.info(
                "No environment generated yet. "
                "Click 'Generate Historical Seasons' to begin."
            )

        st.divider()

        # ── Generate button ────────────────────────────────────────────────
        if st.button(
            "Generate Historical Seasons",
            type="primary",
            use_container_width=True,
        ):
            if not active_models:
                st.error("Select at least one model before generating.")
            elif float(price_min) >= float(price_max):
                st.error("Fix price bounds before generating.")
            else:
                with st.spinner("Simulating historical seasons..."):
                    ep_new = generate_environment_params(
                        N=int(N),
                        T=int(T),
                        seed=int(seed),
                        desirability_std=float(desirability_std),
                        sensitivity_mean=float(sensitivity_mean),
                        sensitivity_std=float(sensitivity_std),
                        seasonality_amplitude=float(seasonality_amplitude),
                        peak_week=int(min(peak_week, T - 1)),
                        peak_bonus=0.8,
                        # price_ref is the mid-season reference price;
                        # desirability_mean is calibrated so that at price_ref
                        # and neutral season, avg lease prob ≈ 3%/week → ~80% occ.
                        price_ref=float(base_price),
                        desirability_mean=-3.5,
                    )
                    hist_new = generate_historical_seasons(
                        ep_new,
                        n_seasons=3,
                        season_shock_std=float(season_shock_std),
                        base_price=float(base_price),
                    )
                    tc = compute_target_curve(hist_new)

                    st.session_state.env_params = ep_new
                    st.session_state.historical = hist_new
                    st.session_state.target_curve = tc
                    st.session_state.model_states = _create_model_states(
                        ep_new,
                        active_models,
                        float(price_min),
                        float(price_max),
                    )
                    st.session_state.current_t = 0
                    st.session_state.season_complete = False
                    st.session_state.hindsight_best = None

                st.success(
                    "Historical data generated! "
                    "Use the controls below to run the current season."
                )
                st.rerun()

        # ── Reset button ───────────────────────────────────────────────────
        if st.button("Reset Current Season", use_container_width=True):
            if st.session_state.env_params is not None:
                st.session_state.model_states = _create_model_states(
                    st.session_state.env_params,
                    active_models,
                    float(price_min),
                    float(price_max),
                )
                st.session_state.current_t = 0
                st.session_state.season_complete = False
                st.session_state.hindsight_best = None
                st.rerun()
            else:
                st.warning("No environment to reset. Generate one first.")

        st.divider()

        can_run = (
            st.session_state.env_params is not None
            and not st.session_state.season_complete
            and len(st.session_state.model_states) > 0
        )

        # ── Step buttons ───────────────────────────────────────────────────
        c1, c2 = st.columns(2)
        with c1:
            if st.button(
                "Run 1 Step",
                disabled=not can_run,
                use_container_width=True,
            ):
                _run_steps(1, float(price_min), float(price_max))
                st.rerun()

        with c2:
            if st.button(
                "Run 10 Steps",
                disabled=not can_run,
                use_container_width=True,
            ):
                _run_steps(10, float(price_min), float(price_max))
                st.rerun()

        if st.button(
            "Run Full Season",
            disabled=not can_run,
            type="secondary",
            use_container_width=True,
        ):
            with st.spinner("Running full season..."):
                T_val = st.session_state.env_params["T"]
                remaining = T_val - st.session_state.current_t
                _run_steps(remaining, float(price_min), float(price_max))
            st.rerun()

        # ── Quick snapshot metrics ─────────────────────────────────────────
        if st.session_state.model_states:
            st.divider()
            st.markdown("**Current Week Snapshot**")
            t_now = st.session_state.current_t

            # Arrange metrics in two columns
            metric_items = []
            for name, state in st.session_state.model_states.items():
                if state["cum_revenue"]:
                    rev = state["cum_revenue"][-1]
                    occ = state["cum_leased"][-1] / max(N, 1) * 100.0
                    price_last = state["prices"][-1] if state["prices"] else 0.0
                    metric_items.append((name, rev, occ, price_last))

            m_cols = st.columns(min(len(metric_items), 2))
            for idx, (name, rev, occ, price_last) in enumerate(metric_items):
                with m_cols[idx % len(m_cols)]:
                    st.metric(
                        label=name,
                        value=f"${rev:,.0f}",
                        delta=f"Occ {occ:.1f}% | ${price_last:,.0f}/wk",
                    )

        # ── Model info expander ────────────────────────────────────────────
        with st.expander("About the pricing models"):
            st.markdown("""
**Static** — Sets a fixed price (midpoint of the price range) for the entire season.
Serves as the naive baseline.

**Occupancy Heuristic** — Tracks a target leasing curve derived from historical seasons.
Uses a proportional controller: raises prices when ahead of target, lowers when behind.

**Greedy Elasticity** — Learns a logistic regression model mapping
`[log(price), week/T]` → P(lease).  After a short warmup, it grid-searches
for the price that maximises expected single-step revenue under the learned model.

**Thompson Sampling** — Bootstrap version of Greedy Elasticity.
Maintains 20 logistic regression models trained on bootstrap resamples of observed
data.  At each step it samples one model uniformly at random and picks the best
price under it — naturally balancing exploration and exploitation.
""")


# ── TAB 2: Live Market ────────────────────────────────────────────────────────
with tab2:
    ep = st.session_state.env_params
    hist = st.session_state.historical
    ms = st.session_state.model_states

    if ep is None or hist is None:
        st.info(
            "Generate historical seasons first "
            "(Tab 1 → 'Generate Historical Seasons')."
        )
    else:
        t_now = st.session_state.current_t
        N_val = ep["N"]
        T_val = ep["T"]

        # ── Row 1: Occupancy curves ────────────────────────────────────────
        st.subheader("Leasing Curves (Cumulative Occupancy %)")
        fig_occ = make_occupancy_figure(hist, ms, N_val, T_val, t_now)
        st.plotly_chart(fig_occ, use_container_width=True)

        # ── Row 2: Price paths + Revenue ──────────────────────────────────
        col_price, col_rev = st.columns(2)

        with col_price:
            st.subheader("Price Paths")
            fig_price = make_price_path_figure(
                ms, T_val, t_now, float(price_min), float(price_max)
            )
            st.plotly_chart(fig_price, use_container_width=True)

        with col_rev:
            st.subheader("Cumulative Revenue")
            fig_rev = make_revenue_figure(ms, T_val, t_now)
            st.plotly_chart(fig_rev, use_container_width=True)

        # ── Row 3: Unit occupancy grid ─────────────────────────────────────
        if ms:
            st.subheader("Unit Occupancy Grid")

            col_select, col_info = st.columns([1, 2])
            with col_select:
                selected_model = st.selectbox(
                    "Select model to inspect",
                    options=list(ms.keys()),
                    key="grid_model_select",
                )

            with col_info:
                if selected_model in ms and ms[selected_model]["cum_leased"]:
                    state = ms[selected_model]
                    leased_count = state["cum_leased"][-1]
                    vacant_count = N_val - leased_count
                    occ_pct = 100.0 * leased_count / max(N_val, 1)
                    st.metric(
                        label=f"{selected_model} — Current occupancy",
                        value=f"{occ_pct:.1f}%",
                        delta=f"{leased_count} leased, {vacant_count} vacant",
                    )

            if selected_model in ms:
                vacant_arr = ms[selected_model]["env"].vacant
                fig_grid = make_unit_grid_figure(vacant_arr, N_val, selected_model)
                st.plotly_chart(fig_grid, use_container_width=True)

        # ── Seasonal signal chart ──────────────────────────────────────────
        with st.expander("View seasonal demand signal"):
            sig = ep.get("seasonal_signal", [])
            if len(sig) > 0:
                fig_sig = go.Figure()
                fig_sig.add_trace(go.Scatter(
                    x=list(range(len(sig))),
                    y=sig.tolist(),
                    mode="lines",
                    line=dict(color="#FFA15A", width=2),
                    fill="tozeroy",
                    fillcolor="rgba(255,161,90,0.1)",
                    name="Seasonal signal s(t)",
                    hovertemplate="Week %{x}: s(t)=%{y:.3f}<extra></extra>",
                ))
                fig_sig.update_layout(
                    template="plotly_dark",
                    xaxis=dict(title="Week"),
                    yaxis=dict(title="s(t) — Demand multiplier"),
                    height=250,
                    margin=dict(l=50, r=20, t=20, b=40),
                )
                st.plotly_chart(fig_sig, use_container_width=True)
                st.caption(
                    "s(t) is added to each unit's logit, shifting P(lease) up "
                    "(high demand) or down (low demand)."
                )


# ── TAB 3: Leaderboard ────────────────────────────────────────────────────────
with tab3:
    ep = st.session_state.env_params
    ms = st.session_state.model_states

    if not ms or ep is None:
        st.info("Start the simulation first (Tab 1 → Run any steps).")
    else:
        N_val = ep["N"]
        T_val = ep["T"]
        t_now = st.session_state.current_t

        hindsight_rev = None
        if st.session_state.hindsight_best is not None:
            hindsight_rev = st.session_state.hindsight_best["revenue"]

        lb_df = compute_leaderboard_df(ms, N_val, T_val, hindsight_rev)

        if lb_df is None or lb_df.empty:
            st.info("Run at least one step to see the leaderboard.")
        else:
            st.subheader(f"Leaderboard — Week {t_now} / {T_val}")

            # ── Hindsight benchmark banner ─────────────────────────────────
            if st.session_state.hindsight_best:
                best_price = st.session_state.hindsight_best["price"]
                best_rev = st.session_state.hindsight_best["revenue"]
                st.info(
                    f"Hindsight-best fixed price: **${best_price:,.0f}** "
                    f"→ Full-season revenue: **${best_rev:,.0f}**"
                )

            # ── Styled table ───────────────────────────────────────────────
            def highlight_best(s):
                """Highlight the best value in each column green."""
                if s.name in ("Revenue ($)", "Occupancy (%)"):
                    is_best = s == s.max()
                    return [
                        "background-color: #1a472a; color: white" if v else ""
                        for v in is_best
                    ]
                elif s.name == "Avg Price ($)":
                    # Highest avg price highlighted (may indicate aggressive strategy)
                    is_best = s == s.max()
                    return [
                        "background-color: #1a2a47; color: white" if v else ""
                        for v in is_best
                    ]
                elif s.name == "Regret ($)":
                    # Lowest regret is best
                    not_nan = s.dropna()
                    if len(not_nan) == 0:
                        return [""] * len(s)
                    min_val = not_nan.min()
                    return [
                        "background-color: #1a472a; color: white"
                        if (not pd.isna(v) and v == min_val)
                        else ""
                        for v in s
                    ]
                return [""] * len(s)

            styled = lb_df.style.apply(highlight_best)
            st.dataframe(styled, use_container_width=True, hide_index=True)

            # ── Revenue bar chart ──────────────────────────────────────────
            fig_bar = go.Figure()
            for _, row in lb_df.iterrows():
                model_name = str(row["Model"])
                color = POLICY_COLORS.get(model_name, "#888888")
                fig_bar.add_trace(go.Bar(
                    x=[model_name],
                    y=[row["Revenue ($)"]],
                    name=model_name,
                    marker_color=color,
                    text=[f"${row['Revenue ($)']:,.0f}"],
                    textposition="auto",
                    hovertemplate=f"{model_name}: $%{{y:,.0f}}<extra></extra>",
                ))

            # Optionally add hindsight reference line
            if st.session_state.hindsight_best and t_now >= T_val:
                fig_bar.add_hline(
                    y=st.session_state.hindsight_best["revenue"],
                    line=dict(color="rgba(255,200,50,0.7)", width=1.5, dash="dash"),
                    annotation_text="Hindsight best",
                    annotation_position="top right",
                    annotation=dict(font_color="rgba(255,200,50,0.9)", font_size=11),
                )

            fig_bar.update_layout(
                title="Cumulative Revenue by Model",
                template="plotly_dark",
                showlegend=False,
                yaxis=dict(tickprefix="$", tickformat=","),
                height=350,
                margin=dict(l=70, r=20, t=50, b=40),
            )
            st.plotly_chart(fig_bar, use_container_width=True)

            # ── Occupancy bar chart ────────────────────────────────────────
            fig_occ_bar = go.Figure()
            for _, row in lb_df.iterrows():
                model_name = str(row["Model"])
                color = POLICY_COLORS.get(model_name, "#888888")
                fig_occ_bar.add_trace(go.Bar(
                    x=[model_name],
                    y=[row["Occupancy (%)"]],
                    name=model_name,
                    marker_color=color,
                    text=[f"{row['Occupancy (%)']:.1f}%"],
                    textposition="auto",
                    hovertemplate=f"{model_name}: %{{y:.1f}}%<extra></extra>",
                ))

            fig_occ_bar.update_layout(
                title="Final Occupancy % by Model",
                template="plotly_dark",
                showlegend=False,
                yaxis=dict(range=[0, 105], title="Occupancy (%)"),
                height=350,
                margin=dict(l=60, r=20, t=50, b=40),
            )
            st.plotly_chart(fig_occ_bar, use_container_width=True)

            # ── Regret bar chart (only if hindsight computed) ──────────────
            if hindsight_rev is not None and "Regret ($)" in lb_df.columns:
                regret_data = lb_df[lb_df["Regret ($)"].notna()]
                if not regret_data.empty:
                    fig_regret = go.Figure()
                    for _, row in regret_data.iterrows():
                        model_name = str(row["Model"])
                        color = POLICY_COLORS.get(model_name, "#888888")
                        fig_regret.add_trace(go.Bar(
                            x=[model_name],
                            y=[row["Regret ($)"]],
                            name=model_name,
                            marker_color=color,
                            text=[f"${row['Regret ($)']:,.0f}"],
                            textposition="auto",
                            hovertemplate=f"{model_name}: $%{{y:,.0f}}<extra></extra>",
                        ))
                    fig_regret.update_layout(
                        title="Regret vs Hindsight Best (lower is better)",
                        template="plotly_dark",
                        showlegend=False,
                        yaxis=dict(tickprefix="$", tickformat=","),
                        height=350,
                        margin=dict(l=70, r=20, t=50, b=40),
                    )
                    st.plotly_chart(fig_regret, use_container_width=True)

            # ── Weekly leased per step comparison ─────────────────────────
            with st.expander("Weekly leasing rate per model"):
                fig_weekly = go.Figure()
                for model_name, state in ms.items():
                    lps = state.get("leased_per_step", [])
                    if not lps:
                        continue
                    color = POLICY_COLORS.get(model_name, "#888888")
                    fig_weekly.add_trace(go.Scatter(
                        x=list(range(1, len(lps) + 1)),
                        y=lps,
                        mode="lines",
                        line=dict(color=color, width=1.5),
                        name=model_name,
                        hovertemplate=f"{model_name}<br>Week %{{x}}: %{{y}} leased<extra></extra>",
                    ))
                fig_weekly.update_layout(
                    template="plotly_dark",
                    xaxis=dict(title="Week"),
                    yaxis=dict(title="Units leased this week"),
                    height=300,
                    margin=dict(l=50, r=20, t=20, b=40),
                    hovermode="x unified",
                )
                st.plotly_chart(fig_weekly, use_container_width=True)

            # ── Season summary table ───────────────────────────────────────
            with st.expander("Historical season summary"):
                hist = st.session_state.historical
                if hist:
                    hist_rows = []
                    for s in hist:
                        hist_rows.append({
                            "Season": s["season_idx"] + 1,
                            "Demand Shock": round(s["demand_shock"], 3),
                            "Final Occupancy (%)": round(s["final_occupancy"] * 100, 1),
                            "Total Revenue ($)": round(s["cum_revenue"][-1], 0),
                            "Avg Price ($)": round(float(np.mean(s["prices"])), 2),
                        })
                    hist_df = pd.DataFrame(hist_rows)
                    st.dataframe(hist_df, use_container_width=True, hide_index=True)
                else:
                    st.info("No historical seasons available.")
