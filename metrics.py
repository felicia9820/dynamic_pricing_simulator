"""
metrics.py — Performance Metrics for the Dynamic Pricing Simulator

Provides:
    compute_hindsight_best_revenue  — oracle benchmark (best fixed price)
    compute_leaderboard_df          — summary DataFrame for all active models
    compute_target_curve            — average historical leasing curve
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Hindsight-optimal revenue
# ---------------------------------------------------------------------------

def compute_hindsight_best_revenue(
    env_params: dict,
    price_candidates: Optional[np.ndarray] = None,
) -> Tuple[float, float, Dict[float, float]]:
    """
    Find the best fixed price in hindsight by simulating the full season with
    each candidate price and selecting the one that maximises total revenue.

    Uses the same environment parameters (including the same CRN array U) as
    the live season, so results are directly comparable.

    Parameters
    ----------
    env_params : dict
        Output of generate_environment_params().
    price_candidates : np.ndarray or None
        Grid of prices to evaluate.  If None, uses 40 evenly-spaced prices
        spanning [price_min, price_max] derived from the distribution of b_i.

    Returns
    -------
    best_price : float
        Price that maximised total revenue.
    best_revenue : float
        Total revenue achieved by best_price.
    revenue_map : dict
        {price: total_revenue} for all evaluated candidates.
    """
    # Import here to avoid circular imports (sim_engine imports nothing from metrics)
    from sim_engine import SimulationEnvironment

    N = env_params["N"]
    T = env_params["T"]

    # Default candidate grid: use price_ref as anchor, search ±80%
    if price_candidates is None:
        price_ref = env_params.get("price_ref", 1300.0)
        price_candidates = np.linspace(price_ref * 0.3, price_ref * 2.5, 40)

    revenue_map: Dict[float, float] = {}
    best_price = float(price_candidates[len(price_candidates) // 2])
    best_revenue = -np.inf

    for price in price_candidates:
        price = float(price)

        # Fresh environment clone for each candidate price
        env = SimulationEnvironment(
            N=N,
            T=T,
            a_i=env_params["a_i"],
            b_i=env_params["b_i"],
            seasonal_signal=env_params["seasonal_signal"],
            U=env_params["U"],
            demand_shock=0.0,
            price_ref=env_params.get("price_ref", 1300.0),
        )

        total_revenue = 0.0
        for t in range(T):
            n_leased, revenue, _ = env.step(t, price)
            total_revenue += revenue

        revenue_map[price] = total_revenue

        if total_revenue > best_revenue:
            best_revenue = total_revenue
            best_price = price

    return best_price, best_revenue, revenue_map


# ---------------------------------------------------------------------------
# Leaderboard DataFrame
# ---------------------------------------------------------------------------

def compute_leaderboard_df(
    model_states: dict,
    N: int,
    T: int,
    hindsight_revenue: Optional[float] = None,
) -> Optional[pd.DataFrame]:
    """
    Build a leaderboard summary DataFrame from current model states.

    Parameters
    ----------
    model_states : dict
        Keyed by model name, each value is a dict with:
            cum_leased      : list[int]
            prices          : list[float]
            revenue_per_step: list[float]
            cum_revenue     : list[float]
    N : int
        Total number of units (for occupancy calculation).
    T : int
        Season length (for pro-rating hindsight revenue).
    hindsight_revenue : float or None
        Total hindsight-best revenue for a full season.  If provided, regret is
        computed as pro-rated hindsight revenue minus achieved revenue.

    Returns
    -------
    pd.DataFrame with columns:
        Rank, Model, Revenue ($), Occupancy (%), Avg Price ($), Regret ($)
    or None if model_states is empty or no model has any data.
    """
    if not model_states:
        return None

    rows = []

    for model_name, state in model_states.items():
        cum_revenue_list = state.get("cum_revenue", [])
        cum_leased_list = state.get("cum_leased", [])
        prices_list = state.get("prices", [])

        # Only include models that have run at least one step
        if not cum_revenue_list:
            continue

        steps_done = len(cum_revenue_list)
        current_revenue = float(cum_revenue_list[-1])
        current_leased = int(cum_leased_list[-1]) if cum_leased_list else 0
        avg_price = float(np.mean(prices_list)) if prices_list else 0.0
        occupancy_pct = (current_leased / max(N, 1)) * 100.0

        # Regret: pro-rate hindsight revenue to the same number of steps
        if hindsight_revenue is not None and T > 0:
            pro_rated_hindsight = hindsight_revenue * (steps_done / T)
            regret = max(pro_rated_hindsight - current_revenue, 0.0)
        else:
            regret = np.nan

        rows.append({
            "Model": model_name,
            "Revenue ($)": round(current_revenue, 2),
            "Occupancy (%)": round(occupancy_pct, 1),
            "Avg Price ($)": round(avg_price, 2),
            "Regret ($)": round(regret, 2) if not np.isnan(regret) else np.nan,
        })

    if not rows:
        return None

    df = pd.DataFrame(rows)
    df = df.sort_values("Revenue ($)", ascending=False).reset_index(drop=True)
    df.insert(0, "Rank", range(1, len(df) + 1))

    return df


# ---------------------------------------------------------------------------
# Target curve
# ---------------------------------------------------------------------------

def compute_target_curve(historical: List[dict]) -> Optional[np.ndarray]:
    """
    Compute the element-wise average cumulative leasing curve across all
    historical seasons.

    Parameters
    ----------
    historical : list of dict
        Each dict must have a 'cum_leased' key (list of int, length T).

    Returns
    -------
    np.ndarray of shape (T,) — the average target leasing trajectory, or
    None if historical is empty or malformed.
    """
    if not historical:
        return None

    valid_curves = []
    for season in historical:
        curve = season.get("cum_leased")
        if curve is not None and len(curve) > 0:
            valid_curves.append(np.array(curve, dtype=float))

    if not valid_curves:
        return None

    # Handle seasons of different lengths by trimming to the shortest
    min_len = min(len(c) for c in valid_curves)
    trimmed = np.stack([c[:min_len] for c in valid_curves], axis=0)  # (n_seasons, T)

    return trimmed.mean(axis=0)  # (T,)
