"""
sim_engine.py — Simulation Engine for Dynamic Pricing Simulator

Implements the leasing simulation environment and historical season generation.

The core leasing probability model:
    p_lease(i, t) = sigmoid(a_i + s(t) - b_i * log(price_t))

Where:
    a_i  = unit desirability (unit-level heterogeneity)
    b_i  = price sensitivity (unit-level, always positive)
    s(t) = seasonal signal at week t
    price_t = price offered at week t

Common Random Numbers (CRN): a pre-generated T×N array of uniform random
variables is shared across all policies so that randomness is identical —
differences in outcomes are due solely to pricing decisions.
"""

import numpy as np
from scipy.special import expit  # numerically stable sigmoid


# ---------------------------------------------------------------------------
# Parameter generation
# ---------------------------------------------------------------------------

def generate_environment_params(
    N: int = 200,
    T: int = 52,
    seed: int = 42,
    desirability_std: float = 1.0,
    desirability_mean: float = -3.5,
    sensitivity_mean: float = 1.5,
    sensitivity_std: float = 0.3,
    seasonality_amplitude: float = 1.5,
    peak_week: int = 12,
    peak_bonus: float = 0.8,
    price_ref: float = 1300.0,
) -> dict:
    """
    Generate all fixed environment parameters for a simulation season.

    Parameters
    ----------
    N : int
        Number of apartment units.
    T : int
        Season length in weeks.
    seed : int
        Master random seed for reproducibility.
    desirability_mean : float
        Mean of unit desirability.  Calibrated so that at price=price_ref and
        neutral season, the average lease probability ≈ sigmoid(desirability_mean).
        Default -3.5 → ~3% per week → ~80% final occupancy at reference price.
    desirability_std : float
        Standard deviation of the unit desirability distribution.
    sensitivity_mean : float
        Mean of the price sensitivity distribution.
    sensitivity_std : float
        Standard deviation of the price sensitivity distribution.
    seasonality_amplitude : float
        Amplitude of the sinusoidal seasonal component.
    peak_week : int
        Week index of the Gaussian demand spike (e.g. spring rush).
    peak_bonus : float
        Height of the Gaussian demand spike.
    price_ref : float
        Reference price for normalizing the log-price feature.
        The logit becomes:  a_i + s(t) - b_i * log(price / price_ref)
        so that at price == price_ref the price term vanishes and
        lease probability = sigmoid(a_i + s(t)).

    Returns
    -------
    dict with keys:
        N, T, seed, price_ref,
        a_i  : np.ndarray shape (N,) — unit desirabilities
        b_i  : np.ndarray shape (N,) — price sensitivities (positive)
        seasonal_signal : np.ndarray shape (T,) — s(t) for t=0..T-1
        U    : np.ndarray shape (T, N) — pre-drawn CRN uniform variates
        and all config params as additional keys.
    """
    rng = np.random.default_rng(seed)

    # Unit desirabilities ~ N(desirability_mean, desirability_std)
    # desirability_mean is calibrated: at price_ref and s(t)=0,
    #   E[p_lease] = sigmoid(desirability_mean).  Default -3.5 → ~3%/week.
    a_i = rng.normal(loc=desirability_mean, scale=desirability_std, size=N)

    # Price sensitivities ~ truncated normal to keep positive
    # Draw from normal, clip negative values to a small positive floor
    b_i_raw = rng.normal(loc=sensitivity_mean, scale=sensitivity_std, size=N)
    b_i = np.clip(b_i_raw, 0.05, None)  # ensure strictly positive

    # Seasonal signal: sinusoid + Gaussian spring peak
    t_vals = np.arange(T, dtype=float)
    sinusoid = seasonality_amplitude * np.sin(2.0 * np.pi * t_vals / T - np.pi / 2.0)
    peak_sigma = max(T / 20.0, 1.0)
    gaussian_peak = peak_bonus * np.exp(-0.5 * ((t_vals - peak_week) / peak_sigma) ** 2)
    seasonal_signal = sinusoid + gaussian_peak

    # Pre-generate CRN uniform array: shape (T, N)
    U = rng.uniform(0.0, 1.0, size=(T, N))

    return dict(
        N=N,
        T=T,
        seed=seed,
        price_ref=price_ref,
        a_i=a_i,
        b_i=b_i,
        seasonal_signal=seasonal_signal,
        U=U,
        # Config params stored for reference / re-generation
        desirability_mean=desirability_mean,
        desirability_std=desirability_std,
        sensitivity_mean=sensitivity_mean,
        sensitivity_std=sensitivity_std,
        seasonality_amplitude=seasonality_amplitude,
        peak_week=peak_week,
        peak_bonus=peak_bonus,
    )


# ---------------------------------------------------------------------------
# Simulation environment
# ---------------------------------------------------------------------------

class SimulationEnvironment:
    """
    Simulates apartment leasing for a single season.

    At each time step t with price p:
        logit_i(t) = a_i + s(t) - b_i * log(p / price_ref)
        p_lease_i(t) = sigmoid(logit_i(t))

    Using log(p/price_ref) keeps the price feature near zero for typical prices,
    making the calibration of a_i intuitive:
        sigmoid(a_i) ≈ lease probability at price_ref and neutral season.

    A unit leases if U[t, i] < p_lease_i(t), where U is the pre-generated
    CRN array.  Already-leased units cannot lease again.

    Parameters
    ----------
    N : int
        Total number of units.
    T : int
        Season length in weeks.
    a_i : np.ndarray shape (N,)
        Unit desirabilities.
    b_i : np.ndarray shape (N,)
        Unit price sensitivities.
    seasonal_signal : np.ndarray shape (T,)
        Seasonal adjustment s(t).
    U : np.ndarray shape (T, N)
        Pre-generated uniform random variables for CRN.
    demand_shock : float
        Additive shift to the entire seasonal signal (used for historical seasons).
    price_ref : float
        Reference price for the log-price normalization (must match env_params).
    """

    def __init__(
        self,
        N: int,
        T: int,
        a_i: np.ndarray,
        b_i: np.ndarray,
        seasonal_signal: np.ndarray,
        U: np.ndarray,
        demand_shock: float = 0.0,
        price_ref: float = 1300.0,
    ):
        self.N = N
        self.T = T
        self.a_i = np.array(a_i, dtype=float)
        self.b_i = np.array(b_i, dtype=float)
        self.seasonal_signal = np.array(seasonal_signal, dtype=float)
        self.U = np.array(U, dtype=float)
        self.demand_shock = float(demand_shock)
        self.price_ref = max(float(price_ref), 1.0)

        # State: boolean array — True means the unit is still vacant
        self.vacant = np.ones(N, dtype=bool)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def n_vacant(self) -> int:
        """Number of currently vacant units."""
        return int(self.vacant.sum())

    @property
    def n_leased(self) -> int:
        """Number of currently leased units."""
        return self.N - self.n_vacant

    # ------------------------------------------------------------------
    # Core methods
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """Reset all units to vacant (start of season)."""
        self.vacant = np.ones(self.N, dtype=bool)

    def leasing_probability(self, t: int, price: float) -> np.ndarray:
        """
        Compute per-unit leasing probability at week t with price p.

        Parameters
        ----------
        t : int
            Current week index.
        price : float
            Offered price (must be > 0).

        Returns
        -------
        np.ndarray shape (N,) of probabilities in [0, 1].
        """
        price = max(price, 1.0)  # guard against log(0)
        s_t = self.seasonal_signal[t] + self.demand_shock
        # Normalized log price: 0 at reference price, positive = more expensive
        log_price_ratio = np.log(price / self.price_ref)
        logit = self.a_i + s_t - self.b_i * log_price_ratio
        return expit(logit)

    def step(self, t: int, price: float):
        """
        Advance the simulation by one week.

        Only vacant units are considered.  A unit leases if its pre-drawn
        uniform variate U[t, i] < p_lease_i(t).

        Parameters
        ----------
        t : int
            Current week index (0-indexed).
        price : float
            Price offered this week.

        Returns
        -------
        n_leased : int
            Number of units leased this step.
        revenue : float
            Revenue earned this step (n_leased * price).
        leased_mask : np.ndarray shape (N,) bool
            True for units that leased this step.
        """
        if t < 0 or t >= self.T:
            raise ValueError(f"t={t} out of range [0, {self.T})")

        prob = self.leasing_probability(t, price)

        # Lease decision: compare CRN uniform to probability
        # Only apply to currently vacant units
        leased_mask = np.zeros(self.N, dtype=bool)
        leased_mask[self.vacant] = self.U[t, self.vacant] < prob[self.vacant]

        # Update state
        self.vacant[leased_mask] = False

        n_leased = int(leased_mask.sum())
        revenue = float(n_leased * price)

        return n_leased, revenue, leased_mask

    def clone(self) -> "SimulationEnvironment":
        """
        Return a deep copy of this environment (same parameters, same state).

        Useful for running counterfactual simulations without modifying the
        original environment.
        """
        env = SimulationEnvironment(
            N=self.N,
            T=self.T,
            a_i=self.a_i.copy(),
            b_i=self.b_i.copy(),
            seasonal_signal=self.seasonal_signal.copy(),
            U=self.U.copy(),
            demand_shock=self.demand_shock,
            price_ref=self.price_ref,
        )
        env.vacant = self.vacant.copy()
        return env


# ---------------------------------------------------------------------------
# Historical season generation
# ---------------------------------------------------------------------------

def generate_historical_seasons(
    env_params: dict,
    n_seasons: int = 3,
    season_shock_std: float = 0.4,
    base_price: float = 1300.0,
) -> list:
    """
    Simulate n_seasons of historical leasing data using a baseline pricing policy.

    Each season uses:
    - A random demand shock drawn from N(0, season_shock_std).
    - A declining price schedule: starts at base_price, declines linearly by
      ~15% over the season, with added noise.
    - A SEPARATE RNG from the current season (seed + 9999) so that historical
      data does not interfere with the CRN used in the live simulation.

    Parameters
    ----------
    env_params : dict
        Output of generate_environment_params().
    n_seasons : int
        Number of historical seasons to simulate.
    season_shock_std : float
        Standard deviation of the per-season demand shock.
    base_price : float
        Starting price for the baseline declining schedule.

    Returns
    -------
    list of dicts, each containing:
        season_idx       : int
        demand_shock     : float
        leased_per_step  : list[int]
        cum_leased       : list[int]   (length T)
        prices           : list[float]
        revenues         : list[float]
        cum_revenue      : list[float] (length T)
        final_occupancy  : float  (fraction in [0,1])
    """
    N = env_params["N"]
    T = env_params["T"]
    seed = env_params["seed"]

    # Separate RNG for historical seasons — does NOT consume from the live RNG
    hist_rng = np.random.default_rng(seed + 9999)

    # Draw demand shocks for all historical seasons
    demand_shocks = hist_rng.normal(0.0, season_shock_std, size=n_seasons)

    # Pre-generate historical CRN arrays — separate from env_params["U"]
    hist_U_all = hist_rng.uniform(0.0, 1.0, size=(n_seasons, T, N))

    seasons = []

    for s_idx in range(n_seasons):
        shock = float(demand_shocks[s_idx])

        # Build a simulation environment for this historical season using
        # its own independent CRN (not the live-season U)
        env = SimulationEnvironment(
            N=N,
            T=T,
            a_i=env_params["a_i"],
            b_i=env_params["b_i"],
            seasonal_signal=env_params["seasonal_signal"],
            U=hist_U_all[s_idx],
            demand_shock=shock,
            price_ref=env_params.get("price_ref", 1300.0),
        )

        # Baseline declining price schedule + noise
        price_start = base_price * 1.10
        price_end = base_price * 0.85
        base_schedule = np.linspace(price_start, price_end, T)
        noise = hist_rng.normal(0.0, base_price * 0.03, size=T)
        price_schedule = base_schedule + noise

        leased_per_step = []
        cum_leased = []
        prices = []
        revenues = []
        cum_revenue = []

        running_leased = 0
        running_revenue = 0.0

        for t in range(T):
            price = float(np.clip(price_schedule[t], base_price * 0.5, base_price * 1.5))
            n_leased, revenue, _ = env.step(t, price)

            running_leased += n_leased
            running_revenue += revenue

            leased_per_step.append(n_leased)
            cum_leased.append(running_leased)
            prices.append(price)
            revenues.append(revenue)
            cum_revenue.append(running_revenue)

        final_occupancy = running_leased / N

        seasons.append(dict(
            season_idx=s_idx,
            demand_shock=shock,
            leased_per_step=leased_per_step,
            cum_leased=cum_leased,
            prices=prices,
            revenues=revenues,
            cum_revenue=cum_revenue,
            final_occupancy=final_occupancy,
        ))

    return seasons
