"""
policies.py — Pricing Policy Implementations

Provides four pricing strategies for the dynamic pricing simulator:

1. StaticPolicy             — Fixed price throughout the season.
2. OccupancyHeuristicPolicy — Proportional controller tracking a target curve.
3. GreedyElasticityPolicy   — Fits a logistic regression model to observed data,
                               then grid-searches for revenue-maximizing price.
4. ThompsonSamplingPolicy   — Bootstrap logistic regression for exploration /
                               exploitation via Thompson Sampling.

All policies share a common BasePolicy interface.
"""

from __future__ import annotations

import abc
from typing import List, Optional

import numpy as np
from sklearn.linear_model import LogisticRegression


# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------

class BasePolicy(abc.ABC):
    """
    Abstract base for all pricing policies.

    Subclasses must implement select_price().

    Parameters
    ----------
    price_min : float
        Minimum allowable price.
    price_max : float
        Maximum allowable price.
    N : int
        Total number of units in the environment.
    T : int
        Season length in weeks.
    **kwargs : dict
        Additional keyword arguments (e.g. base_price) for subclasses.
    """

    # Subclasses should override these class attributes
    name: str = "Base"
    color: str = "#888888"

    def __init__(
        self,
        price_min: float,
        price_max: float,
        N: int,
        T: int,
        **kwargs,
    ):
        self.price_min = float(price_min)
        self.price_max = float(price_max)
        self.N = int(N)
        self.T = int(T)

        # Observation history (filled by update())
        self.obs_t: List[int] = []
        self.obs_price: List[float] = []
        self.obs_leased: List[int] = []
        self.obs_vacant_before: List[int] = []

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @abc.abstractmethod
    def select_price(
        self,
        t: int,
        cum_leased: int,
        target_curve: Optional[np.ndarray],
        n_vacant: Optional[int] = None,
        **kwargs,
    ) -> float:
        """
        Choose a price for week t.

        Parameters
        ----------
        t : int
            Current week index.
        cum_leased : int
            Cumulative units leased so far this season.
        target_curve : np.ndarray or None
            Expected cumulative leasing curve from historical data.
        n_vacant : int or None
            Number of currently vacant units.
        **kwargs : dict
            Additional keyword arguments (e.g. price_min, price_max).

        Returns
        -------
        float : chosen price, ideally in [price_min, price_max].
        """

    # ------------------------------------------------------------------
    # Common helpers
    # ------------------------------------------------------------------

    def update(
        self,
        t: int,
        price: float,
        n_leased: int,
        n_vacant_before: int,
    ) -> None:
        """
        Record an observation after a step completes.

        Parameters
        ----------
        t : int
            Week index at which the observation was made.
        price : float
            Price that was offered.
        n_leased : int
            Number of units leased this step.
        n_vacant_before : int
            Number of vacant units before this step.
        """
        self.obs_t.append(t)
        self.obs_price.append(float(price))
        self.obs_leased.append(int(n_leased))
        self.obs_vacant_before.append(int(n_vacant_before))

    def reset(self) -> None:
        """Clear all recorded observations (start of new season)."""
        self.obs_t = []
        self.obs_price = []
        self.obs_leased = []
        self.obs_vacant_before = []

    def _candidate_prices(self, n: int = 25) -> np.ndarray:
        """
        Return a grid of n evenly-spaced candidate prices in [price_min, price_max].
        """
        return np.linspace(self.price_min, self.price_max, n)


# ---------------------------------------------------------------------------
# StaticPolicy
# ---------------------------------------------------------------------------

class StaticPolicy(BasePolicy):
    """
    Returns a fixed price every week.

    The price defaults to the midpoint of [price_min, price_max] but can be
    overridden via the fixed_price keyword argument.
    """

    name = "Static"
    color = "#636EFA"

    def __init__(self, price_min: float, price_max: float, N: int, T: int, **kwargs):
        super().__init__(price_min, price_max, N, T, **kwargs)
        default_fixed = (price_min + price_max) / 2.0
        self.fixed_price = float(kwargs.get("fixed_price", default_fixed))

    def select_price(
        self,
        t: int,
        cum_leased: int,
        target_curve: Optional[np.ndarray],
        n_vacant: Optional[int] = None,
        **kwargs,
    ) -> float:
        """Return the fixed price regardless of market conditions."""
        return self.fixed_price


# ---------------------------------------------------------------------------
# OccupancyHeuristicPolicy
# ---------------------------------------------------------------------------

class OccupancyHeuristicPolicy(BasePolicy):
    """
    Proportional controller that tracks a target leasing curve.

    If the property is ahead of target → raise the price.
    If the property is behind target  → lower the price.

    Price update rule:
        gap = (cum_leased - target_curve[t]) / N
        new_price = prev_price * (1 + k * gap)

    Falls back to a fixed base_price when no target curve is available.
    """

    name = "Occupancy Heuristic"
    color = "#EF553B"

    def __init__(self, price_min: float, price_max: float, N: int, T: int, **kwargs):
        super().__init__(price_min, price_max, N, T, **kwargs)
        self.k = float(kwargs.get("k", 0.5))
        self.base_price = float(kwargs.get("base_price", (price_min + price_max) / 2.0))
        self._prev_price: float = self.base_price

    def reset(self) -> None:
        super().reset()
        self._prev_price = self.base_price

    def select_price(
        self,
        t: int,
        cum_leased: int,
        target_curve: Optional[np.ndarray],
        n_vacant: Optional[int] = None,
        **kwargs,
    ) -> float:
        """Adjust price proportionally to deviation from the target curve."""
        if target_curve is None or len(target_curve) == 0:
            # No historical data — use base price
            return float(np.clip(self.base_price, self.price_min, self.price_max))

        # Clamp t to valid index range
        t_idx = min(int(t), len(target_curve) - 1)
        target_t = float(target_curve[t_idx])

        gap = (cum_leased - target_t) / max(self.N, 1)
        new_price = self._prev_price * (1.0 + self.k * gap)
        new_price = float(np.clip(new_price, self.price_min, self.price_max))
        self._prev_price = new_price
        return new_price

    def update(self, t: int, price: float, n_leased: int, n_vacant_before: int) -> None:
        super().update(t, price, n_leased, n_vacant_before)
        self._prev_price = price


# ---------------------------------------------------------------------------
# GreedyElasticityPolicy
# ---------------------------------------------------------------------------

class GreedyElasticityPolicy(BasePolicy):
    """
    Fits a logistic regression model to observed leasing data, then greedily
    picks the price that maximizes expected single-step revenue.

    Feature vector per observation:
        [log(price / price_mid), t / T]

    Using log(price/price_mid) centers the price feature near zero for
    prices in the typical range, improving logistic regression conditioning.

    The model is expanded to unit-level rows:
        - n_leased rows with y=1
        - (n_vacant_before - n_leased) rows with y=0

    During warmup (fewer than warmup_steps observations), falls back to
    OccupancyHeuristicPolicy.
    """

    name = "Greedy Elasticity"
    color = "#00CC96"

    def __init__(self, price_min: float, price_max: float, N: int, T: int, **kwargs):
        super().__init__(price_min, price_max, N, T, **kwargs)
        self.warmup_steps: int = int(kwargs.get("warmup_steps", 5))
        self.base_price = float(kwargs.get("base_price", (price_min + price_max) / 2.0))
        # Normalize log-price feature around the midpoint for numerical stability
        self._log_price_mid = np.log(max((price_min + price_max) / 2.0, 1.0))
        # Warmup fallback: heuristic is only used after warmup; during warmup we
        # use base_price so the training data is collected at a neutral price point.
        self._heuristic = OccupancyHeuristicPolicy(
            price_min=price_min,
            price_max=price_max,
            N=N,
            T=T,
            base_price=self.base_price,
        )
        self._model: Optional[LogisticRegression] = None
        self._models_dirty: bool = False  # True when new data arrived but model not yet refit

    def reset(self) -> None:
        super().reset()
        self._heuristic.reset()
        self._model = None
        self._models_dirty = False

    def update(self, t: int, price: float, n_leased: int, n_vacant_before: int) -> None:
        super().update(t, price, n_leased, n_vacant_before)
        self._heuristic.update(t, price, n_leased, n_vacant_before)
        self._models_dirty = True  # signal that a refit is needed

    def _build_training_data(self):
        """
        Construct (X, y) training arrays from observation history.

        Returns (X, y) or (None, None) if insufficient data.
        """
        if len(self.obs_price) == 0:
            return None, None

        X_rows = []
        y_rows = []

        for i, (t, price, n_leased, n_vac) in enumerate(
            zip(self.obs_t, self.obs_price, self.obs_leased, self.obs_vacant_before)
        ):
            if n_vac <= 0:
                continue
            # Normalize log-price to improve logistic regression conditioning
            log_p = np.log(max(price, 1.0)) - self._log_price_mid
            t_norm = t / max(self.T, 1)
            feat = [log_p, t_norm]

            # Positive examples (leased units)
            for _ in range(n_leased):
                X_rows.append(feat)
                y_rows.append(1)

            # Negative examples (vacant units that did not lease)
            n_not_leased = n_vac - n_leased
            for _ in range(max(n_not_leased, 0)):
                X_rows.append(feat)
                y_rows.append(0)

        if len(X_rows) < 2:
            return None, None

        X = np.array(X_rows, dtype=float)
        y = np.array(y_rows, dtype=int)

        # Need both classes present
        if len(np.unique(y)) < 2:
            return None, None

        return X, y

    def _fit_model(self) -> bool:
        """
        Fit (or refit) the logistic regression model.

        Returns True if successful, False otherwise.
        """
        if not self._models_dirty and self._model is not None:
            return True

        X, y = self._build_training_data()
        if X is None:
            return False

        model = LogisticRegression(max_iter=500, solver="lbfgs")
        try:
            model.fit(X, y)
            self._model = model
            self._models_dirty = False
            return True
        except Exception:
            return False

    def _predict_lease_prob(self, price: float, t: int) -> float:
        """
        Use the fitted model to predict P(lease) at a given price and time.
        """
        if self._model is None:
            return 0.0
        log_p = np.log(max(price, 1.0)) - self._log_price_mid
        t_norm = t / max(self.T, 1)
        X_pred = np.array([[log_p, t_norm]])
        try:
            prob = self._model.predict_proba(X_pred)[0, 1]
        except Exception:
            prob = 0.0
        return float(prob)

    def select_price(
        self,
        t: int,
        cum_leased: int,
        target_curve: Optional[np.ndarray],
        n_vacant: Optional[int] = None,
        **kwargs,
    ) -> float:
        """
        Select the revenue-maximizing price from candidate grid.

        During warmup or if model fitting fails, delegates to heuristic.
        """
        n_obs = len(self.obs_price)

        # Warmup phase: use base_price so we gather data at a neutral price
        # before the learned model takes over.  (Using the heuristic here
        # would bias initial data toward low prices.)
        if n_obs < self.warmup_steps:
            return float(np.clip(self.base_price, self.price_min, self.price_max))

        # Attempt to fit/reuse model
        success = self._fit_model()
        if not success:
            return self._heuristic.select_price(
                t=t, cum_leased=cum_leased, target_curve=target_curve,
                n_vacant=n_vacant, **kwargs
            )

        # Grid search over candidate prices to maximize expected revenue
        n_vac = n_vacant if n_vacant is not None else max(self.N - cum_leased, 0)
        n_vac = max(n_vac, 0)

        candidates = self._candidate_prices(n=25)
        best_price = candidates[len(candidates) // 2]
        best_rev = -np.inf

        for price in candidates:
            p_lease = self._predict_lease_prob(price, t)
            expected_rev = price * n_vac * p_lease
            if expected_rev > best_rev:
                best_rev = expected_rev
                best_price = price

        return float(np.clip(best_price, self.price_min, self.price_max))


# ---------------------------------------------------------------------------
# ThompsonSamplingPolicy
# ---------------------------------------------------------------------------

class ThompsonSamplingPolicy(BasePolicy):
    """
    Bootstrap Thompson Sampling policy.

    Maintains a pool of n_bootstrap logistic regression models, each trained
    on a bootstrap resample of the observation history.  At each decision step,
    one model is sampled uniformly at random and used to find the revenue-
    maximizing price — this naturally balances exploration and exploitation.

    During warmup, adds Gaussian noise to the heuristic price for exploration.
    """

    name = "Thompson Sampling"
    color = "#AB63FA"

    def __init__(self, price_min: float, price_max: float, N: int, T: int, **kwargs):
        super().__init__(price_min, price_max, N, T, **kwargs)
        self.n_bootstrap: int = int(kwargs.get("n_bootstrap", 20))
        self.warmup_steps: int = int(kwargs.get("warmup_steps", 4))
        self.base_price = float(kwargs.get("base_price", (price_min + price_max) / 2.0))
        self._log_price_mid = np.log(max((price_min + price_max) / 2.0, 1.0))
        self._heuristic = OccupancyHeuristicPolicy(
            price_min=price_min,
            price_max=price_max,
            N=N,
            T=T,
            base_price=self.base_price,
        )
        self._bootstrap_models: List[LogisticRegression] = []
        self._models_dirty: bool = False
        self._rng = np.random.default_rng(seed=12345)  # internal RNG for bootstrap

    def reset(self) -> None:
        super().reset()
        self._heuristic.reset()
        self._bootstrap_models = []
        self._models_dirty = False
        self._rng = np.random.default_rng(seed=12345)

    def update(self, t: int, price: float, n_leased: int, n_vacant_before: int) -> None:
        super().update(t, price, n_leased, n_vacant_before)
        self._heuristic.update(t, price, n_leased, n_vacant_before)
        self._models_dirty = True

    def _build_training_data(self):
        """
        Construct (X, y) training arrays from observation history.
        Same as GreedyElasticityPolicy._build_training_data.
        """
        if len(self.obs_price) == 0:
            return None, None

        X_rows = []
        y_rows = []

        for t, price, n_leased, n_vac in zip(
            self.obs_t, self.obs_price, self.obs_leased, self.obs_vacant_before
        ):
            if n_vac <= 0:
                continue
            log_p = np.log(max(price, 1.0)) - self._log_price_mid
            t_norm = t / max(self.T, 1)
            feat = [log_p, t_norm]

            for _ in range(n_leased):
                X_rows.append(feat)
                y_rows.append(1)

            n_not_leased = n_vac - n_leased
            for _ in range(max(n_not_leased, 0)):
                X_rows.append(feat)
                y_rows.append(0)

        if len(X_rows) < 2:
            return None, None

        X = np.array(X_rows, dtype=float)
        y = np.array(y_rows, dtype=int)

        if len(np.unique(y)) < 2:
            return None, None

        return X, y

    def _fit_bootstrap_models(self) -> bool:
        """
        Fit n_bootstrap models on bootstrap resamples of the training data.

        Returns True if at least one model was fitted successfully.
        """
        if not self._models_dirty and len(self._bootstrap_models) > 0:
            return True

        X, y = self._build_training_data()
        if X is None:
            return False

        n_samples = len(X)
        fitted_models = []

        for _ in range(self.n_bootstrap):
            # Bootstrap resample (with replacement)
            idx = self._rng.integers(0, n_samples, size=n_samples)
            X_boot = X[idx]
            y_boot = y[idx]

            # Need both classes
            if len(np.unique(y_boot)) < 2:
                continue

            model = LogisticRegression(max_iter=500, solver="lbfgs")
            try:
                model.fit(X_boot, y_boot)
                fitted_models.append(model)
            except Exception:
                continue

        if len(fitted_models) == 0:
            return False

        self._bootstrap_models = fitted_models
        self._models_dirty = False
        return True

    def _predict_lease_prob(self, model: LogisticRegression, price: float, t: int) -> float:
        """Predict P(lease) using a specific bootstrap model."""
        log_p = np.log(max(price, 1.0)) - self._log_price_mid
        t_norm = t / max(self.T, 1)
        X_pred = np.array([[log_p, t_norm]])
        try:
            prob = model.predict_proba(X_pred)[0, 1]
        except Exception:
            prob = 0.0
        return float(prob)

    def select_price(
        self,
        t: int,
        cum_leased: int,
        target_curve: Optional[np.ndarray],
        n_vacant: Optional[int] = None,
        **kwargs,
    ) -> float:
        """
        Thompson Sampling price selection.

        Warmup: heuristic + exploration noise.
        Post-warmup: sample one bootstrap model, grid-search for best price.
        """
        n_obs = len(self.obs_price)
        n_vac = n_vacant if n_vacant is not None else max(self.N - cum_leased, 0)
        n_vac = max(n_vac, 0)

        # Warmup phase — use base_price + exploration noise so training data
        # is collected near a neutral reference point rather than a biased low.
        if n_obs < self.warmup_steps:
            noise_scale = (self.price_max - self.price_min) * 0.08
            noisy_p = self.base_price + self._rng.normal(0.0, noise_scale)
            return float(np.clip(noisy_p, self.price_min, self.price_max))

        # Fit/refit bootstrap models if needed
        success = self._fit_bootstrap_models()
        if not success or len(self._bootstrap_models) == 0:
            return self._heuristic.select_price(
                t=t, cum_leased=cum_leased, target_curve=target_curve,
                n_vacant=n_vacant, **kwargs
            )

        # Sample one model uniformly
        model_idx = int(self._rng.integers(0, len(self._bootstrap_models)))
        sampled_model = self._bootstrap_models[model_idx]

        # Grid search for revenue-maximizing price under sampled model
        candidates = self._candidate_prices(n=25)
        best_price = candidates[len(candidates) // 2]
        best_rev = -np.inf

        for price in candidates:
            p_lease = self._predict_lease_prob(sampled_model, price, t)
            expected_rev = price * n_vac * p_lease
            if expected_rev > best_rev:
                best_rev = expected_rev
                best_price = price

        return float(np.clip(best_price, self.price_min, self.price_max))


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

POLICY_REGISTRY: dict = {
    "Static": StaticPolicy,
    "Occupancy Heuristic": OccupancyHeuristicPolicy,
    "Greedy Elasticity": GreedyElasticityPolicy,
    "Thompson Sampling": ThompsonSamplingPolicy,
}

POLICY_COLORS: dict = {name: cls.color for name, cls in POLICY_REGISTRY.items()}
