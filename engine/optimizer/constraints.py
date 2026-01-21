"""
Portfolio constraints for Portfolio Predict.

Defines constraint specifications and builders for optimization.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


@dataclass
class PortfolioConstraints:
    """Portfolio optimization constraints."""

    # Basic constraints
    fully_invested: bool = True  # sum(w) = 1
    long_only: bool = True  # w >= 0
    max_weight: float = 0.20  # w_i <= max_weight
    min_weight: float = 0.0  # w_i >= min_weight (if held)

    # Sector constraints
    sector_caps: Dict[str, float] = field(default_factory=dict)
    sector_floors: Dict[str, float] = field(default_factory=dict)

    # Turnover constraint
    max_turnover: Optional[float] = None  # |w - w_prev| <= max_turnover

    # Additional constraints
    max_short_weight: float = 0.0  # For long-short portfolios
    gross_exposure: Optional[float] = None  # sum(|w|) <= gross_exposure

    # Tracking error constraint
    max_tracking_error: Optional[float] = None
    benchmark_weights: Optional[np.ndarray] = None

    def validate(self) -> List[str]:
        """Validate constraint consistency.

        Returns:
            List of validation errors (empty if valid)
        """
        errors = []

        if self.min_weight >= self.max_weight:
            errors.append("min_weight must be less than max_weight")

        if self.long_only and self.max_short_weight > 0:
            errors.append("Cannot have long_only=True with max_short_weight > 0")

        if self.max_turnover is not None and self.max_turnover < 0:
            errors.append("max_turnover must be non-negative")

        for sector, cap in self.sector_caps.items():
            if cap < 0 or cap > 1:
                errors.append(f"Invalid sector cap for {sector}: {cap}")

        return errors

    def is_feasible(self, n_assets: int) -> bool:
        """Check if constraints are potentially feasible.

        Args:
            n_assets: Number of assets

        Returns:
            True if constraints might be feasible
        """
        # Check if max_weight allows full investment
        if self.fully_invested and self.max_weight * n_assets < 1:
            return False

        return True


def build_constraints(
    constraints: PortfolioConstraints,
    n_assets: int,
    tickers: List[str],
    sector_map: Optional[Dict[str, str]] = None,
    prev_weights: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Build constraint matrices for cvxpy.

    Args:
        constraints: PortfolioConstraints specification
        n_assets: Number of assets
        tickers: List of ticker symbols
        sector_map: Mapping from ticker to sector
        prev_weights: Previous weights for turnover constraint

    Returns:
        Dictionary with constraint components for cvxpy
    """
    result = {
        "bounds": [],  # List of (lower, upper) tuples per asset
        "equality": [],  # List of (A, b) where Ax = b
        "inequality": [],  # List of (G, h) where Gx <= h
    }

    # Build bounds
    for i in range(n_assets):
        if constraints.long_only:
            lower = max(0, constraints.min_weight)
        else:
            lower = -constraints.max_short_weight

        upper = constraints.max_weight
        result["bounds"].append((lower, upper))

    # Fully invested constraint: sum(w) = 1
    if constraints.fully_invested:
        A = np.ones((1, n_assets))
        b = np.array([1.0])
        result["equality"].append((A, b))

    # Sector constraints
    if sector_map and (constraints.sector_caps or constraints.sector_floors):
        # Build sector membership matrix
        sectors = set(constraints.sector_caps.keys()) | set(constraints.sector_floors.keys())

        for sector in sectors:
            # Find tickers in this sector
            sector_mask = np.array([
                1.0 if sector_map.get(ticker) == sector else 0.0
                for ticker in tickers
            ])

            if sector_mask.sum() == 0:
                continue

            # Cap: sum(w_sector) <= cap
            if sector in constraints.sector_caps:
                G = sector_mask.reshape(1, -1)
                h = np.array([constraints.sector_caps[sector]])
                result["inequality"].append((G, h))

            # Floor: sum(w_sector) >= floor  ->  -sum(w_sector) <= -floor
            if sector in constraints.sector_floors:
                G = -sector_mask.reshape(1, -1)
                h = np.array([-constraints.sector_floors[sector]])
                result["inequality"].append((G, h))

    # Turnover constraint
    if constraints.max_turnover is not None and prev_weights is not None:
        # This needs special handling in the optimizer (L1 norm)
        result["turnover"] = {
            "max_turnover": constraints.max_turnover,
            "prev_weights": prev_weights,
        }

    # Gross exposure constraint
    if constraints.gross_exposure is not None:
        result["gross_exposure"] = constraints.gross_exposure

    # Tracking error constraint
    if constraints.max_tracking_error is not None and constraints.benchmark_weights is not None:
        result["tracking_error"] = {
            "max_te": constraints.max_tracking_error,
            "benchmark": constraints.benchmark_weights,
        }

    return result


def check_constraints_satisfied(
    weights: np.ndarray,
    constraints: PortfolioConstraints,
    tickers: List[str],
    sector_map: Optional[Dict[str, str]] = None,
    prev_weights: Optional[np.ndarray] = None,
    tolerance: float = 1e-6,
) -> Dict[str, bool]:
    """Check if weights satisfy constraints.

    Args:
        weights: Portfolio weights
        constraints: Constraint specification
        tickers: Ticker symbols
        sector_map: Ticker to sector mapping
        prev_weights: Previous weights
        tolerance: Tolerance for constraint violations

    Returns:
        Dictionary mapping constraint name to satisfaction status
    """
    result = {}

    # Fully invested
    if constraints.fully_invested:
        result["fully_invested"] = abs(weights.sum() - 1.0) < tolerance

    # Long only
    if constraints.long_only:
        result["long_only"] = np.all(weights >= -tolerance)

    # Max weight
    result["max_weight"] = np.all(weights <= constraints.max_weight + tolerance)

    # Min weight (for non-zero positions)
    non_zero = weights > tolerance
    if non_zero.any():
        result["min_weight"] = np.all(weights[non_zero] >= constraints.min_weight - tolerance)
    else:
        result["min_weight"] = True

    # Sector caps
    if sector_map and constraints.sector_caps:
        for sector, cap in constraints.sector_caps.items():
            sector_weight = sum(
                weights[i] for i, ticker in enumerate(tickers)
                if sector_map.get(ticker) == sector
            )
            result[f"sector_cap_{sector}"] = sector_weight <= cap + tolerance

    # Turnover
    if constraints.max_turnover is not None and prev_weights is not None:
        turnover = np.sum(np.abs(weights - prev_weights)) / 2
        result["max_turnover"] = turnover <= constraints.max_turnover + tolerance

    return result


def relax_constraints(
    constraints: PortfolioConstraints,
    relaxation_factor: float = 1.1,
) -> PortfolioConstraints:
    """Create relaxed version of constraints for infeasible problems.

    Args:
        constraints: Original constraints
        relaxation_factor: Factor to relax numeric constraints

    Returns:
        Relaxed constraints
    """
    return PortfolioConstraints(
        fully_invested=constraints.fully_invested,
        long_only=constraints.long_only,
        max_weight=min(1.0, constraints.max_weight * relaxation_factor),
        min_weight=constraints.min_weight / relaxation_factor,
        sector_caps={
            k: min(1.0, v * relaxation_factor)
            for k, v in constraints.sector_caps.items()
        },
        sector_floors={
            k: v / relaxation_factor
            for k, v in constraints.sector_floors.items()
        },
        max_turnover=(
            constraints.max_turnover * relaxation_factor
            if constraints.max_turnover else None
        ),
        max_short_weight=constraints.max_short_weight * relaxation_factor,
        gross_exposure=(
            constraints.gross_exposure * relaxation_factor
            if constraints.gross_exposure else None
        ),
    )
