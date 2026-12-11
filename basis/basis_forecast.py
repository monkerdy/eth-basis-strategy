"""AR(1) fit and forecast shared by diagnostics and the trading strategy."""

from __future__ import annotations


def fit_ar1(history: list[float], window: int) -> tuple[float, float] | None:
    """Return (phi, long-run mean) from OLS with an intercept, or None."""
    if window < 3 or len(history) < window:
        return None
    recent = history[-window:]
    x, y = recent[:-1], recent[1:]
    x_mean = sum(x) / len(x)
    y_mean = sum(y) / len(y)
    denominator = sum((value - x_mean) ** 2 for value in x)
    if denominator <= 1e-14:
        return None
    phi = sum((left - x_mean) * (right - y_mean) for left, right in zip(x, y)) / denominator
    if not 0 < phi < 1:
        return None
    intercept = y_mean - phi * x_mean
    return phi, intercept / (1 - phi)


def forecast_ar1(current: float, fit: tuple[float, float], horizon: int) -> float:
    """Forecast the dollar basis at the given number of hours ahead."""
    phi, mean = fit
    return mean + phi ** horizon * (current - mean)
