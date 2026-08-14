"""Tiny numeric helpers so the pipeline needs only numpy."""
import math


def gamma_approx(x: float) -> float:
    return math.gamma(x)
