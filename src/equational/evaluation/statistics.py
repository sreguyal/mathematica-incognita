"""Repeat-run uncertainty conditional on a fixed collection of theories."""

from math import sqrt
from statistics import mean, variance


def mean_and_standard_error(theory_runs):
    """Equal theory weights; estimate variation within each theory only.

    A theory with one run makes the aggregate SE unavailable, not zero.
    Runs must be independent whole-exam evaluations (fresh guides when guided).
    """
    if not theory_runs or any(not runs for runs in theory_runs):
        raise ValueError("each theory needs at least one run")
    average = mean(mean(runs) for runs in theory_runs)
    se = (sqrt(sum(variance(runs)/len(runs) for runs in theory_runs))/len(theory_runs)
          if all(len(runs) > 1 for runs in theory_runs) else None)
    return average, se


def difference_standard_error(left, right):
    """SE of a difference between independent estimated means."""
    return None if left is None or right is None else sqrt(left**2 + right**2)
