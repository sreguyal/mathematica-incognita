"""Checker exploration diversity, with optional descriptive topic labels."""

from equational.experiments_diversity.analysis import analyze_explorations
from equational.experiments_diversity.checker_runner import run_checker_experiment
from equational.experiments_diversity.config import CheckerProtocol
from equational.experiments_diversity.topics import tag_queries

__all__ = ("CheckerProtocol", "run_checker_experiment", "analyze_explorations", "tag_queries")
