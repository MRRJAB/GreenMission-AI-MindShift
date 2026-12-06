"""Thin re-export so the optimisation package does not import upwards twice."""

from ..scheduling.list_scheduler import schedule_fixed_assignment

__all__ = ["schedule_fixed_assignment"]
