"""Trajectory Neighborhood Boundary (TNB) explanation framework.

Plug in any environment that can replay a trajectory and label the outcome,
then call Explainer.explain() on a failed trajectory.
"""
from .core import (CandidateGenerator, Edit, EditScheduler, Explainer,
                   ExplanationPacket, ReplayEngine, Step)

__all__ = ["CandidateGenerator", "Edit", "EditScheduler", "Explainer",
           "ExplanationPacket", "ReplayEngine", "Step"]
