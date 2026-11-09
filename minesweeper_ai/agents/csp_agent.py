from __future__ import annotations

from ..core import Move, Observation
from .base import Agent


class CSPAgent(Agent):
    """
    Agent 3: exact frontier enumeration + global mine-count weighting
    
    TODO
    """
    name = "csp"

    def __init__(self, use_global_count: bool = True):
        self.use_global_count = use_global_count

    def act(self, obs: Observation) -> Move:
        raise NotImplementedError
