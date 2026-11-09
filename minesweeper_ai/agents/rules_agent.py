from __future__ import annotations

from ..core import Move, Observation
from .base import Agent


class RulesAgent(Agent):
    """
    Agent 1: deterministic deduction rules, random guess when stuck

    TODO
    """
    name = "rules"

    def act(self, obs: Observation) -> Move:
        raise NotImplementedError
