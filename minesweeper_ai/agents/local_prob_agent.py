from __future__ import annotations

from ..core import Move, Observation
from .base import Agent


class LocalProbAgent(Agent):
    """
    Agent 2: Agent 1 + local risk estimates for guesses

    TODO
    """
    name = "local_prob"

    def act(self, obs: Observation) -> Move:
        raise NotImplementedError
