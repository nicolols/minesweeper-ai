from __future__ import annotations
from ..core import Move, Observation
from .base import Agent

class RandomAgent(Agent):
    """
    Agent 0: uniformly random among hidden cells
    """
    name = "random"

    def act(self, obs: Observation) -> Move:
        hidden = obs.hidden_cells()
        cell = hidden[int(self.rng.integers(len(hidden)))]
        # All moves from a random agent are guesses
        return Move(cell=cell, is_guess=True)
