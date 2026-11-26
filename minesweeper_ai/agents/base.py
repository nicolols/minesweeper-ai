"""
Agent Interface
Agents import ONLY from minesweeper_ai.core, never the engine.
"""

from __future__ import annotations
from abc import ABC, abstractmethod
import numpy as np
from ..core import BoardConfig, Move, Observation

class Agent(ABC):
    name: str = "agent"
    config: BoardConfig
    rng: np.random.Generator

    def reset(self, config: BoardConfig, rng: np.random.Generator) -> None:
        """
        Called once at the start of every game. Clears ALL per-game memory.
        rng is seeded from the game seed, so any random choices the agent makes are reproducible.
        """
        self.config = config
        self.rng = rng

    @abstractmethod
    def act(self, obs: Observation) -> Move:
        """
        Chooses the next cell to reveal. Called only while the game is in progress.
        Sets Move.is_guess=True when no cell is certain to be safe, 
        and fills in Move.risk with estimated P(mine) if applicable.
        """
