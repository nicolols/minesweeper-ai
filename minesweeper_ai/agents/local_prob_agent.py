from __future__ import annotations
import math

from ..core import Cell, Move, Observation
from minesweeper_ai.agents.rules_agent import RulesAgent
import numpy as np



class LocalProbAgent(RulesAgent):
    """
    Agent 2: Agent 1 + local risk estimates for guesses

    """
    name = "local_prob"

    def _guess(self, obs: Observation):
        candidates = [c for c in obs.hidden_cells() if c not in self.known_mines and not self.known_safe]

        # Local risk: Max risk over all adjacent numbers (conservative)
        risk: dict[Cell, float] = {}
        for hidden, remaining in self._constraints(obs):
            p = remaining / len(hidden)
            for c in hidden:
                risk[c] = max(risk.get(c, 0.0), p)

        # Apply global density risk to isolated mines
        density = (obs.n_mines - len(self.known_mines)) / len(candidates)
        for cell in candidates:
            if cell not in risk:
                risk[cell] = density

        # Return lowest risk move, ties broken at random
        best = min(risk[c] for c in candidates)
        ties = [c for c in candidates if math.isclose(risk[c], best)]
        chosen = ties[int(self.rng.integers(len(ties)))]
        return Move(chosen, is_guess = True, risk = risk[chosen])

