from __future__ import annotations
import numpy as np
from ..core import BoardConfig, Cell, Move, Observation, neighbors
from .base import Agent


class RulesAgent(Agent):
    """
    Agent 1: deterministic deduction rules, random guess when stuck
    """
    name = "rules"

    def reset(self, config: BoardConfig, rng: np.random.Generator):
        super().reset(config, rng)
        self.mines: set[Cell] = set() # internally flagged mines
        self.safe: set[Cell] = set() # safe cells not revealed yet

    def act(self, obs: Observation) -> Move:
        self._deduce(obs)

        # If we found a guaranteed safe cell, reveal it
        while self.safe:
            cell = self.safe.pop()
            if not obs.is_revealed(cell):
                return Move(cell)

        return self._guess(obs)

    def _unrevealed_neighbors(self, cell: Cell, obs: Observation) -> list[Cell]:
        return [nb for nb in neighbors(cell, obs.rows, obs.cols) if not obs.is_revealed(nb)]

    def _constraints(self, obs: Observation) -> list[tuple[frozenset[Cell], int]]:
        # Returns a list of (hidden_neighbors, remaining_mines) per revealed number cell
        output = []
        for r in range(obs.rows):
            for c in range(obs.cols):
                n = int(obs.grid[r, c])
                if n < 0:
                    continue
                nbs = self._unrevealed_neighbors((r, c), obs)
                hidden = frozenset(x for x in nbs if x not in self.mines and x not in self.safe)
                known = sum(1 for x in nbs if x in self.mines)
                if hidden: 
                    output.append((hidden, n - known))
        return output

    def _deduce(self, obs: Observation):
        # Checks for safe and mine cells from current state and updates internal sets
        changed = True
        while changed:
            constraints = self._constraints(obs)
            changed = False
            for hidden, remaining in constraints:
                if remaining == 0:      # rule 2: if no more hidden mines, rest are safe
                    new = hidden - self.safe
                    if new:
                        self.safe.update(new)
                        changed = True
                elif remaining == len(hidden):      # rule 1: if hidden spaces == remaining mines, all are mines
                    new = hidden - self.mines
                    if new:
                        self.mines.update(new)
                        changed = True
                        
            # rule 3: subset rule; if one constraint is completely contained
            # within another, you can subtract the smaller group from the larger
            # group and the difference in mine counts equals the exact number 
            # of mines in those extra cells
            for s1, n1 in constraints:
                for s2, n2 in constraints:
                    if s1 <  s2:
                        diff = s2 - s1
                        k = n2 - n1
                        if k == 0:
                            new = diff - self.safe
                            if new:
                                self.safe.update(new)
                                changed = True
                        elif k == len(diff):
                            new = diff - self.mines
                            if new:
                                self.mines.update(new)
                                changed = True

    def _guess(self, obs: Observation) -> Move:
        # Returns a guess with calculated risk
        candidates = [c for c in obs.hidden_cells() if c not in self.mines and c not in self.safe]
        cell = candidates[self.rng.integers(len(candidates))]
        risk = (obs.n_mines - len(self.mines)) / len(candidates)
        return Move(cell, is_guess=True, risk=risk)