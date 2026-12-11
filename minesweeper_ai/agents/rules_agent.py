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
        self.known_mines: set[Cell] = set() # internally flagged mines
        self.known_safe: set[Cell] = set() # safe cells not revealed yet

    def act(self, obs: Observation) -> Move:
        self._deduce(obs)

        # If we found a guaranteed safe cell, reveal it
        while self.known_safe:
            cell = self.known_safe.pop()
            if not obs.is_revealed(cell):
                return Move(cell)

        return self._guess(obs)

    @staticmethod
    def _clue_cells(obs: Observation) -> list[Cell]:
        """
        Returns the revealed cells that have at least one hidden neighbor (the only ones that give constraints).
        """
        
        hidden = (obs.grid < 0).astype(np.int8)
        padded = np.pad(hidden, 1)
        rows, cols = hidden.shape
        count = sum(
            padded[1 + dr:1 + dr + rows, 1 + dc:1 + dc + cols]
            for dr in (-1, 0, 1) for dc in (-1, 0, 1) if dr or dc
        )
        r, c = np.nonzero((obs.grid >= 0) & (count > 0))
        return list(zip(r.tolist(), c.tolist()))

    def _unrevealed_neighbors(self, cell: Cell, obs: Observation) -> list[Cell]:
        return [nb for nb in neighbors(cell, obs.rows, obs.cols) if not obs.is_revealed(nb)]

    def _constraints(self, obs: Observation) -> list[tuple[frozenset[Cell], int]]:
        # Returns a list of (hidden_neighbors, remaining_mines) per revealed number cell
        output = []
        for r, c in self._clue_cells(obs):
            n = int(obs.grid[r, c])
            nbs = self._unrevealed_neighbors((r, c), obs)
            hidden = frozenset(x for x in nbs if x not in self.known_mines and x not in self.known_safe)
            known = sum(1 for x in nbs if x in self.known_mines)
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
                    new = hidden - self.known_safe
                    if new:
                        self.known_safe.update(new)
                        changed = True
                elif remaining == len(hidden):      # rule 1: if hidden spaces == remaining mines, all are mines
                    new = hidden - self.known_mines
                    if new:
                        self.known_mines.update(new)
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
                            new = diff - self.known_safe
                            if new:
                                self.known_safe.update(new)
                                changed = True
                        elif k == len(diff):
                            new = diff - self.known_mines
                            if new:
                                self.known_mines.update(new)
                                changed = True

    def _guess(self, obs: Observation) -> Move:
        # Returns a guess with calculated risk
        candidates = [c for c in obs.hidden_cells() if c not in self.known_mines and c not in self.known_safe]
        cell = candidates[self.rng.integers(len(candidates))]
        risk = (obs.n_mines - len(self.known_mines)) / len(candidates)
        return Move(cell, is_guess=True, risk=risk)