"""
Interface Contract
Defines shared types between engine, agents, harness, and GUI.
Agents may import only from this module (plus numpy). They should not import
the engine or touch the mine layout. This makes the engine swappable.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Iterator
import numpy as np

# Observation encoding
HIDDEN = -1 # unrevealed cell
FLAG = -2 # unrevealed cell the human/GUI flagged (agents should ignore flags and track mines internally)
# 0-8 = revealed cell with 0-8 neighboring mines
Cell = tuple[int, int] # (row, col) coordinate with (0, 0) at the top left

@dataclass(frozen=True)
class BoardConfig:
    """
    A read-only board configuration defining the number of rows, columns, and mines 
    for a game of Minesweeper. Valid boards have at least one row and column and 
    at least 0 mines but no more than can fit in the board accounting for first-click rules.
    """

    rows: int
    cols: int
    n_mines: int

    # If False, then only the first-clicked cell is guaranteed safe
    # If True, then its neighbors are also mine-free
    safe_first_neighbors: bool = False

    def __post_init__(self) -> None:
        excluded = 9 if self.safe_first_neighbors else 1
        if self.rows < 1 or self.cols < 1:
            raise ValueError("Board must have at least one row and column")
        if not 0 <= self.n_mines <= self.rows * self.cols - excluded:
            raise ValueError("Too many mines")

    @property
    def n_cells(self) -> int:
        return self.rows * self.cols

    @property
    def n_safe_cells(self) -> int:
        return self.n_cells - self.n_mines

# Standard Minesweeper board configurations
BEGINNER = BoardConfig(9, 9, 10)
INTERMEDIATE = BoardConfig(16, 16, 40)
EXPERT = BoardConfig(16, 30, 99)
PRESETS = {"beginner": BEGINNER, "intermediate": INTERMEDIATE, "expert": EXPERT}

@dataclass(frozen=True)
class Observation:
    """
    A read only observation of what an agent is allowed to see.
    This includes cleared cells with their neighboring mine count,
    the global mine count, and remaining unrevealed cells.
    Actual mine locations are hidden.
    `grid` is a read-only copy. This is a guard against accidental mutation, 
    not a security boundary.
    """
    
    grid: np.ndarray # int8, shape: (rows, cols), values in {FLAG, HIDDEN, 0-8}
    n_mines: int # total mines on the board

    def __post_init__(self) -> None:
        if self.grid.flags.writeable:
            ro_grid = self.grid.copy()
            ro_grid.flags.writeable = False
            object.__setattr__(self, "grid", ro_grid)

    @property
    def rows(self) -> int:
        return self.grid.shape[0]

    @property
    def cols(self) -> int:
        return self.grid.shape[1]

    def hidden_cells(self) -> list[Cell]:
        """
        Returns the locations of all unrevealed cells (cells whose count is HIDDEN).
        Flagging is purely for humans/GUI and agents do not flag cells.
        In harness-driven runs, observations never contain a cell with count -2 (FLAG).
        """

        rows, cols = np.nonzero(self.grid < 0)
        return list(zip(rows.tolist(), cols.tolist()))

    def is_revealed(self, cell: Cell) -> bool:
        return bool(self.grid[cell] >= 0)

@dataclass(frozen=True)
class Move:
    """
    An agent's decision, plus metadata the harness logs for analysis.
    """

    cell: Cell
    is_guess: bool = False # True if the agent had no certain to be safe cell to choose from
    risk: float | None = None # agent's estimated P(mine) for a guess

def neighbors(cell: Cell, rows: int, cols: int) -> Iterator[Cell]:
    row, col = cell
    for d_row in (-1, 0, 1):
        for d_col in (-1, 0, 1):
            if (d_row or d_col) and 0 <= row + d_row < rows and 0 <= col + d_col < cols:
                yield (row + d_row, col + d_col)

def render_text(obs: Observation) -> str:
    """
    ASCII view for debugging: '?' = hidden, 'F' = flag, ' ' = 0, and 1-8 digits otherwise.
    """
    
    symbol = {HIDDEN: "?", FLAG: "F", 0: " "}
    return "\n".join(
        " ".join(symbol.get(int(v), str(int(v))) for v in row) for row in obs.grid
    )
