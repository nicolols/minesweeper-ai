"""
Headless Minesweeper Engine
    obs, info = env.reset(seed=123)
    obs, reward, terminated, truncated, info = env.step((row, col))

Design Notes
- The environment follows a Gymnasium style API with reset() and step().
  This makes it easy to experiment with RL in the future as an extension.
  Swapping simulators will also be easy with this design, as many already use this API.
  Also, this is a clean interface design.
- Mines are placed AFTER the first reveal, uniformly among allowed cells.
- Same seed and same first click result in identical mine layouts. The harness fixes the first
  click so every agent faces identical boards (paired comparison).
- The mine layout is private. Only tests, the harness soundness check, and the GUI
  should call `debug_mines()`. Agents never should know the actual positions of mines.
"""

from __future__ import annotations
import numpy as np
from .core import FLAG, HIDDEN, BoardConfig, Cell, Observation, neighbors

class InvalidActionError(ValueError):
    """
    Raised for out-of-bounds, already-revealed, flagged, or post-game actions.
    """

_OFFSETS = [(d_row, d_col) for d_row in (-1, 0, 1) for d_col in (-1, 0, 1) if (d_row, d_col) != (0, 0)]

class MinesweeperEnv:
    def __init__(self, config: BoardConfig):
        self.config = config
        self._rng = np.random.default_rng()
        self._mines: np.ndarray | None = None
        self._neighbor_counts: np.ndarray | None = None
        self._revealed = np.zeros((config.rows, config.cols), dtype=bool)
        self._flags = np.zeros((config.rows, config.cols), dtype=bool)
        self.status = "playing"  # either "playing" | "won" | "lost"

    def reset(self, seed: int | None = None) -> tuple[Observation, dict]:
        """
        Resets the game and returns (observation, any additional information in a dictionary).
        """

        self._rng = np.random.default_rng(seed)
        self._mines = None
        self._neighbor_counts = None
        self._revealed[:] = False
        self._flags[:] = False
        self.status = "playing"
        return self._observe(), {"seed": seed}

    def step(self, action: Cell) -> tuple[Observation, float, bool, bool, dict]:
        """
        Performs the action and returns (observation, reward, terminated, truncated, info).
        Reward: +1 for a win, -1 for a loss, 0 otherwise
        """

        row, col = action
        config = self.config

        if self.status != "playing":
            raise InvalidActionError("Game is over")
        if not (0 <= row < config.rows and 0 <= col < config.cols):
            raise InvalidActionError(f"Cell {action} out of bounds")
        if self._revealed[row, col]:
            raise InvalidActionError(f"Cell {action} already revealed")
        if self._flags[row, col]:
            raise InvalidActionError(f"Cell {action} is flagged")

        # Check if first click
        if self._mines is None:
            self._place_mines(first_click=(row, col))
        assert self._mines is not None

        if self._mines[row, col]:
            self.status = "lost"
            return self._observe(), -1.0, True, False, {"status": "lost"}

        self._flood_reveal((row, col))
        if self.n_revealed == config.n_safe_cells:
            self.status = "won"
        terminated = self.status != "playing"
        reward = 1.0 if self.status == "won" else 0.0
        return self._observe(), reward, terminated, False, {"status": self.status}

    def toggle_flag(self, cell: Cell) -> Observation:
        row, col = cell
        if self.status == "playing" and not self._revealed[row, col]:
            self._flags[row, col] = ~self._flags[row, col]
        return self._observe()

    @property
    def n_revealed(self) -> int:
        return int(self._revealed.sum())

    def debug_mines(self) -> np.ndarray:
        """
        Returns a copy of the actual mine layout (bool array).
        Agents should NOT use this.
        """

        if self._mines is None:
            raise RuntimeError("Mines are not placed until the first reveal")
        return self._mines.copy()

    def _observe(self) -> Observation:
        config = self.config
        grid = np.full((config.rows, config.cols), HIDDEN, dtype=np.int8)
        grid[self._flags] = FLAG
        if self._neighbor_counts is not None:
            grid[self._revealed] = self._neighbor_counts[self._revealed]
        grid.flags.writeable = False
        return Observation(grid=grid, n_mines=config.n_mines)

    def _place_mines(self, first_click: Cell) -> None:
        config = self.config
        allowed_to_be_mines = np.ones((config.rows, config.cols), dtype=bool)
        allowed_to_be_mines[first_click] = False
        if config.safe_first_neighbors:
            for n in neighbors(first_click, config.rows, config.cols):
                allowed_to_be_mines[n] = False

        flat = np.flatnonzero(allowed_to_be_mines)
        chosen_mine_locations = self._rng.choice(flat, size=config.n_mines, replace=False)
        mines = np.zeros(config.rows * config.cols, dtype=bool)
        mines[chosen_mine_locations] = True
        self._mines = mines.reshape(config.rows, config.cols)

        # Pad edges with 0 (False) to indicate no mines so counting neighbors with mines
        # does not have to deal with out of bounds errors
        padded = np.pad(self._mines.astype(np.int8), 1)
        # Capture 8 windows (for each neighbor offset) of the mines array, 
        # so (r_w, c_w) = 1 in the window if the offset neighbor (r+dr, c+dc) 
        # of a cell (r, c) in neighbor_counts is a mine
        self._neighbor_counts = sum(
            padded[1 + d_row: 1 + d_row + config.rows, 1 + d_col: 1 + d_col + config.cols]
            for d_row, d_col in _OFFSETS
        ).astype(np.int8)

    def _flood_reveal(self, starting_cell: Cell) -> None:
        """
        Reveal starting_cell. If it is a 0, cascade through connected zeros and their borders.
        """

        assert self._neighbor_counts is not None and self._mines is not None
        config = self.config
        stack = [starting_cell]
        
        while stack:
            cell = stack.pop()
            if self._revealed[cell]:
                continue
            self._revealed[cell] = True
            self._flags[cell] = False
            if self._neighbor_counts[cell] == 0:
                for neighbor in neighbors(cell, config.rows, config.cols):
                    if not self._revealed[neighbor] and not self._mines[neighbor]:
                        stack.append(neighbor)
