"""
Evaluation Harness
Runs agents on seeded boards and logs one record per game.

Paired comparison: for a given (seed, first_click) the engine builds the identical
mine layout, so every agent plays the same boards. The harness makes the forced
first click itself (center by default) so agents don't affect the layout.
"""

from __future__ import annotations
import csv
import math
import time
from dataclasses import asdict, dataclass, field
from typing import Callable, Iterable, Sequence
import numpy as np
from .core import BoardConfig, Cell
from .engine import MinesweeperEnv
from .agents.base import Agent

@dataclass
class GameRecord:
    agent: str
    seed: int
    rows: int
    cols: int
    n_mines: int
    won: bool
    n_moves: int # number of reveals by the agent (excluding the forced first click)
    n_guesses: int # number of moves with is_guess=True (including a fatal one)
    n_guesses_survived: int
    loss_kind: str # "" (won) | "guess" | "unsound" (a non-guess move hit a mine, AKA a bug)
    cells_revealed: int # progress at game end
    time_s: float
    # (agent's estimated risk or None, hit_mine) per guess (for calibration analysis)
    guess_log: list[tuple[float | None, bool]] = field(default_factory=list, repr=False)

def default_first_click(config: BoardConfig) -> Cell:
    return (config.rows // 2, config.cols // 2)

def run_game(agent: Agent, config: BoardConfig, seed: int, first_click: Cell | None = None, trace: dict | None = None) -> GameRecord:
    env = MinesweeperEnv(config)
    obs, _ = env.reset(seed=seed)
    agent.reset(config, np.random.default_rng([seed, 1]))
    start = time.perf_counter()

    obs, _, terminated, _, info = env.step(first_click or default_first_click(config))
    n_moves = 0
    n_guesses = 0
    survived = 0
    guess_log: list[tuple[float | None, bool]] = []
    loss_kind = ""
    history = []

    while not terminated:
        move = agent.act(obs)
        prev_board = obs.grid
        obs, _, terminated, _, info = env.step(move.cell)
        n_moves += 1
        hit = info["status"] == "lost"
        history.append({"grid": prev_board, "move": move, "died": hit})
        if move.is_guess:
            n_guesses += 1
            survived += 0 if hit else 1
            guess_log.append((move.risk, hit))
        if hit:
            loss_kind = "guess" if move.is_guess else "unsound"
        if trace is not None:
            trace["history"] = history
            trace["mines"] = env.debug_mines()

    return GameRecord(
        agent=agent.name, seed=seed, rows=config.rows, cols=config.cols,
        n_mines=config.n_mines, won=env.status == "won", n_moves=n_moves,
        n_guesses=n_guesses, n_guesses_survived=survived, loss_kind=loss_kind,
        cells_revealed=env.n_revealed, time_s=time.perf_counter() - start, guess_log=guess_log,
    )

def run_experiment(agent_factory: Callable[[], Agent], config: BoardConfig,
                   seeds: Iterable[int], first_click: Cell | None = None,
                   progress_every: int = 0) -> list[GameRecord]:
    """
    Play one game per seed with a fresh agent instance.
    """
    
    agent = agent_factory()
    records = []
    for i, seed in enumerate(seeds, 1):
        records.append(run_game(agent, config, seed, first_click))
        if progress_every and i % progress_every == 0:
            print(f"  {agent.name}: {i} games")
    return records

def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """
    95% Wilson score interval for a win rate.
    """

    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    denominator = 1 + (z**2 / n)
    center = (p + z**2 / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denominator
    return (center - half, center + half)

def summarize(records: Sequence[GameRecord]) -> dict:
    n = len(records)
    wins = sum(r.won for r in records)
    low, high = wilson_interval(wins, n)
    guesses = sum(r.n_guesses for r in records)
    survived = sum(r.n_guesses_survived for r in records)
    return {
        "agent": records[0].agent if records else "",
        "games": n,
        "win_rate": wins / n if n else 0.0,
        "ci_95%": (low, high),
        "guesses_per_game": guesses / n if n else 0.0,
        "guess_success_rate": survived / guesses if guesses else float("nan"),
        "losses_on_guess": sum(r.loss_kind == "guess" for r in records),
        "unsound_losses": sum(r.loss_kind == "unsound" for r in records),
        "mean_time_s": sum(r.time_s for r in records) / n if n else 0.0,
    }

def write_csv(records: Sequence[GameRecord], path: str) -> None:
    """
    Writes a csv with one row per game.
    guess_log is excluded. Use write_guess_csv instead.
    """

    if not records:
        return
    rows = [{k: v for k, v in asdict(r).items() if k != "guess_log"} for r in records]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def write_guess_csv(records: Sequence[GameRecord], path: str) -> None:
    """
    Writes a csv with one row per guess: agent, seed, estimated risk, whether it hit a mine.
    """

    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["agent", "seed", "risk", "hit_mine"])
        for r in records:
            for risk, hit in r.guess_log:
                w.writerow([r.agent, r.seed, "" if risk is None else risk, int(hit)])