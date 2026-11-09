# Minesweeper AI (CS 4100 Final Project)
Building a Minesweeper Agent: From Random Play to Constraint-Based Probabilistic Reasoning

Agents:

0. Random baseline
1. Rule-based logic
2. Logic + local probability
3. Logic + exact CSP with global mine count

## Layout
```
minesweeper_ai/
  core.py        Interface contract: BoardConfig, Observation, Move, constants, neighbors(), render_text()
  engine.py      MinesweeperEnv (reset/step, mines placed after first click)
  harness.py     run_game / run_experiment, GameRecord, Wilson CI, CSV logging
  gui.py         Graphical user interface for Minesweeper
  cli.py         python -m minesweeper_ai.cli --agent random --board beginner --games 1000
  agents/
    base.py          Agent interface (reset, act -> Move)
    random_agent.py  Agent 0
    rules_agent.py   Agent 1
    local_prob_agent.py  Agent 2
    csp_agent.py     Agent 3
    __init__.py      REGISTRY used by the CLI
tests/           engine, harness, and agent tests
results/         CSV output (git ignored)
```

## Important Implementation Notes
- Agents import only `minesweeper_ai.core` (and numpy), never the engine. Never call `env.debug_mines()` from an agent.
- Clear all per-game state using `Agent.reset()`.
- Set `Move.is_guess=True` whenever no cell is certain to be safe; fill `Move.risk` if you have an estimate. This allows the harness to log guess counts, guess success, and calibration.
- Use the same seed and same first click to get the same board for every agent (paired comparison).
- Add each finished agent to `REGISTRY` in `agents/__init__.py`.

## Setup
```
pip install -e ".[dev]"
pytest
python -m minesweeper_ai.cli --agent random --games 1000
```
