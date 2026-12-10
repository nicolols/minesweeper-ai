"""
Analyze failures: python -m minesweeper_ai.viewer
Can change the agent to diagnose other agents
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Slider

from .core import BEGINNER, HIDDEN
from .harness import run_game
from .agents.random_agent import RandomAgent
from .agents.rules_agent import RulesAgent
from .agents.local_prob_agent import LocalProbAgent
from .agents.csp_agent import CSPAgent

def draw(ax, frame, mines = None):
    grid = frame["grid"]
    shade = np.where(grid == HIDDEN, 0.6, 1.0) # hidden = gray, revealed = white
    ax.imshow(shade, cmap = "gray", vmin = 0, vmax = 1)

    for (r, c), v in np.ndenumerate(grid):
        if v > 0:
            ax.text(c, r, str(v), ha = "center", va = "center")

    # highlight move
    move = frame["move"]
    r, c = move.cell
    color = "red" if frame["died"] else ("yellow" if frame["move"].is_guess else "green")
    ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, fill = False, ec = color, lw = 3))

    # show true mines. Only for post-game display.
    if mines is not None:
        for mr, mc in np.argwhere(mines):
            ax.text(mc, mr, "*", ha = "center", va = "center", color = "red")
    risk = "" if move.risk is None else f", est. risk {move.risk:.2f}"
    kind = "guess" if move.is_guess else "certain"
    ax.set_title(f"{kind}{risk}" + (" -> DEAD" if frame["died"] else ""))
    rows, cols = grid.shape
    ax.set_xticks(np.arange(-.5, cols, 1), minor=True)
    ax.set_yticks(np.arange(-.5, rows, 1), minor=True)
    ax.grid(which="minor", color="black", linewidth=1)
    ax.tick_params(which="minor", length=0)

def show(history, mines):
    fig, ax = plt.subplots()
    fig.subplots_adjust(bottom = 0.15)
    last = len(history) - 1
    slider = Slider(fig.add_axes([0.2, 0.03, 0.6, 0.03]), "move", 0, last, valinit = last, valstep = 1)

    def update(i):
        i = int(i)
        ax.clear()
        draw(ax, history[i], mines if i == last else None)
        fig.canvas.draw_idle()

    slider.on_changed(update)
    update(last)
    plt.show()

if __name__ == "__main__":
    agent = CSPAgent()
    shown = 0
    for seed in range(1000):
        trace = {}
        rec = run_game(agent, BEGINNER, seed, trace = trace)
        if not rec.won:
            print(f"seed {seed}: lost ({rec.loss_kind})")
            show(trace["history"], trace["mines"])
            shown += 1
            if shown == 10:
                break