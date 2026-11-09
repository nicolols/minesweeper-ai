"""
Run an experiment:  python -m minesweeper_ai.cli --agent random --board beginner --games 1000
"""

from __future__ import annotations
import argparse
import os
from .agents import REGISTRY
from .core import PRESETS
from .harness import run_experiment, summarize, write_csv, write_guess_csv

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--agent", choices=sorted(REGISTRY), default="random")
    p.add_argument("--board", choices=sorted(PRESETS), default="beginner")
    p.add_argument("--games", type=int, default=1000)
    p.add_argument("--seed-start", type=int, default=0,
                   help="seeds are from seed_start to seed_start+games-1")
    p.add_argument("--out-dir", default="results")
    args = p.parse_args()

    config = PRESETS[args.board]
    seeds = range(args.seed_start, args.seed_start + args.games)
    records = run_experiment(REGISTRY[args.agent], config, seeds, progress_every=max(1, args.games // 10))

    s = summarize(records)
    low, high = s["ci_95%"]
    print(f"{s['agent']} on {args.board}: win rate {s['win_rate']:.3%} "
          f"(95% CI {low:.3%}-{high:.3%}), {s['guesses_per_game']:.2f} guesses/game, "
          f"{s['mean_time_s'] * 1000:.2f} ms/game")

    os.makedirs(args.out_dir, exist_ok=True)
    stem = os.path.join(args.out_dir, f"{args.agent}_{args.board}_{args.games}_{args.seed_start}")
    write_csv(records, stem + ".csv")
    write_guess_csv(records, stem + "_guesses.csv")
    print(f"wrote {stem}.csv and {stem}_guesses.csv")

if __name__ == "__main__":
    main()
