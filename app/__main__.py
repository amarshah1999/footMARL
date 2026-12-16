"""Demo: `python -m app [--rounds N] [--agent static|anneal]`.

Plays an attacker against a defender on the demo corner frame and prints the
objective after every move.
"""

from __future__ import annotations

import argparse

from app import configure_logging
from app.convert import FrameJSON, to_row
from app.skillcorner import DEMO_CORNER_FRAME_ID, DEMO_MATCH_ID, load_matches
from footmarl import AnnealingAgent, Runner, StaticAgent
from footmarl.core import Role, opponent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--agent", choices=["static", "anneal"], default="anneal")
    parser.add_argument("--iterations", type=int, default=200, help="annealing proposals per move")
    args = parser.parse_args()
    configure_logging()

    extracted = load_matches()[DEMO_MATCH_ID].extract(DEMO_CORNER_FRAME_ID)
    attacking = extracted["attackingSide"]
    start, pitch = to_row(FrameJSON.model_validate({**extracted["frame"], "attacking": attacking}))
    if args.agent == "anneal":
        attacker = AnnealingAgent(Role.ATTACK, iterations=args.iterations, verbose=False)
        defender = AnnealingAgent(Role.DEFEND, iterations=args.iterations, verbose=False)
    else:
        attacker, defender = StaticAgent(), StaticAgent()

    sides = {Role.ATTACK: attacking, Role.DEFEND: opponent(attacking)}
    turns = Runner(attacker, defender, pitch).run(start, max_rounds=args.rounds)
    for index, turn in enumerate(turns):
        mover = f"{turn.mover} ({sides[turn.mover]})" if turn.mover else "start"
        print(f"step {index:2d}  {mover:<14}  objective {turn.objective:+.4f}")
    if len(turns) < 1 + 2 * args.rounds:
        print("stopped early: the objective stopped moving")


if __name__ == "__main__":
    main()
