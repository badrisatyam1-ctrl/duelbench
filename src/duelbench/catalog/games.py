"""Games: contestants play each other, or a reference engine."""

from __future__ import annotations

from ..registry import task
from ..scorers import Function
from ..tasks.base import Task
from ..tasks.games import GAMES, opening_samples, solo_vs_engine


def _versus(game_name: str, openings: int, plies: int, seed: int) -> Task:
    game = GAMES[game_name]()
    return Task(name=game_name, dataset=lambda: opening_samples(game, int(openings), int(plies), int(seed)),
                kind="versus", game=game, generate={"max_tokens": 2048},
                description=f"{game.rules} Contestants play each other from {openings} random openings, each "
                            "opening twice with the sides swapped.",
                source="duelbench", license="MIT", tags=["game", "versus"],
                notes=["Score = wins + half the draws. An illegal move gets two retries, then the game is lost "
                       "(forfeits are counted).", "With more than two contestants, Bradley-Terry ratings "
                                                  "(Elo scale) rank them all."])


def _solo(game_name: str, openings: int, plies: int, seed: int, opponent: str, depth: int | None) -> Task:
    game = GAMES[game_name]()
    params = {"opponent": opponent}
    if depth is not None:
        params["depth"] = depth
    best = "a draw at best against perfect play" if game_name == "tictactoe" and opponent == "minimax" else "a win"
    return Task(name=f"{game_name}_vs_{opponent}", kind="generate", game=game,
                dataset=lambda: opening_samples(game, int(openings), int(plies), int(seed), solo=True),
                solver=solo_vs_engine, scorer=Function(lambda s, o: float(o.output or 0.0)),
                generate={"max_tokens": 2048}, params=params, oracle=lambda s: 1.0,
                description=f"{game.rules} The contestant plays both sides of {openings} random openings against "
                            f"the {opponent} engine; the best possible result is {best}.",
                source="duelbench", license="MIT", tags=["game", "solo"], metric_name="game score")


@task("tictactoe", tags=["game", "versus"], description="Tic-tac-toe, contestants against each other")
def tictactoe(openings: int = 20, plies: int = 2, seed: int = 0) -> Task:
    return _versus("tictactoe", openings, plies, seed)


@task("connect4", tags=["game", "versus"], description="Connect Four, contestants against each other")
def connect4(openings: int = 20, plies: int = 4, seed: int = 0) -> Task:
    return _versus("connect4", openings, plies, seed)


@task("tictactoe_solo", tags=["game", "solo"], description="Tic-tac-toe against a minimax (perfect) or random engine")
def tictactoe_solo(openings: int = 20, plies: int = 1, seed: int = 0, opponent: str = "minimax") -> Task:
    return _solo("tictactoe", openings, plies, seed, opponent, None)


@task("connect4_solo", tags=["game", "solo"], description="Connect Four against a depth-4 minimax or random engine")
def connect4_solo(openings: int = 20, plies: int = 2, seed: int = 0, opponent: str = "minimax",
                  depth: int = 4) -> Task:
    return _solo("connect4", openings, plies, seed, opponent, depth)
