"""Turn-based games: two contestants play each other (kind="versus"), or one plays a
reference engine (an ordinary task scored 1 / 0.5 / 0).

Fairness: every opening is played twice with the sides swapped, and openings are
random positions (a few random moves, fixed by the seed) so that deterministic
players do not replay the same game. An illegal move gets two more attempts with
the reason; a third failure forfeits the game (counted separately).
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import Any

from ..types import GenerateRequest, Message, Outcome, Sample
from ..util import strip_thinking


class Game:
    name = "game"
    rules = ""

    def initial(self) -> Any: ...
    def player(self, state: Any) -> int: ...
    def legal(self, state: Any) -> list[str]: ...
    def play(self, state: Any, move: str) -> Any: ...
    def result(self, state: Any) -> float | None: ...  # score of player 0 when over, else None
    def render(self, state: Any) -> str: ...

    def parse(self, text: str, state: Any) -> str | None:
        legal = self.legal(state)
        found = re.findall(r"(?i)(?:move|answer|play)\s*[:=]?\s*\**\s*([A-Za-z]?\d+)", text)
        found += re.findall(r"\b(\d+)\b", text)
        for cand in reversed(found):
            if cand.upper() in legal or cand in legal:
                return cand.upper() if cand.upper() in legal else cand
        return None

    def random_opening(self, rng: random.Random, plies: int) -> Any:
        for _ in range(100):
            s = self.initial()
            for _ in range(plies):
                if self.result(s) is not None:
                    break
                s = self.play(s, rng.choice(self.legal(s)))
            if self.result(s) is None:
                return s
        return self.initial()


@dataclass(frozen=True)
class Board:
    cells: tuple
    turn: int


class TicTacToe(Game):
    name = "tictactoe"
    rules = ("Tic-tac-toe on a 3x3 grid. Cells are numbered 1 to 9, left to right, top to bottom. Players "
             "alternate placing their mark; three in a row (row, column or diagonal) wins. A full grid is a draw.")
    LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]

    def initial(self):
        return Board(tuple([None] * 9), 0)

    def player(self, s):
        return s.turn

    def legal(self, s):
        return [str(i + 1) for i, c in enumerate(s.cells) if c is None] if self.result(s) is None else []

    def play(self, s, move):
        i = int(move) - 1
        cells = list(s.cells)
        cells[i] = s.turn
        return Board(tuple(cells), 1 - s.turn)

    def result(self, s):
        for a, b, c in self.LINES:
            if s.cells[a] is not None and s.cells[a] == s.cells[b] == s.cells[c]:
                return 1.0 if s.cells[a] == 0 else 0.0
        return 0.5 if all(c is not None for c in s.cells) else None

    def render(self, s):
        sym = {0: "X", 1: "O", None: "."}
        rows = [" ".join(sym[s.cells[r * 3 + c]] if s.cells[r * 3 + c] is not None else str(r * 3 + c + 1)
                         for c in range(3)) for r in range(3)]
        return "\n".join(rows)

    def mark(self, p: int) -> str:
        return "X" if p == 0 else "O"


class ConnectFour(Game):
    name = "connect4"
    rules = ("Connect Four on a 6-row, 7-column board. Columns are numbered 1 to 7. On your turn drop a disc in "
             "a column that is not full; it falls to the lowest empty cell. Four in a row (horizontal, vertical or "
             "diagonal) wins. A full board is a draw.")
    R, C = 6, 7

    def initial(self):
        return Board(tuple([None] * (self.R * self.C)), 0)

    def player(self, s):
        return s.turn

    def legal(self, s):
        if self.result(s) is not None:
            return []
        return [str(c + 1) for c in range(self.C) if s.cells[c] is None]

    def play(self, s, move):
        c = int(move) - 1
        cells = list(s.cells)
        for r in range(self.R - 1, -1, -1):
            if cells[r * self.C + c] is None:
                cells[r * self.C + c] = s.turn
                break
        return Board(tuple(cells), 1 - s.turn)

    def result(self, s):
        g = s.cells
        for r in range(self.R):
            for c in range(self.C):
                p = g[r * self.C + c]
                if p is None:
                    continue
                for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                    ok = True
                    for k in range(1, 4):
                        rr, cc = r + dr * k, c + dc * k
                        if not (0 <= rr < self.R and 0 <= cc < self.C) or g[rr * self.C + cc] != p:
                            ok = False
                            break
                    if ok:
                        return 1.0 if p == 0 else 0.0
        return 0.5 if all(x is not None for x in g) else None

    def render(self, s):
        sym = {0: "X", 1: "O", None: "."}
        rows = [" ".join(sym[s.cells[r * self.C + c]] for c in range(self.C)) for r in range(self.R)]
        return "\n".join(rows + [" ".join(str(c + 1) for c in range(self.C))])

    def mark(self, p: int) -> str:
        return "X" if p == 0 else "O"


GAMES = {"tictactoe": TicTacToe, "connect4": ConnectFour}


# --------------------------------------------------------------------- reference engines


def minimax_move(game: Game, s, depth: int = 9, rng: random.Random | None = None) -> str:
    """Perfect play for tic-tac-toe (depth 9); a shallow search with a heuristic otherwise."""
    me = game.player(s)

    def value(state, d, alpha, beta) -> float:
        r = game.result(state)
        if r is not None:
            return r if me == 0 else 1 - r
        if d == 0:
            return 0.5
        moves = game.legal(state)
        if game.player(state) == me:
            best = -1.0
            for m in moves:
                best = max(best, value(game.play(state, m), d - 1, alpha, beta))
                alpha = max(alpha, best)
                if alpha >= beta:
                    break
            return best
        best = 2.0
        for m in moves:
            best = min(best, value(game.play(state, m), d - 1, alpha, beta))
            beta = min(beta, best)
            if alpha >= beta:
                break
        return best

    moves = game.legal(s)
    scored = [(value(game.play(s, m), depth - 1, -1.0, 2.0), m) for m in moves]
    top = max(v for v, _ in scored)
    best = [m for v, m in scored if v == top]
    return (rng or random.Random(0)).choice(best)


# --------------------------------------------------------------------- model players


def move_prompt(game: Game, s, mark: str, history: list[str], error: str | None) -> str:
    legal = ", ".join(game.legal(s))
    text = (f"{game.rules}\n\nYou play {mark}. Current position:\n{game.render(s)}\n\n"
            f"Moves so far: {' '.join(history) or 'none'}.\nLegal moves: {legal}.\n")
    if error:
        text += f"\nYour previous answer was not accepted: {error}\n"
    text += "\nThink if you need to, then give your move on the last line as: MOVE: <number>"
    return text


async def model_move(game: Game, s, model, ctx, history: list[str], max_tokens: int, tries: int = 3) -> dict:
    if getattr(model, "is_baseline", False):  # oracle plays the engine's best move, random a random legal one
        rng = random.Random(f"{model.backend}|{'-'.join(history)}|{ctx.epoch}")
        if model.backend == "oracle":
            mv = minimax_move(game, s, 9 if game.name == "tictactoe" else 4, rng)
        else:
            mv = rng.choice(game.legal(s))
        return {"move": mv, "invalid": 0, "calls": 0, "latency_s": 0.0}
    mark = game.mark(game.player(s))
    error = None
    usage_calls = 0
    for attempt in range(tries):
        req = GenerateRequest([Message("user", move_prompt(game, s, mark, history, error))], max_tokens=max_tokens,
                              temperature=0.0 if attempt == 0 else 0.7, seed=attempt)
        res = await ctx.generate(model, req)
        usage_calls += 1
        mv = game.parse(strip_thinking(res.text), s)
        if mv is not None:
            return {"move": mv, "invalid": attempt, "calls": usage_calls, "latency_s": res.latency_s or 0.0}
        error = f"no legal move found in your answer (legal moves: {', '.join(game.legal(s))})"
    return {"move": None, "invalid": tries, "calls": usage_calls, "latency_s": 0.0}


async def play_match(task, sample: Sample, a, b, a_first: bool) -> dict:
    """Play one game between contestants a and b (each a (model, ctx) pair) from the sample's opening."""
    game: Game = task.game
    state = sample.input
    players = [a, b] if a_first else [b, a]  # players[0] moves first from the opening position
    side_of_a = 0 if a_first else 1
    history: list[str] = list(sample.metadata.get("opening_moves", []))
    invalid = {0: 0, 1: 0}
    forfeit = None
    moves = 0
    first = game.player(state)
    while game.result(state) is None:
        p = game.player(state)
        idx = (p - first) % 2  # whose turn among players[0]/players[1]
        model, ctx = players[idx]
        r = await model_move(game, state, model, ctx, history, int(task.generate.get("max_tokens", 1024)))
        who = 0 if (idx == side_of_a) else 1  # 0 = a, 1 = b
        invalid[who] += r["invalid"] if r["move"] is not None else r["invalid"]
        if r["move"] is None:
            forfeit = "a" if who == 0 else "b"
            break
        state = game.play(state, r["move"])
        history.append(r["move"])
        moves += 1
    if forfeit:
        score_a = 0.0 if forfeit == "a" else 1.0
    else:
        res0 = game.result(state)  # score of the player who moved first in the original game (side 0)
        score_first = res0 if first == 0 else 1 - res0
        score_a = score_first if a_first else 1 - score_first
    return {"score_a": score_a, "moves": moves, "invalid_a": invalid[0], "invalid_b": invalid[1],
            "forfeit": forfeit, "history": " ".join(history), "final": game.render(state)}


async def solo_vs_engine(task, sample: Sample, model, ctx) -> Outcome:
    """One contestant against the reference engine; plays both sides of the opening."""
    game: Game = task.game
    engine = task.params.get("opponent", "minimax")
    depth = int(task.params.get("depth", 9 if game.name == "tictactoe" else 4))
    rng = random.Random(f"{sample.id}|{ctx.epoch}")
    model_side = int(sample.metadata.get("model_side", 0))
    state = sample.input
    history: list[str] = list(sample.metadata.get("opening_moves", []))
    out = Outcome()
    invalid = 0
    while game.result(state) is None:
        if game.player(state) == model_side:
            r = await model_move(game, state, model, ctx, history, int(task.generate.get("max_tokens", 1024)))
            out.calls += r["calls"]
            out.latency_s += r["latency_s"] or 0.0
            invalid += r["invalid"]
            if r["move"] is None:
                out.extra.update(forfeit=True, invalid_moves=invalid)
                out.output, out.text = 0.0, f"forfeit after illegal moves\n{game.render(state)}"
                return out
            mv = r["move"]
        else:
            mv = rng.choice(game.legal(state)) if engine == "random" else minimax_move(game, state, depth, rng)
        state = game.play(state, mv)
        history.append(mv)
    res = game.result(state)
    score = res if model_side == 0 else 1 - res
    out.output = score
    out.text = f"{'win' if score == 1 else 'draw' if score == 0.5 else 'loss'} · moves {' '.join(history)}\n" \
               f"{game.render(state)}"
    out.extra.update(invalid_moves=invalid, forfeit=False)
    return out


def opening_samples(game: Game, n: int, plies: int, seed: int, solo: bool = False) -> list[Sample]:
    rng = random.Random(f"{game.name}|{seed}")
    out = []
    for i in range(n):
        for _ in range(50):
            s = game.initial()
            moves = []
            for _ in range(plies):
                mv = rng.choice(game.legal(s))
                s = game.play(s, mv)
                moves.append(mv)
                if game.result(s) is not None:
                    break
            if game.result(s) is None:
                break
        if solo:
            for side in (0, 1):
                out.append(Sample(id=f"{i:03d}-{'X' if side == 0 else 'O'}", input=s, group=f"{i:03d}",
                                  metadata={"opening_moves": moves, "model_side": side}))
        else:
            out.append(Sample(id=f"{i:03d}", input=s, metadata={"opening_moves": moves}))
    return out
