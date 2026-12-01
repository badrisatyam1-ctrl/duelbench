import random

from duelbench.tasks.games import ConnectFour, TicTacToe, minimax_move, opening_samples


def test_tictactoe_rules():
    g = TicTacToe()
    s = g.initial()
    for mv in ["1", "4", "2", "5", "3"]:
        s = g.play(s, mv)
    assert g.result(s) == 1.0 and g.legal(s) == []


def test_minimax_never_loses_to_random():
    g = TicTacToe()
    rng = random.Random(0)
    for game in range(30):
        s, me = g.initial(), game % 2
        while g.result(s) is None:
            mv = minimax_move(g, s, 9, rng) if g.player(s) == me else rng.choice(g.legal(s))
            s = g.play(s, mv)
        score_me = g.result(s) if me == 0 else 1 - g.result(s)
        assert score_me >= 0.5


def test_connect4_vertical_win_and_full_column():
    g = ConnectFour()
    s = g.initial()
    for mv in ["1", "2", "1", "2", "1", "2", "1"]:
        s = g.play(s, mv)
    assert g.result(s) == 1.0
    s = g.initial()
    for _ in range(6):
        s = g.play(s, "3")
    assert "3" not in g.legal(s)


def test_openings_are_reproducible_and_unfinished():
    a = opening_samples(TicTacToe(), 10, 2, seed=1)
    b = opening_samples(TicTacToe(), 10, 2, seed=1)
    assert [x.metadata["opening_moves"] for x in a] == [x.metadata["opening_moves"] for x in b]
    assert all(TicTacToe().result(x.input) is None for x in a)
