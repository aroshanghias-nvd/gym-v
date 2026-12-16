"""Regression tests for delayed mine placement under interleaved resets."""

import random

import pytest

import gym_v

TextArenaMinesweeper = pytest.importorskip(
    "textarena.envs.Minesweeper.env"
).MinesweeperEnv


@pytest.mark.parametrize(
    ("seed", "action"), [(101, "[4 4]"), (300236, "[0 0]"), (33, "[7 2]")]
)
def test_board_matches_serial_textarena_without_changing_global_rng(seed, action):
    before = random.getstate()
    try:
        reference = TextArenaMinesweeper()
        reference.reset(num_players=1, seed=seed)
        reference.step(action)
        random.setstate(before)
        first, second = [gym_v.make("Games/Minesweeper-v0") for _ in range(2)]
        try:
            first.reset(seed=seed)
            second.reset(seed=202)
            second.step({"agent_0": "[3 4]"})
            first.step({"agent_0": action})
            assert first.unwrapped._ta_env.grid == reference.grid
            assert first.unwrapped._ta_env.revealed == reference.revealed
            assert random.getstate() == before
        finally:
            first.close()
            second.close()
    finally:
        random.setstate(before)


@pytest.mark.parametrize(
    ("rows", "cols", "mines"), [(3, 3, 1), (2, 4, 3), (4, 4, 8), (8, 8, -1)]
)
def test_impossible_safe_zone_rejected_before_play(rows, cols, mines):
    with pytest.raises(ValueError, match="safe zone"):
        gym_v.make("Games/Minesweeper-v0", rows=rows, cols=cols, num_mines=mines)


def test_unseeded_resets_continue_the_session_stream():
    env = gym_v.make("Games/Minesweeper-v0")

    def boards():
        result = []
        for seed in [123, None, None]:
            env.reset(seed=seed)
            env.step({"agent_0": "[4 4]"})
            result.append(tuple(map(tuple, env.unwrapped._ta_env.grid)))
        return result

    try:
        first = boards()
        assert len(set(first)) == 3
        assert boards() == first
    finally:
        env.close()
