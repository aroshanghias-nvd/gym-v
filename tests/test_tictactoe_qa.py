"""Verify the letter-to-answer mapping visible to TicTacToe QA players."""

import re
import string

import pytest

import gym_v
from gym_v.envs.single_turn.puzzles.tictactoe import (
    GAME_RULES,
    TicTacToe,
    TicTacToeQAEnv,
)


@pytest.mark.parametrize("question_type", [0, 1, 2])
def test_tictactoe_visible_choices_match_reward(question_type):
    env = gym_v.make(
        "Puzzles/TicTacToe-QA-v0",
        question_type=question_type,
        disable_text_feedback=True,
    )
    try:
        for seed in [300219, 300203, 300202, 300043, *range(32)]:
            obs, info = env.reset(seed=seed)
            meta = obs["agent_0"].metadata
            assert meta["text_prompt"] == env.description
            assert env.description.count(GAME_RULES) == 1
            assert env.description.count("**Options:**") == 1
            options = re.findall(r"^([A-Z])\. (.+)$", env.description, re.MULTILINE)
            count = 3 if question_type == 0 else 8
            assert [k for k, _ in options] == list(string.ascii_uppercase[:count])
            assert [v for _, v in options] == meta["options"]
            assert len(set(meta["options"])) == count

            game = env.unwrapped._game.copy()
            if question_type != 0:
                assert not game.check_winner()
            if question_type in (0, 2):
                pos = re.search(r"position \((\d), (\d)\)", meta["question"])
                row, col = map(int, pos.groups())
                if question_type == 2:
                    assert game.make_move(row, col)
            if question_type == 0:
                expected = {1: "red", -1: "blue", 0: "white"}[game.board[row][col]]
            else:
                assert "None" in meta["options"]
                if game.check_winner():
                    expected = "None"
                else:
                    move, _ = game.find_best_move(game.current_player)
                    expected = str(move)
            assert dict(options)[info["agent_0"]["oracle_answer"]] == expected

            for label, value in options:
                env.reset(seed=seed)
                _, rewards, done, _, _ = env.step({"agent_0": label})
                assert done["agent_0"]
                assert rewards["agent_0"] == float(value == expected)
    finally:
        env.close()


def test_none_can_be_correct_in_every_slot():
    env = TicTacToeQAEnv()
    env.reset(seed=300180)
    seen = set()
    for _ in range(128):
        options, label = env._move_options(None)
        assert options.count("None") == 1
        assert options[ord(label) - ord("A")] == "None"
        seen.add(label)
    assert seen == set("ABCDEFGH")


def test_color_question_keeps_completed_board():
    env = TicTacToeQAEnv(question_type=0)
    try:
        obs, info = env.reset(seed=300000)
        assert env._game.board[0][2] == -1
        assert "(0, 2)" in obs["agent_0"].metadata["question"]
        assert info["agent_0"]["oracle_answer"] == "B"
    finally:
        env.close()


def test_move_rules_have_independent_expected_answers():
    game = TicTacToe()
    # Two winning squares for O. Take the row-major first even if X threatens.
    game.board = [[1, 1, 0], [1, -1, -1], [0, -1, 0]]
    assert game.find_best_move(1)[0] == (0, 2)
    # O cannot cover both of X's immediate winning squares.
    game.board = [[-1, -1, 0], [-1, 1, 1], [0, 1, 0]]
    assert game.find_best_move(1)[0] is None
