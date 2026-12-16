"""Crosswords must supply clues even with visual-only step feedback."""

import re

import pytest

import gym_v

pytest.importorskip("textarena")


@pytest.mark.parametrize("disable_feedback", [True, False])
def test_crosswords_reset_clues_and_submission(disable_feedback):
    env = gym_v.make("Games/Crosswords-v0", disable_text_feedback=disable_feedback)
    try:
        for seed in [300004, 300005]:
            obs, _ = env.reset(seed=seed)
            state = env.unwrapped._ta_env.state.game_state
            assert obs["agent_0"].image is not None
            text = obs["agent_0"].text
            assert text and "Current Board" not in text and "C00" not in text
            header, *lines = text.splitlines()
            assert "Clues" in header
            assert len(lines) == len(state["placed_words"])
            for word, (r, c, direction) in state["placed_words"].items():
                line = next(
                    s for s in lines if s.startswith(f"({r}, {c}) {direction} ")
                )
                assert f"({len(word)} letters)" in line
                assert not re.search(rf"\b{re.escape(word)}\b", line, re.I)

            guesses = [
                f"[{r} {c} {letter}]"
                for r, row in enumerate(state["solution"])
                for c, letter in enumerate(row)
                if letter != "."
            ]
            step_obs, _, done, _, _ = env.step({"agent_0": guesses[0]})
            assert not done["__all__"]
            feedback = step_obs["agent_0"].text
            assert "Clues" not in (feedback or "")
            if disable_feedback:
                assert feedback is None
            _, reward, done, _, _ = env.step({"agent_0": " ".join(guesses[1:])})
            assert reward["agent_0"] == 1 and done["__all__"]
    finally:
        env.close()


def test_clues_match_placed_words_and_hide_answers():
    from gym_v.envs.multi_turn.games.single_player.crosswords import CrosswordsEnv

    state = {
        "clues": {
            "unused": "Not placed",
            "sudden": "A SUDDEN change. (8 letters)",
            "bee": "Garden pollinator.",
        },
        "placed_words": {"bee": (1, 0, "down"), "sudden": (3, 0, "across")},
    }
    assert CrosswordsEnv._format_clues(state).splitlines()[1:] == [
        "(1, 0) down (3 letters) — Garden pollinator.",
        "(3, 0) across (6 letters) — A ___ change.",
    ]
