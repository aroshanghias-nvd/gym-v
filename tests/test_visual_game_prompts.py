import pytest

import gym_v


def test_campsite_counts_survive_visual_only_feedback():
    env = gym_v.make("Logic/CampsitePuzzle-v0", disable_text_feedback=True, max_n_m=4)
    try:
        for seed in (300001, 300002, 300003):
            obs, info = env.reset(seed=seed)
            solution = info["agent_0"]["oracle_answer"].splitlines()
            rows = [row.count("1") for row in solution]
            cols = [col.count("1") for col in zip(*solution, strict=True)]
            assert f"per row (top to bottom): {rows}" in env.description
            assert f"per column (left to right): {cols}" in env.description
            prompt = obs["agent_0"].metadata["text_prompt"]
            assert "top to bottom) is: " + ", ".join(map(str, rows)) + "." in prompt
            assert "left to right) is: " + ", ".join(map(str, cols)) + "." in prompt
            assert obs["agent_0"].image is not None
            assert obs["agent_0"].text is None
            assert info["agent_0"]["oracle_answer"] not in env.description
    finally:
        env.close()


def test_wordsearch_coordinates():
    pytest.importorskip("textarena")
    from gym_v.envs.multi_turn.games.single_player.wordsearch import WordSearchEnv

    prompt = WordSearchEnv.__new__(WordSearchEnv).description
    assert "starting at zero" in prompt
    assert "[0 0 0 4]" in prompt
    assert "{" not in prompt


def test_found_word_is_highlighted(monkeypatch):
    pytest.importorskip("textarena")
    nltk = pytest.importorskip("nltk")
    try:
        nltk.data.find("corpora/words")
    except LookupError:
        pytest.skip("WordSearch requires the NLTK words corpus")
    monkeypatch.setattr(nltk, "download", lambda *a, **kw: True)
    env = gym_v.make("Games/WordSearch-v0")
    try:
        before, _ = env.reset(seed=300008)
        word, (r, c, direction) = next(iter(env.unwrapped._ta_env.placed_words.items()))
        delta = len(word) - 1
        dr, dc = (0, delta) if direction == "across" else (delta, 0)
        after, *_ = env.step({"agent_0": f"[{r} {c} {r+dr} {c+dc}]"})
        green = (144, 238, 144)

        def has_green(obs):
            image = obs["agent_0"].image
            return any(
                color == green
                for _, color in image.getcolors(image.width * image.height)
            )

        assert not has_green(before)
        assert has_green(after)
    finally:
        env.close()
