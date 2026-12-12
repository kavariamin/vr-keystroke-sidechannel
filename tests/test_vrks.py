import numpy as np
import pytest

from vrks import defenses as D
from vrks.attack import KeystrokeInference, segment
from vrks.sim import KEYS, User, key_layout, simulate
from vrks.words import WORDS


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    def sessions(n_users, n):
        out = []
        for _ in range(n_users):
            u = User.random(rng)
            out += [simulate(" ".join(rng.choice(WORDS, 5)), u, rng) for _ in range(n)]
        return out
    return sessions(12, 5), sessions(4, 3)


def test_layout_has_every_key_and_is_staggered():
    lay = key_layout()
    assert set(lay) == set(KEYS)
    assert lay["a"][0] > lay["q"][0] and lay["z"][0] > lay["a"][0]


def test_simulation_shapes_and_press_times():
    s = simulate("hello world", User.random(np.random.default_rng(1)), np.random.default_rng(2))
    assert s.pose.shape == (len(s.t), 2)
    assert len(s.press_times) == len("hello world")
    assert np.all(np.diff(s.press_times) > 0)


def test_segmentation_finds_most_keystrokes():
    rng = np.random.default_rng(3)
    s = simulate("the quick brown fox", User.random(rng), rng)
    assert 0.6 * len(s.text) <= len(segment(s)) <= 1.4 * len(s.text)


def test_attack_beats_chance_by_a_wide_margin(data):
    train, test = data
    r = KeystrokeInference().fit(train).evaluate(test)
    assert r["top1"] > 10 * r["chance"]


def test_noise_defense_reduces_word_recovery(data):
    train, test = data
    noise = D.gaussian_noise(1.0)
    def words(defense):
        m = KeystrokeInference().fit([defense(s) for s in train])
        hits = sum(g == t for s in test for g, t in zip(m.recover_words(defense(s), WORDS), s.text.split()))
        return hits / sum(len(s.text.split()) for s in test)
    assert words(noise) < words(lambda s: s)


def test_defenses_preserve_shape():
    s = simulate("abc", User.random(np.random.default_rng(4)), np.random.default_rng(5))
    for d in [D.gaussian_noise(1), D.quantize(1), D.downsample(10), D.compose(D.downsample(10), D.quantize(1))]:
        assert d(s).pose.shape == s.pose.shape
