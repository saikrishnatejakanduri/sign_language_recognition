import numpy as np

from sign_language.predictor import SignSession


def fake(x):
    return np.array([[0.9, 0.1]])


def run(frame, n=60):
    s = SignSession(fake, ["HELLO", "YES"])
    for _ in range(n):
        out = s.push(frame)
    return out


def test_word_added_once():
    assert run(np.ones(258))["sentence"] == "HELLO"


def test_no_hands_no_word():
    assert run(np.zeros(258))["sentence"] == ""
