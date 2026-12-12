# Copied from tests/test_rule_memory.py @ work-2026-12-11 fefd1ee (old repo fatehakhribalgebra-source/ask-system2-hjepa).
"""Run sheet T5b unit tests for ask/system2/rule_memory.py (no env, no expert)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ask.system2.rule_memory import (CORRECT, PRED, RULES, WRONG, RuleMemory, p_feedback,  # noqa: E402
                                 true_rule_index)


def truth(known_all, ball):
    c, f = RULES[true_rule_index()]
    return CORRECT if ball == f[known_all[c]] else WRONG


def test_rule_space():
    assert len(RULES) == 81 and PRED.shape == (81, 27)
    c, f = RULES[true_rule_index()]
    assert c == 1 and f == (0, 1, 2)


def test_feedback_likelihood_is_normalised_and_marginalises():
    for known in ({}, {1: 2}, {0: 0, 1: 1, 2: 2}):
        p = p_feedback(known, 0)
        assert np.allclose(p.sum(1), 1.0)
    # with nothing known, a rule names ball 0 in some colour combos: p(correct) is between the extremes
    p = p_feedback({}, 0)[:, CORRECT]
    assert p.min() > 0.02 and p.max() < 0.95


def test_true_rule_wins_and_commits_with_full_information():
    rng = np.random.default_rng(0)
    mem = RuleMemory()
    commit_at = None
    for t in range(200):
        cols = {b: int(rng.integers(3)) for b in range(3)}
        ball = int(rng.integers(3))
        if mem.add(cols, ball, truth(cols, ball)) is not None and commit_at is None:
            commit_at = t
    assert mem.committed == true_rule_index()
    assert commit_at is not None


def test_blind_wrong_choice_hits_rules_that_always_name_that_ball():
    mem = RuleMemory()
    mem.add({}, 0, WRONG)            # nothing seen, left ball chosen, wrong
    share_left = (PRED == 0).mean(1)                     # how often each rule names the left ball
    always = np.flatnonzero(share_left == 1.0)
    never = np.flatnonzero(share_left == 0.0)
    assert len(always) and len(never)
    assert mem.logp[always].max() < mem.logp.min() + 1e-9          # "always left" rules lose the most
    assert np.allclose(mem.logp[never], mem.logp.max())             # "never left" rules gain the most


def test_eig_is_nonnegative_and_vanishes_after_commit_level_certainty():
    mem = RuleMemory()
    for b in range(3):
        assert mem.eig_choice({0: 0, 1: 1, 2: 2}, b) >= -1e-12
    mem.logp[:] = -1e6
    mem.logp[true_rule_index()] = 0.0
    assert mem.eig_choice({0: 0, 1: 1, 2: 2}, 0) < 1e-6


def test_looking_beats_choosing_blind_at_the_start():
    mem = RuleMemory()
    kind, _ = mem.next_action({})
    assert kind == "look"


def test_after_commit_looks_at_context_then_chooses_the_rule_ball():
    mem = RuleMemory()
    mem.committed = true_rule_index()
    assert mem.next_action({}) == ("look", 1)
    assert mem.next_action({1: 2}) == ("choose", 2)       # centre blue -> right
    assert mem.next_action({1: 0, 0: 1}) == ("choose", 0)  # centre red -> left
