# Copied from tests/test_event_memory.py @ work-2026-12-11 fefd1ee (old repo fatehakhribalgebra-source/ask-system2-hjepa).
"""Run sheet T5 unit tests for ask/system2/event_memory.py."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ask.system2.event_memory import (Debounce, EventMemory, Record, TrialBuilder, gaussian_kernel,  # noqa: E402
                                  hard_kernel)

RED, AMBER = np.array([1, 0]), np.array([0, 1])
L, R, J, S = (np.array(v, float) for v in ([0, 12], [16, 12], [8, 12], [8, 0]))   # left, right, junction, start
is_cue = lambda w: isinstance(w, str) and w.startswith("cue")
is_food = lambda w: w == "food"


def rec(t, cue, seen, food=None):
    return Record(trial=t, cue=cue, seen=list(seen), food=food)


def test_hard_kernels_reproduce_hand_counts():
    mem = EventMemory(hard_kernel, hard_kernel)
    trials = [  # (cue, seen, food)
        (RED, [S, J, L], L), (RED, [S, J, R], None), (RED, [S, J, R, J, L], L), (AMBER, [S, J, L], None),
        (AMBER, [S, J, R], R), (RED, [S, J], None), (AMBER, [S, J, L, J, R], R),
    ]
    for t, (c, seen, food) in enumerate(trials):
        mem.add(rec(t, c, seen, food))
    # hand counts: m[c,p] = trials with cue c that reached p; n[c,p] = trials with cue c that ate at p
    expect = {("red", "L"): (2, 2), ("red", "R"): (0, 2), ("red", "J"): (0, 4), ("amber", "L"): (0, 2),
              ("amber", "R"): (2, 2), ("amber", "S"): (0, 3)}
    cues = {"red": RED, "amber": AMBER}
    places = {"L": L, "R": R, "J": J, "S": S}
    for (c, p), (n, m) in expect.items():
        assert mem.counts(cues[c], places[p]) == (n, m), (c, p)
        b = mem.belief(cues[c], places[p])
        assert (b.a, b.b) == (1 + n, 1 + m - n)


def test_two_identical_records_count_twice():
    mem = EventMemory()
    r = rec(0, RED, [S, J, L], L)
    mem.add(r)
    mem.add(rec(1, RED, [S, J, L], L))
    assert mem.counts(RED, L) == (2, 2)
    assert len(mem.records) == 2


def test_one_step_flicker_does_not_count():
    tb = TrialBuilder(is_cue=is_cue, is_food=is_food)
    # where flickers to R for one step; what flickers to cue_amber for one step
    seq = [(S, "cue_red"), (S, "cue_red"), (J, "walk"), (R, "cue_amber"), (J, "walk"), (J, "walk"), (L, "walk"),
           (L, "walk")]
    for w, x in seq:
        tb.update(w, x)
    r = tb.record(0)
    assert r.cue == "cue_red"
    assert not any(np.array_equal(s, R) for s in r.seen)
    assert [tuple(s) for s in r.seen] == [tuple(S), tuple(J), tuple(L)]


def test_eating_counted_once_per_trial_at_first_eating_where():
    tb = TrialBuilder(is_cue=is_cue, is_food=is_food)
    seq = [(S, "cue_red"), (S, "cue_red"), (J, "walk"), (J, "walk"), (L, "food"), (L, "food"), (L, "food"),
           (L, "walk"), (L, "food"), (L, "food")]       # eating twice in the record stream: still one food
    for w, x in seq:
        tb.update(w, x)
    r = tb.record(0)
    assert np.array_equal(r.food, L)
    mem = EventMemory()
    mem.add(r)
    assert mem.counts("cue_red", L) == (1, 1)


def test_debounce_returns_first_index():
    d = Debounce(2)
    assert d.update("a") is None
    assert d.update("a") == ("a", 0)
    assert d.update("a") is None          # committed once
    assert d.update("b") is None
    assert d.update("b") == ("b", 3)


def test_choice_learns_the_rule_and_ties_are_stable():
    mem = EventMemory()
    cands = [L, R]
    # empty memory: a tie, broken by the given order, the same on every call
    assert mem.choose(RED, cands, tie_order=[1, 0]) == 1
    assert mem.choose(RED, cands, tie_order=[1, 0]) == 1
    mem.add(rec(0, RED, [S, J, R], None))        # red: right was empty
    assert mem.choose(RED, cands) == 0
    assert mem.choose(AMBER, cands, tie_order=[1, 0]) == 1   # amber unaffected (hard kernel)


def test_soft_kernel_matches_hard_when_far_apart_and_shares_when_close():
    soft = EventMemory(gaussian_kernel(1.0), gaussian_kernel(0.2))
    soft.add(rec(0, RED, [S, J, L], L))
    n, m = soft.counts(RED, L)
    assert abs(n - 1) < 1e-9 and abs(m - 1) < 1e-9
    n2, m2 = soft.counts(RED, L + np.array([0.5, 0]))      # half a metre away: partial credit
    assert 0.8 < n2 < 0.9


def test_eta_rewards_uncertainty():
    mem = EventMemory()
    for t in range(6):                                   # left: tried 6 times, food 3 times (E = .5, small Var)
        mem.add(rec(t, RED, [S, J, L], L if t % 2 else None))
    cands = [L, R]                                       # right: never tried (E = .5, large Var)
    assert mem.choose(RED, cands, eta=0.0, tie_order=[0, 1]) == 0
    assert mem.choose(RED, cands, eta=1.0, tie_order=[0, 1]) == 1
