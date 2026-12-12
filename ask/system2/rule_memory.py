# Copied from system2/rule_memory.py @ work-2026-12-11 fefd1ee (old repo fatehakhribalgebra-source/ask-system2-hjepa).
"""System 2 for the colour game (three balls, hidden rule): a prior over 81 rules, an event list, Occam's commit.

Protocol section 5b, run sheet T5b. Rule space, likelihood and commit threshold reused from
ask/system2/friston_games/three_ball.py (branches tmaze-games-2026-12-08, antmaze-resnet-2026-12-09), which follows
Friston et al. 2025 (arXiv:2512.21129):
- 81 rules = 3 context balls x 3^3 maps colour -> criterion ball; uniform prior;
- a rule puts a count of 1 on the feedback it predicts and 1/32 on the others (normalised over none / correct / wrong);
- commit when the best rule's log odds against all others pass 16 nats; then preferences (0, +2, -6) nats for
  (none, correct, wrong) and the ball the rule names.

Embodied difference from three_ball.py (v1, where the choice was a colour symbol): here the choice is a BALL (walk to
it), and it is correct iff it is the ball the rule names for the context ball's colour.

Records (one per trial): the colours the agent saw (ball -> colour, others unknown), the chosen ball, the feedback.
Evidence: log p(record | rule), marginalising unseen colours uniformly.
Before commit the agent acts by expected information gain about the rule: look at a ball whose colour is unknown when
that raises the best achievable information gain of the choice, else choose the ball with the largest information gain.
"""
import itertools

import numpy as np

COLOURS = ("red", "green", "blue")
BALLS = ("left", "centre", "right")
SMALL = 1 / 32
PREFS = np.array([0.0, 2.0, -6.0])                 # none, correct, wrong (nats)
COMMIT_NATS = 16.0
TRUE_RULE = (1, (0, 1, 2))                         # context = centre; red -> left, green -> centre, blue -> right
NONE, CORRECT, WRONG = 0, 1, 2

RULES = [(c, f) for c in range(3) for f in itertools.product(range(3), repeat=3)]
COMBOS = np.array(list(itertools.product(range(3), repeat=3)))            # (27, 3): colour of left, centre, right
# PRED[r, k] = the ball rule r names when the colours are COMBOS[k]
PRED = np.array([[f[combo[c]] for combo in COMBOS] for c, f in RULES])     # (81, 27)
P_HIT = 1.0 / (1.0 + 2 * SMALL)                    # probability of the predicted feedback
P_MISS = SMALL / (1.0 + 2 * SMALL)                 # each other feedback


def rule_text(r):
    c, f = RULES[r] if isinstance(r, (int, np.integer)) else r
    return f"context {BALLS[c]}: " + ", ".join(f"{COLOURS[k]} -> {BALLS[f[k]]}" for k in range(3))


def true_rule_index():
    return RULES.index(TRUE_RULE)


def combo_weights(known):
    """Uniform weights over the 27 colour combinations consistent with `known` (dict ball -> colour index)."""
    w = np.ones(len(COMBOS))
    for b, col in known.items():
        w *= COMBOS[:, b] == col
    return w / w.sum()


def p_feedback(known, ball):
    """(81, 3): p(feedback | rule, known colours, chosen ball), unseen colours marginalised."""
    w = combo_weights(known)                                   # (27,)
    hit = (PRED == ball).astype(float)                         # (81, 27): rule predicts 'correct' for this ball
    p_correct = (w * (hit * P_HIT + (1 - hit) * P_MISS)).sum(1)
    p_wrong = (w * (hit * P_MISS + (1 - hit) * P_HIT)).sum(1)
    p_none = np.full(len(RULES), P_MISS)
    return np.stack([p_none, p_correct, p_wrong], 1)


def entropy(p, axis=-1):
    p = np.clip(p, 1e-300, 1.0)
    return -(p * np.log(p)).sum(axis)


class RuleMemory:
    def __init__(self, threshold=COMMIT_NATS):
        self.records = []
        self.logp = np.full(len(RULES), -np.log(len(RULES)))
        self.threshold = threshold
        self.committed = None

    # ---------------------------------------------------------------- evidence
    def add(self, known, ball, feedback):
        """One trial's record: known colours (dict ball -> colour), chosen ball, feedback (CORRECT / WRONG)."""
        self.records.append(dict(known=dict(known), ball=int(ball), feedback=int(feedback)))
        self.logp = self.logp + np.log(p_feedback(known, ball)[:, feedback])
        self.logp -= np.logaddexp.reduce(self.logp)
        if self.committed is None:
            m, lo = self.occam()
            if lo > self.threshold:
                self.committed = m
        return self.committed

    def occam(self):
        m = int(np.argmax(self.logp))
        rest = np.logaddexp.reduce(np.delete(self.logp, m))
        return m, float(self.logp[m] - rest)

    # ---------------------------------------------------------------- information gain
    def eig_choice(self, known, ball):
        """I(rule; feedback) for choosing `ball` given the known colours (nats)."""
        pr = np.exp(self.logp)
        pf_r = p_feedback(known, ball)                         # (81, 3)
        pf = pr @ pf_r
        return float(entropy(pf) - pr @ entropy(pf_r))

    def best_choice_eig(self, known):
        v = np.array([self.eig_choice(known, b) for b in range(3)])
        return v

    def look_value(self, known, ball):
        """Expected best choice-EIG after seeing the colour of `ball` (colours are uniform a priori)."""
        return float(np.mean([self.best_choice_eig({**known, ball: col}).max() for col in range(3)]))

    # ---------------------------------------------------------------- policy
    def next_action(self, known, rng=None, eps=1e-9, cost=None):
        """('look', ball) or ('choose', ball). Exact ties go to the ball with the lowest `cost` (e.g. walking
        distance; default: ball index), so equal-value options do not send the ant back and forth."""
        cost = np.arange(3, dtype=float) if cost is None else np.asarray(cost, float)
        if self.committed is not None:
            c, f = RULES[self.committed]
            if c not in known:
                return ("look", c)
            return ("choose", int(f[known[c]]))           # the rule's ball; preferences (0, +2, -6) pick it
        v_choose = self.best_choice_eig(known)
        unknown = [b for b in range(3) if b not in known]
        v_look = {b: self.look_value(known, b) for b in unknown}
        if v_look and max(v_look.values()) > v_choose.max() + eps:
            best = max(v_look.values())
            return ("look", min((b for b, v in v_look.items() if v >= best - eps), key=lambda b: cost[b]))
        best = np.flatnonzero(v_choose >= v_choose.max() - eps)
        return ("choose", int(min(best, key=lambda b: cost[b])))


class PairCounter:
    """No-prior baseline: pure counting over (ball, its own colour) pairs, Beta(1 + correct, 1 + wrong);
    always looks at all three balls, then chooses the ball with the highest mean (ties at random)."""

    def __init__(self):
        self.n = np.zeros((3, 3))          # correct counts [ball, colour]
        self.m = np.zeros((3, 3))          # tries
        self.committed = None

    def add(self, known, ball, feedback):
        col = known[ball]
        self.m[ball, col] += 1
        self.n[ball, col] += feedback == CORRECT

    def next_action(self, known, rng=None, cost=None):
        cost = np.arange(3, dtype=float) if cost is None else np.asarray(cost, float)
        unknown = [b for b in range(3) if b not in known]
        if unknown:
            return ("look", min(unknown, key=lambda b: cost[b]))
        mean = np.array([(1 + self.n[b, known[b]]) / (2 + self.m[b, known[b]]) for b in range(3)])
        best = np.flatnonzero(np.isclose(mean, mean.max()))
        return ("choose", int(best[0] if rng is None else rng.choice(best)))
