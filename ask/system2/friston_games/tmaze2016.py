# Copied from system2/friston_games/tmaze2016.py @ tmaze-colour-screen-2026-12-11 005cdc7 (old repo fatehakhribalgebra-source/ask-system2-hjepa).
"""The T-maze agent of Friston et al. 2016, "Active inference and learning" (Neurosci Biobehav Rev 68, sec. 4-5.1),
exactly as specified there. The only change: an outcome reaches System 2 when the ant has walked to the chosen place.

Paper -> ant: centre = H, left arm = A, right arm = B, lower arm (cue) = C.
Hidden states: 4 locations x 2 contexts (food left / food right) = 8.
Outcomes: ONE modality, 7 outcomes: centre; left food / left no food; right food / right no food; cue-left / cue-right.
A: food with p = 0.98 in the baited arm; definitive cue at the lower arm; the centre is ambiguous. A, B known.
B: "each action takes the agent to the associated location"; the baited arms are absorbing.
Utilities U = ln P(o): food +3, no food -3, 0 otherwise.
Policies: the 10 allowable 2-move policies (stay at the centre then go to any of 4 locations; go to the left or right
arm and stay; go to the lower arm then go to any of 4 locations). The habit (11th) has prior e = 0: never selected.
Expected free energy of a policy: risk + ambiguity summed over its two moves, with the states it predicts (no
novelty term in this paper). Context learning: d starts at 8 for the centre in each context; after each trial it
accumulates the posterior about the initial state.
Not stated in the text (SPM defaults used): policy precision gamma = 1; action precision alpha = 16 (an action is
sampled with probability proportional to its posterior mass ** alpha).
"""
from __future__ import annotations

import numpy as np

H, A, B, C = 0, 1, 2, 3                      # centre, left arm, right arm, lower arm (cue)
ARMS = (A, B)
PLACE_OF = {H: 0, A: 2, B: 3, C: 1}          # this module's location -> walker place index (H, C, A, B)
LOC_OF = {v: k for k, v in PLACE_OF.items()}
POLICIES = [(H, H), (H, A), (H, B), (H, C), (A, A), (B, B), (C, H), (C, A), (C, B), (C, C)]
U = np.array([0.0, 3.0, -3.0, 3.0, -3.0, 0.0, 0.0])
O_NAMES = ['centre', 'left food', 'left no food', 'right food', 'right no food', 'cue left', 'cue right']
EPS = 1e-16


def likelihood(p=0.98):
    """A[o, loc, ctx]; ctx 0 = food left, 1 = food right."""
    Am = np.zeros((7, 4, 2))
    Am[0, H, :] = 1.0
    Am[1, A, 0], Am[2, A, 0] = p, 1 - p
    Am[1, A, 1], Am[2, A, 1] = 1 - p, p
    Am[3, B, 1], Am[4, B, 1] = p, 1 - p
    Am[3, B, 0], Am[4, B, 0] = 1 - p, p
    Am[5, C, 0] = 1.0
    Am[6, C, 1] = 1.0
    return Am


class Agent2016:
    def __init__(self, d0=8.0, gamma=1.0, alpha=16.0, p=0.98, rng=None):
        self.A = likelihood(p).reshape(7, 8)                       # columns: loc * 2 + ctx
        self.lnC = U - np.log(np.exp(U).sum())                     # ln P(o) normalised
        self.H = -(self.A * np.log(self.A + EPS)).sum(0)           # ambiguity per state
        self.d = np.array([d0, d0], float)
        self.gamma, self.alpha = gamma, alpha
        self.rng = rng or np.random.default_rng(0)
        self.qctx = self.d / self.d.sum()

    def g_step(self, loc_dist, qctx):
        """Risk + ambiguity of being in locations loc_dist (4,) with context belief qctx (2,)."""
        qs = np.outer(loc_dist, qctx).reshape(-1)
        qo = self.A @ qs
        return float((qo * (np.log(qo + EPS) - self.lnC)).sum() + qs @ self.H)

    @staticmethod
    def move(loc, u):
        return loc if loc in ARMS else u

    def G(self, loc, qctx, policies):
        """G of each policy from location loc (states predicted under the policy, not updated by future outcomes)."""
        out = []
        for pol in policies:
            g, l = 0.0, loc
            for u in pol:
                l = self.move(l, u)
                g += self.g_step(np.eye(4)[l], qctx)
            out.append(g)
        return np.array(out)

    def decide(self, loc, qctx, moves_left):
        """Posterior over policies softmax(-gamma G); action = next move, sampled with precision alpha."""
        if moves_left == 2:
            pols = POLICIES
        else:                                                      # second move: the 4 continuations of where it is
            pols = [(u,) for u in (H, A, B, C)]
        G = self.G(loc, qctx, pols)
        pp = np.exp(-self.gamma * (G - G.min())); pp /= pp.sum()
        pu = np.zeros(4)
        for pol, w in zip(pols, pp):
            pu[pol[0]] += w
        pa = pu ** self.alpha; pa /= pa.sum()
        u = int(self.rng.choice(4, p=pa))
        return u, dict(policies=[''.join('HABC'[x] for x in pol) for pol in pols], G=np.round(G, 3).tolist(),
                       p_policy=np.round(pp, 3).tolist(), p_action=np.round(pu, 3).tolist())

    def observe(self, loc, o):
        """Bayes on the context from outcome o at location loc (location is known: told by the walker)."""
        lik = self.A[o].reshape(4, 2)[loc]
        q = self.qctx * lik
        self.qctx = q / q.sum() if q.sum() > 0 else self.qctx

    def learn(self):
        """Context learning: d accumulates the posterior about the initial state (the context is static)."""
        self.d = self.d + self.qctx


def outcome(loc, ctx, rng, p=0.98):
    if loc == H:
        return 0
    if loc == C:
        return 5 + ctx
    baited = (loc == A) == (ctx == 0)
    food = rng.random() < (p if baited else 1 - p)
    return (1 if food else 2) if loc == A else (3 if food else 4)


def play_trial(agent, walker, ctx, rng, max_decisions=6):
    """One trial: initial observation at the centre, then two moves. A failed walk (the walker reports another
    place) does not use up a move: System 2 is told where the ant is and decides again."""
    agent.qctx = agent.d / agent.d.sum()
    loc, moves, steps = H, 0, []
    prior = agent.qctx.copy()
    agent.observe(H, 0)
    for _ in range(max_decisions):
        u, info = agent.decide(loc, agent.qctx, 2 - moves)
        target = agent.move(loc, u)
        arrived = LOC_OF[walker.walk(PLACE_OF[loc], PLACE_OF[target])]
        o = outcome(arrived, ctx, rng)
        agent.observe(arrived, o)
        steps.append(dict(go='HABC'[u], arrived='HABC'[arrived], o=int(o), o_name=O_NAMES[o],
                          q_ctx=np.round(agent.qctx, 4).tolist(), **info))
        if arrived == target:
            moves += 1
        loc = arrived
        if moves >= 2:
            break
    agent.learn()
    first = steps[0]['go']
    last_o = steps[-1]['o']
    return dict(ctx=int(ctx), prior=np.round(prior, 4).tolist(), first=first, cue_first=first == 'C',
                end='HABC'[loc], food=last_o in (1, 3), epistemic=first == 'C' and loc in ARMS,
                pragmatic=first in ('A', 'B'),
                d=np.round(agent.d, 3).tolist(), steps=steps)


def schedule(kind, n, rng):
    """Context per trial. fig4: the first two trials alternate, then food stays left (paper Fig. 4, 32 trials).
    reversal: left for the first half, then right (paper Fig. 5, 64 trials, switch after 32). random: 50/50."""
    if kind == 'fig4':
        return [0, 1] + [0] * (n - 2)
    if kind == 'reversal':
        return [0] * (n // 2) + [1] * (n - n // 2)
    return [int(x) for x in rng.integers(2, size=n)]
