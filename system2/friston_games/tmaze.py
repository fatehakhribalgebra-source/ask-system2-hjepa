"""Game 1: the T-maze (Friston et al. 2015/2016, "Active inference and learning"), played over the ant's four places.

Hidden factors: place (H, C, A, B) x context (food in A, food in B).
Outcomes:  cue    (none, amber = "A", violet = "B")  - shown only at C; known, or learned with Dirichlet counts (R3)
           reward (none, food, no food)              - at the arms; the baited arm gives food with p = 0.98
Preferences: reward log-prefs (0, +3, -3) nats (c = 3); cue flat.
Moves: "go to j" for j in H, C, A, B. Arms are absorbing and end the trial (as in the papers).
Learning between trials: cue counts a (what the cue means) and context-prior counts d.
"""
from __future__ import annotations

import numpy as np

from .engine import Agent, JointSpace, Modality, log_softmax

H, C, A, B = 0, 1, 2, 3
ARMS = (A, B)


def build(cue_known=True, p_reward=0.98, c=3.0, cue_prior=1.0, d0=(1.0, 1.0), **agent_kw):
    sp = JointSpace((4, 2))
    S = sp.S
    cue = np.zeros((3, S))
    rew = np.zeros((3, S))
    for s, (pl, ctx) in enumerate(sp.levels):
        if pl == C:
            cue[1 + ctx, s] = 1.0
        else:
            cue[0, s] = 1.0
        if pl in ARMS:
            baited = (pl == A) == (ctx == 0)
            rew[1, s] = p_reward if baited else 1 - p_reward
            rew[2, s] = 1 - rew[1, s]
        else:
            rew[0, s] = 1.0
    if cue_known:
        m_cue = Modality('cue', A=cue)
    else:
        a = np.where(cue > 0, 512.0, 1 / 32)                     # known everywhere except at C
        for s, (pl, ctx) in enumerate(sp.levels):
            if pl == C:
                a[:, s] = (1 / 32, cue_prior, cue_prior)          # a colour shows, but which one means what is unknown
        m_cue = Modality('cue', a=a)
    m_rew = Modality('reward', A=rew, lnC=log_softmax([0.0, c, -c]))
    Bm = np.zeros((4, S, S))
    for u in range(4):
        for s, (pl, ctx) in enumerate(sp.levels):
            nxt = pl if pl in ARMS else u
            Bm[u, sp.index((nxt, ctx)), s] = 1.0
    d = np.array(d0, float)
    agent = Agent(sp, [m_cue, m_rew], Bm, _D(sp, d), **agent_kw)
    agent.d = d
    return agent


def _D(sp, d):
    D = np.zeros(sp.S)
    for ctx in range(2):
        D[sp.index((H, ctx))] = d[ctx] / d.sum()
    return D


def world_outcome(place, ctx, rng, p_reward=0.98):
    cue = 1 + ctx if place == C else 0
    if place in ARMS:
        baited = (place == A) == (ctx == 0)
        rew = 1 if rng.random() < (p_reward if baited else 1 - p_reward) else 2
    else:
        rew = 0
    return (cue, rew)


def play_trial(agent, walker, ctx, rng, max_moves=2, max_decisions=6, learn=True):
    """One trial from H. Returns a record. max_moves time steps (2 = the papers' T = 3): a move to a new place and a
    stay both use one; only a FAILED walk gives System 2 an extra decision. max_decisions caps the trial."""
    sp = agent.space
    agent.qs = _D(sp, agent.d)
    place, moves, log, seen_cue = H, 0, [], []
    for _ in range(max_decisions):
        u, G, p = agent.act()
        arrived = walker.walk(place, u)
        o = world_outcome(arrived, ctx, rng)
        agent.observe(o, agent.predict(u), known={0: arrived})
        qc = [float(agent.qs @ sp.mask(1, k)) for k in range(2)]
        log.append(dict(go=int(u), arrived=int(arrived), o=list(o), G=[round(float(g), 3) for g in G],
                        p=[round(float(x), 3) for x in p], q_ctx=[round(x, 4) for x in qc]))
        if arrived == u:                                          # reached (or stayed): one time step used
            moves += 1
        place = arrived
        if place == C:
            seen_cue.append(o[0])
        if place in ARMS or moves >= max_moves:
            break
    q_ctx = np.array([agent.qs @ sp.mask(1, k) for k in range(2)])
    if learn:
        m = agent.mods[0]
        if m.learnable:
            for oc in seen_cue:
                m.a[oc, sp.index((C, 0))] += q_ctx[0]
                m.a[oc, sp.index((C, 1))] += q_ctx[1]
        agent.d = agent.d + q_ctx
        agent.refresh()
    m = agent.mods[0]
    cue_counts = None
    if m.learnable:                                               # what the cue means, as counts: rows = colour, cols = ctx
        cue_counts = [[round(float(m.a[k, sp.index((C, c))]), 3) for c in range(2)] for k in (1, 2)]
    first = log[0]['go'] if log else None
    rew = log[-1]['o'][1] if log else 0
    return dict(ctx=int(ctx), first=int(first), cue_first=first == C, end=int(place),
                food=rew == 1, arm_correct=(place == (A if ctx == 0 else B)), decisions=len(log),
                q_ctx=[round(float(x), 4) for x in q_ctx], d=[round(float(x), 3) for x in agent.d],
                cue_counts=cue_counts, steps=log)
