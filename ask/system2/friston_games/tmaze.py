# Copied from system2/friston_games/tmaze.py @ tmaze-colour-screen-2026-12-11 005cdc7 (old repo fatehakhribalgebra-source/ask-system2-hjepa).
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


def build(cue_known=True, p_reward=0.98, c=3.0, cue_prior=1.0, d0=(1.0, 1.0), soph_learning=False, **agent_kw):
    """soph_learning: plan with learning inside the plan (sophisticated learning): the cue counts are updated at the
    END of each imagined trial with the end-of-trial context belief, and the parameter information gain is the exact
    Dirichlet KL between the counts after and before (replaces the W novelty term). Real learning uses the same rule,
    one count per cue look per trial."""
    if soph_learning:
        agent_kw['use_params'] = False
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
    agent.soph_learning = bool(soph_learning)
    return agent


def _kl_dir(a1, a0):
    """KL[Dir(a1) || Dir(a0)] for one column."""
    from scipy.special import digamma, gammaln
    return float(gammaln(a1.sum()) - gammaln(a1).sum() - gammaln(a0.sum()) + gammaln(a0).sum()
                 + ((a1 - a0) * (digamma(a1) - digamma(a1.sum()))).sum())


def _trial_param_ig(agent, cues, qs):
    """Information the trial's learning would give about what the cue means: cue looks `cues` (one count each),
    weighted by the end-of-trial context belief qs."""
    if not cues:
        return 0.0
    sp, m = agent.space, agent.mods[0]
    ig = 0.0
    for ctx in range(2):
        w = float(qs @ sp.mask(1, ctx))
        col = sp.index((C, ctx))
        a0 = m.a[:, col]
        a1 = a0.copy()
        for oc in cues:
            a1[oc] += w
        ig += _kl_dir(a1, a0)
    return ig


def soph_G(agent, cues_so_far, qs=None, depth=None):
    """G of each move with learning inside the plan (sophisticated learning, T-maze). cues_so_far: cue outcomes
    already seen at C this trial (distinct looks). The parameter information gain is scored at the end of the plan."""
    qs = agent.qs if qs is None else qs
    depth = agent.depth if depth is None else depth
    U = agent.B.shape[0]
    QS1 = np.einsum('uts,s->ut', agent.B, qs)
    G, po = agent._g1(QS1)                                       # states IG + utility (no W novelty)
    sp = agent.space
    out = np.zeros(U)
    for u in range(U):
        place = int(np.argmax([QS1[u] @ sp.mask(0, k) for k in range(4)]))
        fut = 0.0
        for o in np.nonzero(po[u] > 1e-12)[0]:
            post = QS1[u] * agent.L[o]
            post = post / post.sum()
            cue_o = o // agent.shape_o[1]                       # joint outcome index -> cue outcome
            cues = list(cues_so_far) + ([int(cue_o)] if place == C and cue_o not in cues_so_far else [])
            if depth > 1:                                        # arms are absorbing: the plan stays there (equal horizons)
                Gn = soph_G(agent, cues, post, depth - 1)
                w = np.exp(-agent.gamma * (Gn - Gn.min())); w /= w.sum()
                fut += po[u, o] * float((w * Gn).sum())
            else:                                                # end of the (imagined) trial: learn, score the IG
                fut += po[u, o] * (-_trial_param_ig(agent, cues, post))
        out[u] = G[u] + fut
    return out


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
    soph = getattr(agent, 'soph_learning', False)
    for _ in range(max_decisions):
        if soph:                                                  # plan to the end of THIS trial, learning inside
            G = soph_G(agent, sorted(set(seen_cue)), depth=max_moves - moves)
            p = np.exp(-agent.gamma * (G - G.min())); p /= p.sum()
            u = int(agent.rng.choice(len(p), p=p))
        else:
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
            for oc in (sorted(set(seen_cue)) if soph else seen_cue):   # soph: one count per distinct cue look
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
