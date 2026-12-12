"""Game 2: three balls, hidden rule (Friston, Da Costa, Tschantz, Heins, Buckley, Verbelen, Parr 2025,
"Active inference and artificial reasoning", arXiv:2512.21129), played over the ant's four places.

Paper -> ant: look at left / centre / right ball = walk to A / C / B; start = H. The colour choice is a symbol (v1).
Factors (S = 3*3*3*4*4 = 432): colour of left, centre, right ball (red, green, blue); where (start, left, centre, right);
choice (none, red, green, blue).
Outcomes: visual (nothing, red, green, blue) at the looked-at ball; feedback (none, correct, incorrect), learned.
Preferences over feedback: (0, 2, -6) nats, used only after the rule is selected; before that they are flat
("initially ... uninformative prior preferences").
Hypotheses: 81 rules = 3 context balls x 3^3 maps colour -> criterion ball (eq. 14). Reduced models put a count of 1
on the outcome a rule predicts and 1/32 elsewhere; the prior is their model average, columns normalised to one.
Occam's razor: commit when the best rule's log odds pass 16 nats; then counts = the rule's counts x 512.
Trial: 6 time points (5 moves); new random colours each trial. True rule (paper's rule 65): context = centre ball;
red -> left, green -> centre, blue -> right.
"""
from __future__ import annotations

import itertools

import numpy as np

from .engine import Agent, JointSpace, Modality, ModelSpace, log_softmax

COLOURS = ('red', 'green', 'blue')
BALLS = ('left', 'centre', 'right')            # on the ant: A, C, B
WHERE_TO_PLACE = (0, 2, 1, 3)                  # where index (start, left, centre, right) -> place index (H, A, C, B)
PLACE_TO_WHERE = {0: 0, 2: 1, 1: 2, 3: 3}
SMALL = 1 / 32
PREFS = (0.0, 2.0, -6.0)
TRUE_RULE = (1, (0, 1, 2))                     # (context ball, criterion ball for red, green, blue)


def rules():
    return [(c, f) for c in range(3) for f in itertools.product(range(3), repeat=3)]


def rule_text(r):
    c, f = r
    return f"if {BALLS[c]} is " + "; ".join(f"{COLOURS[k]} -> {BALLS[f[k]]}" for k in range(3))


def feedback_of(rule, cols, choice):
    """0 none, 1 correct, 2 incorrect."""
    if choice == 0:
        return 0
    c, f = rule
    return 1 if choice - 1 == cols[f[cols[c]]] else 2


def decode(u, touch=False):
    """action index -> (where', touch flag or choice'). touch=False: (where', choice') pairs, U=16 (v1, the choice is a
    symbol). touch=True (Keeper G5 default, 12 Dec): (where', touch) pairs, U=8; touching at a ball chooses its colour."""
    return divmod(u, 2 if touch else 4)


def touched(w, t, cols):
    """choice made by a touch t at where w: 1 + colour of the ball there, 0 at the start or without a touch."""
    return 1 + cols[w - 1] if (t and w > 0) else 0


def build(gamma=16.0, depth_pre=1, depth_post=2, touch=False, **flags):
    sp = JointSpace((3, 3, 3, 4, 4))
    S = sp.S
    vis = np.zeros((4, S))
    for s, (l, c, r, w, ch) in enumerate(sp.levels):
        vis[0 if w == 0 else 1 + (l, c, r)[w - 1], s] = 1.0
    R = rules()
    am = np.full((len(R), 3, S), SMALL)
    for m, rule in enumerate(R):
        for s, (l, c, r, w, ch) in enumerate(sp.levels):
            am[m, feedback_of(rule, (l, c, r), ch), s] = 1.0
    am /= am.sum(1, keepdims=True)
    a0 = am.mean(0)
    fb = Modality('feedback', a=a0)
    m_vis = Modality('visual', A=vis)
    U = 8 if touch else 16                                         # (where', touch) or (where', choice') pairs
    Bm = np.zeros((U, S, S))
    for u in range(U):
        w2, c2 = decode(u, touch)
        for s, (l, c, r, w, ch) in enumerate(sp.levels):
            ch2 = touched(w2, c2, (l, c, r)) if touch else c2
            Bm[u, sp.index((l, c, r, w2, ch2)), s] = 1.0
    D = np.zeros(S)
    for l, c, r in itertools.product(range(3), repeat=3):
        D[sp.index((l, c, r, 0, 0))] = 1 / 27
    ms = ModelSpace(am, fb)
    agent = Agent(sp, [m_vis, fb], Bm, D, gamma=gamma, depth=depth_pre, model_space=ms, model_modality=1, **flags)
    agent.rules, agent.committed, agent.depth_post, agent.touch = R, None, depth_post, touch
    return agent


def commit(agent, m):
    """Occam's razor (eq. 13): replace the posterior counts by the selected rule's counts x 512; adopt preferences."""
    fb = agent.mods[1]
    fb.a = agent.ms.am[m] * 512.0
    fb.a0 = fb.a.copy()
    fb.lnC = log_softmax(PREFS)
    agent.committed = m
    agent.use_models = False
    agent.depth = agent.depth_post
    agent.refresh()


def play_trial(agent, walker, cols, true_rule=TRUE_RULE, n_time=6, learn=True, threshold=16.0, count='final'):
    """count='final': counts use the end-of-trial belief about the colours (smoother; colours are static).
    count='filtered': counts use the belief at each time point (what was known when the feedback came).
    If the walker has screens (walker.screens), the visual outcome is the arrival screen System 2 reads, and the
    feedback is whether a green screen follows a touch (walker.sense_arrival / walker.sense_feedback)."""
    touch = getattr(agent, 'touch', False)
    screens = getattr(walker, 'screens', False)
    sp = agent.space
    D = np.zeros(sp.S)
    for l, c, r in itertools.product(range(3), repeat=3):
        D[sp.index((l, c, r, 0, 0))] = 1 / 27
    agent.qs = D
    where, choice = 0, 0
    hist = [(where, choice, 0)]                                    # t = 0: at start, no choice, no feedback
    steps = []
    agent.observe((0, 0), D, known={3: 0, 4: 0})
    qhist = [agent.qs.reshape(3, 3, 3, 4, 4).sum((3, 4)).reshape(-1)]
    for t in range(1, n_time):
        u, G, p = agent.act()
        w2, c2 = decode(u, touch)
        place = walker.walk(WHERE_TO_PLACE[where], WHERE_TO_PLACE[w2])
        w_real = PLACE_TO_WHERE[place]                             # where the agent is (or, with latent arrival, believes it is)
        tp = getattr(walker, 'true_place', 'same')
        w_world = w_real if tp == 'same' else (0 if tp is None else PLACE_TO_WHERE[tp])   # the world goes by true position
        vis = 0 if w_world == 0 else 1 + cols[w_world - 1]
        if touch:
            c2 = touched(w_world, c2, cols)                        # what the touch really chose, where the ball is
        f = feedback_of(true_rule, cols, c2)
        vis_true, f_true = vis, f
        if screens:                                                # System 2 reads both from what it sees
            vis = walker.sense_arrival(place, vis_true)
            f = walker.sense_feedback(f_true) if c2 else 0
        agent.observe((vis, f), agent.predict(u), known={3: w_real, 4: c2})
        where, choice = w_real, c2
        hist.append((where, choice, f))
        qcol = agent.qs.reshape(3, 3, 3, 4, 4).sum((3, 4))
        qhist.append(qcol.reshape(-1))
        marg = [qcol.sum((1, 2)), qcol.sum((0, 2)), qcol.sum((0, 1))]   # P(colour) of left, centre, right ball
        steps.append(dict(look=BALLS[w2 - 1] if w2 else 'start', arrived=int(place),
                          **({} if tp == 'same' else dict(true_where=int(w_world))), choice=int(c2), fb=int(f),
                          vis=int(vis), u=int(u), G=[round(float(g), 3) for g in G],
                          **(dict(vis_true=int(vis_true), fb_true=int(f_true)) if screens else {}),
                          q_cols=[[round(float(x), 3) for x in mg] for mg in marg]))
    rec = dict(cols=list(map(int, cols)), correct=sum(h[2] == 1 for h in hist), incorrect=sum(h[2] == 2 for h in hist),
               steps=steps)
    if learn and agent.committed is None:
        fbm = agent.mods[1]
        q = agent.qs.reshape(3, 3, 3, 4, 4).sum((3, 4)).reshape(-1)   # final belief about the colours (static)
        for (w, ch, f), qt in zip(hist, qhist):
            idx = [sp.index((l, c, r, w, ch)) for l, c, r in itertools.product(range(3), repeat=3)]
            fbm.a[f, idx] += q if count == 'final' else qt
        agent.refresh()
        m, lo = agent.ms.occam()
        lp = agent.ms.log_post()
        top = np.argsort(-lp)[:8]
        rec.update(best=int(m), log_odds=round(lo, 3),
                   top_rules=[[int(i), round(float(np.exp(lp[i])), 4)] for i in top],
                   n_plausible=int((lp > np.log(1e-3)).sum()))
        if lo > threshold:
            commit(agent, m)
            rec['commit'] = int(m)
    elif agent.committed is not None:
        rec.update(best=int(agent.committed), log_odds=None)
    return rec
