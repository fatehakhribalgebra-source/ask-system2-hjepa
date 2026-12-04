"""System 2 for the kitchen as active inference over changes that can be combined (4 Dec 2026).

Hidden state: one yes/no per object, s_k = "change k has happened" (K = 7, the objects given by us: experiments/kitchen/change_plan.py).
  A  P(o_k | s_k)         how often the recogniser is right; from its errors on the TRAINING demonstrations, never below --err
  B  P(s' | s, choice k)  choice k = "go for change k" during one attempt (60 env steps). Success has a Beta belief: a weak flat prior,
                          plus w pretend counts from imagining the attempt in the level-1 world model (dreams as prior mass),
                          plus real counts made in this task. A failure is counted only when the attempt brought the change no
                          CLOSER (the dream's time left did not shrink): in PointMaze 'not there yet' counted as failure spoiled the memory. What happens to the other objects: from the same dream
  C  preferred outcomes   what the goal image shows, c nats per object
  D  first belief         flat, then the first image
  E  habit                the order of the demonstrations, to the power `habit`
Belief:  Q(s') ~ P(o | s') sum_s P(s' | s, choice) Q(s)          every look (5 env steps)
Choice:  G(k) = risk KL[Q(o | k) || C] + ambiguity E[H P(o | s)] - nov * novelty (expected information gain about the success rate)
         P(k) ~ E(k) exp(-gamma G(k)); the best one is taken. "Do nothing" is one of the choices: when it wins, everything is done.
One choice ahead only (no tree over orders yet): the objects are independent here except through the dream and the habit.
The chosen change is carried out by the skill steering of change_plan.py.
"""
from __future__ import annotations

import numpy as np
import torch
from scipy.special import digamma

from experiments.kitchen.change_plan import ChangePlan

DEFAULT = dict(w=2.0, c=4.0, habit=0.5, nov=1.0, gamma=1.0, err=0.05, H=24, attempt=12)
bern_H = lambda p: -(p * np.log(p) + (1 - p) * np.log(1 - p))


def parse(cfg):
    o = dict(DEFAULT)
    for x in filter(None, cfg.split(",")):
        k, v = x.split("="); assert k in o, k; o[k] = type(DEFAULT[k])(float(v))
    return o


def novelty(a, b):
    """expected information gain about a success rate ~ Beta(a, b) from one more attempt"""
    m = a / (a + b); return bern_H(m) + m * (digamma(a + 1) - digamma(a + b + 1)) + (1 - m) * (digamma(b + 1) - digamma(a + b + 1))


class AIFPlan(ChangePlan):
    def __init__(self, name, Z, M, rows, wm=None, cfg="", device="cuda"):
        """rows: training rows used for A"""
        super().__init__(name, Z, device); self.o, self.wm = parse(cfg), wm
        from experiments.kitchen.change_plan import change_labels
        y = change_labels("labels", Z, M, rows)[0].astype(bool); p = np.concatenate([self.seen(Z[rows[i:i + 8192]]) for i in range(0, len(rows), 8192)]) > 0.5
        e = self.o["err"]; self.hit = np.array([np.clip(p[y[:, k], k].mean(), 0.5, 1 - e) for k in range(self.K)]); self.false = np.array([np.clip(p[~y[:, k], k].mean(), e, 0.5) for k in range(self.K)])

    @torch.no_grad()
    def dream(self, z, q, ks):
        """go for each change in ks inside the world model -> (len(ks), H, K) probability that each object is seen done"""
        n = len(ks); z, q = (torch.as_tensor(x, device=self.dv).float().expand(n, -1) for x in (z, q)); k = torch.as_tensor(ks, device=self.dv); P = []
        for _ in range(self.o["H"]):
            a = self.S(z, q, k).clamp(-1, 1)
            with torch.autocast("cuda", torch.bfloat16):
                z, q = self.wm(z, q, a)
            z, q = z.float(), q.float(); P.append(torch.sigmoid(self.R(z)))
        return torch.stack(P, 1).cpu().numpy()

    def new_agent(self):
        return AIFAgent(self)


class AIFAgent:
    def __init__(self, g):
        self.g, self.Q, self.goal, self.k, self.trace, self.age, self.log = g, np.full(g.K, 0.5), None, None, [], 0, []
        self.left = None                                                                 # looks still needed for the present choice, as dreamt when it was made
        self.a, self.b, self.th = np.zeros(g.K), np.zeros(g.K), 0.5                     # real successes and failures in this task; success rate believed for the present choice

    def _post(self, Q, o):
        g = self.g; l1, l0 = np.where(o, g.hit, 1 - g.hit), np.where(o, g.false, 1 - g.false); return Q * l1 / (Q * l1 + (1 - Q) * l0)

    def target(self, z, zg, q):
        g, o = self.g, self.g.o
        if self.goal is None:
            self.goal = self._post(np.full(g.K, 0.5), g.seen(zg) > 0.5)
        up, stay = np.full(g.K, 0.002), np.full(g.K, 0.998)                              # changes that happen by themselves, per look
        if self.k is not None:
            up[self.k] = 1 - (1 - self.th) ** (1 / o["attempt"])
        self.Q = self._post(np.clip(self.Q * stay + (1 - self.Q) * up, 1e-4, 1 - 1e-4), g.seen(z) > 0.5); self.age += 1
        if self.k is not None:
            if self.Q[self.k] > 0.5:
                self.a[self.k] += 1; self.k = None
            elif self.age < (o["attempt"] if self._dreams() else 30):                     # without a dream there is no 'closer': 150 env steps, as change_plan.py
                return None, "change"
        self.k = self._choose(z, q); self.age = 0
        if self.k is None:
            return None, "all_done"
        self.trace.append(self.k); return None, "change"

    def _dreams(self):
        return self.g.wm is not None and self.g.o["w"] > 0

    def _choose(self, z, q):
        g, o, Q = self.g, self.g.o, self.Q; ks = np.flatnonzero(Q < 0.5)
        want = self.goal; lc = o["c"] * (2 * want - 1); C1 = 1 / (1 + np.exp(-lc))

        def cost(S):                                                                    # risk + ambiguity of believing the objects end up done with probability S
            qo = np.clip(S * g.hit + (1 - S) * g.false, 1e-6, 1 - 1e-6)
            return float((qo * np.log(qo / C1) + (1 - qo) * np.log((1 - qo) / (1 - C1)) + S * bern_H(g.hit) + (1 - S) * bern_H(g.false)).sum())
        if not len(ks):
            return None
        D = g.dream(z, q, ks) if self._dreams() else None; T = {}
        if D is not None:
            for n, k in enumerate(ks):
                p = np.minimum(D[n, :-1, k], D[n, 1:, k]); T[int(k)] = int(np.argmax(p > 0.5)) + 1 if (p > 0.5).any() else D.shape[1] - 1
        if self.k is not None and (D is None or T.get(self.k, 0) > self.left - 3):        # tried, and not at least 3 looks closer than before
            self.b[self.k] += 1
        best, rec = (-o["gamma"] * cost(Q), None), []
        todo = want * (1 - Q)                                                           # how much each object is still to do
        for n, k in enumerate(ks):
            a, b, S = 0.5 + self.a[k], 0.5 + self.b[k], Q.copy(); pd = None
            if D is not None:
                p = np.minimum(D[n, :-1, k], D[n, 1:, k]); h = T[int(k)]; pd = float(p.max())
                a, b = a + o["w"] * pd, b + o["w"] * (1 - pd); f = o["w"] / (o["w"] + 1); S = (1 - f) * Q + f * D[n, h]      # the others: mix of 'stays as it is' and the dream
            m = a / (a + b); S[k] = m; r = [j for j in range(g.K) if j != k]
            pair = np.array([(g.before[k, j] + 5) / (g.before[k, j] + g.before[j, k] + 10) for j in r]); lE = o["habit"] * float((todo[r] * np.log(pair)).sum()) / max(1.0, float(todo[r].sum()))
            v = lE - o["gamma"] * (cost(S) - o["nov"] * novelty(a, b)); rec.append((int(k), round(m, 2), None if pd is None else round(pd, 2), round(v, 2)))
            if v > best[0]:
                best = (v, int(k), m)
        self.log.append(dict(nothing=round(-o["gamma"] * cost(Q), 2), choices=rec, Q=Q.round(2).tolist()))
        if best[1] is not None:
            self.th, self.left = best[2], T.get(best[1])
        return best[1]
