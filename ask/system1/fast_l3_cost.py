# Copied from system2/friston_games/fast_l3_cost.py @ tmaze-colour-screen-2026-12-11 005cdc7 (old repo fatehakhribalgebra-source/ask-system2-hjepa).
"""The PointMaze "Rfast" reflex (eval_s2.level_objective, 3 Dec), on the TOP level only: H-JEPA's level-3 planner keeps
its own predictor and its own gradient descent, but scores a plan in the fast SVReg head's latent,
|g(predicted z3) - g(goal z3)|^2, instead of |predicted z3 - goal z3|^2. Levels 2 and 1 are unchanged.

    use_fast_l3(walker, head)       # after AntWalker(...) is built
"""
from __future__ import annotations


def use_fast_l3(walker, head):
    head.requires_grad_(False).eval()
    m3 = walker.solver.level_models[-1]                      # the top (level-3) JEPA
    orig = m3.criterion

    def criterion(info_dict):
        info = dict(info_dict)
        p = next(head.parameters())
        info['predicted_embed_0'] = head(info['predicted_embed_0'].to(p.dtype))
        info['goal_embed_0'] = head(info['goal_embed_0'].to(p.dtype))
        return orig(info)

    m3.criterion = criterion
    walker.name += '_fastL3'
    return m3
