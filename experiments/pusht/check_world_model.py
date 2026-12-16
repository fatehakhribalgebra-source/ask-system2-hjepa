"""Is the joint model causal? Changes the future and looks for any effect on earlier predictions; compares cached rollouts."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import torch

from experiments.pusht.world_model import HIST, WorldModel

torch.manual_seed(0)
for grid in (7, 14):
    m = WorldModel(grid, width=256, depth=4, heads=4).cuda().double().eval()
    for p in m.parameters():                                    # the output layers start at zero, which would hide a leak
        if p.abs().sum() == 0:
            torch.nn.init.normal_(p, std=0.05)
    c, g, a = (torch.randn(2, HIST, *s, dtype=torch.double, device="cuda") for s in ((grid ** 2, 384), (128,), (10,)))
    with torch.no_grad():
        pc, pg = m(c, g, a)
        for t in range(HIST - 1):                               # new content, geometry and action from t + 1 on
            c2, g2, a2 = c.clone(), g.clone(), a.clone()
            for q in (c2, g2, a2):
                q[:, t + 1:] = torch.randn_like(q[:, t + 1:])
            qc, qg = m(c2, g2, a2)
            past = max((qc - pc)[:, :t + 1].abs().max().item(), (qg - pg)[:, :t + 1].abs().max().item())
            later = min((qc - pc)[:, t + 1:].abs().max().item(), (qg - pg)[:, t + 1:].abs().max().item())
            assert past < 1e-9 < 1e-4 < later, (t, past, later)
        c2 = c.clone()
        c2[:, 0] += 1                                           # both streams are really used: content moves geometry, and back
        g2 = g.clone()
        g2[:, 0] += 1
        assert (m(c2, g, a)[1] - pg)[:, 0].abs().max() > 1e-4 and ((m(c, g2, a)[0] - pc)[:, 0]).abs().max() > 1e-4
        rc, rg = m.rollout(c[:, 0], g[:, 0], a)                 # cache against recomputing everything
        cs, gs = c[:, :1], g[:, :1]
        for k in range(HIST):
            nc, ng = m(cs, gs, a[:, :k + 1])
            cs, gs = torch.cat([cs, nc[:, -1:]], 1), torch.cat([gs, ng[:, -1:]], 1)
        d = max((cs[:, 1:] - rc).abs().max().item(), (gs[:, 1:] - rg).abs().max().item())
        assert d < 1e-9, d
    print(f"grid {grid}: no effect of the future on earlier predictions; content and geometry inform each other; cached rollout = full recompute ({d:.1e})")