"""What does the split latent spend its variance on, and could the frozen features pass the gate at all? 14 Dec 2026.

For the raw model input (DINOv2 + proprio) and for each checkpoint's z_sv / z_sig, on val:
  xy ridge R^2, path rho (all pairs, and pairs whose headings differ by < 20 degrees), participation ratio,
  heading ridge R^2 (cos, sin yaw), and how well each of the top 3 PCs is explained by heading, place, eating, episode.

python experiments/pointmaze_ego/diagnose_split.py checkpoints/pointmaze_split/split_sv10.pt ...
-> results/pointmaze_ego/split/diagnose.json
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch

from experiments.pointmaze_ego.train_split import D_SV, Maze, SplitL1, encode_all, load_split, path_rho, spearman
from system2.slow_svreg import participation_ratio, ridge_r2


def eta2(y, g):
    """share of the variance of y explained by the groups g."""
    n = np.bincount(g)
    m = np.bincount(g, y) / np.maximum(n, 1)
    return float((n * (m - y.mean()) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def main():
    dv, rng = "cuda", np.random.default_rng(0)
    tr, va = load_split("data/pointmaze_ego/large_obj_train", dv), load_split("data/pointmaze_ego/large_obj_val", dv)
    maze = Maze()
    itr, iva = rng.permutation(len(tr["feats"]))[:20000], np.sort(rng.permutation(len(va["feats"]))[:20000])
    xy_tr, xy_va = tr["np"]["xy"][itr], va["np"]["xy"][iva]
    h_tr, h_va = tr["np"]["proprio"][itr, :2], va["np"]["proprio"][iva, :2]
    yaw = np.arctan2(h_va[:, 1], h_va[:, 0])
    cells, ep, eat = maze.cells(xy_va), iva // 400, (va["np"]["eating"][iva] > 0).astype(int)
    ybin = ((yaw + np.pi) / (2 * np.pi) * 16).astype(int) % 16
    i, j = rng.integers(0, len(iva), 400000), rng.integers(0, len(iva), 400000)
    same = np.abs((yaw[i] - yaw[j] + np.pi) % (2 * np.pi) - np.pi) < np.radians(20)
    i, j = i[same], j[same]

    def report(a, b):
        x = b - b.mean(0)
        ev, V = np.linalg.eigh(np.cov(x.T))
        pc, sh = x @ V[:, ::-1][:, :3], ev[::-1][:3] / ev.sum()
        return dict(xy_r2=float(np.mean(ridge_r2(a, xy_tr, b, xy_va))), heading_r2=float(np.mean(ridge_r2(a, h_tr, b, h_va))),
                    path_rho=path_rho(b, cells, maze), PR=participation_ratio(b),
                    path_rho_same_heading=spearman(np.linalg.norm(b[i] - b[j], axis=1), maze.path(cells[i], cells[j])),
                    top_pcs=[dict(var_share=round(float(sh[k]), 3), by_heading16=round(eta2(pc[:, k], ybin), 3),
                                  by_cell=round(eta2(pc[:, k], cells), 3), by_episode=round(eta2(pc[:, k], ep), 3),
                                  by_eating=round(eta2(pc[:, k], eat), 3)) for k in range(3)])

    raw = lambda s, idx: torch.cat([s["feats"][idx].float(), s["sm"]["proprio"][idx]], 1).cpu().numpy()
    out = dict(raw_input=report(raw(tr, torch.from_numpy(itr).to(dv)), raw(va, torch.from_numpy(iva).to(dv))))
    for ck in sys.argv[1:]:
        st = torch.load(ROOT / ck, map_location=dv, weights_only=False)
        m = SplitL1().to(dv)
        m.load_state_dict(st["model"])
        m.eval()
        a, b = (encode_all(m, s, torch.from_numpy(k).to(dv)).cpu().numpy() for s, k in ((tr, itr), (va, iva)))
        out[Path(ck).stem] = dict(step=st["step"], sv=report(a[:, :D_SV], b[:, :D_SV]), sig=report(a[:, D_SV:], b[:, D_SV:]))
    (ROOT / "results" / "pointmaze_ego" / "split" / "diagnose.json").write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        for kk, r in ([("", v)] if "xy_r2" in v else [("sv", v["sv"]), ("sig", v["sig"])]):
            print(k, kk, {q: round(x, 3) for q, x in r.items() if q != "top_pcs"})
            for p in r["top_pcs"]:
                print("     ", p)


if __name__ == "__main__":
    main()
