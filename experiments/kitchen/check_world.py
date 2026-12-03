"""Does the Kitchen simulator here agree with the demonstrations? (3 Dec 2026)
python experiments/kitchen/check_world.py -> printed, results/kitchen/goals/check_world.{json,png}"""
import json
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
from PIL import Image

from experiments.kitchen.kitchen_world import ROOT, TASKS, Kitchen, done_tasks, load_demos

D = load_demos(); out = ROOT / "results" / "kitchen" / "goals"; out.mkdir(parents=True, exist_ok=True)
L = np.array([len(a) for _, a in D])
print(f"{len(D)} episodes, {L.sum()} steps, length min/median/max {L.min()}/{int(np.median(L))}/{L.max()}; |action| max {max(np.abs(a).max() for _, a in D):.2f}")
final, order, firsts, undone = Counter(), Counter(), {k: [] for k in TASKS}, 0
for o, a in D:
    d = done_tasks(o); f = {k: int(v.argmax()) for k, v in d.items() if v.any() and not v[0]}
    undone += sum(v.any() and not v[-1] for v in d.values())
    for k, v in f.items():
        firsts[k].append(v)
    order[tuple(sorted(f, key=f.get))] += 1; final[int(sum(v[-1] for v in d.values()))] += 1
print("tasks done at the end -> episodes:", dict(final), "| tasks done and later undone:", undone)
for k, v in firsts.items():
    print(f"   {k:16s} done in {len(v):3d} episodes, first time median {np.median(v) if v else None}")
print("distinct orders:", len(order)); [print("  ", n, " > ".join(k)) for k, n in order.most_common(8)]
start = np.stack([o[0] for o, _ in D]); print("start spread: robot qpos std", start[:, :9].std(0).round(3), "objects", start[:, 18:39].std(0).max().round(3))
# replay: simulator from the recorded start, with the recorded actions
W = Kitchen(); same, tot, err50 = 0, 0, []
t0 = time.time(); n = 0
for o, a in D[::31]:
    W.set(o[0]); s = [W.obs()]
    for x in a:
        s.append(W.step(x)); n += 1
    s = np.stack(s); err50.append(np.abs(s[50, :9] - o[50, :9]).max())
    r, d = done_tasks(s), done_tasks(o); same += sum(bool(r[k].any()) == bool(d[k].any()) for k in TASKS); tot += len(TASKS)
    print(f"   replay: tasks in the demo {[k for k in TASKS if d[k].any()]}, in the replay {[k for k in TASKS if r[k].any()]}")
ms = 1000 * (time.time() - t0) / n
one, five, move = [], [], []
for o, a in D[::31]:
    for t in range(0, len(a) - 5, 25):
        W.set(o[t]); s1 = W.step(a[t]); [W.step(x) for x in a[t + 1:t + 5]]; s5 = W.obs()
        one.append(np.abs(s1[:9] - o[t + 1, :9]).max()); five.append(np.abs(s5[:9] - o[t + 5, :9]).max()); move.append(np.abs(o[t + 5, :9] - o[t, :9]).max())
print(f"from recorded states: joint error after 1 step median {np.median(one):.4f}, after 5 steps {np.median(five):.4f} (the arm moves {np.median(move):.3f} in 5 steps)")
print(f"replay: joint error after 50 steps median {np.median(err50):.3f}, max {max(err50):.3f}; task outcomes equal {same}/{tot}; {ms:.1f} ms per env step")
t0 = time.time(); o = D[0][0]; fr = []
for i in np.linspace(0, len(o) - 1, 8).astype(int):
    W.set(o[i]); fr.append(W.frame())
print(f"{1000 * (time.time() - t0) / 8:.0f} ms per frame")
Image.fromarray(np.concatenate([np.concatenate(fr[:4], 1), np.concatenate(fr[4:], 1)], 0)).save(out / "check_world.png")
(out / "check_world.json").write_text(json.dumps(dict(episodes=len(D), steps=int(L.sum()), done_at_end=dict(final), replay_equal=[same, tot], replay_joint_err50=float(np.median(err50)), step_ms=ms), indent=1))
