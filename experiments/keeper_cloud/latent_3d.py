# 3D PCA of the saved fast-level latents from one game: ticks coloured by true position,
# the 4 place latents, the 12 edge actions u_ij = z_j - z_i, and one trial's path.
# Writes latent3d.json (for the page) and latent3d_spin.mp4. No new rollouts.
import json, sys, numpy as np
res, out = sys.argv[1], sys.argv[2]
d = np.load(f'{res}/keeper_ticks.npz'); m = np.load(f'{res}/map.npz')
W = json.load(open(f'{res}/walks.json'))
P = ['H', 'C', 'A', 'B']
Zp = np.stack([m[f'{p}_zplace'] for p in P])
Zk = np.concatenate([m[f'{p}_z'] for p in P])            # 5 frames per place
Z = d['z'].astype(np.float64)
X = np.concatenate([Z, Zk, Zp])
mu = X.mean(0); U, S, Vt = np.linalg.svd(X - mu, full_matrices=False)
var = S**2 / (S**2).sum(); V = Vt[:3]
pr = lambda z: ((np.asarray(z, np.float64) - mu) @ V.T)
pts, pl = pr(Z), pr(Zp)
# edge check: z_i + u_ij lands on z_j (u is a real latent difference, not a fit)
edges = []
for i, a in enumerate(P):
    for j, b in enumerate(P):
        if a != b:
            u = m[f'u_{a}{b}']; edges.append(dict(src=a, dst=b, err=float(np.linalg.norm(Zp[i] + u - Zp[j])), norm=float(np.linalg.norm(u))))
xy = d['xy']; lo, hi = xy.min(0), xy.max(0); nxy = (xy - lo) / (hi - lo)
# trial 15 = the last 4 walks (H->C, C->B, B->C, C->B)
last = [i for i in range(len(W)) if i >= len(W) - 4]
path = [int(k) for k in np.where(np.isin(d['ep'], last))[0]]
J = dict(var=var[:3].round(4).tolist(), var_total=float(var[:3].sum()), n=len(Z),
         pts=pts.round(3).tolist(), nxy=nxy.round(3).tolist(),
         places={p: pl[i].round(3).tolist() for i, p in enumerate(P)},
         place_xy={p: m[f'{p}_centre'].tolist() for p in P},
         edges=edges, path=path, path_walks=[f"{W[i]['src']}->{W[i]['dst']}" for i in last])
json.dump(J, open(f'{out}/latent3d.json', 'w'))
print(json.dumps(dict(var=J['var'], total=round(J['var_total'], 3), n=J['n'], path=len(path), walks=J['path_walks'], max_edge_err=max(e['err'] for e in edges))))

# spinning video
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, subprocess
PC = {'H': '#222222', 'A': '#d62728', 'C': '#2ca02c', 'B': '#1f77b4'}
col = np.stack([0.15 + 0.8 * nxy[:, 0], 0.35 + 0.3 * (1 - nxy[:, 1]), 0.15 + 0.8 * nxy[:, 1]], 1).clip(0, 1)
fig = plt.figure(figsize=(7.2, 7.2), dpi=100); ax = fig.add_subplot(projection='3d')
ax.scatter(*pts.T, c=col, s=10, alpha=0.55, depthshade=False)
pp = pts[path]; ax.plot(*pp.T, color='#ff7a1a', lw=2.2)
for e in edges:
    a, b = pl[P.index(e['src'])], pl[P.index(e['dst'])]
    ax.plot(*np.stack([a, b]).T, color='#888', lw=1, alpha=0.7)
for i, p in enumerate(P):
    ax.scatter(*pl[i], s=220, color=PC[p], edgecolor='white', linewidth=1.5, depthshade=False)
    ax.text(*(pl[i] + 0.06 * (pts.max(0) - pts.min(0))), p, fontsize=15, weight='bold', color=PC[p])
ax.set_xlabel(f'PC1 {var[0]:.0%}'); ax.set_ylabel(f'PC2 {var[1]:.0%}'); ax.set_zlabel(f'PC3 {var[2]:.0%}')
ax.set_xticklabels([]); ax.set_yticklabels([]); ax.set_zticklabels([])
fig.suptitle(f'Fast-level latent, 3 axes = {var[:3].sum():.0%} of variance\ncolour = true position, orange = trial 15 path', fontsize=12)
ff = subprocess.Popen(['ffmpeg', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgba', '-s', '720x720', '-r', '30', '-i', '-',
                       '-pix_fmt', 'yuv420p', '-vcodec', 'libx264', f'{out}/latent3d_spin.mp4'], stdin=subprocess.PIPE)
for k in range(240):
    ax.view_init(elev=22 + 10 * np.sin(2 * np.pi * k / 240), azim=k * 1.5)
    fig.canvas.draw(); ff.stdin.write(np.asarray(fig.canvas.buffer_rgba()).tobytes())
ff.stdin.close(); ff.wait()
