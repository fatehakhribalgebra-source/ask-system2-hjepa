"""System 2's decisions drawn on the real latent place graph of a finished PointMaze three-ball game.

Every point is a real DINOv2+projector latent (384-d) the agent saw; the plane is the first two principal components
of all ticks of the game (variance kept is printed on the figure). Nodes = the PlaceGraph's 64 places (mean latent of
their ticks), edges = times the agent walked from one place to the next (consecutive ticks), H/A/C/B = mean latent of
the recorded screen exemplars at each ball place. Per decision: the latent the agent was at, the expected free energy G
of each option (go to start/left/centre/right, then touch or not; lower is better), the chosen one, then the walk.

usage: python -m experiments.keeper_cloud.latent_graph_viz RESDIR OUTDIR [--fps 20] [--no-video]
"""
import argparse, json, os, pickle, subprocess
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

WHERE = ('start', 'left', 'centre', 'right')
WHERE_PLACE = ('H', 'A', 'C', 'B')
PLACE_COL = {'H': '#444444', 'A': '#d62728', 'C': '#2ca02c', 'B': '#1f77b4'}
PLACE_XY = {'H': (2.8, 2.8), 'C': (5.8, 2.8), 'A': (0.8, 0.8), 'B': (0.8, 5.8)}


def load(res):
    d = np.load(f'{res}/keeper_ticks.npz')
    m = np.load(f'{res}/map.npz')
    g = pickle.load(open(f'{res}/place_graph.pkl', 'rb')) if os.path.exists(f'{res}/place_graph.pkl') else None
    T = json.load(open(f'{res}/trials.json'))['trials']
    W = json.load(open(f'{res}/walks.json'))
    L = json.load(open(f'{res}/legs.json'))
    return d, m, g, T, W, L


def decisions(T, W, L):
    """one entry per System 2 step: tick it decided at, G over the 8 options, chosen u, ticks of the walk it caused"""
    leg_i, walk_legs = 0, []
    for w in W:
        walk_legs.append(L[leg_i:leg_i + len(w['legs'])]); leg_i += len(w['legs'])
    last_tick, out = 0, []
    walk_ticks = [sum((l['ticks'] for l in wl), []) for wl in walk_legs]
    done_walk = -1
    for tr in T:
        wi = list(tr['walks']); cur = 'H'
        # ticks of walks before this trial (return walk) move the agent too
        for k in range(done_walk + 1, wi[0] if wi else done_walk + 1):
            if walk_ticks[k]: last_tick = walk_ticks[k][-1]
            done_walk = k
        for si, s in enumerate(tr['steps']):
            dst = WHERE_PLACE[WHERE.index(s['look'])]
            ticks = []
            if dst != cur and wi:
                k = wi.pop(0); ticks = walk_ticks[k]; done_walk = k
            out.append(dict(trial=tr['trial'], step=si + 1, tick=None if (si == 0 or cur == 'H' and not ticks and si == 0) else last_tick, G=np.array(s['G']), u=s['u'], look=s['look'],
                            dst=dst, src=cur, choice=s.get('choice'), fb=s.get('fb'), ticks=ticks,
                            committed=False, p_top=(tr.get('top_rules') or [[0, float('nan')]])[0][1], best=tr.get('best')))
            if ticks: last_tick = ticks[-1]; cur = W[done_walk]['arrived']
    # mark decisions made after the commit trial
    ct = next((tr['trial'] for tr in T if 'commit' in tr), None)
    for o in out:
        o['committed'] = ct is not None and o['trial'] > ct
    return out, ct


def edge_test(Z, EP, XY, lab, rng):
    """the user's idea: are place-to-place latent differences usable as edge 'actions'?"""
    r = {}
    nxt = (EP[1:] == EP[:-1])
    a, b = lab[:-1][nxt], lab[1:][nxt]
    dz = (Z[1:] - Z[:-1])[nxt]; dxy = (XY[1:] - XY[:-1])[nxt]; pos = XY[:-1][nxt]
    unit = lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)
    # (1) same edge, different traversals
    mv = a != b; ea = np.stack([a[mv], b[mv]], 1); du = unit(dz[mv])
    keys, inv, cnt = np.unique(ea, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    within, across = [], []
    for k in np.where(cnt >= 3)[0]:
        idx = np.where(inv == k)[0]; S = du[idx] @ du[idx].T
        within.append(S[np.triu_indices(len(idx), 1)].mean())
    for _ in range(4000):
        i, j = rng.integers(len(du), size=2)
        if inv[i] != inv[j]: across.append(du[i] @ du[j])
    r['edge_traversals'] = int(mv.sum()); r['edges_n3'] = int((cnt >= 3).sum())
    r['cos_within_edge'] = float(np.mean(within)); r['cos_across_edges'] = float(np.mean(across))
    # (2) is the latent step set by the move alone, wherever it happens? (one model step = 5 env steps)
    n = len(dz); tr = rng.permutation(n); te, tr = tr[: n // 4], tr[n // 4:]
    def ridge(X, Y, lam=1e-2):
        X1 = np.c_[X, np.ones(len(X))]; return np.linalg.solve(X1[tr].T @ X1[tr] + lam * np.eye(X1.shape[1]), X1[tr].T @ Y[tr])
    def r2(X, Y, Wt):
        P = np.c_[X, np.ones(len(X))][te] @ Wt; return float(1 - ((Y[te] - P) ** 2).sum() / ((Y[te] - Y[tr].mean(0)) ** 2).sum())
    r['R2_move_from_dz'] = r2(dz, dxy, ridge(dz, dxy, 1.0))
    r['R2_dz_from_move'] = r2(dxy, dz, ridge(dxy, dz))
    # with location: does adding where you are explain much more of the latent step?
    feat = lambda m, p: np.c_[m, m[:, :1] * p, m[:, 1:] * p, p, p ** 2]
    F = feat(dxy, pos); r['R2_dz_from_move_and_place'] = r2(F, dz, ridge(F, dz))
    # same move (direction within 15 deg, length within 20%) at places >2 apart vs opposite moves
    big = np.linalg.norm(dxy, axis=1) > 0.15; ii = np.where(big)[0]; same, opp = [], []
    dzu, mxy = unit(dz), unit(dxy)
    for _ in range(200000):
        i, j = rng.choice(ii, 2)
        if np.linalg.norm(pos[i] - pos[j]) < 2: continue
        c = mxy[i] @ mxy[j]; lr = np.linalg.norm(dxy[i]) / np.linalg.norm(dxy[j])
        if c > np.cos(np.radians(15)) and 0.8 < lr < 1.25: same.append(dzu[i] @ dzu[j])
        elif c < -np.cos(np.radians(15)) and 0.8 < lr < 1.25: opp.append(dzu[i] @ dzu[j])
    r['cos_same_move_far_apart'] = float(np.mean(same)); r['n_same'] = len(same)
    r['cos_opposite_move_far_apart'] = float(np.mean(opp)); r['n_opp'] = len(opp)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('res'); ap.add_argument('out'); ap.add_argument('--fps', type=int, default=20)
    ap.add_argument('--no-video', action='store_true'); ap.add_argument('--tag', default='')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    d, m, g, T, W, L = load(a.res)
    Z, EP, XY = d['z'].astype(np.float64), d['ep'], d['xy']
    mu = Z.mean(0); U, S, Vt = np.linalg.svd(Z - mu, full_matrices=False)
    var = S ** 2 / (S ** 2).sum(); P = (Z - mu) @ Vt[:2].T
    print(f'PCA var PC1 {var[0]:.3f} PC2 {var[1]:.3f} sum {var[:2].sum():.3f}')
    four = g is None                    # 4-place game: System 2's graph is only H, A, C, B with edge actions u = z_j - z_i
    if four:   # stand-in fine labels for the edge test only (k-means-free: nearest of 64 random ticks)
        cen = Z[np.random.default_rng(0).choice(len(Z), 64, replace=False)]
        lab = np.argmin(((Z[:, None, :] - cen[None]) ** 2).sum(-1), 1)
    else:
        lab = g.labels
    K = int(lab.max()) + 1
    node = np.stack([P[lab == k].mean(0) if (lab == k).any() else np.full(2, np.nan) for k in range(K)])
    node_xy = np.stack([XY[lab == k].mean(0) if (lab == k).any() else np.full(2, np.nan) for k in range(K)])
    nt = np.bincount(lab, minlength=K)
    C = np.zeros((K, K))
    nxt = EP[1:] == EP[:-1]
    for i, j in zip(lab[:-1][nxt], lab[1:][nxt]):
        if i != j: C[min(i, j), max(i, j)] += 1
    zp = {p: (m[f'{p}_zplace'] if f'{p}_zplace' in m else m[f'{p}_z'].mean(0)) for p in 'HACB'}
    place = {p: ((zp[p] - mu) @ Vt[:2].T) for p in 'HACB'}
    estat = json.load(open(f'{a.res}/edges.json')) if os.path.exists(f'{a.res}/edges.json') else None
    if four:
        node = np.stack(list(place.values()))
    D, ct = decisions(T, W, L)
    print('decisions', len(D), 'commit after trial', ct)

    er = edge_test(Z.astype(np.float32), EP, XY, lab, np.random.default_rng(0)); er['pca_var'] = var[:3].tolist()
    print(json.dumps(er, indent=1)); json.dump(er, open(f'{a.out}/edge_difference_test{a.tag}.json', 'w'), indent=1)

    ii, jj = np.nonzero(C); cw = C[ii, jj]
    def draw_edges4(ax, faded=False, title=None, chosen=None):
        ax.scatter(P[:, 0], P[:, 1], s=3, c='#cccccc', alpha=.5, zorder=0, label='every latent the agent saw')
        for i in 'HACB':
            for j in 'HACB':
                if i == j: continue
                a0, a1 = place[i], place[j]; d = a1 - a0; nrm = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-9)
                off = nrm * 0.02 * np.linalg.norm(d)            # i->j and j->i drawn side by side
                bold = chosen == (i, j)
                ax.annotate('', xy=a1 + off, xytext=a0 + off, arrowprops=dict(arrowstyle='-|>', lw=3 if bold else 1,
                            color='k' if bold else '#888888', alpha=1 if bold else (.35 if faded else .7),
                            shrinkA=12, shrinkB=12), zorder=3)
                if not faded and estat is not None:
                    r, f = estat['reached_failed'][i + j]
                    mid = a0 + 0.4 * d + off * 4
                    ax.text(*mid, f'u {i}{j}  |u|={estat["u_norm"][i + j]:.0f}  {r}/{r + f}', fontsize=7, color='#555555',
                            ha='center', zorder=4)
        if title: ax.set_title(title, fontsize=10)
    def draw_graph(ax, pts, faded=False, title=None):
        if four: return draw_edges4(ax, faded, title)
        lc = LineCollection(np.stack([pts[ii], pts[jj]], 1), linewidths=0.4 + 2.6 * np.sqrt(cw / cw.max()),
                            colors='#999999', alpha=0.25 if faded else 0.55, zorder=1)
        ax.add_collection(lc)
        ax.scatter(pts[:, 0], pts[:, 1], s=8 + 40 * np.sqrt(nt / nt.max()), c='#bbbbbb' if faded else '#777777',
                   edgecolors='white', linewidths=0.5, zorder=2)
        if title: ax.set_title(title, fontsize=10)
    def mark_places(ax, where):
        for p, q in where.items():
            ax.scatter(*q, s=260, facecolors='none', edgecolors=PLACE_COL[p], linewidths=2.5, zorder=5)
            ax.text(q[0], q[1], p, color=PLACE_COL[p], fontsize=11, weight='bold', ha='center', va='center', zorder=6)
    lim = lambda ax, pts: (ax.set_xlim(pts[:, 0].min() - .6, pts[:, 0].max() + .6), ax.set_ylim(pts[:, 1].min() - .6, pts[:, 1].max() + .6))
    xlab = f'PC1 ({100 * var[0]:.0f}% of latent variance)'; ylab = f'PC2 ({100 * var[1]:.0f}%)'

    # overview
    fig, axs = plt.subplots(1, 2, figsize=(13, 6))
    draw_graph(axs[0], node, title='System 2\'s graph: 4 places, 12 edge actions u = z_j - z_i (real latents, PCA). Label: reached/tried; ball-to-ball edges run through H'
               if four else f'Latent place graph: {K} places, {len(ii)} walked links (real 384-d latents, PCA)')
    mark_places(axs[0], place); lim(axs[0], P if four else np.r_[node, np.stack(list(place.values()))]); axs[0].set_xlabel(xlab); axs[0].set_ylabel(ylab)
    if four:
        axs[1].scatter(XY[:, 0], XY[:, 1], s=3, c='#cccccc'); axs[1].set_title('Where the ball was at each latent (for reference only)', fontsize=10)
        if 'H_centre' in m: mark_places(axs[1], {p: m[f'{p}_centre'] for p in 'HACB'}); axs[1].invert_yaxis()
    else:
        draw_graph(axs[1], node_xy, title='Same graph at each place\'s mean maze position (for reference only)')
    mark_places(axs[1], {p: np.array(v) for p, v in PLACE_XY.items()}); axs[1].set_aspect('equal'); axs[1].invert_yaxis()
    axs[1].set_xlabel('maze x'); axs[1].set_ylabel('maze y')
    fig.tight_layout(); fig.savefig(f'{a.out}/latent_graph_overview{a.tag}.png', dpi=130); plt.close(fig)

    def decision_panel(axL, axR, o, upto=None):
        draw_graph(axL, node, faded=True); mark_places(axL, place)
        cur = place['H'] if o['tick'] is None else P[o['tick']]   # each trial starts with the agent placed at H
        Gd = o['G'].reshape(4, 2); best = o['u']
        base = place[o['src']] if four else cur
        for w in range(4):
            p = WHERE_PLACE[w]; q = place[p]; chosen = best // 2 == w
            if four and p == o['src']:
                axL.text(*(base + np.array([0, 1.5])), f'stay G {Gd[w, 0]:.2f} / touch {Gd[w, 1]:.2f}', fontsize=8,
                         color=PLACE_COL[p], weight='bold' if chosen else 'normal', ha='center', zorder=7,
                         bbox=dict(boxstyle='round,pad=0.2', fc='white', ec=PLACE_COL[p] if chosen else 'none', alpha=.85))
                continue
            axL.annotate('', xy=q, xytext=base, arrowprops=dict(arrowstyle='-|>', lw=3 if chosen else 1.2,
                         color=PLACE_COL[p], alpha=1 if chosen else .45), zorder=4)
            mid = (base + q) / 2
            axL.text(*mid, (f'u {o["src"]}{p}\n' if four else '') + f'G {Gd[w, 0]:.2f}\ntouch {Gd[w, 1]:.2f}', fontsize=8, color=PLACE_COL[p],
                     weight='bold' if chosen else 'normal', ha='center', zorder=7,
                     bbox=dict(boxstyle='round,pad=0.2', fc='white', ec=PLACE_COL[p] if chosen else 'none', alpha=.85))
        tk = o['ticks'] if upto is None else o['ticks'][:upto]
        if len(tk):
            path = np.r_[cur[None], P[tk]]
            axL.plot(path[:, 0], path[:, 1], '-', color='k', lw=1.8, zorder=8)
            axL.scatter(*path[-1], s=60, c='k', marker='o', zorder=9)
        axL.scatter(*cur, s=220, c='gold', marker='*', edgecolors='k', zorder=10)
        lim(axL, np.r_[node, np.stack(list(place.values()))] if not four else P); axL.set_xlabel(xlab); axL.set_ylabel(ylab)
        state = 'after commit to the rule' if o['committed'] else f'before commit (top rule p={o["p_top"]:.2f} at trial end)'
        axL.set_title(f'Trial {o["trial"]}, step {o["step"]}: at {o["src"]}, {state}', fontsize=10)
        names = [f'{WHERE_PLACE[u // 2]}{" +touch" if u % 2 else ""}' for u in range(8)]
        cols = [PLACE_COL[WHERE_PLACE[u // 2]] for u in range(8)]
        bars = axR.barh(range(8), o['G'], color=cols, alpha=.5)
        bars[best].set_alpha(1); bars[best].set_edgecolor('k'); bars[best].set_linewidth(2)
        axR.set_yticks(range(8)); axR.set_yticklabels(names, fontsize=8); axR.invert_yaxis()
        axR.set_xlabel('expected free energy G (lower = chosen)'); axR.set_title(f'chose: {names[best]}', fontsize=10)

    # before / after sheet: first step of the first two trials and of the two trials after commit
    pick = [o for o in D if o['step'] == 1 and o['trial'] in (1, 2)] + [o for o in D if o['committed'] and o['step'] == 1][:2]
    fig = plt.figure(figsize=(16, 4.6 * len(pick)))
    gs = fig.add_gridspec(len(pick), 2, width_ratios=[3, 1])
    for r, o in enumerate(pick):
        decision_panel(fig.add_subplot(gs[r, 0]), fig.add_subplot(gs[r, 1]), o)
    fig.suptitle(('System 2 deciding with edge actions u = z_j - z_i on the 4 real place latents. Gold star = latent the agent '
                  'was at; coloured arrows = the edge actions out of its place with their G; black = latent path walked.') if four else
                 ('System 2 deciding on the real latent graph. Gold star = latent the agent was at; arrows = options to each '
                  'ball place with their G; black = the latent path actually walked.'), fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, .98)); fig.savefig(f'{a.out}/s2_decisions_before_after{a.tag}.png', dpi=110); plt.close(fig)

    if a.no_video: return
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
    path = f'{a.out}/s2_decisions_latent{a.tag}.mp4'
    ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgba', '-s', '1280x720',
                           '-r', str(a.fps), '-i', '-', '-pix_fmt', 'yuv420p', '-vcodec', 'libx264', '-crf', '23', path],
                          stdin=subprocess.PIPE)
    def emit(o, upto, n=1):
        fig.clf(); gs = fig.add_gridspec(1, 2, width_ratios=[3, 1])
        decision_panel(fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), o, upto)
        fig.tight_layout(); fig.canvas.draw(); buf = bytes(fig.canvas.buffer_rgba())
        for _ in range(n): ff.stdin.write(buf)
    for o in D:
        emit(o, 0, n=int(1.2 * a.fps))
        for t in range(1, len(o['ticks']) + 1, 2): emit(o, t)
        if o['ticks']: emit(o, None, n=a.fps // 4)
    ff.stdin.close(); ff.wait(); print('video', path)


if __name__ == '__main__':
    main()
