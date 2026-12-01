"""One table of the latest map check of every Slow SVReg kitchen run (results/kitchen/slow_svreg/*/metrics.jsonl).

  python experiments/kitchen/summarize_runs.py [--match vjf_] [--out results/kitchen/summary_runs.md]
Pass marks against frozen V-JEPA 2.1 4x4 grid (30 Nov): J < 2 (smooth), rho >= 0.57, content within 0.05 of frozen
(arm 0.98, gripper 0.80, light 0.99, kettle quat 0.77) -- the bar a trained head/encoder has to reach.
"""
import argparse
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
REF = {'arm joints': 0.98, 'gripper': 0.80, 'light switch': 0.99, 'kettle quat': 0.77}
COLS = ['arm joints', 'gripper', 'light switch', 'hinge cabinet', 'kettle pos', 'kettle quat']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--match', default='')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    rows = []
    for f in sorted((ROOT / 'results' / 'kitchen' / 'slow_svreg').glob('*/metrics.jsonl')):
        if a.match not in f.parent.name:
            continue
        ev = [json.loads(l) for l in f.read_text().splitlines() if '"eval"' in l]
        if not ev:
            continue
        e = ev[-1]['eval']
        r2 = e['readout_r2']
        ok = e['J'] < 2 and e['rho'] >= 0.57 and all(r2.get(k, 0) >= v - 0.05 for k, v in REF.items())
        rows.append((f.parent.name, ev[-1]['step'], e['J'], e['rho'], e['eff_dim'], [r2.get(c, float('nan')) for c in COLS], ok))
    lines = ['| run | step | J ↓ | ρ ↑ | eff. dim | ' + ' | '.join(COLS) + ' | pass |',
             '|---' * (len(COLS) + 6) + '|']
    for n, s, J, rho, ed, r, ok in rows:
        lines.append(f'| {n} | {s} | {J:.2f} | {rho:.2f} | {ed:.1f} | ' + ' | '.join(f'{x:.2f}' for x in r)
                     + f' | {"yes" if ok else ""} |')
    txt = '\n'.join(lines)
    print(txt)
    if a.out:
        pathlib.Path(a.out).write_text(txt + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
