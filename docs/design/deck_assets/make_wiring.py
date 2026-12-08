import sys
T, W, MU, BD, BX, LN, AM, VI = '#45c4a4', '#e6edf3', '#9aa4af', '#11161d', '#0e1319', '#2a323c', '#e3a84a', '#a98bff'
MONO, SANS = 'JetBrains Mono, Consolas, monospace', 'Inter, Arial, sans-serif'


def esc(s): return str(s).replace('&', '&amp;').replace('<', '&lt;')


def defs(i):
    m = lambda k, c: f'<marker id="{i}{k}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M1 1L9 5L1 9z" fill="{c}"/></marker>'
    return '<defs>' + m('w', W) + m('t', T) + m('a', AM) + '</defs>'


def band(x, y, w, h, label):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{BD}"/><text x="{x+16}" y="{y+24}" font-family="{MONO}" font-size="12" letter-spacing="2.2" fill="{MU}">{esc(label)}</text>'


def box(x, y, w, h, title, l1='', l2='', c=W, dash=False, tc=W):
    s = f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="7" fill="{BX}" stroke="{c}" stroke-width="1.6"' + (' stroke-dasharray="5 4"' if dash else '') + '/>'
    s += f'<text x="{x+w/2}" y="{y+(26 if l1 else h/2+5)}" text-anchor="middle" font-family="{SANS}" font-size="14.5" font-weight="600" fill="{tc}">{esc(title)}</text>'
    if l1: s += f'<text x="{x+w/2}" y="{y+48}" text-anchor="middle" font-family="{MONO}" font-size="12.5" fill="{W}">{esc(l1)}</text>'
    if l2: s += f'<text x="{x+w/2}" y="{y+68}" text-anchor="middle" font-family="{SANS}" font-size="12" fill="{MU}">{esc(l2)}</text>'
    return s


def arr(d, c, i, lab='', lx=0, ly=0, anchor='start'):
    col = {'t': T, 'a': AM}.get(c, W)
    s = f'<path d="{d}" fill="none" stroke="{col}" stroke-width="1.6" marker-end="url(#{i}{c})"/>'
    if lab: s += f'<text x="{lx}" y="{ly}" text-anchor="{anchor}" font-family="{SANS}" font-size="12" fill="{col if c in "ta" else MU}">{esc(lab)}</text>'
    return s


def ant():
    i = 'aw'; h = defs(i)
    h += band(20, 40, 960, 130, 'SYSTEM 2 · FRISTON AGENT (DISCRETE)')
    h += band(20, 190, 960, 110, 'EVIDENCE · COUNTS')
    h += band(20, 320, 960, 130, 'SYSTEM 1 · H-JEPA, 3 LEVELS (FROZEN)')
    h += box(40, 72, 170, 84, 'Belief', 'q(place, ctx)', 'context or rule')
    h += box(260, 72, 180, 84, 'Plan', 'G(π) = risk + amb', '− novelty − info gain', T)
    h += box(490, 72, 170, 84, 'Choose', 'softmax(−γG)', '→ go to place j', T)
    h += box(710, 72, 250, 84, 'Exemplar', 'goal = frame of j', 'ant settled at j (z1, z2, z3)')
    h += f'<rect x="250" y="218" width="530" height="70" rx="8" fill="none" stroke="{T}" stroke-width="1.6"/>'
    for x, t, s in ((262, 'a · A counts', 'what the cue means'), (434, 'd · D counts', 'context prior'), (606, 'ln p(o | m_k)', 'rules · Occam commit')):
        h += f'<rect x="{x}" y="228" width="160" height="52" rx="7" fill="{BX}" stroke="{W}" stroke-width="1.6"/><text x="{x+80}" y="250" text-anchor="middle" font-family="{SANS}" font-size="13" font-weight="600" fill="{W}">{esc(t)}</text><text x="{x+80}" y="270" text-anchor="middle" font-family="{SANS}" font-size="11.5" fill="{MU}">{esc(s)}</text>'
    h += f'<rect x="40" y="222" width="170" height="70" rx="7" fill="{BX}" stroke="{AM}" stroke-width="1.6" stroke-dasharray="5 4"/>'
    h += f'<text x="125" y="246" text-anchor="middle" font-family="{SANS}" font-size="14.5" font-weight="600" fill="{AM}">Game master</text><text x="125" y="266" text-anchor="middle" font-family="{MONO}" font-size="12" fill="{W}">hidden ctx / rule</text><text x="125" y="284" text-anchor="middle" font-family="{SANS}" font-size="11.5" fill="{MU}">answers on arrival</text>'
    h += box(40, 352, 170, 84, 'Encoders', 'E1 → E2 → E3', 'pixels → z1, z2, z3')
    h += box(430, 352, 160, 84, 'L1 planner', '', 'primitive actions')
    h += box(615, 352, 160, 84, 'L2 planner', '', 'subgoals')
    h += box(800, 352, 160, 84, 'L3 planner', 'goal: frame of j', 'own planner (gd)')
    h += f'<rect x="40" y="480" width="920" height="60" rx="8" fill="{BX}" stroke="{W}" stroke-width="1.4"/><text x="500" y="515" text-anchor="middle" font-family="{SANS}" font-size="14.5" font-weight="600" fill="{W}">Visual AntMaze-medium · T at the junction · one long life, no reset between walks</text>'
    h += arr('M212 114 H256', 'w', i) + arr('M442 114 H486', 't', i) + arr('M662 114 H706', 't', i)
    h += arr('M880 158 V348', 'w', i, 'goal image', 890, 256)
    h += arr('M798 394 H779', 'w', i) + arr('M613 394 H594', 'w', i)
    h += arr('M510 438 V476', 'w', i, 'actions', 520, 462)
    h += arr('M125 478 V440', 'w', i, 'pixels', 135, 466)
    h += arr('M125 220 V160', 'a', i, 'o: cue, food, colour, feedback', 135, 186)
    h += arr('M515 216 V160', 't', i, 'counts', 525, 196)
    h += f'<path d="M400 18 H880 V68" fill="none" stroke="{W}" stroke-width="1.4" marker-end="url(#{i}w)"/><path d="M400 18 V68" fill="none" stroke="{W}" stroke-width="1.4"/>'
    h += f'<text x="640" y="13" text-anchor="middle" font-family="{SANS}" font-size="12" fill="{MU}">walk failed → System 2 is told where the ant really is, and decides again</text>'
    return h


def pm():
    i = 'pw'; h = defs(i)
    h += band(20, 40, 960, 130, 'SYSTEM 2 · PLACE MAP (STARTS EMPTY IN EVERY MAZE)')
    h += band(20, 190, 960, 110, 'LEVEL 2 · ONE HOP (LEARNED, 1,900 MAZES)')
    h += band(20, 320, 960, 130, 'SYSTEM 1 · MANY-MAZE JEPA (FROZEN)')
    h += box(40, 72, 190, 84, 'Where am I?', 'min_k ‖z − z_k‖', '< 0.45 hop → place k')
    h += box(260, 72, 200, 84, 'Map', 'places × 4 sides', 'guessed vs lived')
    h += box(490, 72, 220, 84, 'Value of a side', '(b·new + ½H(b)) / (1+cost)', 'curiosity half of AIF', T)
    h += box(740, 72, 220, 84, 'Choose', 'argmax value', '→ route ≤ 3 places ahead', T)
    h += box(262, 214, 236, 76, 'Belief a side opens', 'b = (g + through)', '/ (1 + through + stuck)')
    h += box(540, 214, 200, 76, 'Hop model', 'f(z, side) → p, ẑ', 'opens? what is there?', T)
    h += box(770, 214, 190, 76, 'Target', 'z* = z_k or ẑ', 'known place or new side')
    h += f'<rect x="40" y="214" width="190" height="76" rx="7" fill="{BX}" stroke="{AM}" stroke-width="1.6" stroke-dasharray="5 4"/>'
    h += f'<text x="135" y="240" text-anchor="middle" font-family="{SANS}" font-size="14.5" font-weight="600" fill="{AM}">Unseen maze</text><text x="135" y="260" text-anchor="middle" font-family="{MONO}" font-size="12" fill="{W}">walls hidden</text><text x="135" y="278" text-anchor="middle" font-family="{SANS}" font-size="11.5" fill="{MU}">only pictures come back</text>'
    h += box(40, 352, 190, 84, 'Encoder', 'DINOv2 → proj', 'picture → z ∈ ℝ³⁸⁴')
    h += box(270, 352, 200, 84, 'Predictor', 'z_t+1 = F(z_≤t, a)', 'transformer · history 3')
    h += box(510, 352, 210, 84, 'Steering (MPC)', 'min Σ_t ‖ẑ_t − z*‖²', 'all 5 imagined steps', T)
    h += box(760, 352, 200, 84, 'Spread floors', 'SVReg-style', 'across and within mazes')
    h += f'<rect x="40" y="480" width="920" height="60" rx="8" fill="{BX}" stroke="{W}" stroke-width="1.4"/><text x="500" y="515" text-anchor="middle" font-family="{SANS}" font-size="14.5" font-weight="600" fill="{W}">PointMaze · random mazes never seen in training · camera from above</text>'
    h += arr('M232 114 H256', 'w', i) + arr('M462 114 H486', 't', i) + arr('M712 114 H736', 't', i)
    h += arr('M850 158 V210', 't', i)
    h += arr('M640 212 V160', 'w', i, 'guesses', 650, 190)
    h += arr('M380 212 V160', 'w', i, 'through / stuck', 390, 190)
    h += arr('M865 292 V348', 't', i, 'z*', 875, 326)
    h += arr('M615 438 V476', 'w', i, '5 small moves', 625, 462)
    h += arr('M135 478 V440', 'w', i, 'picture', 145, 466)
    h += arr('M135 350 V292', 'a', i)
    h += arr('M232 394 H266', 'w', i) + arr('M472 394 H506', 'w', i)
    h += arr('M100 350 C 100 330 100 175 110 160', 'w', i, 'z now', 20, 330)
    h += f'<text x="500" y="22" text-anchor="middle" font-family="{SANS}" font-size="12" fill="{MU}">knowledge goes up · decisions go down · one decision = one experiment</text>'
    return h


for name, f in (('ant', ant), ('pm', pm)):
    open(sys.argv[1] + f'/wiring_{name}.svg', 'w', encoding='utf-8').write(f())
