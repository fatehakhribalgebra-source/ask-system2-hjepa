"""Writes sections 15-17 (Designs 1, 2, 3) of math_approach.html, figures included. Edit the text HERE, not in the page:
running this replaces everything between the <!-- ult: --> markers. Safe to run again. Design 3 is in make_design3.py.
Also writes designs_preview.html in the temp folder; open it and look for OVERFLOW 0 at the bottom (no text outside a box).
python -X utf8 docs/design/make_designs_15_17.py
"""
import re, tempfile
from pathlib import Path
HERE=Path(__file__).resolve().parent; P=HERE/'math_approach.html'
class Fig:
    def __init__(s,pre): s.b=[];s.l=[];s.o=[];s.p=pre
    def band(s,y,h,t): s.b.append(f'<rect class="pg-band" x="16" y="{y}" width="1000" height="{h}" rx="8"/><text class="u-ph" x="32" y="{y+26}">{t}</text>')
    def sub(s,x,y,t,a='start',c='sub'): s.o.append(f'<text class="{c}" x="{x}" y="{y}" text-anchor="{a}">{t}</text>')
    def box(s,x,y,w,h,c,title,*lines):
        n=1+len(lines); st=19; y0=y+(h-st*(n-1))/2+4
        t=f'<g class="bx"><rect class="{c}" x="{x}" y="{y}" width="{w}" height="{h}" rx="5"/><text class="pg-tb" x="{x+w/2:g}" y="{y0:g}" text-anchor="middle">{title}</text>'
        for i,q in enumerate(lines):
            k='sub'
            if q[0]=='$': k,q='pg-m',q[1:]
            t+=f'<text class="{k}" x="{x+w/2:g}" y="{y0+st*(i+1):g}" text-anchor="middle">{q}</text>'
        s.o.append(t+'</g>')
    def ar(s,d,c='',both=False,dash=False):
        cl={'':'ln','n':'pg-ln-n','h':'u-lh','b':'u-lb'}[c]
        s.l.append(f'<path class="{cl}" d="{d}" marker-end="url(#{s.p}{c})"'+(f' marker-start="url(#{s.p}{c})"' if both else '')+(' stroke-dasharray="5 4"' if dash else '')+'/>')
    def svg(s,h,label):
        m=''.join(f'<marker id="{s.p}{k}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" class="{c}"/></marker>' for k,c in(('','arrowhead'),('n','pg-h-n'),('h','arrowhead-acc'),('b','pg-h-o')))
        return f'<svg viewBox="0 0 1040 {h}" role="img" aria-label="{label}">\n<defs>{m}</defs>\n'+'\n'.join(s.b+s.l+s.o)+'\n</svg>'
J,A,H,B='box','pg-new','u-hop','u-bol'

# ============================================================ design 1
f=Fig('u1')
f.band(12,466,'1 · TRAIN, THEN PRACTISE')
f.box(32,156,160,96,J,'Experience','frames + torques','from the agent’s own play')
for i,(t,q) in enumerate((('Level 3: E₃, F₃','tick = 20 env steps'),('Level 2: E₂, F₂','tick = 10 env steps'),('Level 1: E₁, F₁','tick = 5 env steps'))):
    f.box(236,52+i*54,210,42,J,t,q)
f.box(32,52,160,84,A,'Fit the trust rule','6 weights, from hops','in other mazes')
f.ar('M192,181 H234'); f.ar('M341,160 V150'); f.ar('M341,106 V96')
f.box(236,222,470,76,J,'H-JEPA loss, summed over levels, no stop-gradient','$‖F(z,a) − z′‖² + λ·SVReg + β·‖Δz_slow‖²','slow term on levels 2 and 3 only (Slow SVReg)')
f.ar('M420,222 V204')
f.box(490,60,230,116,H,'Store places as Hopfield patterns','k-means on real z₃, merged by BMR','$μ_s, Σ_s','+ one real example per place')
f.ar('M446,73 H488','h')
f.box(764,60,236,116,A,'Kernel prior','$b⁰ = ω[ r·1(s′=g)','$+ (1−r)·P̂(s′|s) ]','r = first guess: hops that work')
f.ar('M720,118 H762','n')
f.box(764,222,236,76,J,'Freeze the encoders','the places must not move','while the agent is awake')
f.ar('M706,260 H762')
f.sub(32,344,'PRACTICE: before any test','start','pg-th')
f.ar('M882,298 V318 H236 V354')
for x,q in zip((32,280,528,776),((B,'Ask for a nearby place','Boltzmann choice, no goal,','least-tried moves first'),(J,'The reflex tries','GD at levels 2 and 1, until','it arrives or times out'),(H,'Where did it land?','Hopfield recall gives s′','a timeout counts too'),(A,'Count the landing','$b(s′|s,g) += 1','hits and misses'))): f.box(x,356,224,92,*q)
f.ar('M256,402 H278','b'); f.ar('M504,402 H526'); f.ar('M752,402 H774','h'); f.ar('M888,448 V466 H144 V450','n')
cut=[len(q) for q in (f.b,f.l,f.o)]
f.ar('M520,312 V350'); f.sub(532,336,'world model, places, landing counts, trust rule')

f.band(352,470,'2 · INFERENCE (every tick)')
f.box(32,396,226,112,H,'Where am I? Hopfield recall','$q(s) ∝ e^(−½‖z₃−μ_s‖²)·prior','prior = last hop pushed through θ','$energy E(z) = surprise')
f.box(290,396,236,112,A,'What would each move cost?','$Q(s,g) = τ − η·W','$+ Σ θ_now(s′|s,g)·V(s′)','time − novelty + what remains')
f.box(558,396,222,112,B,'Where next? Boltzmann choice','$π(g|s) ∝ e^(−Q(s,g)/T)','places within one hop, plus one','option: H-JEPA’s own level 3 GD')
f.box(812,396,188,112,A,'Target z₃*','real example of place g','held until the hop lands','or times out')
f.ar('M258,452 H288','h'); f.ar('M526,452 H556','n'); f.ar('M780,452 H810','b')
for i,k in enumerate('₃₂₁'): f.box(32,548+i*64,160,46,J,f'Encoder E{k}',f'z{k}')
f.ar('M112,548 V510'); f.ar('M112,612 V596'); f.ar('M112,676 V660'); f.ar('M112,754 V724')
f.box(812,548,188,76,J,'Level 2 planner: GD','$min ‖ẑ₃ − z₃*‖²','gives z₂*'); f.box(812,648,188,74,J,'Level 1 planner: GD','$min ‖ẑ₂ − z₂*‖²','gives torques')
f.ar('M906,508 V546'); f.ar('M906,624 V646'); f.ar('M906,722 V754')
f.box(32,756,968,48,J,'World','run the torques, see the next frame')
f.box(290,548,236,60,J,'Goal image','same encoders → goal places, V = 0'); f.ar('M408,548 V510')
f.box(558,548,222,60,A,'Does the old map still hold?','$trust p(s,g) → θ_now'); f.ar('M669,548 V528 H470 V510','n')
# mini map
pl=dict(a=(300,690),b=(372,650),c=(385,722),d=(462,676),e=(540,640),g=(612,676),h=(530,722),i=(690,650))
for u,v in('ab','ac','bd','cd','de','dh','eg','hg','gi','cb','ei'):
    (x1,y1),(x2,y2)=pl[u],pl[v]; f.l.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="currentColor" stroke-width="1" opacity=".3"/>')
for k,(x,y) in pl.items():
    f.o.append(f'<circle class="{"place-goal" if k=="i" else "place"}" cx="{x}" cy="{y}" r="15"/>')
f.ar('M315,682 L356,659','b'); f.ar('M314,696 L369,716','n',dash=True)
f.sub(300,695,'s','middle',''); f.sub(372,655,'g','middle',''); f.sub(385,727,'s′','middle','')
f.sub(690,654,'goal','middle','lab')
f.ar('M520,822 V862'); f.sub(532,846,'each finished hop (s, g, s′) and every real z')

f.band(864,342,'3 · CONTINUAL LEARNING')
f.sub(32,914,'AWAKE: after every hop','start','pg-th'); X=[32,280,528,776]; w=224
f.box(X[0],926,w,92,A,'Did the old map hold?','$S += c,  F += 1 − c','c = how well θ explains s′')
f.box(X[1],926,w,92,H,'New place?','$E(z) &gt; ε','keep z in a buffer until sleep')
f.box(X[2],926,w,92,B,'Set the temperature','hops land as planned: T falls','hops fail: T rises, explore more')
f.box(X[3],926,w,92,J,'Adapt the reflex','one gradient step on F₁ and F₂','encoders stay frozen')
f.sub(32,1058,'ASLEEP','start','pg-th')
f.box(X[0],1070,w,110,H,'Rebuild the places','add the buffer, merge by BMR,','recount b, each live hop × c')
f.box(X[1],1070,w,110,B,'Dream','F₃ imagines untried moves,','sampled from π at high T')
f.box(X[2],1070,w,110,A,'Dreams go in the prior','$b⁰ only, with small mass ω','never counted as a real hop')
f.box(X[3],1070,w,110,J,'Protect old worlds','E(z) stays high or p stays low:','open a new map, keep the old')
f.ar('M144,1018 V1068','h'); f.ar('M256,1125 H278','h'); f.ar('M504,1125 H526','b'); f.ar('M392,1018 V1040 H200 V1068','h')
f.ar('M1016,1035 H1030 V587 H1018','n')
for q,c in zip((f.b,f.l,f.o),cut): q[c:]=['<g transform="translate(0,166)">',*q[c:],'</g>']
F1=f.svg(1386,'Design 1 in three phases. Train: H-JEPA is trained on the agent’s own play with Slow SVReg, places are stored as Hopfield patterns and a kernel prior is built. Then the agent practises: it asks its reflex for nearby places and counts where it lands. Inference: encoders give z3, Hopfield recall finds the place, expected cost is computed, a Boltzmann choice picks the next place, and H-JEPA levels 2 and 1 reach it by gradient descent. A trust rule says whether the old landings still hold in this world. Continual learning: awake, real hops update the trust; asleep, places are rebuilt and dreams enter the prior only.')

# ============================================================ design 2
f=Fig('u2')
f.band(12,352,'1 · TRAIN, BOTTOM-UP: ONE BLOCK AT A TIME')
X3=[32,364,696]; w=304
sp=[('Block 1: the body','E₁: 3 frames → z₁','$F₁(z₁, torques) → ẑ₁','SVReg','data: the agent’s own play'),
    ('Block 2: short moves','E₂: 4 steps of z₁ → z₂','$F₂(z₂, g₁) → ẑ₂','Slow SVReg','data: real tries, hits and misses'),
    ('Block 3: long moves','E₃: 4 steps of z₂ → z₃','$F₃(z₃, g₂) → ẑ₃','Slow SVReg','data: real tries, hits and misses')]
for x,q in zip(X3,sp): f.box(x,52,w,118,J,*q)
for k,x in enumerate(X3): f.box(x,194,w,56,H,f'Hopfield memory {k+1}',f'$patterns μ{"¹²³"[k]}: places of z{"₁₂₃"[k]}')
for x in X3: f.ar(f'M{x+152},170 V192','h')
f.ar('M336,111 H362'); f.ar('M668,111 H694')
f.box(174,282,352,66,B,'Coupling J₂: which g₁ leads to which g₂','$J₂ = −½‖F₂(z₂,g₁) − μ²(g₂)‖² + W₂')
f.box(550,282,352,66,B,'Coupling J₃: which g₂ leads to which g₃','$J₃ = −½‖F₃(z₃,g₂) − μ³(g₃)‖² + W₃')
f.ar('M260,250 V280','b'); f.ar('M440,250 V280','b'); f.ar('M600,250 V280','b'); f.ar('M800,250 V280','b')
f.ar('M520,364 V402'); f.sub(532,388,'three blocks and the couplings between them')

f.band(404,492,'2 · INFERENCE (every tick)')
f.box(474,444,222,40,J,'Goal image','encoded by every block')
Y=[512,612,712]; n=['₃','₂','₁']; s3=['³','²','¹']
for i,y in enumerate(Y):
    k=n[i]; u=s3[i]
    f.box(32,y,160,70,J,f'Encoder E{k}',['16 block-1 steps','4 block-1 steps','every step'][i])
    f.box(224,y,218,70,H,f'Recall: where am I?',f'$q{k}(s) ∝ e^(−½‖z{k}−μ{u}‖²)')
    if i<2: f.box(474,y,222,70,A,f'Cost G{k}(g{k})',f'$τ − ηW + Σθ{k}·V{k}')
    else: f.box(474,y,222,70,A,'Reach cost G₁(g₁)','can the body get there?')
    f.box(740,y,260,70,B,f'Boltzmann unit g{k}',['next long move','next short move','next place for the body'][i])
    f.ar(f'M192,{y+35} H222'); f.ar(f'M442,{y+35} H472','h'); f.ar(f'M696,{y+35} H738','n')
f.ar('M112,612 V584'); f.ar('M112,712 V684'); f.ar('M112,822 V784')
f.ar('M585,484 V510')
f.ar('M850,584 V610','b',True); f.ar('M850,684 V710','b',True)
f.sub(862,601,'J₃','start','pg-to'); f.sub(862,701,'J₂','start','pg-to')
f.sub(740,448,'All three units settle together:','start','sub'); f.sub(740,468,'P(g₁,g₂,g₃) ∝ e^(−E/T)','start','pg-m'); f.sub(740,488,'one sweep down, one sweep up','start','sub')
f.box(740,824,260,54,J,'MPC-GD, level 1 only','$min ‖ẑ₁ − z₁*(g₁)‖² → torques'); f.ar('M870,782 V822','b')
f.box(32,824,664,54,J,'World','run the torques, see the next frames'); f.ar('M740,851 H698')
f.ar('M520,896 V934'); f.sub(532,920,'asked for g, landed in s′: a hit or a miss at every level')

f.band(936,348,'3 · CONTINUAL LEARNING')
f.sub(32,986,'AWAKE: learn from what really happened','start','pg-th'); X=[32,280,528,776]; w=224
f.box(X[0],998,w,96,A,'Count, at every level','$b_ℓ(s′|s,g) += 1','real hops only')
f.box(X[1],998,w,96,B,'Positive phase','which lower place really','$led to which upper: P⁺')
f.box(X[2],998,w,96,H,'New pattern?','$E_ℓ(z_ℓ) &gt; ε','keep z in a buffer until sleep')
f.box(X[3],998,w,96,J,'Adapt the predictors','F₁ on torques, F₂ and F₃','on hits and misses')
f.sub(32,1132,'ASLEEP: settle with no world attached','start','pg-th')
f.box(X[0],1144,w,118,B,'Negative phase','let the units settle freely:','what the model expects','$P⁻')
f.box(X[1],1144,w,118,B,'Fix the couplings','$ΔW = κ·(P⁺ − P⁻)','strengthens what happened,','unlearns what it only dreamed')
f.box(X[2],1144,w,118,H,'Rebuild the places','block 1 first, then 2, then 3','merge by BMR','recount b from real hops')
f.box(X[3],1144,w,118,J,'Protect old worlds','E stays high: open a new map,','keep the old patterns,','share E and F')
f.ar('M256,1203 H278','b'); f.ar('M392,1094 V1142','b'); f.ar('M640,1094 V1142','h')
f.ar('M1016,1110 H1030 V647 H1018','n')
F2=f.svg(1298,'Design 2 in three phases. Train: three JEPA blocks are trained bottom-up, each with a Hopfield memory, and couplings join neighbouring blocks. Inference: every block recalls its place and computes its cost, three Boltzmann units settle together, and only level 1 uses gradient descent on torques. Continual learning: awake, the positive phase records real hits; asleep, the negative phase lets the units run free and the couplings are corrected by the difference.')

css='''/* ult:css */
figure .frame > svg .u-ph{font-size:13px;font-weight:700;letter-spacing:.06em}
figure .frame > svg .u-hop{fill:var(--accent);fill-opacity:.1;stroke:var(--accent);stroke-width:1.6}
figure .frame > svg .u-bol{fill:var(--prior);fill-opacity:.13;stroke:var(--prior);stroke-width:1.6}
figure .frame > svg .u-lh{stroke:var(--accent);stroke-width:1.8;fill:none}
figure .frame > svg .u-lb{stroke:var(--prior);stroke-width:1.8;fill:none}
/* ult:cssend */
'''
key='<span class="key" style="background:var(--surface);border:1px solid currentColor"></span>JEPA and planners &nbsp; <span class="key" style="background:var(--nov)"></span>active inference &nbsp; <span class="key" style="background:var(--accent)"></span>Hopfield memory &nbsp; <span class="key" style="background:var(--prior)"></span>Boltzmann choice.'
exec(open(HERE/'make_design3.py',encoding='utf8').read())
html=rf'''<!-- ult:start -->
<h2 id="ultimate1"><span class="n">15</span>Design 1: active inference on H‑JEPA, complete</h2>
<div class="col">
<p>Section 14 made complete. H‑JEPA keeps its three levels, and its gradient planners at levels 2 and 1 stay as the reflex. System 2 replaces the level‑3 planner. The main change from v2 is that the action is now <strong>"go to place \(g\)"</strong>, and the agent learns where that command really takes it. This is a proposal; only the place map, the merge and the reflex contract have been run. The figure shows the finished design. It is built in <a href="#u1-stages">two stages</a>.</p>
</div>
<figure><div class="frame">
{F1}
</div><figcaption>{key} The green line on the right carries the updated map, kernel, trust and reflex back into inference. On the small map, amber is the move it chose and dashed is where it can also land.</figcaption></figure>
<div class="col">
<p><strong>Hopfield: where am I?</strong> A modern Hopfield network stores the places as patterns, and recall is a softmax over distance. v2's place posterior is already this step with one shared width. Design 1 adds a width per place, a prior from the last hop, and uses the energy as surprise:</p></div>
<div class="eq">\[
q(s\mid z)=\frac{{\pi_s\,\mathcal N(z;\mu_s,\Sigma_s)}}{{\sum_j\pi_j\,\mathcal N(z;\mu_j,\Sigma_j)}},\qquad
E(z)=-\ln\sum_s\pi_s\,\mathcal N(z;\mu_s,\Sigma_s),\qquad
\pi_s=\sum_{{s^-}}\theta^{{\text{{now}}}}(s\mid s^-,g^-)\,q(s^-)
\]</div>
<div class="col"><p><strong>Boltzmann: where next?</strong> The choice is a Boltzmann distribution over the places one hop away. Its free energy is the value:</p></div>
<div class="eq">\[
Q(s,g)=\tau(s,g)-\eta\,W(s,g)+\sum_{{s'}}\theta^{{\text{{now}}}}(s'\mid s,g)\,V(s'),\qquad
\pi(g\mid s)=\frac{{e^{{-Q(s,g)/T}}}}{{\sum_{{g'}}e^{{-Q(s,g')/T}}}},\qquad
V(s)=-T\ln\sum_g e^{{-Q(s,g)/T}}
\]</div>
<div class="col">
<p>\(\theta^{{\text{{now}}}}\) is where the agent expects to land in the world it is in now. It is built below from practice and trust. \(V=0\) at the goal places. With a goal, \(\eta\) is near 0. With no goal, novelty \(W\) (section 4's \(I_{{\mathrm{{Dir}}}}\)) drives exploration. Keep \(T\ln|\mathcal N(s)|\) below the smallest hop time, or having many options makes wandering look free.</p>
<p><strong>Practice: where the first counts come from.</strong> The train split shows movement, but never "I asked for \(g\) and landed in \(s'\)", so it holds no failed requests. Before any test the agent therefore plays in the maze with no task goal. It uses the same choice rule with novelty \(W\) switched on and a short look‑ahead, and carries on from wherever it lands. A hop ends when it reaches \(g\) or times out, and the place it is in then is \(s'\). The landing memory adds three sources:</p></div>
<div class="eq">\[
\bar\theta(s'\mid s,g)=\frac{{b^0(s'\mid s,g)+n_{{\text{{practice}}}}(s,g,s')+n_{{\text{{live}}}}(s,g,s')}}{{\sum_{{j}}\big[b^0(j\mid s,g)+n_{{\text{{practice}}}}(s,g,j)+n_{{\text{{live}}}}(s,g,j)\big]}}
\]</div>
<div class="col">
<p>Practice hops are real, so they are counts, and rule R1 holds. The prior \(b^0\) has small mass and mostly matters for moves never tried. Live hops enter \(n_{{\text{{live}}}}\) only during sleep, weighted by the credit \(c\) below, so \(\bar\theta\) is a slow memory. The raw practice stream is kept, so sleep can recount it when places change.</p>
<p id="u1-trust"><strong>Trust: does the old map still hold here?</strong> After practice a corridor has many recorded hits. If it closes, a few misses barely move \(\bar\theta\). So a second, fast memory holds only what happened in the present world: \(S\) for hops that went as practice said, \(F\) for hops that did not. It is emptied for each new world. The rule is the one in <code>system2/level2.py</code> (its "level 2" is not H‑JEPA's level 2):</p></div>
<div class="eq">\[
p(s,g)=\sigma\big(w_0+w_1\ln(1{{+}}F_{{sg}})+w_2\ln(1{{+}}S_{{sg}})+w_3\ln(1{{+}}F^{{\text{{near}}}}_{{sg}})+w_4\ln(1{{+}}S^{{\text{{near}}}}_{{sg}})+w_5\,\mathrm{{logit}}\,f_{{\text{{world}}}}\big)
\]
\[
\theta^{{\text{{now}}}}(s'\mid s,g)=p(s,g)\,\bar\theta(s'\mid s,g)+\big(1-p(s,g)\big)\,u_s(s')
\]</div>
<div class="col">
<p>"Near" adds up the hops beside this one, because one wall blocks several. \(f_{{\text{{world}}}}\) is the share of all hops that failed here. \(u_s\) is where a blocked hop ends: mostly still in \(s\), with a little mass on the places beside it. The six weights \(w\) are fitted in other mazes, so they are a rule and not a map.</p>
<p><strong>It contains the old rule.</strong> If hops land exactly on \(g\), a blocked hop stays in \(s\), and \(T\to0\), the best hop satisfies \(V(s)=\tau+p\,V(g)+(1-p)\,V(s)\). That gives \(V(s)=V(g)+\tau/p\), the route cost <code>level2.py</code> already uses, with \(\tau\) as its base cost. Example: a corridor costs 1 and the detour costs 4. At \(p=0.9\) the corridor costs 1.1 and is taken. At \(p=0.2\) it costs 5 and the agent takes the detour.</p>
<p><strong>What counts as a miss.</strong> A miss is evidence of change only if practice did not expect it. After each hop the old map gets credit \(c\):</p></div>
<div class="eq">\[
c=\frac{{p\,\bar\theta(s'\mid s,g)}}{{p\,\bar\theta(s'\mid s,g)+(1-p)\,u_s(s')}},\qquad S_{{sg}}\mathrel{{+}}=c,\qquad F_{{sg}}\mathrel{{+}}=1-c
\]</div>
<div class="col">
<p>Example, with \(p=0.9\), \(u_s(s)=1\), and the agent still in \(s\) at the timeout. If practice saw that 2 % of the time, \(c=0.15\): strong evidence that something changed. If practice saw it half the time, \(c=0.82\): the hop was always unreliable. This credit is new. <code>level2.py</code> records plain success or failure, so \(w\) must be fitted again.</p>
<p><strong>Cost of practice.</strong> \(K^*\) places × \(k\) neighbours × \(m\) tries. With \(K^*=192\), and assuming \(k=6\), \(m=5\) and 4 model steps per hop, that is 5,760 hops or 23,040 model steps. One 50‑task evaluation is at most 3,000, so practice costs roughly 8 evaluations. Here \(k\) is every place the agent may ask for. v2 now aims 3 places ahead, so \(k\) is larger: at \(k=20\) it is 76,800 model steps, about 26 evaluations. Measure \(k\) on the real map first.</p>
<p><strong>Keep the test fair.</strong> Practice never uses the test starts or goals, and its steps are reported. v2 must get the same practice data, to learn its \(\rho\). Otherwise a gain could come from the extra data and not from \(\theta\).</p>
<p><strong>What replaces what in v2:</strong> \(\bar\theta(s'\mid s,g)\) replaces \(\hat P\), and with the trust \(p\) it replaces \(\rho\). \(V\) replaces the single Dijkstra route and the hold rule F.</p>
</div>
<h3 id="u1-stages">Build order: two stages</h3>
<div class="col"><p>The finished design changes the planner and the world model together. Changing one at a time shows which of them caused a gain or a loss.</p>
<p><strong>Where to test (3 Dec results).</strong> With the map pointing 3 places ahead, v2 solves 50 of 50 tasks in the original maze (seed 42), so Design 1 cannot beat it there. The original maze only checks that nothing got worse. The real test is the <strong>closed maze</strong>: practise in the original maze, then wall off one corridor. v2 gets 46 % there, and 40 % with D (seed 42, each task alone, no practice), so there is room to improve.</p></div>
<div class="tbl"><table>
<thead><tr><th>Part</th><th>Stage 1: new planner only</th><th>Stage 2: add H‑JEPA</th></tr></thead>
<tbody>
<tr><td>Encoder</td><td>The lab model behind the 82 % run, unchanged: DINOv2 + projector, one level</td><td>H‑JEPA, three levels</td></tr>
<tr><td>Reflex</td><td>The same MPC‑GD, unchanged</td><td>GD at levels 2 and 1</td></tr>
<tr><td>Places</td><td>The same \(K^*=192\) map on \(z\), aiming up to 3 places ahead</td><td>Rebuilt on \(z_3\)</td></tr>
<tr><td>Planner</td><td><strong>New:</strong> \(\bar\theta\), the trust \(p\), \(V\) and the Boltzmann choice, with \(T\) near 0 when there is a goal</td><td>Same as stage 1, plus level‑3 GD as one extra option</td></tr>
<tr><td>Practice</td><td>Step 1b only. Run once, shared by every arm that learns from tries</td><td>Run again: new places and a new reflex make the old counts invalid</td></tr>
<tr><td>Check before any task</td><td>On held‑out practice hops, \(\bar\theta\) predicts the landing better than v2's \(\rho\). In changed mazes not used for fitting, \(\theta^{{\text{{now}}}}\) predicts it better than \(\bar\theta\)</td><td>The reflex reaches neighbouring places about as often as in stage 1</td></tr>
<tr><td>Compare</td><td>All 3 ahead: v2 (B + A + C); the same + D, with \(\rho\) from practice; v2 + the trust rule; Design 1 without trust (\(p=1\), live hops added to \(\bar\theta\) at once); Design 1</td><td>H‑JEPA with its own level‑3 GD; H‑JEPA + Design 1; the stage 1 winner</td></tr>
<tr><td>Go on if</td><td>In the closed maze, Design 1 beats all four others on both dev seeds. In the original maze it does not lose to v2</td><td>The same two mazes: H‑JEPA + Design 1 beats both others in the closed one, on both dev seeds</td></tr>
<tr><td>If not</td><td>If v2 + the trust rule does as well, landings were not the bottleneck: keep that simpler planner. If Design 1 without trust does as well, drop the trust</td><td>If the reflex check failed, the problem is H‑JEPA's lower levels, not the planner</td></tr>
</tbody></table></div>
<h3 id="u1-first">Stage 1 starts with v2 + trust</h3>
<div class="col"><p>Stage 1 has two steps. Step 1a adds only the trust rule to v2. It needs no practice and reuses <code>level2.py</code> with the weights already fitted, so it shows cheaply whether the rule survives real vision and real steering. Step 1b adds practice, \(\bar\theta\), \(V\) and the credit \(c\).</p></div>
<div class="tbl"><table>
<thead><tr><th>Step 1a</th><th>Plan</th></tr></thead>
<tbody>
<tr><td>Change</td><td>v2 (B + A + C), 3 places ahead, with every connection's cost divided by its trust \(p\). Nothing else changes</td></tr>
<tr><td>Recording</td><td>Plain success or failure, as in <code>level2.py</code>, written on the next connection of the route, as D does now</td></tr>
<tr><td>To build</td><td>An option in <code>eval_s2.py</code>; today only the logic test uses <code>level2.py</code>. The trust memory must follow the independent and lifelong modes</td></tr>
<tr><td>Compare</td><td>v2; v2 + D; v2 + trust. Original and closed maze, each task alone and lifelong, seeds 42 and 43</td></tr>
<tr><td>Extra check</td><td>v2 + trust with the place <em>told</em> from the simulator, closed maze, lifelong. It separates seeing from steering and is not a result to claim</td></tr>
<tr><td>Cost</td><td>At most 26 evaluations of about 9 minutes, so about 4 hours. Some v2 runs already exist</td></tr>
<tr><td>Go to 1b if</td><td>In the closed maze, lifelong, v2 + trust beats v2 and v2 + D on both seeds, and it does not lose to v2 in the original maze</td></tr>
<tr><td>If it fails, but works when told the place</td><td>Seeing is the problem. Fix place recognition before adding practice</td></tr>
<tr><td>If it fails even when told the place</td><td>The reflex or aiming 3 ahead is the problem. Fit \(w\) again on outcomes of the real reflex, then repeat once</td></tr>
</tbody></table></div>
<div class="col"><p><strong>What to expect.</strong> With the fitted weights, and if only this connection has been tried, its trust falls like this:</p></div>
<div class="tbl"><table>
<thead><tr><th>Misses so far</th><th>Trust \(p\)</th><th>Cost is multiplied by</th></tr></thead>
<tbody><tr><td>0</td><td>0.83</td><td>1.2</td></tr><tr><td>1</td><td>0.49</td><td>2.1</td></tr><tr><td>2</td><td>0.27</td><td>3.7</td></tr><tr><td>3</td><td>0.16</td><td>6.3</td></tr></tbody></table></div>
<div class="col"><p>So it takes a few misses to give up a corridor, and each one uses part of the 60 steps. That is why lifelong mode decides, and each task alone is only reported.</p>
<p><strong>What is not proven yet.</strong> The trust rule has only passed a logic test, where the agent was told its position and used a simple controller. Over ten tasks in the closed maze it went from 5 % to 63 %, while counting failures alone went from 2 % to 0 %. Three things are open:</p>
<ul>
<li><strong>Seeing.</strong> With the real encoder a wrong place looks like a miss, and could lower the trust for no reason. Step 1a checks this.</li>
<li><strong>Aiming 3 places ahead.</strong> A miss then does not say which connection on the way is blocked. The "near" terms may spread the blame well enough; this needs a check.</li>
<li><strong>Time.</strong> The trust starts empty, so it can do little inside one task. Expect the gain mainly in lifelong mode.</li>
</ul>
<p><strong>Memory during tests:</strong> run both modes of <code>eval_s2.py</code>. With each task alone, \(S\) and \(F\) are emptied before every task. In lifelong mode they are kept. The other parts of phase 3 stay off in both stages.</p></div>

<h2 id="ultimate2"><span class="n">16</span>Design 2: the Hopfield–Boltzmann pyramid, complete</h2>
<div class="col">
<p>The pyramid of section 11, with gradient descent kept only at level 1, where the actions are torques. Above it, an action is a place of the block below, so there is a finite list to choose from. The new part is that <strong>the levels decide together</strong>. In section 11 a goal only goes down. Here a lower block can push back when it cannot do what it is asked. Nothing of this has been run.</p>
</div>
<figure><div class="frame">
{F2}
</div><figcaption>{key} Amber double arrows are the couplings: the upper unit asks, the lower unit can refuse. The green line on the right carries the updated memories, counts and couplings back into inference.</figcaption></figure>
<div class="col"><p><strong>One energy for the whole pyramid.</strong> Each block contributes its own cost, and each pair of neighbours a coupling. The JEPA predictor gives the coupling its starting value, and \(W_\ell\) is what experience corrects:</p></div>
<div class="eq">\[
E(g_1,g_2,g_3)=\sum_{{\ell=1}}^{{3}}G_\ell(s_\ell,g_\ell)-\sum_{{\ell=2}}^{{3}}J_\ell(g_\ell,g_{{\ell-1}}),\qquad P(g_1,g_2,g_3)\propto e^{{-E/T}}
\]
\[
J_\ell(g_\ell,g_{{\ell-1}})=-\tfrac12\big\lVert F_\ell(z_\ell,g_{{\ell-1}})-\mu^\ell_{{g_\ell}}\big\rVert^2_{{\Sigma^{{-1}}}}+W_\ell[g_\ell,g_{{\ell-1}}]
\]</div>
<div class="col"><p>The units form a chain, so no slow sampling is needed. One sweep of messages down and one up gives the exact answer. \(M^\downarrow\) is what the block above wants, and \(M^\uparrow\) is what the block below can do:</p></div>
<div class="eq">\[
P(g_\ell)\propto e^{{-G_\ell(g_\ell)/T}}\;M^{{\downarrow}}_\ell(g_\ell)\;M^{{\uparrow}}_\ell(g_\ell),\qquad
M^{{\uparrow}}_\ell(g_\ell)=\sum_{{g_{{\ell-1}}}}e^{{\left(J_\ell(g_\ell,g_{{\ell-1}})-G_{{\ell-1}}(g_{{\ell-1}})\right)/T}}\,M^{{\uparrow}}_{{\ell-1}}(g_{{\ell-1}}),\quad M^\uparrow_1=1
\]</div>
<div class="col"><p><strong>Learning is the Boltzmann machine rule:</strong> what really happened, minus what the model expects by itself in the same situation.</p></div>
<div class="eq">\[
\Delta W_\ell[g_\ell,g_{{\ell-1}}]=\kappa\,\Big(P^{{+}}_{{\text{{awake}}}}(g_\ell,g_{{\ell-1}})-P^{{-}}_{{\text{{asleep}}}}(g_\ell,g_{{\ell-1}})\Big)
\]</div>
<div class="col"><p>This fits rule R1. Dreams are never counted as experience; here they are <em>subtracted</em>. The positive phase uses the places really reached, not the ones asked for.</p></div>

<h3>Designs 1 and 2 side by side</h3>
<div class="tbl"><table>
<thead><tr><th>Part</th><th>Design 1: on H‑JEPA</th><th>Design 2: pyramid</th></tr></thead>
<tbody>
<tr><td>World model</td><td>H‑JEPA, three levels trained together</td><td>Three JEPA blocks, trained bottom‑up</td></tr>
<tr><td>Gradient descent</td><td>Levels 1 and 2</td><td>Level 1 only</td></tr>
<tr><td>Upper action</td><td>Place \(g\) at level 3; H‑JEPA's 4‑d codes at level 2</td><td>A place of the block below, at every upper level</td></tr>
<tr><td>Hopfield</td><td>One memory, on \(z_3\)</td><td>One memory per block</td></tr>
<tr><td>Boltzmann</td><td>Chooses the next place</td><td>Joins all levels, and learns the couplings</td></tr>
<tr><td>Can a lower level refuse?</td><td>Only after failed hops, through the trust \(p\) and \(\theta\)</td><td>Yes, before moving, through \(J\)</td></tr>
<tr><td>Main risk</td><td>Few real tries per pair \((s,g)\), so practice must cover the moves that matter</td><td>Upper blocks need live data, and the lower ones must work first</td></tr>
<tr><td>First test</td><td><a href="#u1-first">Step 1a</a>: v2 + trust against v2 and v2 + D, no practice. Then step 1b: Design 1 with and without trust, against v2, v2 + D and v2 + trust, with the same practice data. Closed maze, two dev seeds</td><td>Two blocks with joint settling against the same two blocks with goals passed down only</td></tr>
</tbody></table></div>
{D3}<!-- ult:end -->
'''
refs='''<!-- ult:refs --><li>H. Ramsauer et al. <em>Hopfield Networks is All You Need.</em> arXiv:2008.02217, 2020. Modern Hopfield recall as a softmax over stored patterns.</li>
<li>D. Ackley, G. Hinton, T. Sejnowski. <em>A learning algorithm for Boltzmann machines.</em> Cognitive Science 9(1):147–169, 1985. The positive and negative phases.</li>
<li>J. Hopfield, D. Feinstein, R. Palmer. <em>'Unlearning' has a stabilizing effect in collective memories.</em> Nature 304:158–159, 1983.</li>
<li>K. Friston et al. <em>Active Inference, Curiosity and Insight.</em> Neural Computation 29(10):2633–2683, 2017. The three-ball game: curiosity about hidden rules.</li><!-- ult:refsend -->
'''
li='''    <!-- ult:li --><li><strong>The three complete designs</strong>: active inference on H‑JEPA (<a href="#ultimate1">section 15</a>), the Hopfield–Boltzmann pyramid (<a href="#ultimate2">section 16</a>), and many maps with curiosity for mazes never seen before (<a href="#ultimate3">section 17</a>). Each has one figure covering training, inference and continual learning.</li><!-- ult:liend -->
'''
raw=open(P,encoding='utf8',newline='').read(); nl='\r\n' if '\r\n' in raw else '\n'; t=raw.replace('\r\n','\n')
t=re.sub(r'<!-- ult:start -->.*?<!-- ult:end -->\n','',t,flags=re.S); t=re.sub(r'/\* ult:css \*/.*?/\* ult:cssend \*/\n','',t,flags=re.S)
t=re.sub(r'<!-- ult:refs -->.*?<!-- ult:refsend -->\n','',t,flags=re.S); t=re.sub(r' *<!-- ult:li -->.*?<!-- ult:liend -->\n','',t,flags=re.S)
def once(a,b):
    global t; assert t.count(a)==1,(a,t.count(a)); t=t.replace(a,b)
once('<h2>Sources</h2>',html+'<h2>Sources</h2>'); once('</style>',css+'</style>')
i=t.rindex('</ol>'); t=t[:i]+refs+t[i:]
k=t.index('<a href="#paths">section 13</a>'); k=t.index('\n',k)+1; t=t[:k]+li+t[k:]
open(P,'w',encoding='utf8',newline='').write(t.replace('\n',nl))
# preview + overflow check
st=re.search(r'<style>.*?</style>',t,re.S).group(0); mj=t[t.index('<script>\nwindow.MathJax') if '<script>\nwindow.MathJax' in t else t.rindex('<script',0,t.index('window.MathJax')):]; mj=mj[:mj.index('async></script>')+len('async></script>')]
chk='''<pre id=r></pre><script>addEventListener('load',()=>setTimeout(()=>{let o=[];document.querySelectorAll('g.bx').forEach(g=>{let r=g.querySelector('rect').getBBox();g.querySelectorAll('text').forEach(x=>{let b=x.getBBox();if(b.x<r.x+5||b.x+b.width>r.x+r.width-5||b.y<r.y||b.y+b.height>r.y+r.height)o.push(x.textContent+' | '+Math.round(b.width)+'/'+r.width)})});r.textContent='OVERFLOW '+o.length+'\\n'+o.join('\\n')},2500))</script>'''
fonts=re.search(r'<link rel="stylesheet"[^>]*>',t).group(0)
open(Path(tempfile.gettempdir())/'designs_preview.html','w',encoding='utf8').write('<!doctype html><html data-theme=light><meta charset=utf8>'+fonts+st+mj+'<main style="max-width:1100px">'+html+'</main>'+chk)
