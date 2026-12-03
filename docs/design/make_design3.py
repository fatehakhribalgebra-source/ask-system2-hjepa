# Design 3 (section 17): figure and text. Run by make_designs_15_17.py, not alone.
f=Fig('u3'); X=[32,280,528,776]; w=224
f.band(12,172,'1 · TRAIN, ACROSS MANY MAZES')
f.box(X[0],52,w,88,J,'Many mazes','the agent’s own play','in a different maze each time')
f.box(X[1],52,w,88,J,'Level 1: the world model','encoder + predictor, then frozen','one latent, no h')
f.box(X[2],52,w,88,H,'Shared places','the same list in every maze','readout z → place')
f.box(X[3],52,w,88,A,'Level 3: general rules','$p_φ(m)','how mazes are usually built')
f.ar('M256,96 H278'); f.ar('M504,96 H526','h'); f.ar('M144,140 V164 H888 V142','n')
f.ar('M520,184 V222'); f.sub(532,208,'world model, places, general rules')

f.band(224,424,'2 · IN A NEW MAZE: PLAY AND FIND THE MAP')
f.box(X[0],266,w,96,A,'Start: the ball','$p(m) = (1−ε)·p_φ(m) + ε·flat','every map is possible,','usual ones weigh more')
f.box(X[1],266,w,96,A,'Level 2: many maps at once','$m₁ … m_N, weights w₁ … w_N','about 1,000 whole maps')
f.box(X[2],266,w,96,A,'What would each try teach?','$I(g) = H[mix] − mean H','large where the maps disagree')
f.box(X[3],266,w,96,B,'Where next? Boltzmann choice','$π(g) ∝ e^(−G/T)','$G = travel + τ − η·I','with a goal: the cheapest route')
f.ar('M256,314 H278','n'); f.ar('M504,314 H526','n'); f.ar('M752,314 H774','n')
f.box(X[0],408,w,92,H,'Seen this maze before?','Hopfield recall of stored maps','that fit the play so far'); f.ar('M144,408 V364','h')
f.box(X[3],408,w,92,J,'Level 1 reflex: MPC‑GD','steer to place g','until it lands or times out'); f.ar('M888,362 V406','b')
base=['..#...','......','#..##.','...#..','.#....','....#.']
var=[{},{(1,3):1,(4,4):1},{(1,3):1,(3,1):1}]
for n,(v,wt) in enumerate(zip(var,('0.5','0.3','0.2'))):
    x0=414+n*112; y0=392
    f.o.append(f'<rect x="{x0}" y="{y0}" width="84" height="84" fill="none" stroke="currentColor" stroke-width="1.2" opacity=".6"/>')
    for r in range(6):
        for c in range(6):
            if base[r][c]=='#' or (r,c) in v: f.o.append(f'<rect x="{x0+c*14}" y="{y0+r*14}" width="14" height="14" fill="currentColor" opacity=".55"/>')
    f.o.append(f'<rect x="{x0+42}" y="{y0+14}" width="14" height="14" fill="none" stroke="var(--prior)" stroke-width="3"/>')
    f.sub(x0+42,494,f'w = {wt}','middle','sub')
f.sub(568,516,'a sketch: try the amber square, the maps disagree there','middle')
f.box(X[0],540,w,92,B,'Too few good maps left?','copy good ones, change a cell,','keep what fits all the play')
f.box(X[1],540,w,92,A,'Reweight the maps','$w_n ∝ w_n · p(o | m_n)','a wrong map fades, never to 0')
f.box(X[2],540,w,92,H,'Where did it land?','readout gives the place','$o = through or blocked')
f.box(X[3],540,w,92,J,'World','run the torques,','see the next frame')
f.ar('M888,500 V538'); f.ar('M776,586 H754'); f.ar('M528,586 H506','h'); f.ar('M280,586 H258','b',True); f.ar('M330,540 V364','n')
f.ar('M520,648 V686'); f.sub(532,672,'the map it ended with, and all real tries')

f.band(688,172,'3 · CONTINUAL LEARNING')
f.box(X[0],730,w,104,H,'Store the finished map','one Hopfield pattern per world','known cells only')
f.box(X[1],730,w,104,A,'Asleep: learn the rules','update p_φ from stored real maps','slowly, over many worlds')
f.box(X[2],730,w,104,B,'Asleep: dream new mazes','sample m from p_φ','practise choosing, never counted')
f.box(X[3],730,w,104,J,'Did the maze change?','all maps fit badly: new ball','and keep the old map')
f.ar('M256,782 H278','h'); f.ar('M504,782 H526','n')
f.ar('M1016,774 H1030 V436 H1018','n')
F3=f.svg(872,'Design 3 in three phases. Train across many mazes: a world model, a list of places shared by all mazes, and general rules about how mazes are built. In a new maze: start with every map possible, keep about a thousand whole maps with weights, compute what each try would teach, choose by Boltzmann, let the reflex try it, and reweight the maps by what happened. Continual learning: store the finished map, learn the general rules from real maps while asleep, dream new mazes for practice only, and start again when the maze has changed.')

D3=rf'''
<h2 id="ultimate3"><span class="n">17</span>Design 3: many maps and curiosity</h2>
<div class="col">
<p>Designs 1 and 2 start from a map. Design 3 starts in a maze it has never seen, with <strong>no map</strong>. It keeps many possible maps at once, like a ball where every map is still possible. Each try removes the maps that were wrong. Curiosity picks the try that should remove the most. Nothing of this has been run.</p>
</div>
<figure><div class="frame">
{F3}
</div><figcaption>{key} The green line on the right carries the stored maps and the better rules into the next maze. The weights in the three small maps are made up.</figcaption></figure>
<div class="col">
<p><strong>Three speeds.</strong> Level 1 learns how the body moves, once. Level 2 learns <em>this</em> maze, in a few tries. Level 3 learns how mazes are usually built, slowly, over many mazes. (These are not H‑JEPA's three levels.) The reflex uses the world model's own latent: no \(h\), because \(h\) stores one maze inside the latent, and the maze is level 2's job.</p>
<p><strong>The ball.</strong> A map \(m\) says open or wall for each place. Our mazes have 36 inner cells, so there are \(2^{{36}}\), about 69 billion maps. The start mixes the general rules with a flat part:</p></div>
<div class="eq">\[
p(m)=(1-\varepsilon)\,p_\varphi(m)+\varepsilon\,2^{{-36}},\qquad
p(m\mid o_{{1:t}})\propto p(m)\prod_{{i=1}}^{{t}}p(o_i\mid m,s_i,g_i)
\]</div>
<div class="col">
<p>The rules make it fast. The flat part keeps it open: a maze that breaks the rules can still win. The outcome \(o\) is "through" or "blocked". The error rates of \(p(o\mid m,s,g)\) must be measured with the real reflex, because a failed try can also be bad steering or a wrongly recognised place.</p>
<p><strong>Curiosity is not "make the biggest map".</strong> It is a competition between maps. A try is worth as much as the maps disagree about it:</p></div>
<div class="eq">\[
I(g)=H\Big[\sum_n w_n\,p(o\mid m_n,g)\Big]-\sum_n w_n\,H\big[p(o\mid m_n,g)\big]
\]</div>
<div class="tbl"><table>
<thead><tr><th>Share of map weight that says "open"</th><th>One try teaches (5 % error both ways)</th></tr></thead>
<tbody><tr><td>50 %</td><td>0.71 bits</td></tr><tr><td>80 %</td><td>0.49 bits</td></tr><tr><td>95 %</td><td>0.17 bits</td></tr><tr><td>100 %</td><td>0 bits</td></tr></tbody></table></div>
<div class="col">
<p>So curiosity stops by itself when the maps agree. Learning all 36 cells from a flat ball takes, on average, at least \(36/0.71\approx 50\) tries. A task with a goal needs much less, only the cells that decide the route.</p>
<p><strong>Expected free energy does not need a ready map.</strong> It needs a <em>belief</em> about the map. The belief gives both the expected cost and the expected learning:</p></div>
<div class="eq">\[
G(g)=\underbrace{{\text{{travel}}(s\to g)+\tau(g)}}_{{\text{{time}}}}-\eta\,\underbrace{{I(g)}}_{{\text{{what it teaches about the map}}}},\qquad
\pi(g)\propto e^{{-G(g)/T}},\qquad
\text{{cost}}(s,g)=\frac{{\tau(s,g)}}{{\bar p(s,g)}},\quad \bar p=\sum_n w_n\,[\,m_n\text{{ says open}}\,]
\]</div>
<div class="col">
<p>Travel is included so that the agent goes to far places at the edge of what it knows. Our AntMaze agent in November stayed within about 3 units of home. With a goal, the agent follows the cheapest route, and \(\bar p\) does the job of the trust \(p\) in <a href="#u1-trust">Design 1</a>. The difference is that \(\bar p\) can also <em>add</em> a connection that was never in the map. The trust rule can only remove one.</p></div>
<h3>The same idea as the three‑ball game</h3>
<div class="tbl"><table>
<thead><tr><th></th><th>Three balls (Friston et al., arXiv:2512.21129; its equations are in section 6)</th><th>Design 3</th></tr></thead>
<tbody>
<tr><td>Hidden now</td><td>The colours of the balls</td><td>The walls of this maze</td></tr>
<tr><td>Hidden rule, the same every time</td><td>Which ball gives the answer (81 possible rules)</td><td>How mazes are built</td></tr>
<tr><td>One action</td><td>Look at one ball</td><td>Try one move</td></tr>
<tr><td>Curiosity</td><td>Look where the rules disagree</td><td>Try where the maps disagree</td></tr>
<tr><td>Insight</td><td>One rule is left, so it commits</td><td>One map has nearly all the weight, so it stops exploring</td></tr>
<tr><td>What is easier there</td><td>The 81 rules are given and can all be checked</td><td>Too many maps to list, so we keep a sample</td></tr>
</tbody></table></div>
<h3>How the maps are kept</h3>
<div class="col"><ul>
<li><strong>First version:</strong> about 1,000 whole maps with weights. When few good ones are left, copy them, change one or two cells, and accept the change with the usual Metropolis rule on all the play so far. Without this step the sample dies out, because 1,000 maps is almost nothing out of 69 billion.</li>
<li><strong>Hopfield:</strong> finished maps are stored as patterns. In a new maze, the ones that fit the play so far join the sample. A maze seen before should then come back after a few tries.</li>
<li><strong>Later:</strong> a network that completes a partly known map, trained on many real mazes.</li>
</ul>
<p><strong>When whole maps are really needed.</strong> With a flat ball, and tries that test one cell each, the cells are independent. Then one probability per cell gives exactly the same answer, and 1,000 maps are wasted work. Whole maps pay off in two cases: the mazes have structure, so one wall tells about others; or one try crosses several cells, as when v2 aims 3 places ahead, so the blame must be shared. "One number per cell" is therefore the baseline to beat.</p></div>
<h3 id="u3-prior">A warning about our mazes</h3>
<div class="col"><p>I measured how much structure the 2,000 training mazes have. <strong>Almost none between neighbours.</strong> Our generator drops walls at random and only keeps the free space connected.</p></div>
<div class="tbl"><table>
<thead><tr><th>Measured on the 2,000 training mazes</th><th>Value</th></tr></thead>
<tbody>
<tr><td>Uncertainty of one cell, alone</td><td>0.915 bits</td></tr>
<tr><td>The same, when three neighbours are known</td><td>0.886 bits</td></tr>
<tr><td>All 36 cells, flat ball</td><td>36 bits</td></tr>
<tr><td>All 36 cells, knowing how often each is a wall</td><td>33 bits</td></tr>
</tbody></table></div>
<div class="col"><p>So here "corridors continue" is a nearly useless rule, and knowing how often each cell is a wall saves only about 4 of the 50 tries. That the free space is connected, and that there are 8 to 16 walls, adds something more that I have not measured. To show much value, level 3 needs mazes with corridors and rooms.</p></div>
<h3 id="u3-test">First test: logic only</h3>
<div class="col"><p>No vision and no MPC‑GD: the agent is told its place and uses the simple controller, as in the trust test. This shows whether the idea is worth connecting to the world model.</p></div>
<div class="tbl"><table>
<thead><tr><th>Question</th><th>Compare</th><th>Measure</th></tr></thead>
<tbody>
<tr><td>Does curiosity find the map faster? (no goal)</td><td>Random play; go to the nearest untried place; \(I\) with one number per cell; \(I\) with whole maps</td><td>Moves until 95 % of the reachable cells are right</td></tr>
<tr><td>Does it help with goals?</td><td>v2; v2 + trust; Design 3. Ten tasks in a row</td><td>Success per task, 1 to 10</td></tr>
<tr><td>Do general rules help?</td><td>Flat ball; rules from many mazes; the rules of the wrong kind of maze</td><td>Both of the above</td></tr>
<tr><td>Where</td><td colspan="2">The 40 unseen random mazes, closed and new. Then a second set with corridors and rooms, split into training and unseen mazes</td></tr>
<tr><td>Go on if</td><td colspan="2">Design 3 beats v2 + trust on tasks in unseen mazes, and \(I\) beats "nearest untried place" with no goal</td></tr>
<tr><td>If not</td><td colspan="2">If "nearest untried place" is as fast, use it: it is simpler. If one number per cell is as good, drop the whole maps. If the rules do not help even with corridors and rooms, drop level 3</td></tr>
</tbody></table></div>
<div class="col"><p>The numbers to beat, v2 + trust in the same kind of logic test: 73 % in closed, 47 % in new, and 49 % and 55 % in two random mazes.</p>
<p><strong>What is not solved:</strong></p>
<ul>
<li><strong>The camera sees the whole maze.</strong> A network could perhaps read the walls from one image, and then there is little left to explore. Curiosity matters most when the agent sees only what is near it, or when its vision cannot be trusted in a new maze.</li>
<li><strong>Shared places.</strong> A map can only be compared between mazes if place 17 means the same spot in each. The many‑maze model allows this with 2.5 % of places wrong, but that readout was fitted on true positions.</li>
<li><strong>The reflex.</strong> Nobody has steered with the many‑maze model yet.</li>
<li><strong>A grid of cells is a gift.</strong> In the kitchen there are no cells. There a "map" would be a list of which changes are possible from which state.</li>
<li><strong>Curiosity has failed us before.</strong> In November, in AntMaze, it was not clearly better than random play. About 70 % of the hops failed at first, so most tries taught nothing. A reflex that works comes first.</li>
</ul></div>
'''
