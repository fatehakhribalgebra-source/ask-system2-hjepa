# What is System 2 for? (4 Dec 2026, draft for discussion, nothing built)

**Proposal in one sentence.** System 1 knows what is usually true; System 2 finds out what is true *here*, by keeping its doubts and turning them into experiments.

## What our own results say

| Result | What it says about System 2 |
|---|---|
| PointMaze, the known maze: 50/50 and 49/50 with a good latent and no map | Where System 1 knows the world, System 2 adds nothing |
| AntMaze: 76.0 ± 4.2 % against 73.3 ± 3.5 % | "A better planner" is at best a small gain. (The paired 82 % against 56 % used a map from the validation split) |
| Old map in a changed maze: 46 % closed, 54 % new, worse than no map (72 %, 64 %) | A stored map of one world is not System 2's knowledge. It can be a burden |
| Dreams counted as experience hurt three times (24 and 26 Nov) | Dreams propose, reality decides |
| Many-maze JEPA, unseen mazes: 91 % right one push away, 1.4 % wrong when sure; one dreamt hop further it is as good as a guess (4 Dec) | System 1 knows "here, now". It does not know "there, later" |
| Trust rule of six numbers learned in other mazes: 5 → 63 % over ten tasks, plain counting 2 → 0 % (logic test, 3 Dec) | What carries over to a new world is *how far to trust yourself*, not the map |
| The rule that turns dreams into probabilities was fitted on other mazes and holds in unseen ones (4 Dec) | The same, found a second time |
| AntMaze play: curious not separable from random; about 70 % of the hops failed | Curiosity needs experiments that can succeed. First a working reflex |
| Kitchen, new combinations: 18 % → 75 % and 58 % (objects given by us) | System 1 had all the parts. What was missing was deciding what is still to do in *this* case |

## What the papers add

- **Friston et al. 2512.21129.** What is worth finding out depends on what you already believe, and that changes with every observation. So it cannot be stored as a fixed habit: "one can learn to infer, one cannot learn to be curious" is their point. That is a reason for System 2 to exist beside any System 1, however large. Their hypotheses were given; ours must come from somewhere.
- **CARL, Cvjetko et al. 2026 (cellular automata).** An agent that sets itself many goals learns to steer a system whose rules it was never told. Charging for every action made it look for states that keep themselves going, so it nudges and then lets go. Its goals still come from the designers; they name "deciding what to investigate" as the open part. That open part is System 2's job here.

## The proposal

System 2 is the only part that holds what is **not in the weights**: beliefs about this world, with doubt. Three jobs:

1. **Doubt.** Keep several explanations of this world. Start from what System 1 expects. An explanation is mainly *where System 1 is wrong here*: a list of exceptions, not a full map of the world.
2. **Ask.** Choose the next goal for System 1. A goal from curiosity and a goal from a task are the same message to System 1; only the reason differs (expected free energy: learn, or get what I want).
3. **Let go.** When the explanations agree, stop asking and leave the work to System 1. Speak only when it changes what will happen.

Two speeds of learning: this world's exceptions, in a few tries, thrown away or stored afterwards; and, over many worlds, how far System 1 can be trusted and where. The second is what makes the first fast.

## What would show it is wrong

- "Go to the nearest untried place" covers and maps as fast: then the doubts are not worth keeping.
- A System 1 trained on more mazes makes the gain vanish everywhere: then System 2 was only repairing a weak model.

The second is a real danger in our mazes. The camera sees every wall, so a better System 1 could read the whole map from one picture. The role is only tested properly where the truth **cannot be seen, only tried**: an invisible wall, a one-way passage, a slippery patch. There no picture and no pretraining can give the answer. It is also the three-ball game in a maze, and the kind of thing ARC-AGI-3 asks for.

Not checked: whether others already claim "System 2 as exceptions to a pretrained world model". That needs a literature search before the paper says it is new.

## The slow level (4 Dec)

Trained again on 2,000 mazes over the frozen many-maze JEPA, 40 unseen mazes:

| | Position wrong | Way round walls (detours) | State far from its place (12 places) | 20 steps ahead, wrong |
|---|---|---|---|---|
| Level 1 | 2.5 % | 0.45 | 0.1 % | 39 % (rolled 4 steps) |
| Slow level, 2 Dec recipe | 95 % | 0.13 | 28 % | 96 % |
| Slow level, must keep the ball apart inside each maze | 6.7 % | 0.50 | 0.6 % | 54 % |
| Straight line (true positions) | – | 0.54 | 2.2 % | – |

The recipe unchanged forgets the ball. The corrected one is usable, but better than level 1 in nothing that matters yet. One seed.
