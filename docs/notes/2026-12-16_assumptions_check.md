# The math's assumptions about the world model, against this week's runs (16 Dec 2026)

Math: "Active Inference over a Learned Latent: from One Latent to Where and What" (working note, 11 Dec, v4).
Runs read for this check:
- Column cue game 1, today's places (cue_low), ResNet 128-d where head, `--show` (results/pointmaze_ego/food_game_resnet128_column_cuelow/results.json, branch column-cue-3d-replay-2026-12-15)
- Head table and games of 15 Dec (docs/notes/2026-12-15_results.md, commit c86032c)
- Push-T content and geometry tests (results/pusht/NOTES.md, branch pusht-content-geometry-2026-12-16, state 16 Dec 18:20)

Column game 2 added on 16 Dec (results/pointmaze_ego/food_game_resnet128_column_cuelow_g23). Game 3 stopped when the cloud machine restarted and was not rerun.

| # | Assumption in the math | Where | What the runs show | Verdict |
|---|---|---|---|---|
| 1 | A thing the agent recognises is a prototype, the centroid of its encoded frames, read by the nearest prototype within its own group | eq. 2 | Cue: 2 groups from 12 unlabeled looks, purity 1.00. Food read from DINOv2 CLS: 12 of 12 right before the game, and the in-game food read agreed with the truth on 15 of 16 trials in game 1 and 16 of 16 in game 2 | Holds |
| 2 | Absence is an outcome: no "nothing" prototype, an empty arm is no event within radius r | §1, §7 | No empty-arm picture anywhere. The 12-visit food check had 6 empty arms, all read as no food | Holds |
| 3 | Location is read, not inferred (s_loc = k*) | §3 | Place belief right after 51 of 52 walks in game 1 and 45 of 46 in game 2 (0.98 both). Median where error 0.13 to 0.14 m | Holds |
| 4 | System 1 reaches a chosen prototype by planning in the latent with the world model, and arrival is read, not assumed | eq. 10 | Walks planned on the ResNet 128-d where latent reached the goal 51 of 52 times (game 1) and 45 of 46 (game 2). Short walks from H: ResNet 18 of 18, DINOv2 128-d 13 of 18, DINOv2 384-d 9 of 18. Push-T: planning on geometry solves 96.7% of 150 tasks (the paper's Slow SVReg: 87.3%). The last look at the cue or an arm is given by the game (`--show`), since the model has no attention to objects yet | Holds for the walks; the last look is setup |
| 5 | Where (ξ): distances in the geometry latent track paths | eq. 11 | ResNet 128-d: path rho 0.88, map score 0.80. DINOv2 384-d: path rho 0.43 to 0.73, and almost flat inside both arms with the handoff's setup | Holds for the ResNet 128-d head, not yet for the 384-d heads |
| 6 | What (ζ): cues and food form separate clusters | eq. 11 | Cue purity 1.00 from unlabeled looks; food 12 of 12; the column and the ball cue fall in different groups | Holds |
| 7 | Where and what are read separately, so the joint readout is the product w(m,n) = wξ(m) wζ(n) | eq. 12 | On 15 Dec the flashing celebration screen at the food moved the place reading (a content event changed "where"). With the flag cheese, content no longer moves the place read (place belief 0.98) | Holds once content events leave the geometry alone; that is why the celebration screen was dropped |
| 8 | Content adds to planning beyond geometry (Part II's two coordinates feed the plan) | §7, §12 | Push-T, goals 25 steps away: geometry alone 96.7%, geometry + content 96.7%, content alone 77.3%. Goals 50 steps away, a first look at 16 tasks: geometry 9 of 16, both 11 of 16; full runs still to come | Not shown yet: the standard test is near its ceiling; the far-goal runs decide it |
| 9 | Side and rule are learned from what the agent reads, with the cue at C | §8 to §10 | Column game 1: food 11 of 16, 7 of 8 in the second half; cue first in 7 of 8 second-half trials, food on every one of them. Game 2: food 11 of 16, 5 of 8 in the second half; it went straight to arm B on trials 2 to 11, then visited the cue every trial from trial 12 and ate every time | Holds; game 2 found the cue later (trial 12) than game 1 |

Notes
- One trained model per head and one game so far for the column cue, so small differences mean little.
- Items 4 and 7 describe the game's setup (the last look, the flag cheese), not limits of the model.
