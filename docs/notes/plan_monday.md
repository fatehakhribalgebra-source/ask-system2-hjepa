# Three machines, Monday 7 to Thursday 10 December

**Goal for Thursday evening:** a complete paper draft with one strong result, two supporting worlds and honest limits. Friday 11 and Saturday 12 are the buffer before your 12 December deadline.

## The paper in one sentence

> A System 2 that learns its map only from its own play, and doubts it, makes a frozen JEPA reach goals in worlds it has never seen.

| Part of the paper | World | Status today | Role |
|---|---|---|---|
| Main result | PointMaze, mazes never seen | Explorer works, goals on its own map not built | Must work |
| Same idea, harder body | AntMaze | Play map got 51 %, H-JEPA's planner 73 % (paper) | Should work |
| Same idea, no navigation | Push-T | Code ready, never run | If Tuesday's check passes |
| Same idea, unknown rules | ARC-AGI-3, 5 public games | Not started | Small study |
| Goal images, no world to act in | ARC-AGI-2 | Not started | Small pilot, appendix |

If time runs out, cut from the bottom up. PointMaze is never cut.

## Before anyone leaves today

1. **Commit and push today's work.** The last commit is from 3 December, and the PC is wiped on restart. `checkpoints/` is not covered by the autosave: add it by hand (`hops.pt`, `hops_picture.pt`, `slow_K4_w0.5.pt`).
2. Put this plan and the `s2_on_l2` folder (H-JEPA level 2) in the repository, so all three machines have them.

## Who does what

| | Machine 1 | Machine 2 | Machine 3 |
|---|---|---|---|
| **World** | PointMaze | AntMaze, then Push-T | ARC-AGI-3, then ARC-AGI-2 |
| **Also** | Owns the shared System 2 code and the paper text | Owns the comparison with H-JEPA | Trains the second level-1 seed for PointMaze (its GPU is free) |
| **Branch** | `paper-m1` | `paper-m2` | `paper-m3` |

| Day | Machine 1 | Machine 2 | Machine 3 |
|---|---|---|---|
| **Mon 7** | Goals on its own map. Join double places. Choose the level 2 by 15:00 | Restore. Run H-JEPA's planner again here. Collect play | Start the level-1 training. Connect 5 games. Random and "nearest untried" baselines |
| **Tue 8** | Learning during tasks. Tune on dev mazes only | Play map against H-JEPA, 50 tasks x 3 seeds. Push-T download and first 3 tasks | Our explorer on the 5 games |
| **Wed 9** | **Freeze at 12:00.** Final runs on new mazes, both level-1 seeds | Finish AntMaze. Push-T 50 tasks if Tuesday's check passed | Final ARC-AGI-3 runs. ARC-AGI-2 pilot, at most 4 hours |
| **Thu 10** | Figures, replays, full draft by 18:00 | Tables, then check every number in the draft against its file | Related work, limits, appendix |

## Checks that decide what stays

| When | Check | If not |
|---|---|---|
| Mon 15:00 | H-JEPA level 2 predicts 20 env steps ahead better than level 1 (39 % wrong) | Use level 1 with the place map, and say so |
| Mon 18:00 | PointMaze: goals on its own map run end to end on 10 tasks | All of Tuesday goes to this; Machine 3 pauses ARC-AGI-2 for good |
| Tue 12:00 | AntMaze: play map has at least 50 of 64 places connected both ways | Use random play (it had 62 of 64), report curiosity as not helping there |
| Tue 18:00 | Push-T: the pipeline solves at least 1 of 3 tasks | Drop Push-T |
| Wed 12:00 | Design frozen | No changes after this, only runs |
| Wed 18:00 | PointMaze: our full system beats "no System 2" by more than 8 points | Write the paper about *when* System 2 helps, not *that* it helps |

## Rules for every machine

- System 2 learns **only from its own play**. Anything that uses a dataset gets its own row, marked "offline map".
- The final test mazes and tasks are run **once**, after Wednesday 12:00.
- Compare only runs from the same machine, on the same tasks. Report mean ± standard error. Under 8 points is noise.
- Dreams are guesses, never counted as experience. That hurt three times in November.
- Push at 13:00 and 17:30. These PCs are wiped on restart, so plan no overnight runs.
- Each machine writes only its own file: `results/paper/m1.md`, `m2.md`, `m3.md`.

---

## Machine 1: PointMaze (the main result)

**Why it can win:** scoring every imagined step already brought our many-maze model to 94 % in the new maze, but only 60 % in the closed one. The closed maze needs a detour, and steering straight at the goal cannot find one. That is System 2's job.

**First message for Claude on this machine:**

```text
Read docs/notes/plan_monday.md, then docs/design/explorer_design.html and docs/notes/2026-12-04_handoff.md. You are Machine 1, branch paper-m1.
Build on system2/explorer.py and experiments/pointmaze_ts/explore_jepa.py. In this order:
1. Join double places (today about 1.5 places for each real one).
2. Goals on its own map: nearest remembered place to the goal picture, route, aim 3 places ahead, level 1 steers with every imagined step scored.
3. The map keeps learning while it is given tasks, failures included.
4. Level 2: compare the H-JEPA level 2 in experiments/pointmaze_ts/s2_on_l2 with hops_picture on the 40 dev mazes. Decide by Monday 15:00.
5. Generate 100 NEW test mazes with a new seed. Do not look at them until Wednesday 12:00.
Final table, each maze and task paired: lab model; our level 1 alone; + System 2 without curiosity; + System 2 without level-2 guesses;
full System 2 after one play and after two plays; full System 2 still learning during tasks. Two level-1 seeds.
Also report the closed maze and the known maze. Start the paper text on Monday with the method section.
```

**Done means:** one table, one coverage curve, one "success against amount of play" curve, 4 replays including one failure.

## Machine 2: AntMaze, then Push-T

**Be careful here.** The 76 % used a map from the validation split, so it cannot be the headline. The map from play got 51 %, because play stayed near home and the map broke into pieces. The new explorer plans where to go next, so it may fix exactly that. This is not certain.

**First message for Claude on this machine:**

```text
Read docs/notes/plan_monday.md, RESTORE.md (AntMaze and Push-T parts) and docs/HISTORY.md sections 5 to 7. You are Machine 2, branch paper-m2.
Tell me the download sizes before downloading.
AntMaze, with --deterministic:
1. Run H-JEPA's own planner (gd) on 50 tasks x seeds 42, 43, 44 on this machine. This is the baseline.
2. Collect play for each seed: random, and curious with the new "where do I learn most for the least travel" rule.
   Do not start play from the evaluation tasks' start states.
3. Build the K=64 map with the sliding window. Check connectivity before any evaluation (map_connectivity.py).
4. Run the play map on the same 50 tasks x 3 seeds. Report success, steps, and the share of steps System 2 decided itself.
   Report tasks 13-49 separately: 0-12 were used for tuning.
Push-T, from Tuesday: 2-level checkpoint, tasks 0-2 first, then 50 tasks. The expert train split gives an "offline map" row, marked as such.
Paper numbers to compare with: H-JEPA 2 levels 45.3, LeWM 40.0.
```

**Done means:** one paired table for AntMaze, and for Push-T either a table or one sentence saying it was dropped.

## Machine 3: ARC-AGI-3, then ARC-AGI-2

**ARC-AGI-3 fits the idea well:** the rules are not given and must be found by trying. Games run locally without the server, at about 2,000 frames per second. The official score is `(human actions / our actions)²` per level, so wasted actions cost a lot.

**Set expectations:** agents built on large language models solve 15 to 20 of the 25 public games. We will not match that. Our claim is only that the same System 2 explores better than random and "nearest untried", with no language model and no training on games.

**ARC-AGI-2 is different from what you described.** The example pairs do have output pictures, but the output of the *test* is hidden: it is the answer. So there is no goal image to steer to at test time, and no world to act in. What we can do: use the example outputs as goal images, search for one sequence of grid operations that reaches **all** of them, then apply it to the test input. This gives a real score, probably a very low one.

**First message for Claude on this machine:**

```text
Read docs/notes/plan_monday.md and system2/explorer.py. You are Machine 3, branch paper-m3.
First, start the second seed of the many-maze level 1 (train_many.py, same settings as long_f05, new seed; add a --seed option, it is fixed to 0 now).
ARC-AGI-3: pip install arc-agi in its own environment (check that it works on Windows first). I will give you an API key to download the games.
1. Choose 5 public games BEFORE testing any agent, and write down why. Keep them.
2. A place = a distinct screen (ignore counters and timers). A connection = an action that was really tried.
3. Agents: random; nearest untried action; ours (curious, with guesses of which actions change something, learned only in that game).
   Same action budget for all, 5 seeds.
4. Report levels solved, distinct screens found per 1,000 actions, and the official score.
ARC-AGI-2, Wednesday only, at most 4 hours, CPU: a small fixed set of grid operations; search for one sequence that turns every example input
into its output; apply it to the test input, two attempts. Develop on the training tasks. Run the 120 public evaluation tasks once.
```

**Done means:** one table for 5 games, one exploration curve, and one honest paragraph for ARC-AGI-2.

---

## What "publishable" means here

- **Realistic by Thursday:** a complete draft good enough for a workshop paper or an arXiv preprint, and for your MSc.
- **Not realistic by Thursday:** a main-conference paper. That would need more seeds, more baselines and a full literature check.
- **Biggest risk:** today the explorer covers no more of the maze than random pushes do (65 % against 64 % after one play). Its advantage must show in **reaching goals with the map**, which is not built yet. That is why Machine 1 does this first.

## Decisions only you can make

1. **AntMaze fallback:** if the play map fails, may Machine 2 use the train-split map, marked "offline"? You cancelled that run on 2 December, so it is not in the plan.
2. **ARC-AGI-3 key:** you need to create it yourself on the ARC Prize site. Without a key only three games are available.
3. **Third machine:** I assume it has the same GPU as the other two (RTX 5070 Ti, 16 GB). If it is weaker, the level-1 training moves to Machine 1 on Monday.
4. **Kitchen:** left out, as you decided on 4 December.

