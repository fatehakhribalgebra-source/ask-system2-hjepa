# 3 Dec 2026: handoff of the design chat

This chat only designs and discusses. The other chat builds and runs; its notes are in [2026-12-03.md](2026-12-03.md).

## Where things are
- Design page: `docs/design/math_approach.html`. Section 14 = v2, 15 = Design 1, 16 = Design 2, 17 = Design 3.
- Sections 15–17 are generated: edit `docs/design/make_designs_15_17.py` (and `make_design3.py`), then run it. Do not edit them in the page.
- Maps of different mazes for each latent: `results/pointmaze_ts/many_mazes/{distance_maps,latent_layouts}.png`.
- v2 + trust rule in other mazes: `results/pointmaze_ts/level2/trust_maps.png` and `trust_maps.json`.
- Replays: `results/pointmaze_ts/s2/{replays_3ahead,replays_fast,replays_fastmap}`.

## The three designs (none of them built as a whole)
1. **Active inference on H-JEPA.** Two build stages. The first step (1a) is only v2 + the trust rule.
2. **Hopfield–Boltzmann pyramid.** Gradient descent only at level 1; the levels decide together.
3. **Many maps and curiosity** (written today). No map at the start, about 1,000 possible maps with weights, go where they disagree. The first test is logic only, with no vision.

## What we learned
- **The fast level (h)** gets 100% in the original maze because it learned that maze. It does not adapt: 72% closed, 64% new. Fateh is not comfortable with it. The current recommendation is to keep it only as a comparison: the maze is level 2's job.
- **v2 in changed mazes:** 46% closed, 54% new (3 ahead, seed 42, each task alone).
- **Trust rule, logic test only** (told its position), map as it is → with trust: closed 64 → 73%, new 37 → 47%, two random mazes 32 → 49% and 44 → 55%. It can remove connections, never add them.
- **Many-maze model** (`checkpoints/ts_many/long_f05.pt`, no h): always moving to the nearest-looking state reaches far goals in 67% of cases in 40 unseen mazes; straight-line distance gets 55%, the lab latent 9%. Offline only, nobody has steered with it.
- **Overshoot in the replays** seems to come mostly from MPC-GD, which scores only the last predicted step. Scoring all steps (`mode="all"`) is an idea, not tested.
- **Our random mazes have almost no structure:** a cell has 0.915 bits of uncertainty alone, 0.886 when three neighbours are known. Design 3's general rules need mazes with corridors and rooms to show much.

## Open, and Fateh said "not now" to all of these
- Design 3 logic test (plan in section 17).
- Step 1a: v2 + trust with real vision and steering, with the fast level as an extra comparison.
- Steering with the many-maze model.
- Kitchen check from this chat (the other chat has since done its own Kitchen work).
