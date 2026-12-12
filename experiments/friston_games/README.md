# Friston's games: agents alone and on the ant (8–11 Dec)

System 2 = an exact discrete active-inference agent (`ask/system2/friston_games/`). The T-maze over places H, C, A, B and
the three-ball rule game (Friston et al. 2025, arXiv:2512.21129).

- `run_agents.py`: R0 (perfect walker) and R1 (walker that fails with probability p). Gave the R0 table in
  `results/friston_games/R0_2026-12-08/`.
  `python experiments/friston_games/run_agents.py --game tmaze --cond known --games 64 --trials 32`
- `gate_g5_tmaze.py`: gate G5. D = the symbolic game; V = the same game played by the MuJoCo ant, outcomes read by
  `ask/system2/perception.py`. PASS = bit-identical JSON in every game. `python experiments/friston_games/gate_g5_tmaze.py`
  (add `--schedules r0 --games 64 --variants tmaze_known,tmaze_learn,tmaze_learn_soph` for the R0 schedule).
- `gate_g5_colour.py`: the same for the colour game. Fails by design (docs/lessons.md, item 10). Kept as a record.
- `walk_test.py`, `play_on_ant.py`: the games walked by the frozen ant H-JEPA (needs torch, H-JEPA and its checkpoint).
- `build_replay_page.py` + `replay_template.html`: the replay page.

Check everything here with `python scripts/check_g4.py`.
